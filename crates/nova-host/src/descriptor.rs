//! The title's descriptor heaps on the host. Each title heap of views or samplers gets a host heap of the same count
//! (views capped at the translator's heap size, pso::VIEW_HEAP; its last slot stays null: translated shaders clamp
//! indices there), shader-visible if the title's is, plus a CPU-only shadow of every slot: D3D12 copies descriptors
//! only from CPU-only heaps, and the title copies from heaps it also binds. A view the title writes is made in the
//! shadow at its index, then copied to the visible heap; a copy of slots is a copy between shadows, then to the
//! visible heap. Render target and depth view heaps stay records in the title's slots (present.rs).
//!
//! Not yet: placed views (the console's views of memory by address: textures need the host's copy of that memory,
//! the detile step), the console's own sampler description, a view of a buffer in PC memory the GPU does not see
//! there; they get null views (counted).

use std::collections::HashMap;
use std::sync::{Mutex, RwLock};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use nova_d3d12x::heap::{DescriptorHeap, locate};
use nova_d3d12x::object::This;
use nova_d3d12x::resource::Resource;
use nova_d3d12x::view::View;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN};

use crate::present::gpu;
use crate::states::{FastMap, FastSet};

/// Views made, null views (nothing the host can show yet), placed views left null, console samplers left as the
/// default, writes and copies outside the host heap's slots, heaps mirrored.
pub static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Why views were left null: constant buffers at no GPU address, not 256-aligned, too big for their region; shader
/// views of buffers the host refuses, of depth textures, of nothing the host has; unordered views of buffers refused,
/// of textures without unordered access, of nothing; placed views not handled.
pub static WHY: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

#[derive(Clone, Copy)]
enum RingRefresh {
    Cb(u64, u32),
    AlignedBuf(u64, u32, u64),
    CpuBuf(u64, u32, u64),
    /// Dynamic placed texture (`mips == 1, slices == 1, <= 16 MiB`): recorded on the consuming command list piece
    /// and checked for CPU-RAM / mirror currency immediately before GPU submission (`placed::record_for_submit`).
    PlacedTex(u64),
}

impl RingRefresh {
    fn run(self) {
        match self {
            RingRefresh::Cb(address, size) => {
                crate::placed::constant_copy(address, size);
                REFRESHED.fetch_add(1, Relaxed);
            }
            RingRefresh::AlignedBuf(address, size, align) => {
                crate::placed::aligned_buffer_copy(address, size, align);
                REFRESHED.fetch_add(1, Relaxed);
            }
            RingRefresh::CpuBuf(address, size, ring_off) => {
                crate::placed::refresh_cpu_copy(address, size, ring_off);
                REFRESHED.fetch_add(1, Relaxed);
            }
            RingRefresh::PlacedTex(_) => {}
        }
    }

    fn run_or_record(self, placed: &mut Vec<u64>, refreshed: &mut FastSet<(u64, u64)>) {
        match self {
            RingRefresh::PlacedTex(address) => {
                if !placed.contains(&address) {
                    placed.push(address);
                }
            }
            RingRefresh::Cb(address, size) => {
                if refreshed.insert((address, u64::from(size))) {
                    self.run();
                }
            }
            RingRefresh::AlignedBuf(address, size, align) => {
                if refreshed.insert((address, u64::from(size) | (align << 32))) {
                    self.run();
                }
            }
            RingRefresh::CpuBuf(_, _, ring_off) => {
                if refreshed.insert((ring_off | (1u64 << 63), 0)) {
                    self.run();
                }
            }
        }
    }
}

/// Dynamic ring state guarded by its own `RwLock` so `relocate_table` runs 100% under `HEAPS.read()`
/// without ever taking a global `HEAPS.write()` lock, and all 8 recording threads hit the cross-list cache in parallel!
struct DynRing {
    next: u32,
    quarter: u32,
    marks: [u64; 4],
    cache: FastMap<(u32, u32), (u32, u64)>,
}

pub struct HostHeap {
    pub kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    pub count: u32,
    pub shadow_count: u32,
    pub step: u32,
    shadow: ID3D12DescriptorHeap,
    shadow_start: usize,
    pub visible: Option<ID3D12DescriptorHeap>,
    visible_start: usize,
    /// View heaps: the bytes per element (and integer format bits) of the buffer view at each slot, for shaders that
    /// pick a buffer by an index they compute (nvrt_shader::emit::SLOT_STRIDES; Nova's descriptor/host.rs
    /// `view_stride_word`): our copy (sized to `shadow_count`), and for a visible heap the upload buffer the GPU reads
    /// (GPU address, mapping, element count).
    strides: Vec<u32>,
    strides_gpu: Option<(ID3D12Resource, u64, usize, usize)>,
    /// What each slot holds (`kind_of`), for the log of a draw's tables (draw.rs `told`).
    kinds: Vec<u8>,
    /// Title GPU address of the buffer/view at each slot (for `USER_VIEW_ADDRESS` in draw.rs).
    addrs: Vec<u64>,
    /// Visible heaps: the tag (source slot, write number) of the view last brought into each slot from where it was
    /// made (`ensure`).
    sources: Vec<(u64, u32)>,
    /// Slots holding a view copied into one of our rings (unaligned CBV, aligned GPU buffer, or persistent CPU buffer):
    /// refreshed when a draw reads the slot (`refresh_constants`).
    cbs: FastMap<u32, RingRefresh>,
    /// Dense 1-bit-per-slot presence mask for `cbs` so `prepare_table`/`relocate_table` scan 64 slots per cycle
    /// instead of doing SipHash lookups on empty slots.
    cbs_bits: Vec<u64>,
    /// Slots holding a host-rendered texture view `(texture, is_uav)`, so `draw.rs` transitions G-Buffer/depth/UAV
    /// textures out of `RENDER_TARGET` / `DEPTH_WRITE` / `COMMON` before shaders read or write them.
    textures: FastMap<u32, (ID3D12Resource, bool)>,
    /// Dense 1-bit-per-slot presence mask for `textures`.
    tex_bits: Vec<u64>,
    /// Slots holding a hardware ray-tracing TLAS SRV (`slot -> console_va`), for [`refresh_tlas_views`].
    tlas_slots: HashMap<u32, u64>,
    /// Retained host TLAS buffers (`slot -> ID3D12Resource`) so a TLAS cannot be freed while a descriptor points to it.
    tlas_kept: HashMap<u32, ID3D12Resource>,
    /// The title heap's memory (slot 0's handle), its slot size, end address, and power-of-two shift.
    title_start: u64,
    title_step: u64,
    title_end: u64,
    title_shift: u32,
    /// Dynamic ring of slots at the top of a visible view heap (just below memdir::base()) for tables whose title
    /// index exceeds the 1M shader-visible heap cap.
    dyn_base: u32,
    dyn_len: u32,
    /// Dynamic ring state + cross-list cache guarded by its own `RwLock` so `relocate_table`
    /// runs 100% under `HEAPS.read()` and cache hits run in parallel across all recording threads!
    dyn_ring: RwLock<DynRing>,
}

/// The dynamic ring's slots. With 16,384 it wrapped several times a frame in gameplay and its tables were written over
/// while lists that read them still waited on the GPU: GPU-based validation saw compute 4401d482ef24797c (the culling
/// chain's first step) read a constant buffer view as an unordered access view at ring slots 980,985..990,224, and that
/// chain hung the GPU in every run (run-20261201-012006). Now 2^18 (title slots past 1M minus this go to the ring), and a
/// quarter is not written again before the GPU passed the lists that read it.
const DYN_SLOTS: u32 = 1 << 18;
/// Relocations that waited for the GPU to pass a ring quarter before writing it again.
pub static RING_WAITS: AtomicU64 = AtomicU64::new(0);
/// Tables past the visible heap cap relocated into the dynamic ring.
pub static RELOCATED: AtomicU64 = AtomicU64::new(0);

// SAFETY: D3D12 objects are free-threaded; read-only lookups under `with_read` only read immutable handles/maps.
unsafe impl Send for HostHeap {}
unsafe impl Sync for HostHeap {}

static HEAPS: RwLock<Option<FastMap<usize, HostHeap>>> = RwLock::new(None);

/// The device went after a view: no more views.
static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn with<T>(f: impl FnOnce(&mut FastMap<usize, HostHeap>) -> T) -> T {
    f(HEAPS.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(FastMap::default))
}

fn with_read<T>(f: impl FnOnce(&FastMap<usize, HostHeap>) -> T) -> T {
    {
        let g = HEAPS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = g.as_ref() {
            return f(m);
        }
    }
    with(|m| f(m))
}

/// An upload buffer of `n` dwords (zeroed), its GPU address, its mapping, and its element count.
fn strides_buffer(device: &ID3D12Device, n: usize) -> Option<(ID3D12Resource, u64, usize, usize)> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (n * 4) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; the mapping lives as long as the buffer.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut r,
            )
            .ok()?;
        let r = r?;
        let mut at: *mut std::ffi::c_void = std::ptr::null_mut();
        r.Map(0, None, Some(&mut at)).ok()?;
        if at.is_null() {
            return None;
        }
        std::ptr::write_bytes(at.cast::<u8>(), 0, n * 4);
        let va = r.GetGPUVirtualAddress();
        Some((r, va, at as usize, n))
    }
}

/// The strides word of a view (0: not a buffer view): its structure stride, 1 for raw, else its format's element
/// bytes, with VIEW_INTEGER / VIEW_SIGNED for typed integer formats (Nova's `view_stride_and_kind`).
fn stride_word(v: &View) -> u32 {
    use nvrt_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let word = |d: &[u8], i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap_or([0; 4]));
    // (format, stride, flags) of a buffer view: SRV buffer member at +16 (first u64, count, stride +28, flags +32),
    // UAV at +8 (first u64, count, stride +20, counter offset u64, flags +32).
    let (d, unordered): (&[u8], bool) = match v {
        View::Resource { desc: Some(d), .. } => (&d[..], false),
        View::Unordered { desc: Some(d), .. } => (&d[..], true),
        View::PlacedResource { resource, desc } if word(resource, 0) == 1 => (&desc[..40], false),
        View::PlacedUnordered { resource, desc } if word(resource, 0) == 1 => (&desc[..40], true),
        _ => return 0,
    };
    if word(d, 4) != 1 {
        return 0;
    }
    let format = nova_d3d12x::format::pc_format(word(d, 0));
    let (stride, flags) = if unordered { (word(d, 20), word(d, 32)) } else { (word(d, 28), word(d, 32)) };
    let raw = flags & 1 != 0;
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        nova_d3d12x::resource::element(format).map_or(0, |(b, _)| b as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    bytes | kind
}

impl HostHeap {
    fn set_stride(&mut self, index: u32, w: u32) {
        let i = index as usize;
        if let Some(e) = self.strides.get_mut(i) {
            if *e == w {
                return;
            }
            *e = w;
        } else {
            return;
        }
        if index < self.count
            && let Some((_, _, at, len)) = &self.strides_gpu
            && i < *len
        {
            // SAFETY: inside the mapped buffer (as long as the GPU strides table).
            unsafe { (*at as *mut u32).add(i).write(w) };
        }
    }

    fn set_visible_strides(&self, slot: u32, words: &[u32]) {
        let base = slot as usize;
        if let Some((_, _, at, len)) = &self.strides_gpu {
            let count = words.len().min(len.saturating_sub(base));
            if count > 0 {
                // SAFETY: `base..base + count` is inside the mapped strides buffer and exclusively reserved by `dyn_ring`.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), (*at as *mut u32).add(base), count) };
            }
        }
    }

    #[inline]
    fn set_cb(&mut self, index: u32, cb: Option<RingRefresh>) {
        let w = (index >> 6) as usize;
        let bit = 1u64 << (index & 63);
        match cb {
            Some(c) => {
                self.cbs.insert(index, c);
                if let Some(e) = self.cbs_bits.get_mut(w) {
                    *e |= bit;
                }
            }
            None => {
                if self.cbs_bits.get(w).is_some_and(|&e| e & bit != 0) {
                    self.cbs.remove(&index);
                    self.cbs_bits[w] &= !bit;
                }
            }
        }
    }

    #[inline]
    fn set_tex(&mut self, index: u32, tex: Option<(ID3D12Resource, bool)>) {
        let w = (index >> 6) as usize;
        let bit = 1u64 << (index & 63);
        match tex {
            Some(t) => {
                self.textures.insert(index, t);
                if let Some(e) = self.tex_bits.get_mut(w) {
                    *e |= bit;
                }
            }
            None => {
                if self.tex_bits.get(w).is_some_and(|&e| e & bit != 0) {
                    self.textures.remove(&index);
                    self.tex_bits[w] &= !bit;
                }
            }
        }
    }

    #[inline]
    fn set_tlas(&mut self, index: u32, tlas: Option<(u64, Option<ID3D12Resource>)>) {
        match tlas {
            Some((va, kept)) => {
                self.tlas_slots.insert(index, va);
                if let Some(res) = kept {
                    self.tlas_kept.insert(index, res);
                } else {
                    self.tlas_kept.remove(&index);
                }
            }
            None => {
                if !self.tlas_slots.is_empty() {
                    self.tlas_slots.remove(&index);
                    self.tlas_kept.remove(&index);
                }
            }
        }
    }

    #[inline]
    fn has_cb(&self, index: u32) -> bool {
        self.cbs_bits.get((index >> 6) as usize).is_some_and(|&e| (e >> (index & 63)) & 1 != 0)
    }

    #[inline]
    fn has_tex(&self, index: u32) -> bool {
        self.tex_bits.get((index >> 6) as usize).is_some_and(|&e| (e >> (index & 63)) & 1 != 0)
    }

    #[inline]
    fn for_each_bit(bits: &[u64], start: u32, end: u32, mut f: impl FnMut(u32)) {
        if start >= end || bits.is_empty() {
            return;
        }
        let max_slot = (bits.len() as u64).saturating_mul(64).min(u64::from(end)) as u32;
        if start >= max_slot {
            return;
        }
        let mut w = (start >> 6) as usize;
        let last_w = ((max_slot - 1) >> 6) as usize;
        while w <= last_w {
            let mut word = bits[w];
            if word != 0 {
                let base = (w as u32) << 6;
                if w == (start >> 6) as usize {
                    word &= !0u64 << (start & 63);
                }
                if w == last_w {
                    let rem = max_slot & 63;
                    if rem != 0 {
                        word &= (1u64 << rem) - 1;
                    }
                }
                while word != 0 {
                    let b = word.trailing_zeros();
                    word &= word - 1;
                    f(base + b);
                }
            }
            w += 1;
        }
    }
}

/// Title GPU address of a view (for `USER_VIEW_ADDRESS`, which shaders pass into `memdir` to read/write by pointer).
fn view_title_address(v: &View) -> u64 {
    let word = |d: &[u8], i: usize| u32::from_le_bytes(d[i..i + 4].try_into().unwrap_or([0; 4]));
    let qword = |d: &[u8], i: usize| u64::from_le_bytes(d[i..i + 8].try_into().unwrap_or([0; 8]));
    let buf_off = |d: &[u8], unordered: bool| -> u64 {
        let fmt = nova_d3d12x::format::pc_format(word(d, 0));
        let (first, stride, flags) = if unordered {
            (qword(d, 8), word(d, 20), word(d, 32))
        } else {
            (qword(d, 16), word(d, 28), word(d, 32))
        };
        let eb = if stride > 0 {
            u64::from(stride)
        } else if flags & 1 != 0 {
            4
        } else {
            nova_d3d12x::resource::element(fmt).map_or(0, |(b, _)| u64::from(b))
        };
        first.saturating_mul(eb)
    };
    match v {
        View::Constants { address, .. } => *address,
        View::Resource { resource, desc } => {
            if let Some(d) = desc
                && word(d, 4) == 11
            {
                let loc = qword(d, 16);
                if loc != 0 {
                    return loc;
                }
            }
            if resource.is_null() {
                return 0;
            }
            // SAFETY: a live title resource.
            let base = unsafe { (*resource.cast::<Resource>()).address() };
            if base == 0 {
                return 0;
            }
            match desc {
                Some(d) if word(d, 4) == 1 => base.wrapping_add(buf_off(d, false)),
                _ => base,
            }
        }
        View::Unordered { resource, desc, .. } => {
            if resource.is_null() {
                return 0;
            }
            // SAFETY: a live title resource.
            let base = unsafe { (*resource.cast::<Resource>()).address() };
            if base == 0 {
                return 0;
            }
            match desc {
                Some(d) if word(d, 4) == 1 => base.wrapping_add(buf_off(d, true)),
                _ => base,
            }
        }
        View::PlacedResource { resource, desc } => {
            if word(desc, 4) == 11 {
                let loc = qword(desc, 16);
                if loc != 0 {
                    return loc;
                }
            }
            let base = qword(desc, 40);
            if base == 0 {
                return 0;
            }
            if word(resource, 0) == 1 && word(desc, 4) == 1 {
                base.wrapping_add(buf_off(&desc[..40], false))
            } else {
                base
            }
        }
        View::PlacedUnordered { resource, desc } => {
            let base = qword(desc, 40);
            if base == 0 {
                return 0;
            }
            if word(resource, 0) == 1 && word(desc, 4) == 1 {
                base.wrapping_add(buf_off(&desc[..40], true))
            } else {
                base
            }
        }
        View::Sampler { .. } | View::SamplerX { .. } => 0,
    }
}

/// The title GPU address of the buffer view at `table_handle + dword * 4` (for `USER_VIEW_ADDRESS`).
pub fn view_address(table_handle: u64, dword: u32) -> u64 {
    if table_handle == 0 {
        return 0;
    }
    let at = table_handle.wrapping_add(u64::from(dword) * 4);
    let target = nova_d3d12x::view::tag_at(at).map_or(at, |(src, _)| src);
    with_read(|all| {
        locate_in_all(all, target, None)
            .and_then(|(h, index)| h.addrs.get(index as usize).copied())
            .unwrap_or(0)
    })
}

/// Fast `USER_VIEW_ADDRESS` lookup for an already-resolved `target` descriptor address, checking `heap_hint` first
/// (O(1) hash lookup) before scanning all heaps.
pub(crate) fn view_address_hint(heap_hint: usize, target: u64) -> u64 {
    if target == 0 {
        return 0;
    }
    with_read(|all| {
        let hint = if heap_hint != 0 { all.get(&heap_hint) } else { None };
        locate_in_all(all, target, hint)
            .and_then(|(h, index)| h.addrs.get(index as usize).copied())
            .unwrap_or(0)
    })
}

/// What a slot holds, as one letter in the log: `.` never written, C constants, c constants left zero, B buffer view,
/// T texture view, n null view, U / u unordered view made / null, P / p placed buffer view made / null, X / x placed
/// texture view made / null, Q / q placed unordered made / null, S sampler, s console sampler (default).
fn kind_of(v: &View, made: bool) -> u8 {
    let buffer = |r: &[u8; 56]| u32::from_le_bytes(r[0..4].try_into().unwrap_or([0; 4])) == 1;
    match (v, made) {
        (View::Constants { .. }, true) => b'C',
        (View::Constants { .. }, false) => b'c',
        (View::Resource { desc, .. }, true) => {
            if desc.is_some_and(|d| d[4] == 1) { b'B' } else { b'T' }
        }
        (View::Resource { .. }, false) => b'n',
        (View::Unordered { .. }, true) => b'U',
        (View::Unordered { .. }, false) => b'u',
        (View::PlacedResource { resource, .. }, m) => match (buffer(resource), m) {
            (true, true) => b'P',
            (true, false) => b'p',
            (false, true) => b'X',
            (false, false) => b'x',
        },
        (View::PlacedUnordered { .. }, true) => b'Q',
        (View::PlacedUnordered { .. }, false) => b'q',
        (View::Sampler { .. }, _) => b'S',
        (View::SamplerX { .. }, _) => b's',
    }
}

struct ResolvedSlot {
    i: u32,
    src: u64,
    write: u32,
    from: D3D12_CPU_DESCRIPTOR_HANDLE,
    to_shadow: D3D12_CPU_DESCRIPTOR_HANDLE,
    to_visible: D3D12_CPU_DESCRIPTOR_HANDLE,
    stride: u32,
    kind: u8,
    addr: u64,
    cb: Option<RingRefresh>,
    tex: Option<(ID3D12Resource, bool)>,
    tlas: Option<(u64, Option<ID3D12Resource>)>,
}

/// Stack-backed small buffer for `ResolvedSlot` (up to 16 slots inline, overflowing to `Vec`) so `prepare_table`
/// avoids per-call heap allocations on the common path.
struct ResolvedBuf {
    stack: [std::mem::MaybeUninit<ResolvedSlot>; 16],
    start: usize,
    len: usize,
    overflow: Vec<ResolvedSlot>,
}

impl ResolvedBuf {
    #[inline]
    fn new() -> Self {
        Self {
            stack: [const { std::mem::MaybeUninit::uninit() }; 16],
            start: 0,
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.start == self.len && self.overflow.is_empty()
    }

    #[inline]
    fn push(&mut self, slot: ResolvedSlot) {
        if self.len < self.stack.len() {
            self.stack[self.len].write(slot);
            self.len += 1;
        } else {
            self.overflow.push(slot);
        }
    }

    #[inline]
    fn drain_each(&mut self, mut f: impl FnMut(ResolvedSlot)) {
        while self.start < self.len {
            let i = self.start;
            self.start = i + 1;
            // SAFETY: `i` is in `start..len` (initialized in `push`) and `start` is advanced before `f` runs.
            f(unsafe { self.stack[i].assume_init_read() });
        }
        for slot in self.overflow.drain(..) {
            f(slot);
        }
    }
}

impl Drop for ResolvedBuf {
    fn drop(&mut self) {
        for i in self.start..self.len {
            // SAFETY: indices `start..len` were initialized in `push` and not yet drained.
            unsafe { self.stack[i].assume_init_drop() };
        }
    }
}

/// Slots the title filled by copying descriptors itself (its own memory copies of the 32-byte slots, not
/// CopyDescriptors): the tag in each slot (nova_d3d12x::view::tag_at) names the slot the view was made in; that view is
/// brought into the visible heap here, before a draw reads it. Called for the slots a draw's shaders read (draw.rs).
pub fn ensure(heap: This, index: u32, n: u32) {
    let Some(g) = gpu() else {
        return;
    };
    let mut resolved: Vec<ResolvedSlot> = Vec::new();
    let mut copy_step = 0usize;
    let mut copy_kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    with_read(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return;
        };
        if h.visible.is_none() {
            return;
        }
        let end = index.saturating_add(n).min(h.count.saturating_sub(1));
        let mut last_sh: Option<&HostHeap> = Some(h);
        for i in index..end {
            let at = h.title_start + u64::from(i) * h.title_step;
            let Some((src, write)) = nova_d3d12x::view::tag_at(at) else {
                continue;
            };
            if src == at || h.sources.get(i as usize) == Some(&(src, write)) {
                continue;
            }
            let Some((sh, si)) = locate_in_all(all, src, last_sh) else {
                continue;
            };
            if sh.kind != h.kind || si >= sh.shadow_count {
                continue;
            }
            last_sh = Some(sh);
            resolved.push(ResolvedSlot {
                i,
                src,
                write,
                from: handle(sh.shadow_start, sh.step, si),
                to_shadow: handle(h.shadow_start, h.step, i),
                to_visible: handle(h.visible_start, h.step, i),
                stride: sh.strides.get(si as usize).copied().unwrap_or(0),
                kind: sh.kinds.get(si as usize).copied().unwrap_or(0),
                addr: sh.addrs.get(si as usize).copied().unwrap_or(0),
                cb: if sh.has_cb(si) { sh.cbs.get(&si).copied() } else { None },
                tex: if sh.has_tex(si) { sh.textures.get(&si).cloned() } else { None },
                tlas: if !sh.tlas_slots.is_empty() {
                    sh.tlas_slots.get(&si).map(|&va| (va, sh.tlas_kept.get(&si).cloned()))
                } else {
                    None
                },
            });
        }
        if !resolved.is_empty() {
            copy_step = h.step as usize;
            copy_kind = h.kind;
        }
    });
    if resolved.is_empty() {
        return;
    }
    let mut shadow_pairs: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::with_capacity(resolved.len());
    let mut visible_pairs: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::with_capacity(resolved.len());
    let mut ensured_count = 0u64;
    with(|all| {
        let Some(hm) = all.get_mut(&(heap as usize)) else {
            return;
        };
        for r in resolved {
            if hm.sources.get(r.i as usize) == Some(&(r.src, r.write)) {
                continue;
            }
            shadow_pairs.push((r.to_shadow, r.from));
            visible_pairs.push((r.to_visible, r.from));
            ensured_count += 1;
            if let Some(e) = hm.sources.get_mut(r.i as usize) {
                *e = (r.src, r.write);
            }
            hm.set_stride(r.i, r.stride);
            if let Some(e) = hm.kinds.get_mut(r.i as usize) {
                *e = r.kind;
            }
            if let Some(e) = hm.addrs.get_mut(r.i as usize) {
                *e = r.addr;
            }
            hm.set_cb(r.i, r.cb);
            hm.set_tex(r.i, r.tex);
            hm.set_tlas(r.i, r.tlas);
        }
    });
    if ensured_count > 0 {
        ENSURED.fetch_add(ensured_count, Relaxed);
        // SAFETY: slots of our live heaps, CPU-only shadow handles as sources.
        unsafe {
            copy_pairs(&g.device, &shadow_pairs, copy_step, copy_kind);
            copy_pairs(&g.device, &visible_pairs, copy_step, copy_kind);
        }
    }
}

/// Fast combined path for `root_indexed_views`: brings in a single `memcpy`-copied slot if changed, transitions any
/// host-rendered texture it points to, and refreshes/records any ring CB/buffer or placed-texture dependency under a
/// single `HEAPS.read()` lock on the common unchanged path.
pub fn ensure_slot_and_collect_placed(
    heap: This,
    slot: u32,
    placed: &mut Vec<u64>,
    refreshed: &mut FastSet<(u64, u64)>,
    mut on_tex: impl FnMut(&ID3D12Resource, bool),
) {
    enum Action {
        Done(Option<RingRefresh>),
        Update(Box<ResolvedSlot>, D3D12_DESCRIPTOR_HEAP_TYPE),
    }
    let action = with_read(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return Action::Done(None);
        };
        if h.visible.is_some() && slot < h.count.saturating_sub(1) {
            let at = h.title_start + u64::from(slot) * h.title_step;
            if let Some((src, write)) = nova_d3d12x::view::tag_at(at)
                && src != at
                && h.sources.get(slot as usize) != Some(&(src, write))
                && let Some((sh, si)) = locate_in_all(all, src, Some(h))
                && sh.kind == h.kind
                && si < sh.shadow_count
            {
                return Action::Update(
                    Box::new(ResolvedSlot {
                        i: slot,
                        src,
                        write,
                        from: handle(sh.shadow_start, sh.step, si),
                        to_shadow: handle(h.shadow_start, h.step, slot),
                        to_visible: handle(h.visible_start, h.step, slot),
                        stride: sh.strides.get(si as usize).copied().unwrap_or(0),
                        kind: sh.kinds.get(si as usize).copied().unwrap_or(0),
                        addr: sh.addrs.get(si as usize).copied().unwrap_or(0),
                        cb: if sh.has_cb(si) { sh.cbs.get(&si).copied() } else { None },
                        tex: if sh.has_tex(si) { sh.textures.get(&si).cloned() } else { None },
                        tlas: if !sh.tlas_slots.is_empty() {
                            sh.tlas_slots.get(&si).map(|&va| (va, sh.tlas_kept.get(&si).cloned()))
                        } else {
                            None
                        },
                    }),
                    h.kind,
                );
            }
        }
        if h.has_tex(slot)
            && let Some((tex, is_uav)) = h.textures.get(&slot)
        {
            on_tex(tex, *is_uav);
        }
        let cb = if h.has_cb(slot) { h.cbs.get(&slot).copied() } else { None };
        Action::Done(cb)
    });
    match action {
        Action::Done(Some(r)) => {
            r.run_or_record(placed, refreshed);
        }
        Action::Done(None) => {}
        Action::Update(r, copy_kind) => {
            let ResolvedSlot { i, src, write, from, to_shadow, to_visible, stride, kind, addr, cb, tex, tlas } = *r;
            let tex_for_barrier = tex.clone();
            let did_update = with(|all| {
                let Some(hm) = all.get_mut(&(heap as usize)) else {
                    return false;
                };
                if hm.sources.get(i as usize) == Some(&(src, write)) {
                    return false;
                }
                if let Some(e) = hm.sources.get_mut(i as usize) {
                    *e = (src, write);
                }
                hm.set_stride(i, stride);
                if let Some(e) = hm.kinds.get_mut(i as usize) {
                    *e = kind;
                }
                if let Some(e) = hm.addrs.get_mut(i as usize) {
                    *e = addr;
                }
                hm.set_cb(i, cb);
                hm.set_tex(i, tex);
                hm.set_tlas(i, tlas);
                true
            });
            if did_update
                && let Some(g) = gpu()
            {
                ENSURED.fetch_add(1, Relaxed);
                // SAFETY: slots of our live heaps, CPU-only shadow handle as source.
                unsafe {
                    g.device.CopyDescriptorsSimple(1, to_shadow, from, copy_kind);
                    g.device.CopyDescriptorsSimple(1, to_visible, from, copy_kind);
                }
            }
            if let Some((t, is_uav)) = tex_for_barrier {
                on_tex(&t, is_uav);
            }
            if let Some(r) = cb {
                r.run_or_record(placed, refreshed);
            }
        }
    }
}

/// Returns the host-rendered texture bound at `(heap, index)` (following `tag_at` for `memcpy`-copied slots), if any.
pub fn texture_at_slot(heap: This, index: u32) -> Option<ID3D12Resource> {
    with_read(|all| {
        let h = all.get(&(heap as usize))?;
        let at = h.title_start + u64::from(index) * h.title_step;
        if let Some((src, _)) = nova_d3d12x::view::tag_at(at)
            && let Some((sh, si)) = locate_in_all(all, src, Some(h))
            && sh.has_tex(si)
            && let Some((t, _)) = sh.textures.get(&si)
        {
            return Some(t.clone());
        }
        if h.has_tex(index) {
            h.textures.get(&index).map(|(t, _)| t.clone())
        } else {
            None
        }
    })
}

/// Host-rendered textures (and whether UAV) bound in slots `index..index + n` of `heap` (following `tag_at` for
/// `memcpy`-copied slots), so `draw.rs` transitions them to SRV/UAV state before a draw or dispatch.
pub fn table_textures(heap: This, index: u32, n: u32) -> Vec<(ID3D12Resource, bool)> {
    with(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return Vec::new();
        };
        let (title_start, title_step) = (h.title_start, h.title_step);
        let mut out = Vec::new();
        for i in index..index.saturating_add(n) {
            let at = title_start + u64::from(i) * title_step;
            let found = if let Some((src, _)) = nova_d3d12x::view::tag_at(at)
                && let Some((sheap, si)) = locate(src)
                && let Some(sh) = all.get(&(sheap as usize))
            {
                sh.textures.get(&si).cloned()
            } else {
                all.get(&(heap as usize)).and_then(|h| h.textures.get(&i).cloned())
            };
            if let Some(t) = found {
                out.push(t);
            }
        }
        out
    })
}

/// Copies again, for the next submission, any ring-copied views (constant buffers, aligned GPU buffers, persistent
/// `0x9...` CPU buffers) in slots `index..index + n` that a draw reads.
pub fn refresh_constants(heap: This, index: u32, n: u32) {
    let wanted: Vec<RingRefresh> = with(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return Vec::new();
        };
        if h.cbs.is_empty() {
            return Vec::new();
        }
        (index..index.saturating_add(n)).filter_map(|i| h.cbs.get(&i).copied()).collect()
    });
    for r in wanted {
        r.run();
    }
}

/// Single CPU-only null buffer SRV slot reused by batched `CopyDescriptors` in `relocate_table` (avoids calling
/// `CreateShaderResourceView` per null slot on the hot path).
struct NullSlot(#[allow(dead_code)] ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE);
// SAFETY: D3D12 objects are free-threaded; slot is read-only after init.
unsafe impl Send for NullSlot {}
// SAFETY: as above.
unsafe impl Sync for NullSlot {}

fn null_srv_slot(device: &ID3D12Device) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static SLOT: std::sync::OnceLock<Option<NullSlot>> = std::sync::OnceLock::new();
    SLOT.get_or_init(|| {
        let _va = crate::mem::driver_allocates();
        // SAFETY: plain 1-slot CPU-only heap creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .ok()?;
            let h = heap.GetCPUDescriptorHandleForHeapStart();
            null_srv(device, h, true);
            Some(NullSlot(heap, h))
        }
    })
    .as_ref()
    .map(|s| s.1)
}

/// Copies `srcs.len()` descriptors into a contiguous destination starting at `dst_start` in ONE `CopyDescriptors`
/// call, coalescing adjacent source handles into ranges.
/// SAFETY: `dst_start..dst_start + srcs.len() * step` and all `srcs` are valid handles in live heaps of `kind`.
unsafe fn copy_contiguous_dst(
    device: &ID3D12Device,
    dst_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    srcs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    step: usize,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    let total = srcs.len() as u32;
    if total == 0 {
        return;
    }
    if total == 1 {
        unsafe { device.CopyDescriptorsSimple(1, dst_start, srcs[0], kind) };
        return;
    }
    if srcs.len() <= 64 {
        let mut src_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 64];
        let mut src_sizes = [0u32; 64];
        let mut count = 0usize;
        for &s in srcs {
            if count > 0 && s.ptr == src_starts[count - 1].ptr + (src_sizes[count - 1] as usize) * step {
                src_sizes[count - 1] += 1;
            } else {
                src_starts[count] = s;
                src_sizes[count] = 1;
                count += 1;
            }
        }
        if count == 1 {
            unsafe { device.CopyDescriptorsSimple(total, dst_start, src_starts[0], kind) };
            return;
        }
        unsafe {
            device.CopyDescriptors(
                1,
                &dst_start,
                Some(&total),
                count as u32,
                src_starts.as_ptr(),
                Some(src_sizes.as_ptr()),
                kind,
            );
        }
        return;
    }
    let mut src_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(srcs.len());
    let mut src_sizes: Vec<u32> = Vec::with_capacity(srcs.len());
    for &s in srcs {
        if let (Some(last_s), Some(last_n)) = (src_starts.last(), src_sizes.last_mut())
            && s.ptr == last_s.ptr + (*last_n as usize) * step
        {
            *last_n += 1;
        } else {
            src_starts.push(s);
            src_sizes.push(1);
        }
    }
    if src_starts.len() == 1 {
        unsafe { device.CopyDescriptorsSimple(total, dst_start, src_starts[0], kind) };
        return;
    }
    unsafe {
        device.CopyDescriptors(
            1,
            &dst_start,
            Some(&total),
            src_starts.len() as u32,
            src_starts.as_ptr(),
            Some(src_sizes.as_ptr()),
            kind,
        );
    }
}

/// Copies arbitrary `(dst, src)` descriptor pairs in ONE `CopyDescriptors` call, coalescing adjacent ranges on both
/// sides.
/// SAFETY: all handles are valid in live heaps of `kind`.
unsafe fn copy_pairs(
    device: &ID3D12Device,
    pairs: &[(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)],
    step: usize,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    if pairs.is_empty() {
        return;
    }
    if pairs.len() == 1 {
        unsafe { device.CopyDescriptorsSimple(1, pairs[0].0, pairs[0].1, kind) };
        return;
    }
    if pairs.len() <= 64 {
        let mut dst_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 64];
        let mut dst_sizes = [0u32; 64];
        let mut src_starts = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 64];
        let mut src_sizes = [0u32; 64];
        let (mut dc, mut sc) = (0usize, 0usize);
        for &(d, s) in pairs {
            if dc > 0 && d.ptr == dst_starts[dc - 1].ptr + (dst_sizes[dc - 1] as usize) * step {
                dst_sizes[dc - 1] += 1;
            } else {
                dst_starts[dc] = d;
                dst_sizes[dc] = 1;
                dc += 1;
            }
            if sc > 0 && s.ptr == src_starts[sc - 1].ptr + (src_sizes[sc - 1] as usize) * step {
                src_sizes[sc - 1] += 1;
            } else {
                src_starts[sc] = s;
                src_sizes[sc] = 1;
                sc += 1;
            }
        }
        unsafe {
            device.CopyDescriptors(
                dc as u32,
                dst_starts.as_ptr(),
                Some(dst_sizes.as_ptr()),
                sc as u32,
                src_starts.as_ptr(),
                Some(src_sizes.as_ptr()),
                kind,
            );
        }
        return;
    }
    let mut dst_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(pairs.len());
    let mut dst_sizes: Vec<u32> = Vec::with_capacity(pairs.len());
    let mut src_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(pairs.len());
    let mut src_sizes: Vec<u32> = Vec::with_capacity(pairs.len());
    for &(d, s) in pairs {
        if let (Some(ld), Some(ln)) = (dst_starts.last(), dst_sizes.last_mut())
            && d.ptr == ld.ptr + (*ln as usize) * step
        {
            *ln += 1;
        } else {
            dst_starts.push(d);
            dst_sizes.push(1);
        }
        if let (Some(ls), Some(ln)) = (src_starts.last(), src_sizes.last_mut())
            && s.ptr == ls.ptr + (*ln as usize) * step
        {
            *ln += 1;
        } else {
            src_starts.push(s);
            src_sizes.push(1);
        }
    }
    unsafe {
        device.CopyDescriptors(
            dst_starts.len() as u32,
            dst_starts.as_ptr(),
            Some(dst_sizes.as_ptr()),
            src_starts.len() as u32,
            src_starts.as_ptr(),
            Some(src_sizes.as_ptr()),
            kind,
        );
    }
}

/// Combined hot path for `draw.rs`: uses a shared `RwLock::read()` fast path when no slots in `index..index+n`
/// changed (95%+ of draws -> zero contention across all 8 recording threads!), and executes `CopyDescriptorsSimple`
/// **outside** the `HEAPS` lock whenever slots do need bringing in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_table(
    heap: This,
    index: u32,
    n: u32,
    do_ensure: bool,
    want_textures: bool,
    texs: &mut Vec<(ID3D12Resource, bool)>,
    placed: &mut Vec<u64>,
    refreshed: &mut FastSet<(u64, u64)>,
    mut on_tex: impl FnMut(&ID3D12Resource, bool),
) {
    let Some(g) = gpu() else {
        return;
    };
    let mut cbs_stack = [RingRefresh::Cb(0, 0); 16];
    let mut cbs_len = 0usize;
    let mut cbs_overflow: Vec<RingRefresh> = Vec::new();
    let mut resolved = ResolvedBuf::new();
    let mut copy_step = 0usize;
    let mut copy_kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // Fast path: shared read lock -- scan `tag_at` AND resolve source metadata here using `last_sh` caching so
    // `HEAPS.write()` never calls `tag_at()` or `locate_in_all()` under the global exclusive lock!
    let need_write = with_read(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return false;
        };
        if do_ensure && h.visible.is_some() {
            let end = index.saturating_add(n).min(h.count.saturating_sub(1));
            let mut last_sh: Option<&HostHeap> = Some(h);
            let title_step = h.title_step;
            let mut at = h.title_start + u64::from(index) * title_step;
            for i in index..end {
                if let Some((src, write)) = nova_d3d12x::view::tag_at(at)
                    && src != at
                    && h.sources.get(i as usize) != Some(&(src, write))
                    && let Some((sh, si)) = locate_in_all(all, src, last_sh)
                    && sh.kind == h.kind
                    && si < sh.shadow_count
                {
                    last_sh = Some(sh);
                    resolved.push(ResolvedSlot {
                        i,
                        src,
                        write,
                        from: handle(sh.shadow_start, sh.step, si),
                        to_shadow: handle(h.shadow_start, h.step, i),
                        to_visible: handle(h.visible_start, h.step, i),
                        stride: sh.strides.get(si as usize).copied().unwrap_or(0),
                        kind: sh.kinds.get(si as usize).copied().unwrap_or(0),
                        addr: sh.addrs.get(si as usize).copied().unwrap_or(0),
                        cb: if sh.has_cb(si) { sh.cbs.get(&si).copied() } else { None },
                        tex: if sh.has_tex(si) { sh.textures.get(&si).cloned() } else { None },
                        tlas: if !sh.tlas_slots.is_empty() {
                            sh.tlas_slots.get(&si).map(|&va| (va, sh.tlas_kept.get(&si).cloned()))
                        } else {
                            None
                        },
                    });
                }
                at += title_step;
            }
            if !resolved.is_empty() {
                copy_step = h.step as usize;
                copy_kind = h.kind;
                return true;
            }
        }
        // No slots need `ensure` -- collect `cbs` and notify `on_tex` directly under the shared read lock
        // with zero COM AddRef/Release clones!
        let range_end = index.saturating_add(n);
        if do_ensure && !h.cbs.is_empty() {
            HostHeap::for_each_bit(&h.cbs_bits, index, range_end, |i| {
                if let Some(&c) = h.cbs.get(&i) {
                    if cbs_len < cbs_stack.len() {
                        cbs_stack[cbs_len] = c;
                        cbs_len += 1;
                    } else {
                        cbs_overflow.push(c);
                    }
                }
            });
        }
        if want_textures {
            if do_ensure {
                if !h.textures.is_empty() {
                    HostHeap::for_each_bit(&h.tex_bits, index, range_end, |i| {
                        if let Some((tex, is_uav)) = h.textures.get(&i) {
                            on_tex(tex, *is_uav);
                        }
                    });
                }
            } else {
                let mut last_sh: Option<&HostHeap> = Some(h);
                let title_step = h.title_step;
                let mut at = h.title_start + u64::from(index) * title_step;
                for i in index..range_end {
                    if let Some((src, _)) = nova_d3d12x::view::tag_at(at)
                        && let Some((sh, si)) = locate_in_all(all, src, last_sh)
                    {
                        last_sh = Some(sh);
                        if sh.has_tex(si)
                            && let Some((tex, is_uav)) = sh.textures.get(&si)
                        {
                            on_tex(tex, *is_uav);
                        }
                    } else if h.has_tex(i)
                        && let Some((tex, is_uav)) = h.textures.get(&i)
                    {
                        on_tex(tex, *is_uav);
                    }
                    at += title_step;
                }
            }
        }
        false
    });
    if need_write {
        const STACK_PAIRS: usize = 128;
        let mut shadow_stack =
            [const { std::mem::MaybeUninit::<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)>::uninit() }; STACK_PAIRS];
        let mut visible_stack =
            [const { std::mem::MaybeUninit::<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)>::uninit() }; STACK_PAIRS];
        let mut pair_len = 0usize;
        let mut shadow_overflow: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::new();
        let mut visible_overflow: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::new();
        let mut ensured_count = 0u64;
        with(|all| {
            let Some(hm) = all.get_mut(&(heap as usize)) else {
                return;
            };
            if do_ensure && hm.visible.is_some() {
                resolved.drain_each(|r| {
                    if hm.sources.get(r.i as usize) == Some(&(r.src, r.write)) {
                        return;
                    }
                    if pair_len < STACK_PAIRS {
                        shadow_stack[pair_len].write((r.to_shadow, r.from));
                        visible_stack[pair_len].write((r.to_visible, r.from));
                        pair_len += 1;
                    } else {
                        shadow_overflow.push((r.to_shadow, r.from));
                        visible_overflow.push((r.to_visible, r.from));
                    }
                    ensured_count += 1;
                    if let Some(e) = hm.sources.get_mut(r.i as usize) {
                        *e = (r.src, r.write);
                    }
                    hm.set_stride(r.i, r.stride);
                    if let Some(e) = hm.kinds.get_mut(r.i as usize) {
                        *e = r.kind;
                    }
                    if let Some(e) = hm.addrs.get_mut(r.i as usize) {
                        *e = r.addr;
                    }
                    hm.set_cb(r.i, r.cb);
                    hm.set_tex(r.i, r.tex);
                    hm.set_tlas(r.i, r.tlas);
                });
            }
            let range_end = index.saturating_add(n);
            if do_ensure && !hm.cbs.is_empty() {
                HostHeap::for_each_bit(&hm.cbs_bits, index, range_end, |i| {
                    if let Some(&c) = hm.cbs.get(&i) {
                        if cbs_len < cbs_stack.len() {
                            cbs_stack[cbs_len] = c;
                            cbs_len += 1;
                        } else {
                            cbs_overflow.push(c);
                        }
                    }
                });
            }
            if want_textures && !hm.textures.is_empty() {
                HostHeap::for_each_bit(&hm.tex_bits, index, range_end, |i| {
                    if let Some(t) = hm.textures.get(&i) {
                        texs.push(t.clone());
                    }
                });
            }
        });
        if ensured_count > 0 {
            ENSURED.fetch_add(ensured_count, Relaxed);
        }
        // Run batched D3D12 descriptor copies OUTSIDE the `HEAPS` lock so all 8 worker threads copy in parallel!
        if pair_len > 0 {
            // SAFETY: 0..pair_len were initialized above; slots of our live heaps, CPU-only shadow handles as sources.
            unsafe {
                let shadow_slice = std::slice::from_raw_parts(shadow_stack.as_ptr().cast(), pair_len);
                let visible_slice = std::slice::from_raw_parts(visible_stack.as_ptr().cast(), pair_len);
                copy_pairs(&g.device, shadow_slice, copy_step, copy_kind);
                copy_pairs(&g.device, visible_slice, copy_step, copy_kind);
                if !shadow_overflow.is_empty() {
                    copy_pairs(&g.device, &shadow_overflow, copy_step, copy_kind);
                    copy_pairs(&g.device, &visible_overflow, copy_step, copy_kind);
                }
            }
        }
        for (tex, is_uav) in texs.drain(..) {
            on_tex(&tex, is_uav);
        }
    }
    for r in &cbs_stack[..cbs_len] {
        r.run_or_record(placed, refreshed);
    }
    for r in cbs_overflow {
        r.run_or_record(placed, refreshed);
    }
}

/// Records a dynamic placed-texture dependency at `(heap, index)` into `placed`, if present (used by root-indexed views).
pub fn collect_placed_slot(heap: This, index: u32, placed: &mut Vec<u64>) {
    let found = with_read(|all| {
        let h = all.get(&(heap as usize))?;
        if h.has_cb(index)
            && let Some(&RingRefresh::PlacedTex(addr)) = h.cbs.get(&index)
        {
            return Some(addr);
        }
        None
    });
    if let Some(addr) = found
        && !placed.contains(&addr)
    {
        placed.push(addr);
    }
}

type BindlessSeenMap = FastMap<usize, (u64, Vec<(u64, u32)>)>;
static BINDLESS_LAST_HEAP: AtomicUsize = AtomicUsize::new(0);
static BINDLESS_LAST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static BINDLESS_SEEN: Mutex<Option<BindlessSeenMap>> = Mutex::new(None);

/// Brings in any bindless slots copied into a visible view heap by title `memcpy` (for shaders using SLOT_STRIDES = 255
/// / DX12_RESOURCE_HEAP_PTR), throttled to at most once per presented frame per heap. Scans title tags **outside** the
/// global `HEAPS` mutex so worker command-list recording threads are never stalled during the 1M-slot scan!
pub fn ensure_bindless(heap: This) {
    let heap_key = heap as usize;
    let frame = crate::present::PRESENT_FRAME.load(Relaxed);
    if BINDLESS_LAST_HEAP.load(Relaxed) == heap_key && BINDLESS_LAST_FRAME.load(Relaxed) == frame {
        return;
    }
    let Some((title_start, title_step, count)) = with_read(|all| {
        all.get(&heap_key)
            .filter(|h| h.visible.is_some())
            .map(|h| (h.title_start, h.title_step, h.count))
    }) else {
        return;
    };
    let limit = count.saturating_sub(1);
    // Lock-free scan of title memory tags against a per-heap cache of last-seen `(src, write)` per slot.
    let mut dirty: Vec<u32> = Vec::new();
    {
        let mut guard = BINDLESS_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(FastMap::default);
        let (last_frame, seen) = map.entry(heap_key).or_insert_with(|| (u64::MAX, Vec::new()));
        if *last_frame == frame {
            BINDLESS_LAST_HEAP.store(heap_key, Relaxed);
            BINDLESS_LAST_FRAME.store(frame, Relaxed);
            return;
        }
        *last_frame = frame;
        BINDLESS_LAST_HEAP.store(heap_key, Relaxed);
        BINDLESS_LAST_FRAME.store(frame, Relaxed);
        if seen.len() < limit as usize {
            seen.resize(limit as usize, (0, 0));
        }
        for i in 0..limit {
            let at = title_start + u64::from(i) * title_step;
            if let Some((src, write)) = nova_d3d12x::view::tag_at(at)
                && src != at
                && seen[i as usize] != (src, write)
            {
                seen[i as usize] = (src, write);
                dirty.push(i);
            }
        }
    }
    if dirty.is_empty() {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    let mut resolved: Vec<ResolvedSlot> = Vec::new();
    let mut copy_step = 0usize;
    let mut copy_kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    with_read(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return;
        };
        if h.visible.is_none() {
            return;
        }
        copy_step = h.step as usize;
        copy_kind = h.kind;
        let mut last_sh: Option<&HostHeap> = Some(h);
        for i in dirty {
            let at = title_start + u64::from(i) * title_step;
            let Some((src, write)) = nova_d3d12x::view::tag_at(at) else {
                continue;
            };
            if src == at || h.sources.get(i as usize) == Some(&(src, write)) {
                continue;
            }
            let Some((sh, si)) = locate_in_all(all, src, last_sh) else {
                continue;
            };
            if sh.kind != h.kind || si >= sh.shadow_count {
                continue;
            }
            last_sh = Some(sh);
            resolved.push(ResolvedSlot {
                i,
                src,
                write,
                from: handle(sh.shadow_start, sh.step, si),
                to_shadow: handle(h.shadow_start, h.step, i),
                to_visible: handle(h.visible_start, h.step, i),
                stride: sh.strides.get(si as usize).copied().unwrap_or(0),
                kind: sh.kinds.get(si as usize).copied().unwrap_or(0),
                addr: sh.addrs.get(si as usize).copied().unwrap_or(0),
                cb: if sh.has_cb(si) { sh.cbs.get(&si).copied() } else { None },
                tex: if sh.has_tex(si) { sh.textures.get(&si).cloned() } else { None },
                tlas: if !sh.tlas_slots.is_empty() {
                    sh.tlas_slots.get(&si).map(|&va| (va, sh.tlas_kept.get(&si).cloned()))
                } else {
                    None
                },
            });
        }
    });
    if resolved.is_empty() {
        return;
    }
    let mut shadow_pairs: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::with_capacity(resolved.len());
    let mut visible_pairs: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> = Vec::with_capacity(resolved.len());
    let mut ensured_count = 0u64;
    with(|all| {
        let Some(hm) = all.get_mut(&(heap as usize)) else {
            return;
        };
        for r in resolved {
            if hm.sources.get(r.i as usize) == Some(&(r.src, r.write)) {
                continue;
            }
            shadow_pairs.push((r.to_shadow, r.from));
            visible_pairs.push((r.to_visible, r.from));
            ensured_count += 1;
            if let Some(e) = hm.sources.get_mut(r.i as usize) {
                *e = (r.src, r.write);
            }
            hm.set_stride(r.i, r.stride);
            if let Some(e) = hm.kinds.get_mut(r.i as usize) {
                *e = r.kind;
            }
            if let Some(e) = hm.addrs.get_mut(r.i as usize) {
                *e = r.addr;
            }
            hm.set_cb(r.i, r.cb);
            hm.set_tex(r.i, r.tex);
            hm.set_tlas(r.i, r.tlas);
        }
    });
    if ensured_count > 0 {
        ENSURED.fetch_add(ensured_count, Relaxed);
        // SAFETY: slots of our live heaps, CPU-only shadow handles as sources.
        unsafe {
            copy_pairs(&g.device, &shadow_pairs, copy_step, copy_kind);
            copy_pairs(&g.device, &visible_pairs, copy_step, copy_kind);
        }
    }
}

/// Fast lock-free lookup of a title descriptor address `src` inside the already-locked `all: HashMap<usize, HostHeap>`,
/// checking `hint` first (95%+ hit rate on the same heap), avoiding `nova_d3d12x::heap::HEAPS.read()` per slot!
#[inline]
fn locate_in_all<'a>(
    all: &'a FastMap<usize, HostHeap>,
    src: u64,
    hint: Option<&'a HostHeap>,
) -> Option<(&'a HostHeap, u32)> {
    let check = |h: &'a HostHeap| -> Option<(&'a HostHeap, u32)> {
        if src < h.title_start || src >= h.title_end {
            return None;
        }
        let off = src - h.title_start;
        let idx = if h.title_shift != 0 { off >> h.title_shift } else { off / h.title_step };
        Some((h, idx as u32))
    };
    if let Some(h) = hint
        && let Some(found) = check(h)
    {
        return Some(found);
    }
    for h in all.values() {
        if let Some(found) = check(h) {
            return Some(found);
        }
    }
    None
}

/// If a table at `title_index..title_index + n` extends past the visible heap's direct cap, copies its descriptors
/// (and strides) into the dynamic ring below `memdir::base()` and returns `Some(new_slot)`.
/// Reuses an existing ring slot across command lists when the same `(title_index, n)` has unchanged descriptor tags
/// within the current ring quarter, and notifies `on_tex` directly under `HEAPS.read()` with zero COM clones.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relocate_table(
    heap: This,
    title_index: u32,
    n: u32,
    want_textures: bool,
    placed: &mut Vec<u64>,
    refreshed: &mut FastSet<(u64, u64)>,
    mut on_tex: impl FnMut(&ID3D12Resource, bool),
) -> Option<u32> {
    if n == 0 || n > 128 {
        return None;
    }
    let g = gpu()?;
    let mut cbs_stack = [RingRefresh::Cb(0, 0); 16];
    let mut cbs_len = 0usize;
    let mut cbs_overflow: Vec<RingRefresh> = Vec::new();
    let mut srcs = [const { std::mem::MaybeUninit::<D3D12_CPU_DESCRIPTOR_HANDLE>::uninit() }; 128];
    let mut strides_buf = [const { std::mem::MaybeUninit::<u32>::uninit() }; 128];
    let mut dst_start = D3D12_CPU_DESCRIPTOR_HANDLE::default();
    let mut copy_step = 0usize;
    let mut need_fence = 0u64;
    let mut copy_kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let mut any_null = false;
    // Runs 100% under `HEAPS.read()` -- never blocks `prepare_table`, `strides_of`, or other threads!
    let (slot, cache_hit) = with_read(|all| {
        let h = all.get(&(heap as usize))?;
        if h.visible.is_none() || h.dyn_len == 0 || title_index.saturating_add(n) <= h.count || n > h.dyn_len {
            return None;
        }
        let (title_start, title_step, visible_start, step, kind, shadow_count, dyn_base, dyn_len) =
            (h.title_start, h.title_step, h.visible_start, h.step, h.kind, h.shadow_count, h.dyn_base, h.dyn_len);
        copy_kind = kind;
        copy_step = step as usize;
        let mut last_sh: Option<&HostHeap> = Some(h);
        let mut tags_hash: u64 = 0xcbf29ce484222325;
        let mut at = title_start + u64::from(title_index) * title_step;
        for k in 0..n {
            let ti = title_index.saturating_add(k);
            let mut from_opt: Option<D3D12_CPU_DESCRIPTOR_HANDLE> = None;
            let mut stride = 0u32;
            let mut tag_mix: u64 = 0;
            if let Some((src, write)) = nova_d3d12x::view::tag_at(at)
                && let Some((sh, si)) = locate_in_all(all, src, last_sh)
                && sh.kind == kind
            {
                last_sh = Some(sh);
                from_opt = Some(handle(sh.shadow_start, sh.step, si));
                stride = sh.strides.get(si as usize).copied().unwrap_or(0);
                tag_mix = src ^ (u64::from(write).wrapping_mul(0x9e3779b97f4a7c15));
                if sh.has_cb(si)
                    && let Some(&cb) = sh.cbs.get(&si)
                {
                    if cbs_len < cbs_stack.len() {
                        cbs_stack[cbs_len] = cb;
                        cbs_len += 1;
                    } else {
                        cbs_overflow.push(cb);
                    }
                }
                if want_textures
                    && sh.has_tex(si)
                    && let Some((tex, is_uav)) = sh.textures.get(&si)
                {
                    on_tex(tex, *is_uav);
                }
            }
            if from_opt.is_none()
                && ti < shadow_count
                && h.kinds.get(ti as usize).copied().unwrap_or(0) != 0
            {
                from_opt = Some(handle(h.shadow_start, h.step, ti));
                stride = h.strides.get(ti as usize).copied().unwrap_or(0);
                tag_mix = (from_opt.unwrap().ptr as u64) ^ (u64::from(h.kinds[ti as usize]) << 56);
                if h.has_cb(ti)
                    && let Some(&cb) = h.cbs.get(&ti)
                {
                    if cbs_len < cbs_stack.len() {
                        cbs_stack[cbs_len] = cb;
                        cbs_len += 1;
                    } else {
                        cbs_overflow.push(cb);
                    }
                }
                if want_textures
                    && h.has_tex(ti)
                    && let Some((tex, is_uav)) = h.textures.get(&ti)
                {
                    on_tex(tex, *is_uav);
                }
            }
            if let Some(from) = from_opt {
                srcs[k as usize].write(from);
                tag_mix ^= (from.ptr as u64).rotate_left(17) ^ u64::from(stride);
            } else {
                srcs[k as usize].write(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 });
                any_null = true;
            }
            strides_buf[k as usize].write(stride);
            tags_hash = (tags_hash ^ tag_mix).wrapping_mul(0x100000001b3);
            at += title_step;
        }
        let (slot, hit) = {
            let cached = {
                let ring = h.dyn_ring.read().unwrap_or_else(|e| e.into_inner());
                ring.cache
                    .get(&(title_index, n))
                    .copied()
                    .filter(|&(_, cached_hash)| cached_hash == tags_hash)
                    .map(|(cached_slot, _)| cached_slot)
            };
            if let Some(cached_slot) = cached {
                (cached_slot, true)
            } else {
                let mut ring = h.dyn_ring.write().unwrap_or_else(|e| e.into_inner());
                if let Some(&(cached_slot, cached_hash)) = ring.cache.get(&(title_index, n))
                    && cached_hash == tags_hash
                {
                    (cached_slot, true)
                } else {
                    let off = if ring.next + n > dyn_len { 0 } else { ring.next };
                    ring.next = off + n;
                    let quarter_len = (dyn_len / 4).max(1);
                    let q = ((off + n - 1) / quarter_len).min(3);
                    if q != ring.quarter {
                        ring.marks[((q + 2) % 4) as usize] = g.submitted();
                        need_fence = std::mem::take(&mut ring.marks[q as usize]);
                        ring.quarter = q;
                        ring.cache.clear();
                    }
                    let s = dyn_base + off;
                    ring.cache.insert((title_index, n), (s, tags_hash));
                    (s, false)
                }
            }
        };
        if !hit {
            dst_start = handle(visible_start, step, slot);
            // SAFETY: `strides_buf[..n]` was initialized in the loop above.
            let strides_slice = unsafe { std::slice::from_raw_parts(strides_buf.as_ptr().cast::<u32>(), n as usize) };
            h.set_visible_strides(slot, strides_slice);
            RELOCATED.fetch_add(1, Relaxed);
        }
        Some((slot, hit))
    })?;
    if !cache_hit {
        // SAFETY: `srcs[..n]` was initialized in the loop above.
        let srcs_slice = unsafe { std::slice::from_raw_parts_mut(srcs.as_mut_ptr().cast::<D3D12_CPU_DESCRIPTOR_HANDLE>(), n as usize) };
        if any_null {
            let null_handle = null_srv_slot(&g.device)?;
            for s in srcs_slice.iter_mut() {
                if s.ptr == 0 {
                    *s = null_handle;
                }
            }
        }
        if need_fence > g.done() {
            RING_WAITS.fetch_add(1, Relaxed);
            g.wait_for(need_fence);
        }
        // Execute ONE batched `CopyDescriptors` call OUTSIDE `HEAPS` lock so all 8 worker threads copy in parallel!
        // SAFETY: `dst_start..` is exclusively reserved in our dynamic ring; all `srcs` are live CPU-only shadow slots.
        unsafe { copy_contiguous_dst(&g.device, dst_start, srcs_slice, copy_step, copy_kind) };
    }
    for r in &cbs_stack[..cbs_len] {
        r.run_or_record(placed, refreshed);
    }
    for r in cbs_overflow {
        r.run_or_record(placed, refreshed);
    }
    Some(slot)
}

/// Constant buffers of views copied again for a draw (`refresh_constants`).
pub static REFRESHED: AtomicU64 = AtomicU64::new(0);

/// Slots brought in from where their view was made (`ensure`).
pub static ENSURED: AtomicU64 = AtomicU64::new(0);

/// What slots `index..index + n` of a title heap hold, as letters (`kind_of`).
pub fn kinds_of(heap: This, index: u32, n: u32) -> String {
    with_read(|all| {
        all.get(&(heap as usize)).map_or_else(
            || "no host heap".into(),
            |h| {
                (index..index + n)
                    .map(|i| h.kinds.get(i as usize).map_or('?', |&k| if k == 0 { '.' } else { k as char }))
                    .collect()
            },
        )
    })
}

/// Direct shader-visible slot capacity of a title heap (tables with `index + span <= cap` never need relocation).
pub fn direct_cap_of(heap: This) -> u32 {
    with_read(|all| {
        all.get(&(heap as usize))
            .filter(|h| h.visible.is_some() && h.dyn_len > 0)
            .map_or(u32::MAX, |h| h.count)
    })
}

/// The GPU address of a title view heap's strides table (draw.rs: SLOT_STRIDES, SLOT_TABLE_STRIDES).
pub fn strides_of(heap: This) -> Option<u64> {
    with_read(|all| all.get(&(heap as usize)).and_then(|h| h.strides_gpu.as_ref().map(|s| s.1)))
}

/// Resolves the host visible heap, GPU descriptor handle, and non-shader-visible CPU descriptor handle for
/// `ClearUnorderedAccessViewUint/Float`. Returns `None` if the slot does not hold a valid host UAV (`'U'` or `'Q'`).
pub fn uav_clear_handles(
    gpu_handle: u64,
    cpu_handle: u64,
) -> Option<(ID3D12DescriptorHeap, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)> {
    let (gheap, gi) = locate(gpu_handle)?;
    ensure(gheap, gi, 1);
    with_read(|all| {
        let gh = all.get(&(gheap as usize))?;
        if gh.kind != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || gi >= gh.count {
            return None;
        }
        let kind = gh.kinds.get(gi as usize).copied().unwrap_or(0);
        if kind != b'U' && kind != b'Q' {
            return None;
        }
        let vis = gh.visible.as_ref()?.clone();
        // SAFETY: live shader-visible descriptor heap.
        let mut gpu = unsafe { vis.GetGPUDescriptorHandleForHeapStart() };
        gpu.ptr += u64::from(gi) * u64::from(gh.step);
        let cpu = if let Some((cheap, ci)) = locate(cpu_handle)
            && let Some(ch) = all.get(&(cheap as usize))
            && ch.kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            && ci < ch.shadow_count
            && matches!(ch.kinds.get(ci as usize).copied().unwrap_or(0), b'U' | b'Q')
        {
            handle(ch.shadow_start, ch.step, ci)
        } else if gi < gh.shadow_count {
            handle(gh.shadow_start, gh.step, gi)
        } else {
            return None;
        };
        Some((vis, gpu, cpu))
    })
}

/// The host's shader-visible heap of a title heap, for SetDescriptorHeaps.
pub fn visible_of(heap: This) -> Option<ID3D12DescriptorHeap> {
    with_read(|all| all.get(&(heap as usize)).and_then(|h| h.visible.clone()))
}

/// NOVA_DESC (unset: 1, everything): 0 no host heaps; `heaps` heaps without views; 1 everything; else a list of what
/// to make: cbv, srv, uav, placed, sampler, copy (to isolate a fault that removes the device).
fn wants() -> &'static (u8, String) {
    static M: std::sync::OnceLock<(u8, String)> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let v = std::env::var("NOVA_DESC").unwrap_or_default();
        let m = match v.as_str() {
            "0" => 0,
            // Unset: everything (kind_on takes an empty list as all).
            "" => 2,
            "heaps" | "null" => 1,
            _ => 2,
        };
        tracing::warn!(target: "nova", mode = m, what = %v, "nova descriptors: NOVA_DESC");
        (m, v)
    })
}

fn mode() -> u8 {
    wants().0
}

/// Whether views of this kind are made (NOVA_DESC=1: all).
fn kind_on(what: &str) -> bool {
    let (m, v) = wants();
    *m == 2 && (v.is_empty() || v == "1" || v.split(',').any(|w| w.trim() == what))
}

/// The title made a heap: its host heaps.
pub fn made(heap: This) {
    if mode() == 0 {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    // SAFETY: one of our heaps.
    let d = unsafe { (*heap.cast::<DescriptorHeap>()).desc };
    let (kind, cap) = match d.kind {
        0 => (D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, crate::pso::VIEW_HEAP.get().map_or(1_000_000, |v| v.0)),
        1 => (D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 2048),
        _ => return,
    };
    let visible = d.flags & 1 != 0;
    // A visible view heap has the translator's whole size whatever the title's count: translated shaders clamp view
    // indices to its last slot (kept null). CPU-only shadow heaps have no 1M D3D12 limit, so size `shadow` to the
    // full title heap count (up to 16M) â€” views written past the 1M visible cap stay alive in `shadow` and get
    // copied into the dynamic ring by `relocate_table` when a draw binds a table there.
    let count = if visible && d.kind == 0 { cap } else { d.count.clamp(1, cap) };
    let shadow_count = if d.kind == 0 { d.count.clamp(1, 16_000_000).max(count) } else { count };
    let _va = crate::mem::driver_allocates();
    // SAFETY: plain creation.
    unsafe {
        let make = |n, flags| {
            g.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: n,
                Flags: flags,
                NodeMask: 0,
            })
        };
        let Ok(shadow) = make(shadow_count, D3D12_DESCRIPTOR_HEAP_FLAG_NONE) else {
            tracing::warn!(target: "nova", count, shadow_count, "nova descriptors: no host heap");
            return;
        };
        let visible = if visible { make(count, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE).ok() } else { None };
        // Every slot of a visible heap a null view (or sampler) from the start: a shader that reads a slot nothing was
        // made in reads zeros, not whatever the heap's memory held. Made in place, no copies.
        if let Some(v) = &visible {
            let start = v.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = g.device.GetDescriptorHandleIncrementSize(kind) as usize;
            for i in 0..count as usize {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step };
                if kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
                    null_sampler(&g.device, at);
                } else {
                    null_srv(&g.device, at, true);
                }
            }
        }
        // The strides table: zeros (no buffer) until views are written.
        let table = if kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
            count.min(nvrt_shader::emit::SLOT_STRIDES_COUNT) as usize
        } else {
            0
        };
        let strides_cpu_len = if kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV { shadow_count as usize } else { 0 };
        let strides_gpu = if visible.is_some() && table > 0 { strides_buffer(&g.device, table) } else { None };
        let (direct_count, dyn_base, dyn_len) = if visible.is_some() && kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
            let mem_base = crate::memdir::base();
            let capped = count.min(mem_base);
            if capped > DYN_SLOTS * 2 {
                (capped - DYN_SLOTS, capped - DYN_SLOTS, DYN_SLOTS)
            } else {
                (capped, 0, 0)
            }
        } else {
            (count, 0, 0)
        };
        let bit_words = ((shadow_count as usize) + 63) / 64;
        let title_start = (*heap.cast::<DescriptorHeap>()).start;
        let title_step = u64::from(nova_d3d12x::heap::increment(d.kind).unwrap_or(32));
        let title_end = title_start.saturating_add(u64::from(shadow_count).saturating_mul(title_step));
        let title_shift = if title_step.is_power_of_two() { title_step.trailing_zeros() } else { 0 };
        let h = HostHeap {
            sources: if visible.is_some() { vec![(0, 0); count as usize] } else { Vec::new() },
            cbs: FastMap::default(),
            cbs_bits: vec![0; bit_words],
            textures: FastMap::default(),
            tex_bits: vec![0; bit_words],
            tlas_slots: HashMap::new(),
            tlas_kept: HashMap::new(),
            title_start,
            title_step,
            title_end,
            title_shift,
            kinds: vec![0; shadow_count as usize],
            addrs: vec![0; if kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV { shadow_count as usize } else { 0 }],
            strides: vec![0; strides_cpu_len],
            strides_gpu,
            kind,
            // A visible view heap keeps the title out of the dynamic ring and memdir slots.
            count: direct_count,
            shadow_count,
            step: g.device.GetDescriptorHandleIncrementSize(kind),
            shadow_start: shadow.GetCPUDescriptorHandleForHeapStart().ptr,
            visible_start: visible.as_ref().map_or(0, |v| v.GetCPUDescriptorHandleForHeapStart().ptr),
            shadow,
            visible,
            dyn_base,
            dyn_len,
            dyn_ring: RwLock::new(DynRing { next: 0, quarter: 0, marks: [0; 4], cache: FastMap::default() }),
        };
        COUNTS[5].fetch_add(1, Relaxed);
        if d.count > cap || COUNTS[5].load(Relaxed) <= 8 {
            tracing::warn!(target: "nova", title_count = d.count, count, shadow_count, visible = h.visible.is_some(), kind = d.kind, "nova descriptors: heap mirrored");
        }
        let memory_runs = h.visible.is_some() && kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        with(|all| all.insert(heap as usize, h));
        // The run of slots for memory by address (memdir.rs): the zeros and the copies so far.
        if memory_runs {
            crate::memdir::heap_made(heap);
        }
    }
}

/// Runs `f` with the device and the slots of `heap`'s visible view heap (by index).
pub fn write_visible(heap: This, f: impl FnOnce(&ID3D12Device, &dyn Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE)) {
    let Some(g) = gpu() else {
        return;
    };
    with(|all| {
        let Some(h) = all.get(&(heap as usize)) else {
            return;
        };
        if h.visible.is_none() || h.kind != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
            return;
        }
        let (start, step) = (h.visible_start, h.step);
        f(&g.device, &|i| handle(start, step, i));
    });
}

/// As [`write_visible`] for every visible view heap.
pub fn write_all_visible(f: impl Fn(&ID3D12Device, &dyn Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE)) {
    let Some(g) = gpu() else {
        return;
    };
    with(|all| {
        for h in all.values() {
            if h.visible.is_none() || h.kind != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
                continue;
            }
            let (start, step) = (h.visible_start, h.step);
            f(&g.device, &|i| handle(start, step, i));
        }
    });
}

/// A null raw unordered view (memdir.rs: the slot of pages without a copy).
/// # Safety
/// `at` is a slot of a heap of ours.
pub unsafe fn null_raw_uav(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    // SAFETY: as the caller says.
    unsafe { null_uav(device, at, true) }
}

pub fn gone(heap: This) {
    let heap_key = heap as usize;
    with(|all| all.remove(&heap_key));
    if BINDLESS_LAST_HEAP.load(Relaxed) == heap_key {
        BINDLESS_LAST_HEAP.store(0, Relaxed);
    }
    if let Some(m) = BINDLESS_SEEN.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(&heap_key);
    }
}

fn handle(start: usize, step: u32, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + step as usize * index as usize }
}

/// The title's resource: a buffer of title memory the GPU sees (host resource, offset in it, bytes from there), or
/// a texture's host texture.
enum Behind {
    Buffer(ID3D12Resource, u64, u64),
    Texture(ID3D12Resource),
    Nothing,
}

fn behind(resource: This) -> Behind {
    if resource.is_null() {
        return Behind::Nothing;
    }
    // SAFETY: one of our resources.
    let r = unsafe { &*resource.cast::<Resource>() };
    if r.desc.dimension == 1 {
        return match crate::mem::buffer_at(r.address()) {
            Some((res, offset, room)) => Behind::Buffer(res, offset, room),
            None => Behind::Nothing,
        };
    }
    match crate::present::texture_of(resource) {
        Some(t) => Behind::Texture(t),
        None => Behind::Nothing,
    }
}

fn element_bytes(format: u32, stride: u32, raw: bool) -> u64 {
    if stride > 0 {
        u64::from(stride)
    } else if raw {
        4
    } else {
        nova_d3d12x::resource::element(nova_d3d12x::format::pc_format(format)).map_or(4, |e| e.0)
    }
}

/// Nova's nvrt-gpu descriptor/host.rs `buffer_view_ok`: a buffer view the host takes (one it refuses removes
/// the device): raw = R32_TYPELESS, no stride, the first element on 16 bytes; structured = no format, a stride of at
/// most 2048 and a multiple of 4; typed = a format with a size that is not typeless; inside `width` bytes.
fn buffer_view_ok(format: u32, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    let element = if raw {
        if format != 39 || stride != 0 || first % 4 != 0 {
            return false;
        }
        4
    } else if stride > 0 {
        if format != 0 || stride > 2048 || stride % 4 != 0 {
            return false;
        }
        u64::from(stride)
    } else {
        if format == 0 || typeless(format as i32) {
            return false;
        }
        match nova_d3d12x::resource::element(format) {
            Some((bytes, 1)) if bytes > 0 => bytes,
            _ => return false,
        }
    };
    // Also within what the hardware addresses: a typed view of at most 2^27 elements
    // (D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP), ending in the first 4 GB of its resource (a view 5.7 GB into
    // the 16 GB reserved buffer of the V removed the device, run step3).
    let typed = !raw && stride == 0;
    count > 0
        && (!typed || count <= 1 << 27)
        && first
            .checked_add(u64::from(count))
            .and_then(|e| e.checked_mul(element))
            .is_some_and(|e| e <= width && e <= 1 << 32)
}

/// The host form of a title buffer view's fields (`buffer_at`: FirstElement at that offset in the PC description,
/// then NumElements, StructureByteStride; `flags_at`: its Flags), moved by `offset` (the view's buffer in its host
/// resource) and checked against the resource's `width`; None: the host would refuse it.
fn buffer_view(desc: &mut [u8; 40], buffer_at: usize, flags_at: usize, offset: u64, width: u64) -> Option<()> {
    let mut format = nova_d3d12x::format::pc_format(u32::from_le_bytes(desc[0..4].try_into().ok()?));
    let mut first = u64::from_le_bytes(desc[buffer_at..buffer_at + 8].try_into().ok()?);
    let mut count = u32::from_le_bytes(desc[buffer_at + 8..buffer_at + 12].try_into().ok()?);
    let mut stride = u32::from_le_bytes(desc[buffer_at + 12..buffer_at + 16].try_into().ok()?);
    let mut flags = u32::from_le_bytes(desc[flags_at..flags_at + 4].try_into().ok()?);
    let mut raw = flags & 1 != 0;
    // StructuredBuffer as RAW (nvrt-gpu descriptor/host.rs `raw_window`): translated shaders read/write structured
    // buffers through raw loads/stores (using SLOT_STRIDES), and on NVIDIA a raw read through a structured view returns
    // zeros; also lifts the `offset % stride == 0` constraint for strides like 36, 48, 56 down to 16-byte alignment.
    if format == 0 && stride > 0 {
        let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
        let bytes = u64::from(count).checked_mul(u64::from(stride))?;
        if start % 16 == 0
            && bytes % 4 == 0
            && let Ok(dwords) = u32::try_from(bytes / 4)
        {
            format = 39; // DXGI_FORMAT_R32_TYPELESS
            first = start / 4;
            count = dwords;
            stride = 0;
            flags |= 1; // RAW
            raw = true;
        } else {
            let element = u64::from(stride);
            if offset % element != 0 {
                return None;
            }
            first += offset / element;
        }
    } else {
        let element = element_bytes(format, stride, raw);
        if element == 0 || offset % element != 0 {
            return None;
        }
        first += offset / element;
    }
    if !buffer_view_ok(format, first, count, stride, raw, width) {
        return None;
    }
    desc[0..4].copy_from_slice(&format.to_le_bytes());
    desc[buffer_at..buffer_at + 8].copy_from_slice(&first.to_le_bytes());
    desc[buffer_at + 8..buffer_at + 12].copy_from_slice(&count.to_le_bytes());
    desc[buffer_at + 12..buffer_at + 16].copy_from_slice(&stride.to_le_bytes());
    desc[flags_at..flags_at + 4].copy_from_slice(&flags.to_le_bytes());
    Some(())
}

fn width_of(r: &ID3D12Resource) -> u64 {
    // SAFETY: a live resource.
    unsafe { r.GetDesc() }.Width
}

/// Creates a host `RaytracingAccelerationStructure` SRV at `at` for `console_va` (falls back to a null SRV if HWRT is inactive).
/// Records `(console_va, kept)` in `out_tlas` so the caller tracks the slot for `refresh_tlas_views` and retains the host TLAS resource.
unsafe fn make_tlas_srv(
    device: &ID3D12Device,
    console_va: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    out_tlas: &mut Option<(u64, Option<ID3D12Resource>)>,
) -> bool {
    let (host_va, kept) = crate::hwrt::tlas_for_descriptor(console_va);
    if host_va == 0 {
        // SAFETY: `at` is a live CPU descriptor slot of our shadow heap.
        unsafe { null_srv(device, at, true) };
        return false;
    }
    let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: host_va,
            },
        },
    };
    // SAFETY: `at` is a live CPU descriptor slot of our shadow heap; `host_va` is a live host TLAS GPU VA.
    unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const d), at) };
    *out_tlas = Some((console_va, kept));
    true
}

/// Hardware ray tracing: rewrites every tracked TLAS SRV slot viewing `console_va` across all heaps
/// (shadow + visible) to point at `host_va`, and updates the retained `ID3D12Resource`.
pub(crate) fn refresh_tlas_views(console_va: u64, host_va: u64, kept: &ID3D12Resource) {
    if console_va == 0 || host_va == 0 {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    let mut targets: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, Option<D3D12_CPU_DESCRIPTOR_HANDLE>)> = Vec::new();
    with(|all| {
        for h in all.values_mut() {
            if h.kind != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || h.tlas_slots.is_empty() {
                continue;
            }
            let matching: Vec<u32> = h
                .tlas_slots
                .iter()
                .filter_map(|(&idx, &va)| (va == console_va).then_some(idx))
                .collect();
            if matching.is_empty() {
                continue;
            }
            let has_vis = h.visible.is_some();
            for idx in matching {
                h.tlas_kept.insert(idx, kept.clone());
                let shadow = handle(h.shadow_start, h.step, idx);
                let vis = (has_vis && idx < h.count).then(|| handle(h.visible_start, h.step, idx));
                targets.push((shadow, vis));
            }
            if has_vis {
                h.dyn_ring.write().unwrap_or_else(|e| e.into_inner()).cache.clear();
            }
        }
    });
    if targets.is_empty() {
        return;
    }
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: host_va,
            },
        },
    };
    for (shadow, vis) in targets {
        // SAFETY: `shadow` and `vis` are live CPU descriptor handles of our heaps, and `host_va` is a live TLAS GPU VA.
        unsafe {
            g.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const desc), shadow);
            if let Some(v) = vis {
                g.device.CopyDescriptorsSimple(1, v, shadow, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
        }
    }
}

/// Makes `v` at host slot `at` (a shadow slot); false: a null view was made instead.
fn make(
    device: &ID3D12Device,
    v: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    out_tex: &mut Option<(ID3D12Resource, bool)>,
    out_refresh: &mut Option<RingRefresh>,
    out_tlas: &mut Option<(u64, Option<ID3D12Resource>)>,
) -> bool {
    // SAFETY (all): host descriptions of live resources into a slot of ours.
    unsafe {
        match *v {
            View::Constants { address, size } => {
                // D3D12 wants 256-byte aligned constant buffers of at most 64 KB inside their resource (an invalid view
                // removes the device); the console takes others: those wait for the raw path (null for now).
                let size = size.min(64 << 10).next_multiple_of(256);
                match crate::mem::gpu_address(address) {
                    None => WHY[0].fetch_add(1, Relaxed),
                    Some((va, _)) if va % 256 != 0 => WHY[1].fetch_add(1, Relaxed),
                    Some((_, room)) if u64::from(size) > room && (room & !255) < 256 => WHY[2].fetch_add(1, Relaxed),
                    _ => 0,
                };
                if let Some((gpu_va, room)) = crate::mem::gpu_address(address)
                    && gpu_va % 256 == 0
                    && size > 0
                    && size <= 65536
                {
                    let clamped = u64::from(size).min(room & !255) as u32;
                    if clamped >= 256 {
                        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: gpu_va, SizeInBytes: clamped };
                        device.CreateConstantBufferView(Some(&raw const desc), at);
                        return true;
                    }
                }
                // Not 256-aligned (the console takes 16): a 256-aligned copy of ours, made on the GPU before the
                // submission's lists run (placed.rs `constant_copy`).
                if let Some(va) = crate::placed::constant_copy(address, size) {
                    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: va, SizeInBytes: size };
                    device.CreateConstantBufferView(Some(&raw const desc), at);
                    return true;
                }
                // Not a null description (D3D12 may take that as an invalid call): our zeroed buffer instead.
                if let Some(va) = crate::draw::zeros_va() {
                    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: va, SizeInBytes: 256 };
                    device.CreateConstantBufferView(Some(&raw const desc), at);
                }
                false
            }
            View::Resource { resource, desc } => {
                if let Some(bytes) = desc
                    && u32::from_le_bytes(bytes[4..8].try_into().unwrap_or([0; 4]))
                        == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
                {
                    let mut console_va = u64::from_le_bytes(bytes[16..24].try_into().unwrap_or([0; 8]));
                    if console_va == 0 && !resource.is_null() {
                        console_va = (*resource.cast::<Resource>()).address();
                    }
                    return make_tlas_srv(device, console_va, at, out_tlas);
                }
                // Non-RT/DS/UAV title texture backed by title memory (e.g. CPU-decoded Bink Y/Cb/Cr video planes,
                // UI/font atlases): detile from title memory via `placed::view` so CPU/DirectStorage writes reach the GPU
                // instead of reading an empty host texture.
                if !resource.is_null() {
                    let r = &*resource.cast::<Resource>();
                    let rd = r.desc;
                    let raddr = r.address();
                    if (2..=4).contains(&rd.dimension) && rd.flags & 0x7 == 0 && rd.sample_count <= 1 && raddr != 0 {
                        let mut res_bytes = [0u8; 56];
                        std::ptr::copy_nonoverlapping((&raw const rd).cast::<u8>(), res_bytes.as_mut_ptr(), 56);
                        let mut placed_desc = [0u8; 64];
                        if let Some(bytes) = desc {
                            placed_desc[..40].copy_from_slice(&bytes);
                        } else {
                            let slices = u32::from(rd.depth_or_array_size).max(1);
                            let vdim: u32 = match rd.dimension {
                                2 => if slices > 1 { 3 } else { 2 },
                                3 => if slices > 1 { 5 } else { 4 },
                                4 => 8,
                                _ => 0,
                            };
                            placed_desc[0..4].copy_from_slice(&rd.format.to_le_bytes());
                            placed_desc[4..8].copy_from_slice(&vdim.to_le_bytes());
                            placed_desc[8..12].copy_from_slice(&D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING.to_le_bytes());
                            // MostDetailedMip = 0 (offset 16), MipLevels = u32::MAX (offset 20).
                            placed_desc[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
                            if vdim == 3 || vdim == 5 {
                                // FirstArraySlice = 0 (offset 24), ArraySize = slices (offset 28).
                                placed_desc[28..32].copy_from_slice(&slices.to_le_bytes());
                            }
                        }
                        placed_desc[40..48].copy_from_slice(&raddr.to_le_bytes());
                        if let crate::placed::ViewResult::Made { track_address } =
                            crate::placed::view(device, &res_bytes, &placed_desc, at)
                        {
                            if let Some(addr) = track_address {
                                *out_refresh = Some(RingRefresh::PlacedTex(addr));
                            }
                            return true;
                        }
                    }
                }
                let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
                if let Some(bytes) = desc {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                    d.Format = DXGI_FORMAT(nova_d3d12x::format::pc_format(d.Format.0 as u32) as i32);
                }
                match behind(resource) {
                    Behind::Buffer(res, offset, _) => {
                        let mut bytes = desc.unwrap_or([0; 40]);
                        if desc.is_some() && buffer_view(&mut bytes, 16, 32, offset, width_of(&res)).is_some() {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                            // The console has no component mapping: the default's.
                            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                            device.CreateShaderResourceView(&res, Some(&raw const d), at);
                            return true;
                        }
                        WHY[3].fetch_add(1, Relaxed);
                        null_srv(device, at, true);
                        false
                    }
                    Behind::Texture(t) => {
                        if crate::present::has_flag(&t, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
                            if let Some(w) = depth_srv(&t, desc.is_some().then_some(&d)) {
                                device.CreateShaderResourceView(&t, Some(&raw const w), at);
                                *out_tex = Some((t, false));
                                return true;
                            }
                            WHY[4].fetch_add(1, Relaxed);
                            null_srv_for_dim(device, at, desc.is_some().then_some(d.ViewDimension));
                            return false;
                        }
                        match tex_srv(&t, desc.is_some().then_some(&d)) {
                            Some(w) => device.CreateShaderResourceView(&t, Some(&raw const w), at),
                            None => device.CreateShaderResourceView(&t, None, at),
                        }
                        *out_tex = Some((t, false));
                        true
                    }
                    Behind::Nothing => {
                        let n = WHY[5].fetch_add(1, Relaxed);
                        if n < 24 && !resource.is_null() {
                            // (Local diagnostic: whether the memory is ours and mapped when the view is made.)
                            let r = &*resource.cast::<Resource>();
                            let a = r.address();
                            tracing::warn!(
                                target: "nova",
                                n,
                                address = format_args!("{a:#x}"),
                                dimension = r.desc.dimension,
                                width = r.desc.width,
                                ours = crate::mem::ours(a),
                                region = ?crate::mem::region_of(a).map(|(s, l, p)| (format!("{s:#x}"), l, p)),
                                cpu_reaches = crate::mem::cpu_reaches(a, 4),
                                "nova descriptors: a shader resource view with nothing behind it"
                            );
                        }
                        null_srv_for_dim(device, at, desc.is_some().then_some(d.ViewDimension));
                        false
                    }
                }
            }
            View::Unordered { resource, desc, .. } => {
                let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC::default();
                if let Some(bytes) = desc {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                    d.Format = DXGI_FORMAT(nova_d3d12x::format::target_format(d.Format.0 as u32) as i32);
                }
                match behind(resource) {
                    Behind::Buffer(res, offset, _) => {
                        let mut bytes = desc.unwrap_or([0; 40]);
                        if desc.is_some() && buffer_view(&mut bytes, 8, 32, offset, width_of(&res)).is_some() {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                            d.Format = DXGI_FORMAT(nova_d3d12x::format::target_format(d.Format.0 as u32) as i32);
                            // No counter resource: no counter offset.
                            d.Anonymous.Buffer.CounterOffsetInBytes = 0;
                            device.CreateUnorderedAccessView(&res, None::<&ID3D12Resource>, Some(&raw const d), at);
                            return true;
                        }
                        let n = WHY[6].fetch_add(1, Relaxed);
                        if n < 8 {
                            let fmt = u32::from_le_bytes(bytes[0..4].try_into().unwrap_or([0; 4]));
                            let first = u64::from_le_bytes(bytes[8..16].try_into().unwrap_or([0; 8]));
                            let cnt = u32::from_le_bytes(bytes[16..20].try_into().unwrap_or([0; 4]));
                            let strd = u32::from_le_bytes(bytes[20..24].try_into().unwrap_or([0; 4]));
                            let flg = u32::from_le_bytes(bytes[32..36].try_into().unwrap_or([0; 4]));
                            tracing::warn!(target: "nova", offset, width = width_of(&res), fmt, first, cnt, strd, flg, "nova descriptors: uav_buffer_refused");
                        }
                        null_uav(device, at, true);
                        false
                    }
                    Behind::Texture(t) => {
                        // A depth texture the title also writes as unordered access: its views name the colour twin. Of a
                        // depth-stencil texture, a view of plane 1 or in a stencil format (X32_TYPELESS_G8X24_UINT 22,
                        // X24_TYPELESS_G8_UINT 47) names its stencil plane's twin, any other its depth plane's (twin.rs).
                        let plane = match d.ViewDimension {
                            D3D12_UAV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.PlaneSlice,
                            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => d.Anonymous.Texture2DArray.PlaneSlice,
                            _ => 0,
                        };
                        let stencil = plane == 1 || matches!(d.Format.0, 22 | 47);
                        if !crate::present::has_flag(&t, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                            && crate::present::has_flag(&t, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
                            && let Some(c) = crate::twin::colour_for(device, &t, stencil)
                        {
                            depth_uav_seen(&t, &d, plane, &c);
                            // The twin's colour format (R16_UNORM, R32_FLOAT; R8_UINT for a stencil plane's twin):
                            // `view_format` takes none for a typeless depth family, and a typeless unordered access view
                            // removes the device.
                            let colour = match c.GetDesc().Format {
                                DXGI_FORMAT_R8_TYPELESS => Some(62),
                                f => nova_d3d12x::format::depth_srv_of(f.0 as u32, d.Format.0 as u32).map(|(f, _)| f),
                            };
                            match (tex_uav(&c, desc.is_some().then_some(&d)).or_else(|| whole_uav(&c, DXGI_FORMAT(0))), colour) {
                                (Some(mut w), Some(f)) => {
                                    w.Format = DXGI_FORMAT(f as i32);
                                    device.CreateUnorderedAccessView(&c, None::<&ID3D12Resource>, Some(&raw const w), at);
                                }
                                _ => {
                                    null_uav_for_dim(device, at, desc.is_some().then_some(d.ViewDimension));
                                    return false;
                                }
                            }
                            *out_tex = Some((c, true));
                            return true;
                        }
                        if !crate::present::has_flag(&t, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
                            let n = WHY[7].fetch_add(1, Relaxed);
                            if n < 24 {
                                // (Local diagnostic: which title textures get unordered access views without the flag.)
                                let r = &*resource.cast::<Resource>();
                                let h = t.GetDesc();
                                tracing::warn!(
                                    target: "nova",
                                    n,
                                    address = format_args!("{:#x}", r.address()),
                                    dimension = r.desc.dimension,
                                    width = r.desc.width,
                                    height = r.desc.height,
                                    format = r.desc.format,
                                    title_flags = r.desc.flags,
                                    host_format = h.Format.0,
                                    host_flags = h.Flags.0,
                                    view_dim = d.ViewDimension.0,
                                    view_format = d.Format.0,
                                    "nova descriptors: uav_no_flag"
                                );
                            }
                            null_uav_for_dim(device, at, desc.is_some().then_some(d.ViewDimension));
                            return false;
                        }
                        match tex_uav(&t, desc.is_some().then_some(&d)) {
                            Some(w) => device.CreateUnorderedAccessView(&t, None::<&ID3D12Resource>, Some(&raw const w), at),
                            None => device.CreateUnorderedAccessView(&t, None::<&ID3D12Resource>, None, at),
                        }
                        *out_tex = Some((t, true));
                        true
                    }
                    Behind::Nothing => {
                        let n = WHY[8].fetch_add(1, Relaxed);
                        if n < 8 {
                            let (dim, addr, width) = if resource.is_null() {
                                (0, 0, 0)
                            } else {
                                let r = &*resource.cast::<Resource>();
                                (r.desc.dimension, r.address(), r.desc.width)
                            };
                            tracing::warn!(target: "nova", null = resource.is_null(), dim, addr = format_args!("{addr:#x}"), width, view_dim = d.ViewDimension.0, fmt = d.Format.0, "nova descriptors: uav_nothing");
                        }
                        null_uav_for_dim(device, at, desc.is_some().then_some(d.ViewDimension));
                        false
                    }
                }
            }
            View::PlacedResource { resource, desc } => {
                if u32::from_le_bytes(desc[4..8].try_into().unwrap_or([0; 4]))
                    == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
                {
                    let mut console_va = u64::from_le_bytes(desc[16..24].try_into().unwrap_or([0; 8]));
                    if console_va == 0 {
                        console_va = u64::from_le_bytes(desc[40..48].try_into().unwrap_or([0; 8]));
                    }
                    return make_tlas_srv(device, console_va, at, out_tlas);
                }
                // Buffers in title memory: a view of the memory itself, at the view's address.
                let is_buffer = u32::from_le_bytes(resource[0..4].try_into().unwrap_or([0; 4])) == 1;
                if is_buffer {
                    let address = u64::from_le_bytes(desc[40..48].try_into().unwrap_or([0; 8]));
                    if let Some((res, offset, _)) = crate::mem::buffer_at(address) {
                        let mut bytes: [u8; 40] = desc[..40].try_into().unwrap_or([0; 40]);
                        if buffer_view(&mut bytes, 16, 32, offset, width_of(&res)).is_some() {
                            let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                            device.CreateShaderResourceView(&res, Some(&raw const d), at);
                            return true;
                        }
                        // Unaligned structured or typed buffer SRV (e.g. offset % 16 != 0 or R32G32B32_FLOAT 12-byte
                        // elements): own-bytes copy into the aligned ring so `buffer_view` succeeds.
                        let fmt = u32::from_le_bytes(desc[0..4].try_into().unwrap_or([0; 4]));
                        let first = u64::from_le_bytes(desc[16..24].try_into().unwrap_or([0; 8]));
                        let cnt = u32::from_le_bytes(desc[24..28].try_into().unwrap_or([0; 4]));
                        let strd = u32::from_le_bytes(desc[28..32].try_into().unwrap_or([0; 4]));
                        let flg = u32::from_le_bytes(desc[32..36].try_into().unwrap_or([0; 4]));
                        let eb = if fmt == 0 && strd > 0 {
                            u64::from(strd)
                        } else if fmt != 0 && strd == 0 && (flg & 1) == 0 {
                            element_bytes(fmt, 0, false)
                        } else {
                            0
                        };
                        let align = if eb > 0 && eb % 3 == 0 { 768 } else { 256 };
                        if eb > 0
                            && let Some(bytes_len) = u64::from(cnt).checked_mul(eb).and_then(|b| u32::try_from(b).ok())
                            && let Some(start_addr) = first.checked_mul(eb).and_then(|o| address.checked_add(o))
                            && let Some((ring_res, ring_off)) = crate::placed::aligned_buffer_copy(start_addr, bytes_len, align)
                        {
                            let mut rb: [u8; 40] = desc[..40].try_into().unwrap_or([0; 40]);
                            rb[16..24].copy_from_slice(&0u64.to_le_bytes());
                            if buffer_view(&mut rb, 16, 32, ring_off, width_of(&ring_res)).is_some() {
                                let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
                                std::ptr::copy_nonoverlapping(rb.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                                d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                                device.CreateShaderResourceView(&ring_res, Some(&raw const d), at);
                                *out_refresh = Some(RingRefresh::AlignedBuf(start_addr, bytes_len, align));
                                return true;
                            }
                        }
                        static REFUSED: AtomicU64 = AtomicU64::new(0);
                        if REFUSED.fetch_add(1, Relaxed) < 12 {
                            let fmt = u32::from_le_bytes(desc[0..4].try_into().unwrap_or([0; 4]));
                            let vdim = u32::from_le_bytes(desc[4..8].try_into().unwrap_or([0; 4]));
                            let first = u64::from_le_bytes(desc[16..24].try_into().unwrap_or([0; 8]));
                            let cnt = u32::from_le_bytes(desc[24..28].try_into().unwrap_or([0; 4]));
                            let strd = u32::from_le_bytes(desc[28..32].try_into().unwrap_or([0; 4]));
                            let flg = u32::from_le_bytes(desc[32..36].try_into().unwrap_or([0; 4]));
                            tracing::warn!(target: "nova", addr = format_args!("{address:#x}"), offset, width = width_of(&res), fmt, vdim, first, cnt, strd, flg, "nova descriptors: placed_buffer_refused");
                        }
                    } else if address != 0 {
                        // Buffer lives in CPU-only (onion / 0x9...) memory: copy into our UPLOAD ring so the GPU can read it.
                        let fmt = u32::from_le_bytes(desc[0..4].try_into().unwrap_or([0; 4]));
                        let first = u64::from_le_bytes(desc[16..24].try_into().unwrap_or([0; 8]));
                        let cnt = u32::from_le_bytes(desc[24..28].try_into().unwrap_or([0; 4]));
                        let strd = u32::from_le_bytes(desc[28..32].try_into().unwrap_or([0; 4]));
                        let flg = u32::from_le_bytes(desc[32..36].try_into().unwrap_or([0; 4]));
                        let eb = if fmt == 0 && strd > 0 {
                            u64::from(strd)
                        } else if (flg & 1) != 0 {
                            4
                        } else if fmt != 0 && strd == 0 {
                            element_bytes(fmt, 0, false)
                        } else {
                            0
                        };
                        let align = if eb > 0 && eb % 3 == 0 { 768 } else { 256 };
                        if eb > 0
                            && let Some(bytes_len) = u64::from(cnt).checked_mul(eb).and_then(|b| u32::try_from(b).ok())
                            && let Some(start_addr) = first.checked_mul(eb).and_then(|o| address.checked_add(o))
                            && let Some((ring_res, ring_off, _)) = crate::placed::cpu_buffer_copy_persistent(start_addr, bytes_len, align)
                        {
                            let mut rb: [u8; 40] = desc[..40].try_into().unwrap_or([0; 40]);
                            rb[16..24].copy_from_slice(&0u64.to_le_bytes());
                            if buffer_view(&mut rb, 16, 32, ring_off, width_of(&ring_res)).is_some() {
                                let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
                                std::ptr::copy_nonoverlapping(rb.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                                d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                                device.CreateShaderResourceView(&ring_res, Some(&raw const d), at);
                                *out_refresh = Some(RingRefresh::CpuBuf(start_addr, bytes_len, ring_off));
                                return true;
                            }
                        }
                        static NOBUF: AtomicU64 = AtomicU64::new(0);
                        if NOBUF.fetch_add(1, Relaxed) < 12 {
                            tracing::warn!(target: "nova", addr = format_args!("{address:#x}"), "nova descriptors: placed_buffer_no_mem");
                        }
                    }
                    COUNTS[2].fetch_add(1, Relaxed);
                    WHY[9].fetch_add(1, Relaxed);
                    null_srv(device, at, true);
                    return false;
                }
                // Prefer aliasing a host-rendered texture at `address` BEFORE detiling title memory (so placed SRVs of
                // render targets / depth / UAV textures read the live GPU-rendered texture instead of uninitialized RAM).
                if let Some(t) = crate::placed::alias_view(device, &resource, &desc, at, false, true) {
                    *out_tex = Some((t, false));
                    return true;
                }
                if let crate::placed::ViewResult::Made { track_address } =
                    crate::placed::view(device, &resource, &desc, at)
                {
                    if let Some(addr) = track_address {
                        *out_refresh = Some(RingRefresh::PlacedTex(addr));
                    }
                    return true;
                }
                if let Some(t) = crate::placed::alias_view(device, &resource, &desc, at, false, false) {
                    *out_tex = Some((t, false));
                    return true;
                }
                COUNTS[2].fetch_add(1, Relaxed);
                WHY[9].fetch_add(1, Relaxed);
                let vdim = D3D12_SRV_DIMENSION(u32::from_le_bytes(desc[4..8].try_into().unwrap_or([0; 4])) as i32);
                null_srv_for_dim(device, at, Some(vdim));
                false
            }
            View::PlacedUnordered { resource, desc } => {
                // Buffers in title memory: a view of the memory itself (textures: not yet).
                let buffer = u32::from_le_bytes(resource[0..4].try_into().unwrap_or([0; 4])) == 1;
                if buffer {
                    let address = u64::from_le_bytes(desc[40..48].try_into().unwrap_or([0; 8]));
                    if let Some((res, offset, _)) = crate::mem::buffer_at(address) {
                        let mut bytes: [u8; 40] = desc[..40].try_into().unwrap_or([0; 40]);
                        if buffer_view(&mut bytes, 8, 32, offset, width_of(&res)).is_some() {
                            let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC::default();
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (&raw mut d).cast::<u8>(), 40);
                            d.Format = DXGI_FORMAT(nova_d3d12x::format::target_format(d.Format.0 as u32) as i32);
                            d.Anonymous.Buffer.CounterOffsetInBytes = 0;
                            device.CreateUnorderedAccessView(&res, None::<&ID3D12Resource>, Some(&raw const d), at);
                            return true;
                        }
                    }
                }
                if !buffer
                    && let Some(t) = crate::placed::alias_view(device, &resource, &desc, at, true, false)
                {
                    *out_tex = Some((t, true));
                    return true;
                }
                COUNTS[2].fetch_add(1, Relaxed);
                WHY[9].fetch_add(1, Relaxed);
                if buffer {
                    null_uav(device, at, true);
                } else {
                    let vdim = D3D12_UAV_DIMENSION(u32::from_le_bytes(desc[4..8].try_into().unwrap_or([0; 4])) as i32);
                    null_uav_for_dim(device, at, Some(vdim));
                }
                false
            }
            View::Sampler { desc } => {
                let mut d = D3D12_SAMPLER_DESC::default();
                std::ptr::copy_nonoverlapping(desc.as_ptr(), (&raw mut d).cast::<u8>(), size_of::<D3D12_SAMPLER_DESC>());
                device.CreateSampler(&d, at);
                true
            }
            View::SamplerX { desc } => {
                let d = decode_sampler_x(&desc);
                device.CreateSampler(&d, at);
                true
            }
        }
    }
}

/// Decodes a console `D3D12XBOX_SAMPLER_DESC` (108 bytes) into a PC `D3D12_SAMPLER_DESC`.
fn decode_sampler_x(desc: &[u8; 108]) -> D3D12_SAMPLER_DESC {
    let u32_at = |off: usize| u32::from_le_bytes(desc[off..off + 4].try_into().unwrap_or([0; 4]));
    let f32_at = |off: usize| f32::from_le_bytes(desc[off..off + 4].try_into().unwrap_or([0; 4]));
    let filter_mag = u32_at(4);
    let filter_min = u32_at(8);
    let filter_mip = u32_at(12);
    let filter_mode = u32_at(20);
    let addr = |v: u32| -> D3D12_TEXTURE_ADDRESS_MODE {
        D3D12_TEXTURE_ADDRESS_MODE(match v {
            1..=5 => v as i32,
            6 => 4,     // HALF_BORDER -> BORDER
            7 | 8 => 5, // MIRROR_ONCE_*BORDER -> MIRROR_ONCE
            _ => 3,     // CLAMP
        })
    };
    let raw_min_lod = f32_at(36);
    let min_lod = if raw_min_lod.is_finite() { raw_min_lod } else { 0.0 };
    let raw_max_lod = f32_at(40);
    let raw_max_lod = if raw_max_lod.is_nan() {
        f32::MAX
    } else if raw_max_lod.is_infinite() {
        if raw_max_lod.is_sign_positive() { f32::MAX } else { min_lod }
    } else {
        raw_max_lod
    };
    let raw_bias = f32_at(44);
    let mip_lod_bias = if raw_bias.is_finite() { raw_bias.clamp(-16.0, 15.99) } else { 0.0 };
    let raw_aniso = u32_at(52).clamp(1, 16);
    let cmp = u32_at(64);
    let border = [f32_at(68), f32_at(72), f32_at(76), f32_at(80)];

    let is_aniso = (filter_mag >= 2 || filter_min >= 2) && raw_aniso > 1;
    let max_aniso = if is_aniso { raw_aniso } else { 1 };
    let basic: i32 = if is_aniso {
        0x55 // D3D12_FILTER_ANISOTROPIC
    } else {
        let min_b = if filter_min == 1 || filter_min == 3 { 0x10 } else { 0 };
        let mag_b = if filter_mag == 1 || filter_mag == 3 { 0x04 } else { 0 };
        let mip_b = if filter_mip == 2 { 0x01 } else { 0 };
        min_b | mag_b | mip_b
    };
    let reduction: i32 = match filter_mode {
        1 => 0x100, // MINIMUM
        2 => 0x180, // MAXIMUM
        _ if (2..=7).contains(&cmp) => 0x80, // COMPARISON (LESS..=GREATER_EQUAL)
        _ => 0,     // STANDARD
    };
    let max_lod = if filter_mip == 0 { min_lod } else { raw_max_lod.max(min_lod) };
    let comparison_func = if reduction == 0x80 {
        D3D12_COMPARISON_FUNC(if (1..=8).contains(&cmp) { cmp as i32 } else { D3D12_COMPARISON_FUNC_NEVER.0 })
    } else {
        D3D12_COMPARISON_FUNC_NEVER
    };

    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(basic | reduction),
        AddressU: addr(u32_at(24)),
        AddressV: addr(u32_at(28)),
        AddressW: addr(u32_at(32)),
        MipLODBias: mip_lod_bias,
        MaxAnisotropy: max_aniso,
        ComparisonFunc: comparison_func,
        BorderColor: border,
        MinLOD: min_lod,
        MaxLOD: max_lod,
    }
}

/// DXGI's typeless formats: a view of such a texture must name a format (the default view is refused).
fn typeless(f: i32) -> bool {
    matches!(f, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 90 | 92 | 94 | 97 | 100)
}

/// The format a view of a typeless host texture of `resource` takes for the title's `format`: the title's (in its
/// stand-in, format::target_format) when it is of the texture's family (or castable 32-bit `R32 <-> R9G9B9E5`), else
/// the family's own (a view of 86, the stand-in's original, on an RGBA8 texture removed the device, run step3; Nova's
/// `fits`).
fn view_format(format: i32, resource: i32, castable_32: bool) -> DXGI_FORMAT {
    let pc = nova_d3d12x::format::pc_format(format.max(0) as u32);
    if castable_32
        && matches!(resource, 39 | 41 | 42 | 43 | 67)
        && matches!(pc, 41 | 42 | 43 | 67)
    {
        return DXGI_FORMAT(pc as i32);
    }
    let f = nova_d3d12x::format::target_format(pc);
    let family = |x: u32| nova_d3d12x::format::typeless_of(x).unwrap_or(x);
    if f == 0 || typeless(f as i32) || family(f) != resource as u32 {
        DXGI_FORMAT(nova_d3d12x::format::typed_of(resource as u32) as i32)
    } else {
        DXGI_FORMAT(f as i32)
    }
}

/// Validates a D3D12 `Shader4ComponentMapping` (bit 12 set, no bits above bit 12, each 3-bit lane in `0..=5`),
/// falling back to `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING` if zero or invalid.
fn sanitize_component_mapping(m: u32) -> u32 {
    if (m & !0x1FFF) == 0
        && (m & 0x1000) != 0
        && (m & 7) <= 5
        && ((m >> 3) & 7) <= 5
        && ((m >> 6) & 7) <= 5
        && ((m >> 9) & 7) <= 5
    {
        m
    } else {
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    }
}

/// SRV description for a depth texture (made typeless in present.rs::host_texture), picking the depth or stencil plane
/// and preserving the title's mip/slice/LOD/CubeArray ranges and `Shader4ComponentMapping`.
fn depth_srv(t: &ID3D12Resource, title: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    // SAFETY: a live resource.
    let r = unsafe { t.GetDesc() };
    let wanted_format = title.map_or(DXGI_FORMAT(0), |s| s.Format);
    let (fmt, plane) = nova_d3d12x::format::depth_srv_of(r.Format.0 as u32, wanted_format.0 as u32)?;
    let mapping = title.map_or(D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, |s| {
        sanitize_component_mapping(s.Shader4ComponentMapping)
    });
    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(fmt as i32),
        Shader4ComponentMapping: mapping,
        ..Default::default()
    };
    let mips = u32::from(r.MipLevels.max(1));
    let layers = u32::from(r.DepthOrArraySize.max(1));
    let msaa = r.SampleDesc.Count > 1;
    let clamp_mips = |most: &mut u32, count: &mut u32| {
        *most = (*most).min(mips - 1);
        if *count != u32::MAX {
            *count = (*count).min(mips - *most).max(1);
        }
    };
    let sanitize_lod = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    if let Some(src) = title {
        // SAFETY: reading the active union member selected by `src.ViewDimension`.
        let matched = unsafe {
            match src.ViewDimension {
                D3D12_SRV_DIMENSION_TEXTURE2D if !msaa => {
                    let mut t2 = src.Anonymous.Texture2D;
                    clamp_mips(&mut t2.MostDetailedMip, &mut t2.MipLevels);
                    t2.PlaneSlice = plane;
                    t2.ResourceMinLODClamp = sanitize_lod(t2.ResourceMinLODClamp);
                    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                    d.Anonymous.Texture2D = t2;
                    true
                }
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY if !msaa => {
                    let mut a = src.Anonymous.Texture2DArray;
                    clamp_mips(&mut a.MostDetailedMip, &mut a.MipLevels);
                    a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                    a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                    a.PlaneSlice = plane;
                    a.ResourceMinLODClamp = sanitize_lod(a.ResourceMinLODClamp);
                    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                    d.Anonymous.Texture2DArray = a;
                    true
                }
                D3D12_SRV_DIMENSION_TEXTURE2DMS if msaa => {
                    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
                    true
                }
                D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY if msaa => {
                    let mut a = src.Anonymous.Texture2DMSArray;
                    a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                    a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                    d.Anonymous.Texture2DMSArray = a;
                    true
                }
                D3D12_SRV_DIMENSION_TEXTURECUBE if !msaa && layers >= 6 && plane == 0 => {
                    let mut c = src.Anonymous.TextureCube;
                    clamp_mips(&mut c.MostDetailedMip, &mut c.MipLevels);
                    c.ResourceMinLODClamp = sanitize_lod(c.ResourceMinLODClamp);
                    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                    d.Anonymous.TextureCube = c;
                    true
                }
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY if !msaa && layers >= 6 && plane == 0 => {
                    let mut a = src.Anonymous.TextureCubeArray;
                    clamp_mips(&mut a.MostDetailedMip, &mut a.MipLevels);
                    a.First2DArrayFace = a.First2DArrayFace.min(layers - 6);
                    let max_cubes = (layers - a.First2DArrayFace) / 6;
                    a.NumCubes = a.NumCubes.min(max_cubes).max(1);
                    a.ResourceMinLODClamp = sanitize_lod(a.ResourceMinLODClamp);
                    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                    d.Anonymous.TextureCubeArray = a;
                    true
                }
                _ => false,
            }
        };
        if matched {
            return Some(d);
        }
    }
    if msaa {
        if layers > 1 {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
            d.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { ArraySize: layers, ..Default::default() };
        } else {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        }
    } else if layers == 1 {
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: u32::MAX, PlaneSlice: plane, ..Default::default() };
    } else {
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: layers, PlaneSlice: plane, ..Default::default() };
    }
    Some(d)
}

/// Builds a host SRV description for a GPU-rendered texture `t`, preserving the title's `ViewDimension` (e.g.
/// `TEXTURECUBE`, `TEXTURE2DARRAY`), `MostDetailedMip`, `MipLevels`, `FirstArraySlice` and `ArraySize` while clamping
/// them safely against `t`'s actual D3D12 desc (critical for Hi-Z pyramids, auto-exposure, bloom, and cubemap probes).
fn tex_srv(t: &ID3D12Resource, title: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    let Some(src) = title else {
        return whole_srv(t, DXGI_FORMAT(0));
    };
    // SAFETY: a live resource.
    let r = unsafe { t.GetDesc() };
    let mips = u32::from(r.MipLevels.max(1));
    let layers = u32::from(r.DepthOrArraySize.max(1));
    let msaa = r.SampleDesc.Count > 1;
    let castable_32 = crate::present::is_castable_32(t);
    let fmt = if castable_32 && matches!(src.Format.0, 41 | 42 | 43 | 67) {
        src.Format
    } else if typeless(r.Format.0) {
        view_format(src.Format.0, r.Format.0, castable_32)
    } else {
        r.Format
    };
    let mut d = *src;
    d.Format = fmt;
    d.Shader4ComponentMapping = sanitize_component_mapping(src.Shader4ComponentMapping);
    let clamp_mips = |most: &mut u32, count: &mut u32| {
        *most = (*most).min(mips - 1);
        if *count != u32::MAX {
            *count = (*count).min(mips - *most).max(1);
        }
    };
    let ok = unsafe {
        match d.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                clamp_mips(&mut d.Anonymous.Texture1D.MostDetailedMip, &mut d.Anonymous.Texture1D.MipLevels);
                true
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                let a = &mut d.Anonymous.Texture1DArray;
                clamp_mips(&mut a.MostDetailedMip, &mut a.MipLevels);
                a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                true
            }
            D3D12_SRV_DIMENSION_TEXTURE2D if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && !msaa => {
                let t2 = &mut d.Anonymous.Texture2D;
                clamp_mips(&mut t2.MostDetailedMip, &mut t2.MipLevels);
                t2.PlaneSlice = 0;
                true
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && !msaa => {
                let a = &mut d.Anonymous.Texture2DArray;
                clamp_mips(&mut a.MostDetailedMip, &mut a.MipLevels);
                a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                a.PlaneSlice = 0;
                true
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && msaa => true,
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && msaa => {
                let a = &mut d.Anonymous.Texture2DMSArray;
                a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                true
            }
            D3D12_SRV_DIMENSION_TEXTURE3D if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                clamp_mips(&mut d.Anonymous.Texture3D.MostDetailedMip, &mut d.Anonymous.Texture3D.MipLevels);
                true
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && !msaa && layers >= 6 => {
                clamp_mips(&mut d.Anonymous.TextureCube.MostDetailedMip, &mut d.Anonymous.TextureCube.MipLevels);
                true
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && !msaa && layers >= 6 => {
                let a = &mut d.Anonymous.TextureCubeArray;
                clamp_mips(&mut a.MostDetailedMip, &mut a.MipLevels);
                a.First2DArrayFace = a.First2DArrayFace.min(layers - 6);
                let max_cubes = (layers - a.First2DArrayFace) / 6;
                a.NumCubes = a.NumCubes.min(max_cubes).max(1);
                true
            }
            _ => false,
        }
    };
    if ok { Some(d) } else { whole_srv(t, src.Format) }
}

/// Builds a host UAV description for a GPU-rendered texture `t`, preserving `MipSlice`, `FirstArraySlice`,
/// `ArraySize`, `FirstWSlice`, and `WSize` so mip-chain compute passes (Hi-Z, exposure, bloom, screen probes) write to
/// the exact mip/slice requested instead of overwriting mip 0.
/// The first unordered access views of each depth texture with a twin, logged once each (texture, view format,
/// plane): which planes the title's shaders write, and as what.
fn depth_uav_seen(t: &ID3D12Resource, d: &D3D12_UNORDERED_ACCESS_VIEW_DESC, plane: u32, twin: &ID3D12Resource) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(usize, i32, u32)>>> = std::sync::Mutex::new(None);
    let key = (windows::core::Interface::as_raw(t) as usize, d.Format.0, plane);
    if SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(key) {
        // SAFETY: live textures.
        let (td, cd) = unsafe { (t.GetDesc(), twin.GetDesc()) };
        tracing::warn!(target: "nova", size = format_args!("{}x{} f{}", td.Width, td.Height, td.Format.0), view_format = d.Format.0, dimension = d.ViewDimension.0, plane, twin_format = cd.Format.0, "nova twins: an unordered access view of a depth texture");
    }
}

fn tex_uav(t: &ID3D12Resource, title: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    let Some(src) = title else {
        return whole_uav(t, DXGI_FORMAT(0));
    };
    // SAFETY: a live resource.
    let r = unsafe { t.GetDesc() };
    let mips = u32::from(r.MipLevels.max(1));
    let layers = u32::from(r.DepthOrArraySize.max(1));
    let castable_32 = crate::present::is_castable_32(t);
    let fmt = if castable_32 && matches!(src.Format.0, 41 | 42 | 43) {
        src.Format
    } else if typeless(r.Format.0) {
        DXGI_FORMAT(nova_d3d12x::format::linear(view_format(src.Format.0, r.Format.0, false).0 as u32) as i32)
    } else {
        DXGI_FORMAT(nova_d3d12x::format::linear(r.Format.0 as u32) as i32)
    };
    let mut d = *src;
    d.Format = fmt;
    let ok = unsafe {
        match d.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE1D if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                d.Anonymous.Texture1D.MipSlice = d.Anonymous.Texture1D.MipSlice.min(mips - 1);
                true
            }
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                let a = &mut d.Anonymous.Texture1DArray;
                a.MipSlice = a.MipSlice.min(mips - 1);
                a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                true
            }
            D3D12_UAV_DIMENSION_TEXTURE2D if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                let t2 = &mut d.Anonymous.Texture2D;
                t2.MipSlice = t2.MipSlice.min(mips - 1);
                t2.PlaneSlice = 0;
                true
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                let a = &mut d.Anonymous.Texture2DArray;
                a.MipSlice = a.MipSlice.min(mips - 1);
                a.FirstArraySlice = a.FirstArraySlice.min(layers - 1);
                a.ArraySize = a.ArraySize.min(layers - a.FirstArraySlice).max(1);
                a.PlaneSlice = 0;
                true
            }
            D3D12_UAV_DIMENSION_TEXTURE3D if r.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                let t3 = &mut d.Anonymous.Texture3D;
                t3.MipSlice = t3.MipSlice.min(mips - 1);
                let depth_at_mip = (layers >> t3.MipSlice).max(1);
                t3.FirstWSlice = t3.FirstWSlice.min(depth_at_mip - 1);
                if t3.WSize != u32::MAX {
                    t3.WSize = t3.WSize.min(depth_at_mip - t3.FirstWSlice).max(1);
                }
                true
            }
            _ => false,
        }
    };
    if ok { Some(d) } else { whole_uav(t, src.Format) }
}

/// For a typeless texture: the whole texture in the format the title's view names (None: the default view does).
fn whole_srv(t: &ID3D12Resource, format: DXGI_FORMAT) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    // SAFETY: a live resource.
    let r = unsafe { t.GetDesc() };
    let castable_32 = crate::present::is_castable_32(t);
    let cast_32 = castable_32 && matches!(format.0, 41 | 42 | 43 | 67);
    if !typeless(r.Format.0) && !(cast_32 && format != r.Format) {
        return None;
    }
    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: if cast_32 {
            format
        } else {
            view_format(format.0, r.Format.0, castable_32)
        },
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    match (r.Dimension, r.DepthOrArraySize) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, _) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            d.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: u32::MAX, ..Default::default() };
        }
        (_, 1) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: u32::MAX, ..Default::default() };
        }
        (_, n) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: u32::from(n), ..Default::default() };
        }
    }
    Some(d)
}

fn whole_uav(t: &ID3D12Resource, format: DXGI_FORMAT) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let r = unsafe { t.GetDesc() };
    let castable_32 = crate::present::is_castable_32(t);
    let cast_32 = castable_32 && matches!(format.0, 41 | 42 | 43);
    if !typeless(r.Format.0) && !(cast_32 && format != r.Format) {
        return None;
    }
    // (Unordered access: never sRGB, Nova's `fits`.)
    let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: if cast_32 {
            format
        } else {
            DXGI_FORMAT(nova_d3d12x::format::linear(view_format(format.0, r.Format.0, false).0 as u32) as i32)
        },
        ..Default::default()
    };
    match (r.Dimension, r.DepthOrArraySize) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, n) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            d.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: u32::from(n), ..Default::default() };
        }
        (_, 1) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            d.Anonymous.Texture2D = D3D12_TEX2D_UAV::default();
        }
        (_, n) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: u32::from(n), ..Default::default() };
        }
    }
    Some(d)
}

const _: () = assert!(size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() == 40);
const _: () = assert!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == 40);
const _: () = assert!(size_of::<D3D12_SAMPLER_DESC>() == 52);

/// A plain linear sampler (samplers have no null form).
/// SAFETY: a slot of ours.
unsafe fn null_sampler(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let d = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    // SAFETY: as the caller says.
    unsafe { device.CreateSampler(&d, at) };
}

/// Creates a null SRV matching `dim` (`1D`, `1DArray`, `2D`, `2DArray`, `2DMS`, `2DMSArray`, `3D`, `Cube`,
/// `CubeArray`, `Buffer`; falls back to `2D` for unknown/none).
/// SAFETY: a slot of ours.
unsafe fn null_srv_for_dim(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE, dim: Option<D3D12_SRV_DIMENSION>) {
    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    match dim {
        Some(D3D12_SRV_DIMENSION_BUFFER) => {
            d.Format = DXGI_FORMAT_R32_TYPELESS;
            d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { NumElements: 1, Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURE1D) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURE1DARRAY) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURE2DARRAY) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURE2DMS) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMS: D3D12_TEX2DMS_SRV::default(),
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV { ArraySize: 1, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURE3D) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURECUBE) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() },
            };
        }
        Some(D3D12_SRV_DIMENSION_TEXTURECUBEARRAY) => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
            d.Anonymous = D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() },
            };
        }
        _ => {}
    }
    // SAFETY: as the caller says.
    unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const d), at) };
}

/// SAFETY: a slot of ours.
unsafe fn null_srv(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE, buffer: bool) {
    let dim = if buffer { D3D12_SRV_DIMENSION_BUFFER } else { D3D12_SRV_DIMENSION_TEXTURE2D };
    // SAFETY: as the caller says.
    unsafe { null_srv_for_dim(device, at, Some(dim)) };
}

/// Creates a null UAV matching `dim` (`Buffer`, `1D`, `1DArray`, `2D`, `2DArray`, `3D`; falls back to `2D`).
/// SAFETY: a slot of ours.
unsafe fn null_uav_for_dim(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE, dim: Option<D3D12_UAV_DIMENSION>) {
    // Buffer null UAV: typed R32_UINT without FLAG_RAW (as Nova's descriptor/host.rs `null_for`).
    // A RAW (R32_TYPELESS + FLAG_RAW) null UAV hung NVIDIA GPUs when a shader opened it as RWTypedBuffer
    // (CS_MultOperation 339ca8f4 / CS_AddOperation a507a5c3, kinds=uuuu).
    let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dim {
        Some(D3D12_UAV_DIMENSION_BUFFER) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            d.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            d.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: u32::MAX, ..Default::default() };
        }
        _ => {}
    }
    // SAFETY: as the caller says.
    unsafe { device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&raw const d), at) };
}

/// SAFETY: a slot of ours.
unsafe fn null_uav(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE, buffer: bool) {
    let dim = if buffer { D3D12_UAV_DIMENSION_BUFFER } else { D3D12_UAV_DIMENSION_TEXTURE2D };
    // SAFETY: as the caller says.
    unsafe { null_uav_for_dim(device, at, Some(dim)) };
}

/// The title wrote a view at `title_handle`.
pub fn written(title_handle: u64, v: &View) {
    if mode() < 2 {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    let what = match v {
        View::Constants { .. } => "cbv",
        View::Resource { .. } => "srv",
        View::Unordered { .. } => "uav",
        View::PlacedResource { .. } | View::PlacedUnordered { .. } => "placed",
        View::Sampler { .. } | View::SamplerX { .. } => "sampler",
    };
    if !kind_on(what) {
        return;
    }
    let Some((heap, index)) = locate(title_handle) else {
        return;
    };
    if crate::placed::slot_traced(index) {
        crate::placed::trace_slot(index, v);
    }
    // Read immutable heap handles under `HEAPS.read()`, run D3D12 `Create*View` / `placed::view` / `CopyDescriptors`
    // completely OUTSIDE `HEAPS.write()`, and only take the write lock briefly to store the slot metadata!
    let Some((shadow, visible_dst, kind)) = with_read(|all| {
        let h = all.get(&(heap as usize))?;
        if index >= h.shadow_count {
            COUNTS[4].fetch_add(1, Relaxed);
            return None;
        }
        let shadow = handle(h.shadow_start, h.step, index);
        let visible_dst = (h.visible.is_some() && index < h.count).then(|| handle(h.visible_start, h.step, index));
        Some((shadow, visible_dst, h.kind))
    }) else {
        return;
    };
    if GONE.load(Relaxed) {
        return;
    }
    let w = stride_word(v);
    let mut host_tex: Option<(ID3D12Resource, bool)> = None;
    let mut ring_refresh: Option<RingRefresh> = None;
    let mut host_tlas: Option<(u64, Option<ID3D12Resource>)> = None;
    let made = make(&g.device, v, shadow, &mut host_tex, &mut ring_refresh, &mut host_tlas);
    // The first view after which the device is gone, said once (the views of the title removed it,
    // earlier run): then no more views.
    // SAFETY: a plain query.
    if let Err(e) = unsafe { g.device.GetDeviceRemovedReason() } {
        if !GONE.swap(true, Relaxed) {
            let resource = match v {
                View::Resource { resource, .. } | View::Unordered { resource, .. } => *resource,
                _ => std::ptr::null(),
            };
            let rdesc = (!resource.is_null()).then(|| unsafe { (*resource.cast::<Resource>()).desc });
            let host = match behind(resource) {
                Behind::Buffer(r, off, room) => format!("buffer width {} offset {off} room {room}", width_of(&r)),
                Behind::Texture(t) => format!("texture {:?}", unsafe { t.GetDesc() }),
                Behind::Nothing => "nothing".into(),
            };
            tracing::error!(target: "nova", error = %e, made, view = ?v, title_resource = ?rdesc, host, index, "nova descriptors: the device went right after this view");
        }
    }
    COUNTS[usize::from(!made)].fetch_add(1, Relaxed);
    let ring_cb = ring_refresh.or_else(|| match *v {
        View::Constants { address, size } => crate::mem::gpu_address(address)
            .filter(|&(va, _)| va % 256 != 0)
            .map(|_| RingRefresh::Cb(address, size.min(64 << 10).next_multiple_of(256))),
        _ => None,
    });
    let k = kind_of(v, made);
    let va = view_title_address(v);
    if let Some(dst) = visible_dst {
        // SAFETY: one slot from our shadow to our visible heap.
        unsafe { g.device.CopyDescriptorsSimple(1, dst, shadow, kind) };
    }
    with(|all| {
        if let Some(hm) = all.get_mut(&(heap as usize)) {
            hm.set_stride(index, w);
            hm.set_cb(index, ring_cb);
            hm.set_tex(index, host_tex);
            hm.set_tlas(index, host_tlas);
            if let Some(e) = hm.kinds.get_mut(index as usize) {
                *e = k;
            }
            if let Some(e) = hm.addrs.get_mut(index as usize) {
                *e = va;
            }
        }
    });
}

/// Replaces any shadow/visible descriptor slots pointing to an evicted placed texture's title address with a safe
/// null SRV so the GPU can never page-fault on a freed `ID3D12Resource`.
/// Collects all placed texture addresses currently bound in any shader-visible CBV/SRV/UAV heap.
/// Used by `placed::evict_vram_budget()` so live bindless world textures are never evicted to null SRVs.
pub fn live_visible_addrs() -> crate::states::FastSet<u64> {
    let mut out = crate::states::FastSet::default();
    with_read(|all| {
        for h in all.values() {
            if h.kind == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && h.visible.is_some() {
                for &a in &h.addrs {
                    if a != 0 {
                        out.insert(a);
                    }
                }
            }
        }
    });
    out
}

pub fn nullify_placed_addrs(addrs: &std::collections::HashSet<u64>) {
    if addrs.is_empty() {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    let Some(null_slot) = null_srv_slot(&g.device) else {
        return;
    };
    let mut dsts: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, usize, D3D12_DESCRIPTOR_HEAP_TYPE)> = Vec::new();
    with(|all| {
        for h in all.values_mut() {
            if h.kind != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || h.addrs.is_empty() {
                continue;
            }
            let step = h.step as usize;
            let has_vis = h.visible.is_some();
            let mut cleared: Vec<u32> = Vec::new();
            for (i, a) in h.addrs.iter_mut().enumerate() {
                if *a != 0 && addrs.contains(a) {
                    *a = 0;
                    if let Some(k) = h.kinds.get_mut(i) {
                        *k = 0;
                    }
                    let idx = i as u32;
                    cleared.push(idx);
                    dsts.push((handle(h.shadow_start, h.step, idx), step, h.kind));
                    if has_vis && idx < h.count {
                        dsts.push((handle(h.visible_start, h.step, idx), step, h.kind));
                    }
                }
            }
            for idx in cleared {
                h.set_cb(idx, None);
            }
            // Also clear any cached dynamic-ring relocations so evicted slots are not reused from the ring.
            if has_vis {
                h.dyn_ring.write().unwrap_or_else(|e| e.into_inner()).cache.clear();
            }
        }
    });
    // SAFETY: live descriptor heap slots and live CPU-only `null_slot`.
    unsafe {
        for (dst, _, kind) in dsts {
            g.device.CopyDescriptorsSimple(1, dst, null_slot, kind);
        }
    }
}

/// The title copied `count` slots from `src` to `dst`.
pub fn copied(dst: u64, src: u64, count: u32) {
    if !kind_on("copy") {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    let (Some((dh, di)), Some((sh, si))) = (locate(dst), locate(src)) else {
        return;
    };
    // Zero-alloc fast path for single-slot copies (the most frequent case).
    if count == 1 {
        let Some((d_shadow, s_shadow, d_vis, kind, word, kind_b, addr, cb, tex, tlas)) = with_read(|all| {
            let (d, s) = (all.get(&(dh as usize))?, all.get(&(sh as usize))?);
            if d.kind != s.kind {
                return None;
            }
            if di >= d.shadow_count || si >= s.shadow_count {
                COUNTS[4].fetch_add(1, Relaxed);
                return None;
            }
            let d_shadow = handle(d.shadow_start, d.step, di);
            let s_shadow = handle(s.shadow_start, s.step, si);
            let d_vis = (d.visible.is_some() && di < d.count).then(|| handle(d.visible_start, d.step, di));
            let word = s.strides.get(si as usize).copied().unwrap_or(0);
            let kind_b = s.kinds.get(si as usize).copied().unwrap_or(0);
            let addr = s.addrs.get(si as usize).copied().unwrap_or(0);
            let cb = if s.has_cb(si) { s.cbs.get(&si).copied() } else { None };
            let tex = if s.has_tex(si) { s.textures.get(&si).cloned() } else { None };
            let tlas = if !s.tlas_slots.is_empty() {
                s.tlas_slots.get(&si).map(|&va| (va, s.tlas_kept.get(&si).cloned()))
            } else {
                None
            };
            Some((d_shadow, s_shadow, d_vis, d.kind, word, kind_b, addr, cb, tex, tlas))
        }) else {
            return;
        };
        // SAFETY: live shadow/visible heap slots.
        unsafe {
            g.device.CopyDescriptorsSimple(1, d_shadow, s_shadow, kind);
            if let Some(vis_dst) = d_vis {
                g.device.CopyDescriptorsSimple(1, vis_dst, d_shadow, kind);
            }
        }
        if crate::placed::slot_traced(di) {
            crate::placed::trace_address(di, addr);
        }
        with(|all| {
            if let Some(dm) = all.get_mut(&(dh as usize)) {
                dm.set_stride(di, word);
                if let Some(e) = dm.kinds.get_mut(di as usize) {
                    *e = kind_b;
                }
                if let Some(e) = dm.addrs.get_mut(di as usize) {
                    *e = addr;
                }
                dm.set_cb(di, cb);
                dm.set_tex(di, tex);
                dm.set_tlas(di, tlas);
            }
        });
        return;
    }
    // Read handles and source metadata under `HEAPS.read()`, run D3D12 `CopyDescriptorsSimple` OUTSIDE the lock,
    // and only take `HEAPS.write()` briefly to update destination metadata!
    let Some((d_shadow, s_shadow, d_vis, kind, n, vis_n, words, kinds, addrs, cbs, texs, tlass)) = with_read(|all| {
        let (d, s) = (all.get(&(dh as usize))?, all.get(&(sh as usize))?);
        if d.kind != s.kind {
            return None;
        }
        let n = count.min(d.shadow_count.saturating_sub(di)).min(s.shadow_count.saturating_sub(si));
        if n < count {
            COUNTS[4].fetch_add(1, Relaxed);
        }
        if n == 0 {
            return None;
        }
        let d_shadow = handle(d.shadow_start, d.step, di);
        let s_shadow = handle(s.shadow_start, s.step, si);
        let (d_vis, vis_n) = if d.visible.is_some() && di < d.count {
            (Some(handle(d.visible_start, d.step, di)), n.min(d.count - di))
        } else {
            (None, 0)
        };
        let words: Vec<u32> = (0..n).map(|k| s.strides.get((si + k) as usize).copied().unwrap_or(0)).collect();
        let kinds: Vec<u8> = (0..n).map(|k| s.kinds.get((si + k) as usize).copied().unwrap_or(0)).collect();
        let addrs: Vec<u64> = (0..n).map(|k| s.addrs.get((si + k) as usize).copied().unwrap_or(0)).collect();
        let cbs: Vec<Option<RingRefresh>> = (0..n).map(|k| if s.has_cb(si + k) { s.cbs.get(&(si + k)).copied() } else { None }).collect();
        let texs: Vec<Option<(ID3D12Resource, bool)>> = (0..n).map(|k| if s.has_tex(si + k) { s.textures.get(&(si + k)).cloned() } else { None }).collect();
        let tlass: Vec<Option<(u64, Option<ID3D12Resource>)>> = if !s.tlas_slots.is_empty() {
            (0..n).map(|k| s.tlas_slots.get(&(si + k)).map(|&va| (va, s.tlas_kept.get(&(si + k)).cloned()))).collect()
        } else {
            Vec::new()
        };
        Some((d_shadow, s_shadow, d_vis, d.kind, n, vis_n, words, kinds, addrs, cbs, texs, tlass))
    }) else {
        return;
    };
    // SAFETY: ranges of our heaps' slots, shadows as sources (CPU-only heaps).
    unsafe {
        g.device.CopyDescriptorsSimple(n, d_shadow, s_shadow, kind);
        if let Some(vis_dst) = d_vis {
            g.device.CopyDescriptorsSimple(vis_n, vis_dst, d_shadow, kind);
        }
    }
    for (k, a) in addrs.iter().enumerate() {
        if crate::placed::slot_traced(di + k as u32) {
            crate::placed::trace_address(di + k as u32, *a);
        }
    }
    with(|all| {
        if let Some(dm) = all.get_mut(&(dh as usize)) {
            for (k, w) in words.into_iter().enumerate() {
                dm.set_stride(di + k as u32, w);
            }
            for (k, w) in kinds.into_iter().enumerate() {
                if let Some(e) = dm.kinds.get_mut((di + k as u32) as usize) {
                    *e = w;
                }
            }
            for (k, a) in addrs.into_iter().enumerate() {
                if let Some(e) = dm.addrs.get_mut((di + k as u32) as usize) {
                    *e = a;
                }
            }
            for (k, c) in cbs.into_iter().enumerate() {
                dm.set_cb(di + k as u32, c);
            }
            for (k, t) in texs.into_iter().enumerate() {
                dm.set_tex(di + k as u32, t);
            }
            if !tlass.is_empty() {
                for (k, t) in tlass.into_iter().enumerate() {
                    dm.set_tlas(di + k as u32, t);
                }
            } else if !dm.tlas_slots.is_empty() {
                for k in 0..n {
                    dm.set_tlas(di + k, None);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_component_mapping_preserves_valid_and_falls_back_on_invalid() {
        assert_eq!(
            sanitize_component_mapping(D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING),
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
        );
        // Custom RRR1 swizzle: (0, 0, 0, 5) | (1 << 12) = 0x1A00.
        let rrr1 = (5 << 9) | 0x1000;
        assert_eq!(sanitize_component_mapping(rrr1), rrr1);
        // Zero / missing always-set bit / invalid lane (6 or 7) / high bits -> default.
        assert_eq!(sanitize_component_mapping(0), D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
        assert_eq!(sanitize_component_mapping(0x0688), D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
        assert_eq!(sanitize_component_mapping(0x1006), D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
        assert_eq!(sanitize_component_mapping(0x3688), D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
    }

    #[test]
    fn decode_sampler_x_sanitizes_lods_aniso_and_comparison() {
        let mut raw = [0u8; 108];
        // Non-aniso point filter (mag=0, min=0, mip=2) with raw max_aniso=8 and non-comparison cmp=8 (ALWAYS).
        raw[12..16].copy_from_slice(&2u32.to_le_bytes());
        raw[36..40].copy_from_slice(&f32::NAN.to_le_bytes());
        raw[40..44].copy_from_slice(&f32::INFINITY.to_le_bytes());
        raw[44..48].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        raw[52..56].copy_from_slice(&8u32.to_le_bytes());
        raw[64..68].copy_from_slice(&8u32.to_le_bytes());
        let d = decode_sampler_x(&raw);
        assert_eq!(d.MinLOD, 0.0);
        assert_eq!(d.MaxLOD, f32::MAX);
        assert_eq!(d.MipLODBias, 0.0);
        assert_eq!(d.MaxAnisotropy, 1);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        // Comparison filter (cmp = 4 = LESS_EQUAL) with aniso (mag=2, max_aniso=4) and finite bias > 15.99.
        raw[4..8].copy_from_slice(&2u32.to_le_bytes());
        raw[36..40].copy_from_slice(&1.0f32.to_le_bytes());
        raw[40..44].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        raw[44..48].copy_from_slice(&20.0f32.to_le_bytes());
        raw[52..56].copy_from_slice(&4u32.to_le_bytes());
        raw[64..68].copy_from_slice(&4u32.to_le_bytes());
        let d2 = decode_sampler_x(&raw);
        assert_eq!(d2.MinLOD, 1.0);
        assert_eq!(d2.MaxLOD, 1.0);
        assert_eq!(d2.MipLODBias, 15.99);
        assert_eq!(d2.MaxAnisotropy, 4);
        assert_eq!(d2.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    }

    #[test]
    fn view_format_preserves_r9g9b9e5_and_r32_when_castable_32() {
        // R9G9B9E5_SHAREDEXP (67) on R32_TYPELESS (39) / R32_UINT (42) when castable_32 is true.
        assert_eq!(view_format(67, 39, true), DXGI_FORMAT(67));
        assert_eq!(view_format(67, 42, true), DXGI_FORMAT(67));
        // Without castable_32, R9G9B9E5 on R32_TYPELESS falls back to R32_FLOAT (41).
        assert_eq!(view_format(67, 39, false), DXGI_FORMAT(41));
        // R32_UINT (42) on R9G9B9E5_SHAREDEXP (67) when castable_32 is true.
        assert_eq!(view_format(42, 67, true), DXGI_FORMAT(42));
    }
}
