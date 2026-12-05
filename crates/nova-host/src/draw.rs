//! The title's draws and dispatches on the host list (NOVA_DRAW=1; off, the list records nothing but the clears).
//!
//! The list keeps the state as the title sets it (root tables, constants and views per root parameter, targets,
//! viewports...) and, at each draw or dispatch, sets on the host list what the translated shaders read (the binding
//! model of nvrt-shader emit/mod.rs, as Nova's nvrt-gpu draw.rs fills it):
//! - the user-data dwords as root constants: a table is the byte offset of its first descriptor in its heap (the
//!   console's units, 32 bytes a view, 16 a sampler); a constant is the value; host values (USER_*) computed;
//! - root CBV/SRV/UAV as root descriptors at the host address of the title's (ours: the table of strides, the
//!   directory of memory by address, the faults buffer: a zeroed buffer for now);
//! - the host heaps mirroring the title's (descriptor.rs), indexed directly.
//!
//! Texture states: states.rs (Nova's model): each list asks for the state it needs, a prelude at submission
//! brings the texture from where the last list left it; targets to RENDER_TARGET, depth to DEPTH_WRITE or, for a
//! read-only view, DEPTH_READ.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use nova_d3d12x::host::{Command, CopyLocation, IndexView, Rect, RootView, TargetRecord, VertexView, Viewport};
use nova_d3d12x::object::This;
use nvrt_shader::RootType;
use nvrt_shader::emit::{
    SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES, USER_DISPATCH_THREADS_X, USER_MEMORY_BASE,
    USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::present::{NovaList, gpu};

/// NOVA_DUMP (local diagnostic): what a pipeline's draws read (draw/dump.rs).
mod dump;
mod snap;
pub(crate) mod litwatch;

/// NOVA_SNAP (snap.rs): reports the mid-frame copies whose lists have run.
pub(crate) fn snap_flush() {
    snap::flush();
}

/// NOVA_SNAP (snap.rs): list `key` is being submitted.
pub(crate) fn snap_submitted(key: usize) {
    snap::submitted(key);
}

/// Draws run, draws left out (no host pipeline yet), dispatches run, dispatches left out, mesh dispatches run, draws
/// left out for missing state (viewport, a mesh pipeline drawn as vertices...), root views at no host address.
pub static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Sub-breakdown of `draw::command()` recording time (ns): [0] relocate_table, [1] prepare_table+states,
/// [2] ensure_bindless+indexed, [3] user_data+root_views, [4] clamp+indirect, [5] pso::get/set_common.
pub static REC_TIME: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `NOVA_PROFILE=1`: enable fine-grained per-command `Instant::now()` recording timers (~130k QPC calls/frame).
/// Off by default so CPU command recording runs without QPC overhead.
#[inline]
pub(crate) fn profiling() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NOVA_PROFILE").is_ok_and(|v| v == "1"))
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // On unless NOVA_DRAW=0.
        let on = !std::env::var("NOVA_DRAW").is_ok_and(|v| v == "0");
        tracing::warn!(target: "nova", on, "nova draws: NOVA_DRAW");
        on
    })
}

/// NOVA_DRAW_SKIP: letters of what not to set on the host list (to isolate a fault): t targets, v viewports and
/// scissors, i topology and index/vertex buffers, o blend factor, stencil reference and depth bounds, b barriers.
fn skips(c: char) -> bool {
    static S: OnceLock<String> = OnceLock::new();
    S.get_or_init(|| {
        let s = std::env::var("NOVA_DRAW_SKIP").unwrap_or_default();
        tracing::warn!(target: "nova", skip = %s, "nova draws: NOVA_DRAW_SKIP");
        s
    })
    .contains(c)
}

pub(crate) const SLOTS: usize = 64;

/// Flags for `Root::table_prepped` / `Root::recent_prepped`:
/// - `PREP_CHECKED_TEX`: the table was scanned with `want_textures == true`.
/// - `PREP_HAS_TEX`: at least one host-rendered texture was found in the table (only these entries
///   need invalidation in `clear_prepped()` across `Targets`/`Barrier`/`Copy`/`Clear` commands).
const PREP_CHECKED_TEX: u8 = 1;
const PREP_HAS_TEX: u8 = 2;

/// One root (graphics or compute) as the title set it, by root parameter.
pub struct Root {
    tables: [u64; SLOTS],
    /// Cached `(heap, index, kind, direct_cap)` resolved once when `Command::Table` sets `tables[s]`.
    table_loc: [Option<(This, u32, u32, u32)>; SLOTS],
    views: [u64; SLOTS],
    constants: Box<[[u32; 64]; SLOTS]>,
    /// Per-list cache of `(handle, max_span, relocated_slot)` so unchanged root tables skip `relocate_table`.
    table_reloc: [(u64, u32, Option<u32>); SLOTS],
    /// Per-list cache of `(handle, max_span, prep_flags)` so unchanged root tables skip `prepare_table`.
    table_prepped: [(u64, u32, u8); SLOTS],
    /// 256-entry 4-way set-associative per-list cache (64 sets, 1 cache line per set) of recently relocated
    /// `(handle, max_span, relocated_slot)` so alternating between material/light tables reuses the `dyn_ring` copy.
    recent_reloc: [(u64, u32, u32); 256],
    recent_next: usize,
    /// 256-entry 4-way set-associative per-list cache (64 sets, 1 cache line per set) of recently prepared
    /// `(handle, max_span, prep_flags)` so alternating between material/object tables skips redundant `prepare_table`.
    recent_prepped: [(u64, u32, u8); 256],
    recent_prepped_next: usize,
    /// True if any entry in `table_prepped` or `recent_prepped` has `PREP_HAS_TEX`, so `clear_prepped()` skips
    /// scanning when no host-rendered texture was cached since the last invalidation.
    has_prepped_tex: bool,
}

impl Default for Root {
    fn default() -> Self {
        Root {
            tables: [0; SLOTS],
            table_loc: [None; SLOTS],
            views: [0; SLOTS],
            constants: Box::new([[0; 64]; SLOTS]),
            table_reloc: [(0, 0, None); SLOTS],
            table_prepped: [(0, 0, 0); SLOTS],
            recent_reloc: [(0, 0, 0); 256],
            recent_next: 0,
            recent_prepped: [(0, 0, 0); 256],
            recent_prepped_next: 0,
            has_prepped_tex: false,
        }
    }
}

impl Root {
    #[inline]
    fn recent_set(handle: u64) -> usize {
        ((((handle >> 5).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) as usize) << 2
    }

    fn clear_table_cache(&mut self) {
        self.table_reloc = [(0, 0, None); SLOTS];
        self.table_prepped = [(0, 0, 0); SLOTS];
        self.recent_reloc = [(0, 0, 0); 256];
        self.recent_next = 0;
        self.recent_prepped = [(0, 0, 0); 256];
        self.recent_prepped_next = 0;
        self.has_prepped_tex = false;
    }

    fn clear_prepped(&mut self) {
        if !self.has_prepped_tex {
            return;
        }
        // Only invalidate entries that actually contained host-rendered textures (`PREP_HAS_TEX`); pure
        // CBV/buffer/placed-texture tables do not need re-transitioning across Targets/Barrier/Copy commands.
        for e in &mut self.table_prepped {
            if (e.2 & PREP_HAS_TEX) != 0 {
                *e = (0, 0, 0);
            }
        }
        for e in &mut self.recent_prepped {
            if (e.2 & PREP_HAS_TEX) != 0 {
                *e = (0, 0, 0);
            }
        }
        self.has_prepped_tex = false;
    }

    #[inline]
    fn set_table_prepped(&mut self, s: usize, handle: u64, span: u32, flags: u8) {
        self.table_prepped[s] = (handle, span, flags);
        if (flags & PREP_HAS_TEX) != 0 {
            self.has_prepped_tex = true;
        }
    }

    #[inline]
    fn find_recent_prepped(&self, handle: u64, span: u32, want_tex: bool) -> Option<(u32, u8)> {
        let base = Self::recent_set(handle);
        for way in 0..4 {
            let e = self.recent_prepped[base + way];
            if e.0 == handle && span <= e.1 && (!want_tex || (e.2 & PREP_CHECKED_TEX) != 0) {
                return Some((e.1, e.2));
            }
        }
        None
    }

    #[inline]
    fn push_recent_prepped(&mut self, handle: u64, span: u32, flags: u8) {
        if (flags & PREP_HAS_TEX) != 0 {
            self.has_prepped_tex = true;
        }
        let base = Self::recent_set(handle);
        let mut empty = None;
        for way in 0..4 {
            let e = &mut self.recent_prepped[base + way];
            if e.0 == handle {
                let merged_flags = if span > e.1 {
                    flags | (e.2 & PREP_HAS_TEX)
                } else if span < e.1 {
                    e.2 | (flags & PREP_HAS_TEX)
                } else {
                    e.2 | flags
                };
                *e = (handle, span.max(e.1), merged_flags);
                return;
            }
            if e.0 == 0 && empty.is_none() {
                empty = Some(way);
            }
        }
        if let Some(way) = empty {
            self.recent_prepped[base + way] = (handle, span, flags);
        } else {
            let way = self.recent_prepped_next & 3;
            self.recent_prepped[base + way] = (handle, span, flags);
            self.recent_prepped_next = self.recent_prepped_next.wrapping_add(1);
        }
    }

    #[inline]
    fn find_recent_reloc(&self, handle: u64, span: u32) -> Option<u32> {
        let base = Self::recent_set(handle);
        for way in 0..4 {
            let e = self.recent_reloc[base + way];
            if e.0 == handle && span <= e.1 {
                return Some(e.2);
            }
        }
        None
    }

    #[inline]
    fn push_recent_reloc(&mut self, handle: u64, span: u32, slot: u32) {
        let base = Self::recent_set(handle);
        let mut empty = None;
        for way in 0..4 {
            let e = &mut self.recent_reloc[base + way];
            if e.0 == handle {
                *e = (handle, span.max(e.1), slot);
                return;
            }
            if e.0 == 0 && empty.is_none() {
                empty = Some(way);
            }
        }
        if let Some(way) = empty {
            self.recent_reloc[base + way] = (handle, span, slot);
        } else {
            let way = self.recent_next & 3;
            self.recent_reloc[base + way] = (handle, span, slot);
            self.recent_next = self.recent_next.wrapping_add(1);
        }
    }
}

/// 128-entry 2-way set-associative per-list cache of `mem::gpu_address(a) -> Option<(u64, u64)>`.
/// Key `0` = empty; `va == u64::MAX` = `None` (CPU-only memory).
struct GpuVaCache {
    entries: [(u64, u64, u64); 128],
    next: usize,
}

impl Default for GpuVaCache {
    fn default() -> Self {
        Self { entries: [(0, 0, 0); 128], next: 0 }
    }
}

impl GpuVaCache {
    #[inline]
    fn set_of(addr: u64) -> usize {
        ((((addr >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) as usize) << 1
    }

    #[inline]
    fn clear(&mut self) {
        self.entries = [(0, 0, 0); 128];
        self.next = 0;
    }

    #[inline]
    fn get(&self, addr: u64) -> Option<Option<(u64, u64)>> {
        let base = Self::set_of(addr);
        let a = self.entries[base];
        if a.0 == addr {
            return Some((a.1 != u64::MAX).then_some((a.1, a.2)));
        }
        let b = self.entries[base + 1];
        if b.0 == addr {
            return Some((b.1 != u64::MAX).then_some((b.1, b.2)));
        }
        None
    }

    #[inline]
    fn insert(&mut self, addr: u64, res: Option<(u64, u64)>) {
        let (va, room) = res.unwrap_or((u64::MAX, 0));
        let base = Self::set_of(addr);
        if self.entries[base].0 == addr || self.entries[base].0 == 0 {
            self.entries[base] = (addr, va, room);
        } else if self.entries[base + 1].0 == addr || self.entries[base + 1].0 == 0 {
            self.entries[base + 1] = (addr, va, room);
        } else {
            let way = self.next & 1;
            self.entries[base + way] = (addr, va, room);
            self.next ^= 1;
        }
    }
}

/// 64-entry 2-way set-associative per-list cache of unaligned root CBV copies (`title_addr -> copied_gpu_va`).
/// All `root_constant_copy` copies execute once in the submission prelude, so reusing the same slice within a list
/// avoids redundant `MEM.read()` / `QUEUED.write()` / `CB_COPIES.lock()` contention and duplicate 16 KiB copies.
struct RootCbCache {
    entries: [(u64, u64); 64],
    next: usize,
}

impl Default for RootCbCache {
    fn default() -> Self {
        Self { entries: [(0, 0); 64], next: 0 }
    }
}

impl RootCbCache {
    #[inline]
    fn set_of(addr: u64) -> usize {
        ((((addr >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 59) as usize) << 1
    }

    #[inline]
    fn clear(&mut self) {
        self.entries = [(0, 0); 64];
        self.next = 0;
    }

    #[inline]
    fn get(&self, addr: u64) -> Option<u64> {
        let base = Self::set_of(addr);
        let a = self.entries[base];
        if a.0 == addr {
            return Some(a.1);
        }
        let b = self.entries[base + 1];
        if b.0 == addr {
            return Some(b.1);
        }
        None
    }

    #[inline]
    fn insert(&mut self, addr: u64, copied_va: u64) {
        let base = Self::set_of(addr);
        if self.entries[base].0 == addr || self.entries[base].0 == 0 {
            self.entries[base] = (addr, copied_va);
        } else if self.entries[base + 1].0 == addr || self.entries[base + 1].0 == 0 {
            self.entries[base + 1] = (addr, copied_va);
        } else {
            let way = self.next & 1;
            self.entries[base + way] = (addr, copied_va);
            self.next ^= 1;
        }
    }
}

/// 64-entry 2-way set-associative per-list cache of `USER_VIEW_ADDRESS` (`(src, write) -> title_gpu_addr`),
/// avoiding `HEAPS.read()` on repeated descriptor address lookups within the same command list.
struct ViewAddrCache {
    entries: [(u64, u32, u64); 64],
    next: usize,
}

impl Default for ViewAddrCache {
    fn default() -> Self {
        Self { entries: [(0, 0, 0); 64], next: 0 }
    }
}

impl ViewAddrCache {
    #[inline]
    fn set_of(src: u64) -> usize {
        ((((src >> 5).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 59) as usize) << 1
    }

    #[inline]
    fn clear(&mut self) {
        self.entries = [(0, 0, 0); 64];
        self.next = 0;
    }

    #[inline]
    fn get(&self, src: u64, write: u32) -> Option<u64> {
        let base = Self::set_of(src);
        let a = self.entries[base];
        if a.0 == src && a.1 == write {
            return Some(a.2);
        }
        let b = self.entries[base + 1];
        if b.0 == src && b.1 == write {
            return Some(b.2);
        }
        None
    }

    #[inline]
    fn insert(&mut self, src: u64, write: u32, addr: u64) {
        let base = Self::set_of(src);
        if self.entries[base].0 == src || self.entries[base].0 == 0 {
            self.entries[base] = (src, write, addr);
        } else if self.entries[base + 1].0 == src || self.entries[base + 1].0 == 0 {
            self.entries[base + 1] = (src, write, addr);
        } else {
            let way = self.next & 1;
            self.entries[base + way] = (src, write, addr);
            self.next ^= 1;
        }
    }
}

/// Exact per-root cache of the last `Set*Root32BitConstants` call for up to 4 stage user-data parameters (`n <= 32`).
struct RootConstCache {
    slots: [(u32, u32, [u32; 32]); 4],
    next: usize,
}

impl Default for RootConstCache {
    fn default() -> Self {
        Self { slots: [(0, 0, [0; 32]); 4], next: 0 }
    }
}

impl RootConstCache {
    #[inline]
    fn clear(&mut self) {
        for s in &mut self.slots {
            s.1 = 0;
        }
        self.next = 0;
    }

    #[inline]
    fn unchanged(&mut self, param: u32, words: &[u32]) -> bool {
        let n = words.len();
        if n == 0 || n > 32 {
            for s in &mut self.slots {
                if s.1 != 0 && s.0 == param {
                    s.1 = 0;
                }
            }
            return false;
        }
        let n32 = n as u32;
        for s in &mut self.slots {
            if s.1 != 0 && s.0 == param {
                if s.1 == n32 && &s.2[..n] == words {
                    return true;
                }
                s.1 = n32;
                s.2[..n].copy_from_slice(words);
                return false;
            }
        }
        let idx = self.next;
        self.next = (idx + 1) & 3;
        self.slots[idx].0 = param;
        self.slots[idx].1 = n32;
        self.slots[idx].2[..n].copy_from_slice(words);
        false
    }
}

/// Lock-free cache for `memdir::addresses()` (both GPU VAs are immutable once the directory is created).
#[inline]
fn memdir_addresses() -> Option<(u64, u64)> {
    static CACHED: OnceLock<(u64, u64)> = OnceLock::new();
    if let Some(&pair) = CACHED.get() {
        return Some(pair);
    }
    let pair = crate::memdir::addresses()?;
    let _ = CACHED.set(pair);
    Some(pair)
}

#[derive(Default)]
pub struct State {
    roots: [Root; 2],
    pipeline: usize,
    /// The title's view and sampler heaps (SetDescriptorHeaps).
    heaps: [usize; 2],
    /// Cached `(start, end, step, heap_ptr, direct_cap)` for `heaps[0..2]` so `Command::Table` resolves handles
    /// without taking global `HEAPS` or `descriptor::HEAPS` locks.
    heap_ranges: [(u64, u64, u64, usize, u32); 2],
    /// Cached GPU VA of `descriptor::strides_of(heaps[0])` (avoids `HEAPS.read()` on every draw/dispatch).
    strides_va: u64,
    /// Cached whether the currently bound graphics pipeline has a non-zero depth format.
    pipeline_has_depth: bool,
    /// Cached whether the currently bound compute pipeline is a dead RT pass skipped by `NOVA_RT_SKIP_DEAD`.
    pipeline_dead_rt: bool,
    /// Cached indirect-light / volumetric role of the currently bound compute pipeline (when RT is off).
    ambient_role: Option<crate::ambient::Role>,
    /// Reusable scratch buffer for textures collected during `relocate_table` / `prepare_table`.
    reloc_texs: Vec<(ID3D12Resource, bool)>,
    /// Per-list recording time accumulators (flushed once in `closing()` to avoid cross-core atomic false sharing).
    pub(crate) rec_total_ns: u64,
    rec_ns: [u64; 6],
    /// Per-list telemetry counters flushed once in `closing()`.
    mem_users: u64,
    view_addr_users: u64,
    indexed_views: u64,
    root_cb_copies: u64,
    /// Per-list caches for `rec_views_ms` / `rec_prep_ms` hot paths.
    gpu_va_cache: GpuVaCache,
    root_cb_cache: RootCbCache,
    view_addr_cache: ViewAddrCache,
    refreshed_cbs: crate::states::FastSet<(u64, u64)>,
    /// What was last set on the host list (to set it again only when it changed).
    set_pipeline: usize,
    set_root_sig: [usize; 2],
    set_root_views: [[u64; 32]; 2],
    set_root_consts: [RootConstCache; 2],
    set_heaps: [usize; 2],
    /// Raw COM pointer of the currently bound shader-visible CBV/SRV/UAV host heap (`0` = none/unknown).
    set_host_view_heap: usize,
    set_topology: u32,
    set_blend: Option<[u32; 4]>,
    set_stencil: Option<u32>,
    set_depth_bounds: Option<(u32, u32)>,
    set_viewports: Option<([[u32; 6]; 16], u8)>,
    set_scissors: Option<([[i32; 4]; 16], u8)>,
    set_index: Option<Option<(u64, u32, i32)>>,
    set_vertex: [Option<(u64, u32, u32)>; 32],
    /// Per-list 4-entry cache of `(kind, stride) -> &'static ID3D12CommandSignature` (avoids `MADE.read()` per indirect).
    sig_cache: [(u32, u32, Option<&'static ID3D12CommandSignature>); 4],
    sig_next: usize,
    topology: u32,
    index: Option<IndexView>,
    /// The bound depth texture (in DEPTH_WRITE until unbound) and colour targets (RENDER_TARGET until unbound).
    pub(crate) depth: Option<ID3D12Resource>,
    /// The state the bound depth texture is in for the draws (twin.rs puts it back there after a copy).
    pub(crate) depth_state: D3D12_RESOURCE_STATES,
    colour: Vec<ID3D12Resource>,
    viewports: bool,
    /// The last viewport and scissor set (for the log of the first draws, `told`).
    last_viewport: Option<Viewport>,
    last_scissor: Option<Rect>,
    /// Slot in clamp.rs's budget ring for this list (reset to None on list reset).
    budget_slot: Option<u32>,
    /// Whether a UAV barrier already ran since the start of this list / last compute dispatch.
    uav_clean: bool,
    /// The fixed-function state the title set, set again on the host list after a cut (`after_cut`).
    replay: Replay,
}

/// What a list cut (nova-d3d12x queue.rs: the title's waits for memory values) sets again on the new host list: the
/// state the title set before the wait holds after it.
#[derive(Default)]
struct Replay {
    viewports: Option<Vec<Viewport>>,
    scissors: Option<Vec<Rect>>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    bounds: Option<(f32, f32)>,
    index_set: bool,
    /// Per input slot, the vertex view the title set (None: set without a view).
    vertex: Vec<Option<Option<VertexView>>>,
    targets: Option<(Vec<Option<TargetRecord>>, Option<TargetRecord>)>,
}

/// The title's fixed-function state is noted always: a cut (queue waits) and a pass of ours in the title's list
/// (twin.rs `publish`) both set it again.
fn replay_on() -> bool {
    true
}

/// Notes the fixed-function state `c` sets (for `after_cut`).
fn note_replay(l: &mut NovaList, c: &Command<'_>) {
    let r = &mut l.draw.replay;
    match *c {
        Command::Viewports(v) => {
            let x = r.viewports.get_or_insert_with(Vec::new);
            x.clear();
            x.extend_from_slice(v);
        }
        Command::Scissors(v) => {
            let x = r.scissors.get_or_insert_with(Vec::new);
            x.clear();
            x.extend_from_slice(v);
        }
        Command::BlendFactor(f) => r.blend = Some(f),
        Command::StencilRef(v) => r.stencil = Some(v),
        Command::DepthBounds(a, b) => r.bounds = Some((a, b)),
        Command::IndexBuffer(_) => r.index_set = true,
        Command::VertexBuffers { start, count, views } => {
            let n = views.map_or(count as usize, |v| v.len());
            let end = (start as usize + n).min(32);
            if r.vertex.len() < end {
                r.vertex.resize(end, None);
            }
            for i in start as usize..end {
                r.vertex[i] = Some(views.and_then(|v| v.get(i - start as usize).copied()));
            }
        }
        Command::Targets { targets, depth } => {
            let (v, d) = r.targets.get_or_insert_with(|| (Vec::new(), None));
            v.clear();
            v.extend_from_slice(targets);
            *d = depth;
        }
        _ => {}
    }
}

/// After a cut (present.rs `NovaList::cut`): the new host list gets the title's state again. The pipeline, heaps and
/// root parameters are set again by the next draw's `set_common` (its caches say nothing was set on this list).
pub fn after_cut(l: &mut NovaList) {
    l.draw.set_pipeline = 0;
    l.draw.set_root_sig = [0, 0];
    l.draw.set_root_views = [[0; 32]; 2];
    l.draw.set_root_consts[0].clear();
    l.draw.set_root_consts[1].clear();
    l.draw.set_heaps = [0, 0];
    l.draw.set_host_view_heap = 0;
    l.draw.set_topology = 0;
    l.draw.set_blend = None;
    l.draw.set_stencil = None;
    l.draw.set_depth_bounds = None;
    l.draw.set_viewports = None;
    l.draw.set_scissors = None;
    l.draw.set_index = None;
    l.draw.set_vertex = [None; 32];
    l.draw.uav_clean = false;
    l.draw.roots[0].clear_table_cache();
    l.draw.roots[1].clear_table_cache();
    l.draw.gpu_va_cache.clear();
    l.draw.root_cb_cache.clear();
    l.draw.view_addr_cache.clear();
    l.draw.refreshed_cbs.clear();
    if !on() || !l.open {
        return;
    }
    let r = std::mem::take(&mut l.draw.replay);
    let ht = host_topology(l.draw.topology);
    l.draw.set_topology = ht;
    // SAFETY (all): an open list.
    unsafe { l.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(ht as i32)) };
    if let Some(v) = &r.viewports {
        viewports(l, v);
    }
    if let Some(v) = &r.scissors {
        scissors(l, v);
    }
    if let Some(f) = r.blend {
        l.draw.set_blend = Some(f.map(f32::to_bits));
        unsafe { l.list.OMSetBlendFactor(Some(&f)) };
    }
    if let Some(v) = r.stencil {
        l.draw.set_stencil = Some(v);
        unsafe { l.list.OMSetStencilRef(v) };
    }
    if let Some((a, b)) = r.bounds
        && let Some(l1) = &l.list1
    {
        l.draw.set_depth_bounds = Some((a.to_bits(), b.to_bits()));
        unsafe { l1.OMSetDepthBounds(a, b) };
    }
    if r.index_set {
        index_buffer(l, l.draw.index);
    }
    for (i, v) in r.vertex.iter().enumerate() {
        if let Some(v) = v {
            match v {
                Some(view) => vertex_buffers(l, i as u32, 1, Some(std::slice::from_ref(view))),
                None => vertex_buffers(l, i as u32, 1, None),
            }
        }
    }
    if let Some((targets, depth)) = &r.targets {
        set_targets(l, targets, *depth);
    }
    l.draw.replay = r;
}

/// After a pass of ours recorded in the title's list (twin.rs `publish`, Streamline DLSS, or DXR 1.1 HWRT):
/// invalidates cached root signature, PSO, heaps, root views, root constants, topology and targets, then restores
/// the title's topology, viewports, scissors and targets.
pub(crate) fn after_pass(l: &mut NovaList) {
    l.draw.set_pipeline = 0;
    l.draw.set_root_sig = [0, 0];
    l.draw.set_root_views = [[0; 32]; 2];
    l.draw.set_root_consts[0].clear();
    l.draw.set_root_consts[1].clear();
    l.draw.set_heaps = [0, 0];
    l.draw.set_host_view_heap = 0;
    l.draw.set_topology = 0;
    l.draw.set_blend = None;
    l.draw.set_stencil = None;
    l.draw.set_depth_bounds = None;
    l.draw.set_viewports = None;
    l.draw.set_scissors = None;
    l.draw.set_index = None;
    l.draw.set_vertex = [None; 32];
    l.draw.uav_clean = false;
    l.draw.roots[0].clear_table_cache();
    l.draw.roots[1].clear_table_cache();
    if !l.open {
        return;
    }
    let r = std::mem::take(&mut l.draw.replay);
    let ht = host_topology(l.draw.topology);
    l.draw.set_topology = ht;
    // SAFETY (all): an open list.
    unsafe { l.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(ht as i32)) };
    if let Some(v) = &r.viewports {
        viewports(l, v);
    }
    if let Some(v) = &r.scissors {
        scissors(l, v);
    }
    if let Some((targets, depth)) = &r.targets {
        set_targets(l, targets, *depth);
    } else {
        // SAFETY: an open list; no targets, as the title had set none.
        unsafe { l.list.OMSetRenderTargets(0, None, false, None) };
        l.draw.colour.clear();
        l.draw.depth = None;
    }
    l.draw.replay = r;
}

fn direct_mesh_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Default OFF: console indirect DispatchMesh args often carry y=0, z=0, which PC D3D12
    // drops as 0 thread groups (missing terrain / black sand / missing world meshes). Routing
    // through `clamp.rs` normalizes `(x, 0, 0)` to `(x, 1, 1)`. Opt in with `NOVA_DIRECT_MESH=1`.
    *ON.get_or_init(|| std::env::var("NOVA_DIRECT_MESH").is_ok_and(|v| v == "1"))
}

fn root_of(c: bool) -> usize {
    usize::from(c)
}

/// A zeroed buffer of ours for root views the title did not set and the tables of ours (16 MB: the directory of
/// memory by address has 2^21 entries of 8 bytes).
fn zeros() -> Option<(&'static ID3D12Resource, u64)> {
    static Z: OnceLock<Option<(ID3D12Resource, u64)>> = OnceLock::new();
    buffer_of_ours(&Z)
}

/// A buffer of ours that takes stores nobody reads: the faults the translated shaders note (SLOT_FAULTS) and root
/// UAVs the title did not set. Before, those went to the zeroed buffer, which is also every null view's and the
/// directory of memory by address: shaders stored page numbers over its first 16 KiB, so null constant buffers read
/// garbage and directory entries named copies that do not exist.
fn sink() -> Option<(&'static ID3D12Resource, u64)> {
    static S: OnceLock<Option<(ID3D12Resource, u64)>> = OnceLock::new();
    buffer_of_ours(&S)
}

fn buffer_of_ours(cell: &'static OnceLock<Option<(ID3D12Resource, u64)>>) -> Option<(&'static ID3D12Resource, u64)> {
    cell.get_or_init(|| {
        let g = gpu()?;
        let mut r: Option<ID3D12Resource> = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16 << 20,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        // SAFETY: plain creation (a committed buffer is zeroed).
        unsafe {
            g.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .ok()?;
        }
        let r = r?;
        // SAFETY: a live buffer.
        let va = unsafe { r.GetGPUVirtualAddress() };
        Some((r, va))
    })
    .as_ref()
    .map(|(r, va)| (r, *va))
}

/// The GPU address of our zeroed buffer (null views that need a real one).
pub fn zeros_va() -> Option<u64> {
    zeros().map(|z| z.1)
}

/// A depth view ring of ours.
pub(crate) fn dsv_slot() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static RING: OnceLock<Option<(ID3D12DescriptorHeap, usize, u32)>> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    const N: u32 = 4096;
    let (_, start, step) = RING
        .get_or_init(|| {
            let g = gpu()?;
            // SAFETY: plain creation.
            unsafe {
                let h: ID3D12DescriptorHeap = g
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                        NumDescriptors: N,
                        ..Default::default()
                    })
                    .ok()?;
                let start = h.GetCPUDescriptorHandleForHeapStart().ptr;
                let step = g.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
                Some((h, start, step))
            }
        })
        .as_ref()?;
    let i = (NEXT.fetch_add(1, Relaxed) % u64::from(N)) as usize;
    Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * *step as usize })
}

/// A depth view of ours for the title's record, its texture, and the state the view needs the texture in.
///
/// The view always names a depth format: a texture in a depth format's typeless family (the title's 1x1 depth
/// target is R32G8X24 typeless, format 19, run step7) takes no view without one, and a view
/// D3D12 refuses is not refused without the debug layer: the slot is left with junk and the GPU hangs when it is
/// bound or cleared (the hang of every run with draws or depth clears on). The read-only flags ask for DEPTH_READ
/// (Nova's nvrt-gpu draw.rs `depth_state`).
fn dsv_of(view: &TargetRecord) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource, D3D12_RESOURCE_STATES)> {
    use nova_d3d12x::format::{depth_of, pc_format};
    let g = gpu()?;
    let t = crate::present::texture_of(view.resource())?;
    if !crate::present::has_flag(&t, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
        crate::present::REFUSED_VIEWS.fetch_add(1, Relaxed);
        return None;
    }
    // SAFETY: a live texture.
    let td = unsafe { t.GetDesc() };
    let own = depth_of(td.Format.0 as u32);
    let mut desc = D3D12_DEPTH_STENCIL_VIEW_DESC::default();
    if view.described != 0 {
        // SAFETY: both 24 bytes, the same layout (GDKX d3d12_xs.h: format, dimension, flags, the dimension's).
        unsafe { std::ptr::copy_nonoverlapping(view.desc.as_ptr().cast::<u8>(), (&raw mut desc).cast::<u8>(), 24) };
        let named = desc.Format.0 as u32;
        desc.Format = DXGI_FORMAT(if named == 0 { own } else { depth_of(pc_format(named)) } as i32);
    } else {
        // The whole texture, mip 0, as D3D12 would take it with no desc (which a typeless texture cannot have).
        desc.Format = DXGI_FORMAT(own as i32);
        let layers = u32::from(td.DepthOrArraySize.max(1));
        let samples = td.SampleDesc.Count > 1;
        if td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1D;
        } else if samples && layers > 1 {
            desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
            desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV { FirstArraySlice: 0, ArraySize: layers };
        } else if samples {
            desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS;
        } else if layers > 1 {
            desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
        } else {
            desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        }
    }
    // D16_UNORM and D32_FLOAT have no stencil plane: their read-only view needs only the depth flag.
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !matches!(desc.Format.0, 40 | 55) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    let state = if desc.Flags.0 & needed == needed { D3D12_RESOURCE_STATE_DEPTH_READ } else { D3D12_RESOURCE_STATE_DEPTH_WRITE };
    // NOVA_DEPTH_VIEWS=1 (local diagnostic): each distinct depth view the title binds, once: its record and the view made.
    static VIEWS_ON: OnceLock<bool> = OnceLock::new();
    if *VIEWS_ON.get_or_init(|| std::env::var("NOVA_DEPTH_VIEWS").is_ok_and(|v| v == "1")) {
        static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(usize, u32, [u32; 6])>>> = std::sync::Mutex::new(None);
        let key = (view.resource as usize, view.described, view.desc);
        let new = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(key);
        if new {
            tracing::warn!(
                target: "nova",
                resource = format_args!("{:#x}", view.resource),
                size = format_args!("{}x{} f{}", td.Width, td.Height, td.Format.0),
                described = view.described,
                record = ?view.desc,
                format = desc.Format.0,
                dimension = desc.ViewDimension.0,
                flags = desc.Flags.0,
                state = state.0,
                "nova depth view"
            );
        }
    }
    let slot = dsv_slot()?;
    // SAFETY: a live texture, a slot of ours, a desc naming a depth format.
    unsafe { g.device.CreateDepthStencilView(&t, Some(&raw const desc), slot) };
    crate::present::gone_after("depth view", &t, || format!("format={} dimension={} flags={} described={} texture_format={} record={:?}", desc.Format.0, desc.ViewDimension.0, desc.Flags.0, view.described, td.Format.0, view.desc));
    Some((slot, t, state))
}

/// The list closes: nothing to put back (states.rs: the next list's prelude starts from where this one leaves
/// its textures).
pub fn closing(l: &mut NovaList) {
    if l.draw.rec_total_ns != 0 {
        crate::present::TIMING[3].fetch_add(std::mem::take(&mut l.draw.rec_total_ns), Relaxed);
    }
    for (i, ns) in l.draw.rec_ns.iter_mut().enumerate() {
        if *ns != 0 {
            REC_TIME[i].fetch_add(std::mem::take(ns), Relaxed);
        }
    }
    if l.draw.mem_users != 0 {
        MEMORY_USERS.fetch_add(std::mem::take(&mut l.draw.mem_users), Relaxed);
    }
    if l.draw.view_addr_users != 0 {
        VIEW_ADDRESS_USERS.fetch_add(std::mem::take(&mut l.draw.view_addr_users), Relaxed);
    }
    if l.draw.indexed_views != 0 {
        INDEXED_VIEWS.fetch_add(std::mem::take(&mut l.draw.indexed_views), Relaxed);
    }
    if l.draw.root_cb_copies != 0 {
        ROOT_CB_COPIES.fetch_add(std::mem::take(&mut l.draw.root_cb_copies), Relaxed);
    }
}

/// Invalidate both roots' prepped tables (draw.rs:135-148), for callers outside draw.rs:
/// `State.roots` is private to this module, so present.rs cannot call `Root::clear_prepped`
/// itself. Same two lines `command_inner` runs for Targets/Copy/ClearUav/Barrier.
pub(crate) fn clear_prepped(l: &mut NovaList) {
    l.draw.roots[0].clear_prepped();
    l.draw.roots[1].clear_prepped();
}

pub fn clear_depth(l: &mut NovaList, view: &TargetRecord, flags: u32, depth: f32, stencil: u8) {
    // On unless NOVA_DEPTH_CLEAR=0 (once it removed the device; since 878abcb it runs, and without it depth is never
    // cleared).
    static CLEAR_OFF: OnceLock<bool> = OnceLock::new();
    if !l.open || !on() || *CLEAR_OFF.get_or_init(|| std::env::var("NOVA_DEPTH_CLEAR").is_ok_and(|v| v == "0")) {
        return;
    }
    // (A clear writes: DEPTH_WRITE whatever the view's flags.)
    let Some((slot, t, _)) = dsv_of(view) else {
        return;
    };
    crate::twin::use_depth(l, &t, if flags & 1 != 0 { crate::twin::DepthUse::Overwrite } else { crate::twin::DepthUse::Write });
    l.states.want(&l.list, &t, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    // A clear rewrites the texture: root tables prepped against its old contents are stale from
    // here on (same invalidation Targets/Copy/ClearUav/Barrier do in command_inner).
    l.draw.roots[0].clear_prepped();
    l.draw.roots[1].clear_prepped();
    // SAFETY: an open list, the texture in DEPTH_WRITE from here on (states.rs), our slot.
    unsafe { l.list.ClearDepthStencilView(slot, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, None) };
    l.held.push(t);
    l.work = true;
}

pub fn command(l: &mut NovaList, c: &Command<'_>) {
    if replay_on() {
        note_replay(l, c);
    }
    command_inner(l, c);
    // NOVA_SNAP (snap.rs): a copy of the lit target right after a named pass's draw or dispatch.
    if matches!(
        c,
        Command::Draw { .. } | Command::DrawIndexed { .. } | Command::Dispatch { .. } | Command::DispatchMesh { .. } | Command::Indirect { .. }
    ) {
        litwatch::after_draw(l, c);
        snap::after(l);
        // Depth-stencil twins this command wrote (twin.rs): into their textures now, then the title's state again.
        if !l.written_twins.is_empty() && crate::twin::publish(l) {
            after_pass(l);
        }
    } else if matches!(c, Command::ClearUavUint { .. } | Command::ClearUavFloat { .. })
        && !l.written_twins.is_empty()
        && crate::twin::publish(l)
    {
        after_pass(l);
    }
}

fn command_inner(l: &mut NovaList, c: &Command<'_>) {
    if let Command::Pipeline(p) = c
        && l.draw.pipeline != *p as usize
    {
        crate::pso::wanted(*p);
    }
    if !on() || !l.open {
        return;
    }
    match *c {
        Command::Pipeline(p) => {
            if l.draw.pipeline != p as usize {
                l.draw.pipeline = p as usize;
                let pp = nova_d3d12x::pipeline::pipeline(p);
                let has_depth = pp.is_some_and(|pp| pp.graphics.as_ref().is_some_and(|g| g.depth_format != 0));
                let dead_rt = crate::pso::is_dead_rt_skipped(p);
                let role = if !dead_rt && pp.is_some_and(|pp| pp.graphics.is_none()) && crate::ambient::level() > 0.0 {
                    static AMBIENT_ROLE: std::sync::RwLock<Option<crate::states::FastMap<usize, Option<crate::ambient::Role>>>> =
                        std::sync::RwLock::new(None);
                    let cached = AMBIENT_ROLE
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .and_then(|m| m.get(&(p as usize)).copied());
                    match cached {
                        Some(r) => r,
                        None => {
                            let r = pp.and_then(|pp| {
                                pp.shaders
                                    .iter()
                                    .filter(|s| s.stage == "compute")
                                    .find_map(|s| crate::ambient::role_of(&s.bytes))
                            });
                            AMBIENT_ROLE
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .get_or_insert_with(Default::default)
                                .insert(p as usize, r);
                            r
                        }
                    }
                } else {
                    None
                };
                l.draw.pipeline_has_depth = has_depth;
                l.draw.pipeline_dead_rt = dead_rt;
                l.draw.ambient_role = role;
            }
        }
        Command::Heaps(h) => {
            let mut changed = false;
            for &heap in h {
                // SAFETY: one of our heaps.
                let dh = unsafe { &*heap.cast::<nova_d3d12x::heap::DescriptorHeap>() };
                let kind = dh.desc.kind;
                if kind < 2 && l.draw.heaps[kind as usize] != heap as usize {
                    l.draw.heaps[kind as usize] = heap as usize;
                    let step = if kind == 1 { 16u64 } else { 32u64 };
                    let end = dh.start.saturating_add(u64::from(dh.desc.count.max(1)).saturating_mul(step));
                    let cap = crate::descriptor::direct_cap_of(heap);
                    l.draw.heap_ranges[kind as usize] = (dh.start, end, step, heap as usize, cap);
                    changed = true;
                }
            }
            if changed {
                l.draw.strides_va = crate::descriptor::strides_of(l.draw.heaps[0] as This).unwrap_or(0);
                l.draw.roots[0].clear_table_cache();
                l.draw.roots[1].clear_table_cache();
            }
        }
        Command::Table { compute, slot, handle } => {
            let r = &mut l.draw.roots[root_of(compute)];
            let s = slot as usize;
            if let Some(t) = r.tables.get_mut(s) {
                if *t != handle {
                    *t = handle;
                    r.table_loc[s] = if handle != 0 {
                        let mut found = None;
                        for (kind, &(start, end, _step, heap_u, cap)) in l.draw.heap_ranges.iter().enumerate() {
                            if heap_u != 0 && handle >= start && handle < end {
                                let shift = if kind == 1 { 4 } else { 5 };
                                found = Some((heap_u as This, ((handle - start) >> shift) as u32, kind as u32, cap));
                                break;
                            }
                        }
                        found.or_else(|| {
                            nova_d3d12x::heap::locate(handle).map(|(heap, index)| {
                                // SAFETY: one of our heaps.
                                let kind = unsafe { (*heap.cast::<nova_d3d12x::heap::DescriptorHeap>()).desc.kind };
                                let cap = crate::descriptor::direct_cap_of(heap);
                                (heap, index, kind, cap)
                            })
                        })
                    } else {
                        None
                    };
                    r.table_reloc[s] = (0, 0, None);
                    r.table_prepped[s] = (0, 0, 0);
                }
            }
        }
        Command::Constants { compute, slot, offset, values } => {
            if let Some(c) = l.draw.roots[root_of(compute)].constants.get_mut(slot as usize) {
                let start = offset as usize;
                if start < c.len() {
                    let n = values.len().min(c.len() - start);
                    c[start..start + n].copy_from_slice(&values[..n]);
                }
            }
        }
        Command::View { compute, slot, address, .. } => {
            if let Some(v) = l.draw.roots[root_of(compute)].views.get_mut(slot as usize) {
                *v = address;
            }
        }
        Command::Topology(_) | Command::IndexBuffer(_) | Command::VertexBuffers { .. } if skips('i') => {}
        Command::Viewports(_) | Command::Scissors(_) if skips('v') => {
            l.draw.viewports = true;
        }
        Command::BlendFactor(_) | Command::StencilRef(_) | Command::DepthBounds(..) if skips('o') => {}
        Command::Targets { .. } if skips('t') => {}
        Command::Barrier if skips('b') => {}
        Command::Topology(t) => {
            l.draw.topology = t;
            let ht = host_topology(t);
            if l.draw.set_topology != ht || ht == 0 {
                l.draw.set_topology = ht;
                // SAFETY: an open list; a topology the PC has.
                unsafe { l.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(ht as i32)) };
            }
        }
        Command::Viewports(v) => {
            l.draw.last_viewport = v.first().copied();
            viewports(l, v)
        }
        Command::Scissors(r) => {
            l.draw.last_scissor = r.first().copied();
            scissors(l, r)
        }
        Command::BlendFactor(f) => {
            let bits = f.map(f32::to_bits);
            if l.draw.set_blend != Some(bits) {
                l.draw.set_blend = Some(bits);
                // SAFETY: an open list.
                unsafe { l.list.OMSetBlendFactor(Some(&f)) };
            }
        }
        Command::StencilRef(r) => {
            if l.draw.set_stencil != Some(r) {
                l.draw.set_stencil = Some(r);
                // SAFETY: an open list.
                unsafe { l.list.OMSetStencilRef(r) };
            }
        }
        Command::DepthBounds(min, max) => {
            let bits = (min.to_bits(), max.to_bits());
            if l.draw.set_depth_bounds != Some(bits)
                && let Some(l1) = &l.list1
            {
                l.draw.set_depth_bounds = Some(bits);
                // SAFETY: an open list.
                unsafe { l1.OMSetDepthBounds(min, max) };
            }
        }
        Command::IndexBuffer(v) => {
            l.draw.index = v;
            index_buffer(l, v);
        }
        Command::VertexBuffers { start, count, views } => vertex_buffers(l, start, count, views),
        Command::Targets { targets, depth } => {
            l.draw.roots[0].clear_prepped();
            l.draw.roots[1].clear_prepped();
            set_targets(l, targets, depth);
        }
        Command::Draw { vertices, instances, first, first_instance } => {
            if crate::streamline::hudless_wanted()
                && l.draw.depth.is_none()
                && l.draw.colour.len() == 1
                && vertices == 3
                && instances == 1
                && crate::pso::ready(l.draw.pipeline as This).is_some_and(|hp| hp.interface_composite)
            {
                let target = l.draw.colour[0].clone();
                let _ = crate::streamline::hudless_capture(l, &target);
            }
            if bind(l, false) {
                // SAFETY: an open list with its state set.
                mark(l);
                unsafe { l.list.DrawInstanced(vertices, instances.max(1), first, first_instance) };
                COUNTS[0].fetch_add(1, Relaxed);
                told(l, vertices, instances);
                for t in &l.draw.colour {
                    crate::present::drawn_into(t);
                }
                l.work = true;
            }
        }
        Command::DrawIndexed { indices, instances, first, base, first_instance } => {
            if crate::streamline::hudless_wanted()
                && l.draw.depth.is_none()
                && l.draw.colour.len() == 1
                && indices == 3
                && instances == 1
                && crate::pso::ready(l.draw.pipeline as This).is_some_and(|hp| hp.interface_composite)
            {
                let target = l.draw.colour[0].clone();
                let _ = crate::streamline::hudless_capture(l, &target);
            }
            if bind(l, false) {
                // SAFETY: as above.
                mark(l);
                unsafe { l.list.DrawIndexedInstanced(indices, instances.max(1), first, base, first_instance) };
                COUNTS[0].fetch_add(1, Relaxed);
                told(l, indices, instances);
                for t in &l.draw.colour {
                    crate::present::drawn_into(t);
                }
                l.work = true;
            }
        }
        Command::Dispatch { x, y, z } => {
            if dead_rt_off(l) || skipped(l) || builder_off(l) {
                COUNTS[3].fetch_add(1, Relaxed);
            } else if bind(l, true) {
                // SAFETY: as above.
                mark(l);
                unsafe { l.list.Dispatch(x, y, z) };
                if let Some(rq) = crate::pso::ready(l.draw.pipeline as This)
                    .and_then(|hp| hp.ray_queries.as_ref())
                    .filter(|rq| rq.found() > 0)
                {
                    crate::hwrt::note_dispatch(rq);
                }
                l.draw.uav_clean = false;
                if let Some(role) = l.draw.ambient_role {
                    maybe_run_ambient(l, role);
                }
                COUNTS[2].fetch_add(1, Relaxed);
                l.work = true;
            } else {
                COUNTS[3].fetch_add(1, Relaxed);
            }
        }
        Command::DispatchMesh { x } => {
            if bind_mesh(l) && l.list6.is_some() {
                mark(l);
                if let Some(l6) = &l.list6 {
                    // SAFETY: as above; the console numbers mesh groups in x only.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                }
                COUNTS[4].fetch_add(1, Relaxed);
                for t in &l.draw.colour {
                    crate::present::drawn_into(t);
                }
                l.work = true;
            }
        }
        Command::Indirect { kind, stride, max, arguments, count } => {
            // The records copied and clamped first (clamp.rs: garbage ones reset the display driver), with a pass of
            // ours: then the title's pipeline and root arguments are bound again.
            let mode = indirect_mode();
            let wanted = l.draw.pipeline != 0
                && (kind != 2 || (!dead_rt_off(l) && !skipped(l) && !builder_off(l)))
                && mode != "none"
                && !(mode == "nodispatch" && kind == 2);
            // Optional bypass for DispatchMesh (kind == 10): default OFF so `clamp.rs` normalizes `(x, 0, 0)`
            // to `(x, 1, 1)`. Opt in with `NOVA_DIRECT_MESH=1`.
            if wanted && kind == 10 && mode != "empty" && direct_mesh_on() {
                let ready = bind_mesh(l);
                let qslot = if ready { mesh_stats_begin(l) } else { None };
                if ready && indirect_raw(l, kind, stride, max, arguments, count) {
                    if let Some(slot) = qslot {
                        mesh_stats_end(l, slot);
                    }
                    INDIRECT[0].fetch_add(1, Relaxed);
                    for t in &l.draw.colour {
                        crate::present::drawn_into(t);
                    }
                    l.work = true;
                } else {
                    if let Some(slot) = qslot {
                        mesh_stats_end(l, slot);
                    }
                    INDIRECT[1].fetch_add(1, Relaxed);
                }
                return;
            }
            // NOVA_INDIRECT=empty: dispatches run through the whole indirect path with no groups (clamp kind 3).
            let t_ind = profiling().then(std::time::Instant::now);
            let clamp_kind = if mode == "empty" && kind == 2 { 3 } else { kind };
            let clamped = if wanted {
                crate::clamp::clamp(&l.list, &mut l.states, &mut l.draw.budget_slot, clamp_kind, stride, max, arguments, count)
            } else {
                None
            };
            if let Some(t) = t_ind {
                l.draw.rec_ns[4] += t.elapsed().as_nanos() as u64;
            }
            if clamped.is_some() {
                // `clamp::clamp` only binds a compute root signature/params (`[1]`) and `SetPipelineState`;
                // in D3D12, graphics (`[0]`) root state is completely independent and stays valid.
                l.draw.set_pipeline = 0;
                l.draw.set_root_sig[1] = 0;
                l.draw.set_root_views[1] = [0; 32];
                l.draw.set_root_consts[1].clear();
            }
            let ready = clamped.is_some()
                && match kind {
                    2 => bind(l, true),
                    10 => bind_mesh(l),
                    _ => bind(l, false),
                };
            let qslot = if ready && kind == 10 { mesh_stats_begin(l) } else { None };
            if ready && let Some(c) = &clamped && indirect(l, kind, stride, c) {
                if kind == 2 {
                    if let Some(rq) = crate::pso::ready(l.draw.pipeline as This)
                        .and_then(|hp| hp.ray_queries.as_ref())
                        .filter(|rq| rq.found() > 0)
                    {
                        crate::hwrt::note_dispatch(rq);
                    }
                    l.draw.uav_clean = false;
                    if let Some(role) = l.draw.ambient_role {
                        maybe_run_ambient(l, role);
                    }
                }
                if let Some(slot) = qslot {
                    mesh_stats_end(l, slot);
                }
                INDIRECT[0].fetch_add(1, Relaxed);
                if kind != 2 {
                    for t in &l.draw.colour {
                        crate::present::drawn_into(t);
                    }
                }
                l.work = true;
            } else {
                if let Some(slot) = qslot {
                    mesh_stats_end(l, slot);
                }
                INDIRECT[1].fetch_add(1, Relaxed);
            }
        }
        Command::Copy { dst, src, len } => copy(l, dst, src, len),
        Command::CopyTexture { dst, x, y, z, src, src_box } => {
            l.draw.roots[0].clear_prepped();
            l.draw.roots[1].clear_prepped();
            copy_texture(l, dst, x, y, z, src, src_box);
        }
        Command::CopyResourceTex { dst, src } => {
            l.draw.roots[0].clear_prepped();
            l.draw.roots[1].clear_prepped();
            copy_resource_tex(l, dst, src);
        }
        Command::ClearUavUint { gpu_handle, cpu_handle, resource, values, rects } => {
            l.draw.roots[0].clear_prepped();
            l.draw.roots[1].clear_prepped();
            clear_uav(l, gpu_handle, cpu_handle, resource, ClearVal::Uint(values), rects);
        }
        Command::ClearUavFloat { gpu_handle, cpu_handle, resource, values, rects } => {
            l.draw.roots[0].clear_prepped();
            l.draw.roots[1].clear_prepped();
            clear_uav(l, gpu_handle, cpu_handle, resource, ClearVal::Float(values), rects);
        }
        Command::Barrier => {
            l.draw.roots[0].clear_prepped();
            l.draw.roots[1].clear_prepped();
            let b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()) },
                ..Default::default()
            };
            // SAFETY: an open list; a barrier on every unordered access.
            unsafe { l.list.ResourceBarrier(&[b]) };
        }
        Command::RootSignature { .. } => {}
    }
}

enum ClearVal {
    Uint([u32; 4]),
    Float([f32; 4]),
}

/// UAV clears executed and dropped (null/non-UAV slot or missing host resource).
pub static UAV_CLEARS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn clear_uav(l: &mut NovaList, gpu_handle: u64, cpu_handle: u64, resource: This, val: ClearVal, rects: &[Rect]) {
    if resource.is_null() {
        UAV_CLEARS[1].fetch_add(1, Relaxed);
        return;
    }
    let Some((vis_heap, host_gpu, host_cpu)) = crate::descriptor::uav_clear_handles(gpu_handle, cpu_handle) else {
        UAV_CLEARS[1].fetch_add(1, Relaxed);
        return;
    };
    // SAFETY: one of our resource objects.
    let r = unsafe { &*resource.cast::<nova_d3d12x::resource::Resource>() };
    let is_buffer = r.desc.dimension == 1;
    let res = if is_buffer {
        let Some((buf, _, _)) = crate::mem::buffer_at(r.address()) else {
            UAV_CLEARS[1].fetch_add(1, Relaxed);
            return;
        };
        buf
    } else {
        let Some(tex) = crate::present::texture_of(resource) else {
            UAV_CLEARS[1].fetch_add(1, Relaxed);
            return;
        };
        let tex = if crate::present::has_flag(&tex, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
            tex
        } else if let Some(t) = crate::twin::twin_of(&tex) {
            t
        } else {
            UAV_CLEARS[1].fetch_add(1, Relaxed);
            return;
        };
        crate::twin::use_colour(l, &tex);
        litwatch::touch(&l.list, &tex, || format!("unordered access clear to {}", match &val { ClearVal::Uint(v) => format!("{v:?}"), ClearVal::Float(v) => format!("{v:?}") }));
        l.states.want(&l.list, &tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        tex
    };
    let d3d_rects: Vec<windows::Win32::Foundation::RECT> = if rects.is_empty() {
        Vec::new()
    } else {
        rects
            .iter()
            .map(|rc| windows::Win32::Foundation::RECT { left: rc.left, top: rc.top, right: rc.right, bottom: rc.bottom })
            .collect()
    };
    let vis_raw = vis_heap.as_raw() as usize;
    // SAFETY: an open list; live visible heap, matching GPU/CPU UAV descriptors, and host resource in UAV state.
    unsafe {
        if l.draw.set_host_view_heap != vis_raw {
            l.list.SetDescriptorHeaps(&[Some(vis_heap)]);
            l.draw.set_heaps = [0, 0];
            l.draw.set_host_view_heap = vis_raw;
        }
        match val {
            ClearVal::Uint(v) => l.list.ClearUnorderedAccessViewUint(host_gpu, host_cpu, &res, &v, &d3d_rects),
            // Structured buffers are created as RAW (R32_TYPELESS) on the host; D3D12 only allows ClearUAVUint on RAW,
            // which writes the exact same IEEE-754 float bit pattern.
            ClearVal::Float(v) if is_buffer => {
                let bits = v.map(f32::to_bits);
                l.list.ClearUnorderedAccessViewUint(host_gpu, host_cpu, &res, &bits, &d3d_rects);
            }
            ClearVal::Float(v) => l.list.ClearUnorderedAccessViewFloat(host_gpu, host_cpu, &res, &v, &d3d_rects),
        }
        let b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()) },
            ..Default::default()
        };
        l.list.ResourceBarrier(&[b]);
    }
    l.held.push(res);
    l.draw.uav_clean = true;
    l.work = true;
    let n = UAV_CLEARS[0].fetch_add(1, Relaxed) + 1;
    if n <= 4 || n == 100 || n == 1000 {
        tracing::warn!(target: "nova", n, is_buffer, dim = r.desc.dimension, fmt = r.desc.format, "nova draws: ClearUnorderedAccessView");
    }
}

/// Hardware `PIPELINE_STATISTICS` query sampling up to 16 indirect mesh draws targeting the 1280x720 G-Buffer,
/// so we see CInvocations / CPrimitives / PSInvocations directly from the GPU.
struct MeshQuery {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    map: *const u64,
}
// SAFETY: D3D12 objects are free-threaded; `map` points to a persistently mapped readback buffer.
unsafe impl Send for MeshQuery {}
unsafe impl Sync for MeshQuery {}

const MESH_QUERY_SLOTS: u32 = 16;
const MESH_QUERY_STRIDE: u64 = 128;
static MESH_QUERY_SEEN: AtomicU64 = AtomicU64::new(0);
static MESH_QUERY_USED: AtomicU64 = AtomicU64::new(0);

fn mesh_query() -> Option<&'static MeshQuery> {
    static Q: OnceLock<Option<MeshQuery>> = OnceLock::new();
    Q.get_or_init(|| {
        let g = gpu()?;
        // SAFETY: plain query heap + readback buffer creation.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            g.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
                        Count: MESH_QUERY_SLOTS,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
                .ok()?;
            let heap = heap?;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(MESH_QUERY_SLOTS) * MESH_QUERY_STRIDE,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut rb: Option<ID3D12Resource> = None;
            let _va = crate::mem::driver_allocates();
            g.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .ok()?;
            let readback = rb?;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut ptr)).ok()?;
            if ptr.is_null() {
                return None;
            }
            Some(MeshQuery { heap, readback, map: ptr.cast() })
        }
    })
    .as_ref()
}

fn mesh_stats_begin(l: &NovaList) -> Option<u32> {
    if MESH_QUERY_USED.load(Relaxed) >= u64::from(MESH_QUERY_SLOTS) {
        return None;
    }
    let is_gbuf = l.draw.colour.first().is_some_and(|t| {
        // SAFETY: live host texture.
        let d = unsafe { t.GetDesc() };
        d.Width == 1280 && d.Height == 720
    });
    if !is_gbuf {
        return None;
    }
    if MESH_QUERY_SEEN.fetch_add(1, Relaxed) % 200 != 0 {
        return None;
    }
    let slot = MESH_QUERY_USED.fetch_add(1, Relaxed) as u32;
    if slot >= MESH_QUERY_SLOTS {
        return None;
    }
    let q = mesh_query()?;
    // SAFETY: an open list and a live query heap.
    unsafe { l.list.BeginQuery(&q.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot) };
    Some(slot)
}

fn mesh_stats_end(l: &NovaList, slot: u32) {
    let Some(q) = mesh_query() else {
        return;
    };
    // SAFETY: matching EndQuery + ResolveQueryData into our readback buffer.
    unsafe {
        l.list.EndQuery(&q.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot);
        l.list.ResolveQueryData(
            &q.heap,
            D3D12_QUERY_TYPE_PIPELINE_STATISTICS,
            slot,
            1,
            &q.readback,
            u64::from(slot) * MESH_QUERY_STRIDE,
        );
    }
}

/// Logs hardware pipeline statistics collected from sampled 1280x720 G-Buffer indirect mesh draws.
pub fn log_mesh_stats() {
    let rt_dead_psos = crate::pso::RT_DEAD_PSOS_SKIPPED.load(Relaxed);
    let rt_dead_dispatches = RT_DEAD_SKIPPED.load(Relaxed);
    if rt_dead_psos > 0 || rt_dead_dispatches > 0 {
        tracing::warn!(
            target: "nova",
            rt_dead_psos_skipped = rt_dead_psos,
            rt_dead_dispatches_skipped = rt_dead_dispatches,
            "nova rt-skip: dead RT compute passes skipped (NOVA_RT_SKIP_DEAD)"
        );
    }
    let used = (MESH_QUERY_USED.load(Relaxed) as u32).min(MESH_QUERY_SLOTS);
    if used == 0 {
        return;
    }
    let Some(q) = mesh_query() else {
        return;
    };
    let (mut c_inv, mut c_prim, mut ps_inv) = (0u64, 0u64, 0u64);
    // SAFETY: persistently mapped readback buffer of `MESH_QUERY_SLOTS * 128` bytes.
    unsafe {
        for s in 0..used {
            let base = q.map.add(s as usize * (MESH_QUERY_STRIDE as usize / 8));
            c_inv = c_inv.saturating_add(base.add(5).read_volatile());
            c_prim = c_prim.saturating_add(base.add(6).read_volatile());
            ps_inv = ps_inv.saturating_add(base.add(7).read_volatile());
        }
    }
    tracing::warn!(
        target: "nova",
        samples = used,
        c_inv,
        c_prim,
        ps_inv,
        "nova mesh stats (1280x720 G-Buffer)"
    );
}

/// Texture copies run on the GPU: buffer-to-texture (uploads, video, UI), texture-to-texture, and dropped.
pub static TEX_COPIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

const UPLOAD_RING: u64 = 64 << 20;
static UPLOAD_NEXT: AtomicU64 = AtomicU64::new(0);

fn upload_ring() -> Option<(&'static ID3D12Resource, usize)> {
    static U: OnceLock<Option<(ID3D12Resource, usize)>> = OnceLock::new();
    U.get_or_init(|| {
        let g = gpu()?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: UPLOAD_RING,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        let _va = crate::mem::driver_allocates();
        // SAFETY: plain upload buffer creation, mapped for the process's life.
        unsafe {
            g.device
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
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            r.Map(0, None, Some(&mut ptr)).ok()?;
            if ptr.is_null() {
                return None;
            }
            Some((r, ptr as usize))
        }
    })
    .as_ref()
    .map(|(r, p)| (r, *p))
}

fn subresource_count(d: &D3D12_RESOURCE_DESC) -> u32 {
    let mips = u32::from(d.MipLevels.max(1));
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    mips.saturating_mul(slices)
}

/// A texture copy left out: counted, and the first 60 logged with why and both title resources (local diagnostic).
fn tex_pair_dropped(why: &str, dst: This, src: This, dst_sub: u64, src_sub: u64) {
    TEX_COPIES[2].fetch_add(1, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) >= 60 {
        return;
    }
    let describe = |r: This| {
        if r.is_null() {
            return "null".to_string();
        }
        // SAFETY: one of our resource objects.
        let r = unsafe { &*r.cast::<nova_d3d12x::resource::Resource>() };
        let d = &r.desc;
        format!(
            "{}x{}x{} mips {} dim {} format {} mapped format {} layout {:#x} flags {:#x} samples {}:{} at {:#x}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.mip_levels,
            d.dimension,
            d.format,
            nova_d3d12x::format::pc_format(d.format),
            d.layout,
            d.flags,
            d.sample_count,
            d.sample_quality,
            r.address()
        )
    };
    tracing::warn!(target: "nova", why, dst = %describe(dst), src = %describe(src), dst_sub, src_sub, "nova copies: a texture copy left out");
}

/// Resolve the source before asking the existing texture path to allocate the destination. A source
/// failure otherwise creates a destination that the copy cannot use.
fn texture_copy_endpoints(
    dst: This,
    src: This,
    subresources: Option<(u64, u64)>,
) -> Option<(ID3D12Resource, ID3D12Resource)> {
    let (dst_sub, src_sub) = subresources.unwrap_or_default();
    let report = |source| {
        let why = match (subresources.is_some(), source) {
            (true, true) => "CopyTextureRegion: no host source texture",
            (true, false) => "CopyTextureRegion: no host destination texture",
            (false, true) => "CopyResource: no host source texture",
            (false, false) => "CopyResource: no host destination texture",
        };
        tex_pair_dropped(why, dst, src, dst_sub, src_sub);
    };
    let Some(src_tex) = (!src.is_null()).then(|| crate::present::texture_of(src)).flatten() else {
        report(true);
        return None;
    };
    let Some(dst_tex) = (!dst.is_null()).then(|| crate::present::texture_of(dst)).flatten() else {
        report(false);
        return None;
    };
    Some((dst_tex, src_tex))
}

/// A buffer-to-texture copy left out: counted, and the first 60 logged with why and what (local diagnostic).
fn tex_copy_dropped(why: &str, dst: &CopyLocation, src: &CopyLocation) {
    TEX_COPIES[2].fetch_add(1, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) >= 60 {
        return;
    }
    let dd = crate::present::texture_of(dst.resource).map(|t| {
        // SAFETY: a live host texture.
        let d = unsafe { t.GetDesc() };
        (d.Width, d.Height, d.Format.0)
    });
    let src_addr = if src.resource.is_null() {
        0
    } else {
        // SAFETY: one of our resource objects.
        unsafe { &*src.resource.cast::<nova_d3d12x::resource::Resource>() }.address().wrapping_add(src.offset)
    };
    tracing::warn!(
        target: "nova",
        why,
        dst = ?dd,
        dst_sub = dst.offset,
        src_addr = format_args!("{src_addr:#x}"),
        src_offset = src.offset,
        width = src.width,
        height = src.height,
        depth = src.depth,
        row_pitch = src.row_pitch,
        format = src.format,
        "nova copies: a buffer-to-texture copy left out"
    );
}

fn copy_texture(l: &mut NovaList, dst: CopyLocation, x: u32, y: u32, z: u32, src: CopyLocation, src_box: Option<[u32; 6]>) {
    let b = src_box.map(|v| D3D12_BOX { left: v[0], top: v[1], front: v[2], right: v[3], bottom: v[4], back: v[5] });
    let box_ptr = b.as_ref().map(|v| v as *const D3D12_BOX);
    // Buffer (PLACED_FOOTPRINT = 1) -> Texture (SUBRESOURCE_INDEX = 0): video frames, UI/fonts, CPU uploads.
    if src.kind == 1 && dst.kind == 0 {
        let Some(dst_tex) = crate::present::texture_of(dst.resource) else {
            tex_copy_dropped("no host texture", &dst, &src);
            return;
        };
        // SAFETY: a live host texture.
        let td = unsafe { dst_tex.GetDesc() };
        let dst_sub = dst.offset as u32;
        if dst_sub >= subresource_count(&td) || src.resource.is_null() || src.width == 0 || src.height == 0 {
            tex_copy_dropped("bad subresource or empty source", &dst, &src);
            return;
        }
        // SAFETY: one of our resource objects.
        let sr = unsafe { &*src.resource.cast::<nova_d3d12x::resource::Resource>() };
        if sr.desc.dimension != 1 {
            tex_copy_dropped("source not a buffer", &dst, &src);
            return;
        }
        let Some(src_addr) = sr.address().checked_add(src.offset) else {
            tex_copy_dropped("source address overflows", &dst, &src);
            return;
        };
        let fmt = if src.format != 0 { nova_d3d12x::format::pc_format(src.format) } else { td.Format.0 as u32 };
        let Some((eb, block)) = nova_d3d12x::resource::element(fmt) else {
            tex_copy_dropped("unknown format", &dst, &src);
            return;
        };
        let block = block.max(1) as u32;
        let depth = src.depth.max(1);
        let rows = u64::from(src.height.div_ceil(block));
        let row_bytes = u64::from(src.width.div_ceil(block)) * eb;
        let src_pitch = u64::from(src.row_pitch);
        let src_total = src_pitch.saturating_mul(rows).saturating_mul(u64::from(depth));
        if src_pitch < row_bytes || src_total == 0 {
            tex_copy_dropped("pitch below row or empty", &dst, &src);
            return;
        }
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the call (ManuallyDrop).
            pResource: unsafe { std::mem::transmute_copy(&dst_tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: dst_sub },
        };
        // Repack through our 512/256-aligned upload ring when the CPU can read the source (handles console pitches).
        let m = nova_d3d12x::device::backend();
        if m.cpu_reaches(src_addr, src_total)
            && let Some((up_buf, up_base)) = upload_ring()
        {
            let dst_pitch = src_pitch.max(row_bytes).next_multiple_of(256);
            let total = dst_pitch.saturating_mul(rows).saturating_mul(u64::from(depth)).next_multiple_of(512);
            if total <= UPLOAD_RING / 2 && let Ok(dst_pitch_u32) = u32::try_from(dst_pitch) {
                let at = loop {
                    let now = UPLOAD_NEXT.load(Relaxed);
                    let start = if now + total > UPLOAD_RING { 0 } else { now };
                    if UPLOAD_NEXT.compare_exchange(now, start + total, Relaxed, Relaxed).is_ok() {
                        break start;
                    }
                };
                // SAFETY: `cpu_reaches` checked `src_total` bytes at `src_addr`; `at + total <= UPLOAD_RING`.
                unsafe {
                    let dst_ptr = (up_base as *mut u8).add(at as usize);
                    let src_ptr = src_addr as *const u8;
                    for r in 0..(rows * u64::from(depth)) {
                        std::ptr::copy_nonoverlapping(src_ptr.add((r * src_pitch) as usize), dst_ptr.add((r * dst_pitch) as usize), row_bytes as usize);
                    }
                }
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: unsafe { std::mem::transmute_copy(up_buf) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: at,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT(fmt as i32),
                                Width: src.width,
                                Height: src.height,
                                Depth: depth,
                                RowPitch: dst_pitch_u32,
                            },
                        },
                    },
                };
                l.states.want(&l.list, &dst_tex, D3D12_RESOURCE_STATE_COPY_DEST);
                // SAFETY: an open list; live host resources; 512/256-aligned footprint inside upload ring.
                unsafe { l.list.CopyTextureRegion(&dst_loc, x, y, z, &src_loc, box_ptr) };
                l.held.push(dst_tex);
                l.work = true;
                TEX_COPIES[0].fetch_add(1, Relaxed);
                return;
            }
        }
        // Fallback: direct from GPU buffer if already 512/256 aligned.
        if let Some((buf, off, room)) = crate::mem::buffer_at(src_addr)
            && off % 512 == 0
            && src_pitch % 256 == 0
            && src_total <= room
        {
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: unsafe { std::mem::transmute_copy(&buf) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: off,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT(fmt as i32),
                            Width: src.width,
                            Height: src.height,
                            Depth: depth,
                            RowPitch: src.row_pitch,
                        },
                    },
                },
            };
            l.states.want(&l.list, &dst_tex, D3D12_RESOURCE_STATE_COPY_DEST);
            // SAFETY: an open list; aligned GPU buffer and live host texture.
            unsafe { l.list.CopyTextureRegion(&dst_loc, x, y, z, &src_loc, box_ptr) };
            l.held.push(dst_tex);
            l.work = true;
            TEX_COPIES[0].fetch_add(1, Relaxed);
            return;
        }
        tex_copy_dropped("not CPU-reachable and not 512/256-aligned", &dst, &src);
        return;
    }
    // Texture (SUBRESOURCE_INDEX = 0) -> Texture (SUBRESOURCE_INDEX = 0).
    if src.kind == 0 && dst.kind == 0 {
        let Some((dst_tex, src_tex)) = texture_copy_endpoints(dst.resource, src.resource, Some((dst.offset, src.offset))) else {
            return;
        };
        let (dst_sub, src_sub) = (dst.offset as u32, src.offset as u32);
        if dst_tex == src_tex {
            if dst_sub != src_sub {
                // ListStates transitions whole resources, so it cannot put these two subresources in different states.
                tex_pair_dropped("same image requires per-subresource states", dst.resource, src.resource, dst.offset, src.offset);
            }
            return;
        }
        // SAFETY: live host textures.
        let (dd, sd) = unsafe { (dst_tex.GetDesc(), src_tex.GetDesc()) };
        if dst_sub >= subresource_count(&dd)
            || src_sub >= subresource_count(&sd)
            || dd.SampleDesc.Count != sd.SampleDesc.Count
            || dd.SampleDesc.Quality != sd.SampleDesc.Quality
        {
            tex_pair_dropped("subresource or samples", dst.resource, src.resource, dst.offset, src.offset);
            return;
        }
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&dst_tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: dst_sub },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&src_tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: src_sub },
        };
        l.states.want(&l.list, &src_tex, D3D12_RESOURCE_STATE_COPY_SOURCE);
        l.states.want(&l.list, &dst_tex, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: an open list; live host textures in COPY_SOURCE/COPY_DEST.
        unsafe { l.list.CopyTextureRegion(&dst_loc, x, y, z, &src_loc, box_ptr) };
        l.held.push(src_tex);
        l.held.push(dst_tex);
        l.work = true;
        TEX_COPIES[1].fetch_add(1, Relaxed);
        return;
    }
    // Texture (SUBRESOURCE_INDEX) -> buffer (PLACED_FOOTPRINT): the title's readbacks (the exposure's 1x1 and 5x1
    // RGBA32F, which left out gave a black or a blown-out picture).
    if src.kind == 0 && dst.kind == 1 {
        copy_texture_to_buffer(l, dst, x, y, z, src, box_ptr);
        return;
    }
    tex_pair_dropped("other copy kind", dst.resource, src.resource, dst.offset, src.offset);
}

/// Our scratch for texture-to-buffer copies whose destination D3D12 cannot take directly (offset not 512-aligned or
/// pitch not 256-aligned): a ring, used in order on the one queue, left in COMMON after each use.
const READ_RING: u64 = 16 << 20;
static READ_NEXT: AtomicU64 = AtomicU64::new(0);

/// A texture-to-buffer copy waiting for the GPU: rows at `ring_at` in our readback ring, for the title's memory at `dst`.
pub(crate) struct Readback {
    ring_at: u64,
    ring_pitch: u64,
    dst: u64,
    pitch: u64,
    rows: u64,
    row_bytes: u64,
}

struct ReadbackRing {
    buffer: ID3D12Resource,
    map: usize,
}
// SAFETY: D3D12 objects are free-threaded; `map` is a persistently mapped readback buffer.
unsafe impl Send for ReadbackRing {}
unsafe impl Sync for ReadbackRing {}

static READBACK_NEXT: AtomicU64 = AtomicU64::new(0);

fn readback_ring() -> Option<&'static ReadbackRing> {
    static R: OnceLock<Option<ReadbackRing>> = OnceLock::new();
    R.get_or_init(|| {
        let g = gpu()?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: READ_RING,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        let _va = crate::mem::driver_allocates();
        // SAFETY: plain creation of a readback buffer, mapped for good.
        unsafe {
            g.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut r,
                )
                .ok()?;
            let buffer = r?;
            let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut p)).ok()?;
            (!p.is_null()).then_some(ReadbackRing { buffer, map: p as usize })
        }
    })
    .as_ref()
}

/// Once the GPU ran the lists: their texture-to-buffer copies into the title's memory (present.rs `execute`).
pub(crate) fn read_back(work: Vec<Readback>) {
    let Some(rb) = readback_ring() else {
        return;
    };
    for r in work {
        for row in 0..r.rows {
            // SAFETY: rows our copy wrote into the mapped ring (the GPU is done with them); the title's own buffer
            // memory, checked to hold `pitch * (rows - 1) + row_bytes` bytes from `dst`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (rb.map as *const u8).add((r.ring_at + row * r.ring_pitch) as usize),
                    (r.dst as *mut u8).add((row * r.pitch) as usize),
                    r.row_bytes as usize,
                );
            }
        }
        let n = READ_BACK.fetch_add(1, Relaxed);
        // (Local diagnostic: what the title reads back, first 4 floats of each row's start: exposure values.)
        if n % 100 == 0 {
            // SAFETY: the bytes just written above (at least `row_bytes`, a multiple of 16 for these formats).
            let f: Vec<String> = (0..(r.row_bytes / 4).min(20))
                .map(|k| format!("{:.4}", unsafe { ((r.dst as *const u8).add(k as usize * 4) as *const f32).read_unaligned() }))
                .collect();
            tracing::warn!(target: "nova", n, frame = nova_d3d12x::frame::frames(), row_bytes = r.row_bytes, values = %f.join(" "), "nova copies: read back");
        }
    }
}

/// Texture-to-buffer copies written into the title's memory.
pub static READ_BACK: AtomicU64 = AtomicU64::new(0);

fn read_ring() -> Option<(&'static ID3D12Resource, u64)> {
    static R: OnceLock<Option<(ID3D12Resource, u64)>> = OnceLock::new();
    buffer_of_ours(&R)
}

fn transition(list: &ID3D12GraphicsCommandList, r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed for the call (ManuallyDrop).
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
        ..Default::default()
    };
    // SAFETY: an open list; a live resource in `before`.
    unsafe { list.ResourceBarrier(&[b]) };
}

fn copy_texture_to_buffer(l: &mut NovaList, dst: CopyLocation, x: u32, y: u32, z: u32, src: CopyLocation, box_ptr: Option<*const D3D12_BOX>) {
    let dropped = |why: &str| tex_pair_dropped(why, dst.resource, src.resource, dst.offset, src.offset);
    let Some(src_tex) = crate::present::texture_of(src.resource) else {
        return dropped("texture to buffer: no host texture");
    };
    if dst.resource.is_null() || dst.width == 0 || dst.height == 0 {
        return dropped("texture to buffer: empty destination");
    }
    // SAFETY: one of our resource objects.
    let dr = unsafe { &*dst.resource.cast::<nova_d3d12x::resource::Resource>() };
    // SAFETY: a live host texture.
    let sd = unsafe { src_tex.GetDesc() };
    let src_sub = src.offset as u32;
    if dr.desc.dimension != 1 || src_sub >= subresource_count(&sd) || x != 0 || y != 0 || z != 0 {
        return dropped("texture to buffer: not a buffer, bad subresource or an offset into the footprint");
    }
    let fmt = if dst.format != 0 { nova_d3d12x::format::pc_format(dst.format) } else { sd.Format.0 as u32 };
    let Some((eb, block)) = nova_d3d12x::resource::element(fmt) else {
        return dropped("texture to buffer: unknown format");
    };
    let block = block.max(1) as u32;
    let depth = dst.depth.max(1);
    let rows = u64::from(dst.height.div_ceil(block)) * u64::from(depth);
    let row_bytes = u64::from(dst.width.div_ceil(block)) * eb;
    let pitch = u64::from(dst.row_pitch);
    let Some(addr) = dr.address().checked_add(dst.offset) else {
        return dropped("texture to buffer: address overflows");
    };
    // (The last row needs only its own bytes.)
    let total = pitch.saturating_mul(rows.saturating_sub(1)) + row_bytes;
    if pitch < row_bytes {
        return dropped("texture to buffer: pitch below row");
    }
    let Some((buf, off, room)) = crate::mem::buffer_at(addr) else {
        // Not on the card: the title's own memory (a readback buffer the CPU reads after its fence). Copied into our
        // readback ring, and from there into the title's memory once the GPU ran the list (before the title's fence
        // is set: present.rs `execute`).
        if crate::mem::ours(addr) || dst.offset.saturating_add(total) > dr.desc.width {
            return dropped("texture to buffer: destination neither on the card nor the buffer's own memory");
        }
        let Some(rb) = readback_ring() else {
            return dropped("texture to buffer: no readback ring");
        };
        let ring_pitch = row_bytes.next_multiple_of(256);
        let need = (ring_pitch * rows).next_multiple_of(512);
        if need > READ_RING / 2 || u32::try_from(ring_pitch).is_err() {
            return dropped("texture to buffer: too big for the readback ring");
        }
        let at = loop {
            let now = READBACK_NEXT.load(Relaxed);
            let start = if now + need > READ_RING { 0 } else { now };
            if READBACK_NEXT.compare_exchange(now, start + need, Relaxed, Relaxed).is_ok() {
                break start;
            }
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the call (ManuallyDrop).
            pResource: unsafe { std::mem::transmute_copy(&src_tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: src_sub },
        };
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the call (ManuallyDrop).
            pResource: unsafe { std::mem::transmute_copy(&rb.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: at,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(fmt as i32), Width: dst.width, Height: dst.height, Depth: depth, RowPitch: ring_pitch as u32 },
                },
            },
        };
        l.states.want(&l.list, &src_tex, D3D12_RESOURCE_STATE_COPY_SOURCE);
        mark_as(l, crate::gputime::KEY_COPY);
        if writers_on() {
            static SEEN: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);
            let first = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(src_tex.as_raw() as usize);
            static WRITERS_SAID: AtomicU64 = AtomicU64::new(0);
            if first && WRITERS_SAID.fetch_add(1, Relaxed) < 64 {
                // SAFETY: a live texture.
                let d = unsafe { src_tex.GetDesc() };
                tracing::warn!(target: "nova", width = d.Width, height = d.Height, format = d.Format.0, at = format_args!("{addr:#x}"), writers = ?writers_of(&src_tex), "nova copies: a read-back texture and the pipelines that wrote it");
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 24 {
            READBACK_LOGS_LEFT.fetch_sub(1, Relaxed);
            let recent: Vec<String> =
                RECENT_COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|h| format!("{h:016x}")).collect();
            tracing::warn!(target: "nova", width = dst.width, height = dst.height, depth, fmt, pitch, at = format_args!("{addr:#x}"), src_sub, ?recent, "nova copies: a texture-to-buffer copy read back into the title's memory");
        }
        // SAFETY: an open list; our readback ring (always COPY_DEST), an aligned footprint inside it; the texture in
        // COPY_SOURCE.
        unsafe { l.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, box_ptr) };
        l.readbacks.push(Readback { ring_at: at, ring_pitch, dst: addr, pitch, rows, row_bytes });
        l.held.push(src_tex);
        l.work = true;
        TEX_COPIES[3].fetch_add(1, Relaxed);
        return;
    };
    if total > room {
        return dropped("texture to buffer: past the buffer");
    }
    let footprint = |offset: u64, row_pitch: u32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(fmt as i32), Width: dst.width, Height: dst.height, Depth: depth, RowPitch: row_pitch },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed for the call (ManuallyDrop).
        pResource: unsafe { std::mem::transmute_copy(&src_tex) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: src_sub },
    };
    l.states.want(&l.list, &src_tex, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()) },
        ..Default::default()
    };
    mark_as(l, crate::gputime::KEY_COPY);
    let direct = off % 512 == 0 && pitch % 256 == 0 && u32::try_from(pitch).is_ok();
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 8 {
        tracing::warn!(target: "nova", width = dst.width, height = dst.height, depth, fmt, pitch, offset = off, direct, src_sub, "nova copies: a texture-to-buffer copy");
    }
    if direct {
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the call (ManuallyDrop).
            pResource: unsafe { std::mem::transmute_copy(&buf) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint(off, pitch as u32) },
        };
        // SAFETY: an open list; the title's buffer (promoted from COMMON, as `copy`'s) and a live host texture in
        // COPY_SOURCE; a 512/256-aligned footprint inside the buffer.
        unsafe {
            l.list.ResourceBarrier(&[uav.clone()]);
            l.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, box_ptr);
            l.list.ResourceBarrier(&[uav]);
        }
    } else {
        // Through our scratch at a 256-aligned pitch, then row by row into the title's buffer.
        let Some((ring, _)) = read_ring() else {
            return dropped("texture to buffer: no scratch");
        };
        let ring_pitch = row_bytes.next_multiple_of(256);
        let need = (ring_pitch * rows).next_multiple_of(512);
        if need > READ_RING / 2 {
            return dropped("texture to buffer: too big for the scratch");
        }
        let at = loop {
            let now = READ_NEXT.load(Relaxed);
            let start = if now + need > READ_RING { 0 } else { now };
            if READ_NEXT.compare_exchange(now, start + need, Relaxed, Relaxed).is_ok() {
                break start;
            }
        };
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: borrowed for the call (ManuallyDrop).
            pResource: unsafe { std::mem::transmute_copy(ring) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint(at, ring_pitch as u32) },
        };
        transition(&l.list, ring, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: an open list; our scratch in COPY_DEST, an aligned footprint inside it; the texture in COPY_SOURCE.
        unsafe { l.list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, box_ptr) };
        transition(&l.list, ring, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: an open list; the title's buffer (promoted from COMMON), rows inside it (`total <= room`).
        unsafe {
            l.list.ResourceBarrier(&[uav.clone()]);
            for r in 0..rows {
                l.list.CopyBufferRegion(&buf, off + r * pitch, ring, at + r * ring_pitch, row_bytes);
            }
            l.list.ResourceBarrier(&[uav]);
        }
        transition(&l.list, ring, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    }
    l.held.push(src_tex);
    l.work = true;
    TEX_COPIES[3].fetch_add(1, Relaxed);
}

fn copy_resource_tex(l: &mut NovaList, dst: This, src: This) {
    let Some((dst_tex, src_tex)) = texture_copy_endpoints(dst, src, None) else {
        return;
    };
    if dst_tex == src_tex {
        return;
    }
    // SAFETY: live host textures.
    let (dd, sd) = unsafe { (dst_tex.GetDesc(), src_tex.GetDesc()) };
    if dd.Dimension != sd.Dimension
        || dd.Width != sd.Width
        || dd.Height != sd.Height
        || dd.DepthOrArraySize != sd.DepthOrArraySize
        || dd.MipLevels != sd.MipLevels
        || dd.SampleDesc.Count != sd.SampleDesc.Count
        || dd.SampleDesc.Quality != sd.SampleDesc.Quality
    {
        tex_pair_dropped("CopyResource: shapes differ", dst, src, 0, 0);
        return;
    }
    l.states.want(&l.list, &src_tex, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l.states.want(&l.list, &dst_tex, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: an open list; matching host textures in COPY_SOURCE/COPY_DEST.
    unsafe { l.list.CopyResource(&dst_tex, &src_tex) };
    l.held.push(src_tex);
    l.held.push(dst_tex);
    l.work = true;
    TEX_COPIES[1].fetch_add(1, Relaxed);
}

/// Title memory copies done by the GPU, those it could not (nothing the GPU reads, overlap in one buffer) done on the
/// CPU right away, and those dropped.
pub static COPIES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A title memory copy at its place in the list: the console's GPU does these in list order, so the dispatches after
/// them read what was copied (counters, loop bounds). Done as CopyBufferRegion between UAV barriers.
/// shortcut: no state transitions (the buffers stay as promoted from COMMON, as with the indirect arguments).
fn copy(l: &mut NovaList, dst: u64, src: u64, len: u64) {
    if len == 0 {
        return;
    }
    if let (Some((dr, doff, droom)), Some((sr, soff, sroom))) = (crate::mem::buffer_at(dst), crate::mem::buffer_at(src)) {
        let len = len.min(droom).min(sroom);
        let overlap = dr == sr && doff < soff + len && soff < doff + len;
        if len > 0 && !overlap {
            let b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()) },
                ..Default::default()
            };
            mark_as(l, crate::gputime::KEY_COPY);
            // SAFETY: an open list; live host buffers, `len` bytes inside both regions, not overlapping.
            unsafe {
                l.list.ResourceBarrier(&[b.clone()]);
                l.list.CopyBufferRegion(&dr, doff, &sr, soff, len);
                l.list.ResourceBarrier(&[b]);
            }
            l.work = true;
            COPIES[0].fetch_add(1, Relaxed);
            return;
        }
    }
    let m = nova_d3d12x::device::backend();
    if m.cpu_reaches(dst, len) && m.cpu_reaches(src, len) {
        // SAFETY: title memory the CPU reaches (checked), `len` bytes each; overlap tolerated.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        COPIES[1].fetch_add(1, Relaxed);
    } else {
        COPIES[2].fetch_add(1, Relaxed);
    }
}

/// The console's own topologies (GDKX d3d12_xs.h, "Xbox extension": triangle fan 6, rectangles 17, line loop 18,
/// quads 19, quad strip 20) are not the PC's: passed on raw they hung the GPU before the first draw (every run with
/// draws on; NOVA_DRAW_SKIP=vio ran 5103 draws, run skipB). As Nova (nvrt-gpu draw.rs
/// `set_topology`): triangle lists for now.
/// shortcut: rectangles and quads drawn as triangle lists lose their last corner (Nova's primitive.rs expands them).
fn host_topology(t: u32) -> u32 {
    match t {
        6 | 17 | 18 | 19 | 20 => {
            static TOLD: AtomicU64 = AtomicU64::new(0);
            if TOLD.fetch_add(1, Relaxed) < 4 {
                tracing::warn!(target: "nova", topology = t, "nova draws: a console topology drawn as a triangle list");
            }
            4
        }
        t => t,
    }
}

/// Left out unless NOVA_SKIP says otherwise: compute 339ca8f420103222 (its loop never ends, found by NOVA_DRED).
const DEFAULT_SKIP: &str = "339ca8f420103222";

/// Runs the ambient lighting stand-in / air-volume & ray-miss NaN-zero clamps when `NOVA_AMBIENT > 0`.
fn maybe_run_ambient(l: &mut NovaList, role: crate::ambient::Role) {
    let r = &l.draw.roots[1];
    let ran = match role {
        crate::ambient::Role::Resolve => {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let (l_slot, l_off) = crate::ambient::LIGHT_SLOT;
            let (d_slot, d_off) = crate::ambient::DEPTH_SLOT;
            let loc = r.table_loc.get(l_slot).copied().flatten();
            let light = loc.and_then(|(l_heap, l_idx, _, _)| crate::descriptor::texture_at_slot(l_heap, l_idx.saturating_add(l_off)));
            let depth = r
                .table_loc
                .get(d_slot)
                .copied()
                .flatten()
                .and_then(|(d_heap, d_idx, _, _)| crate::descriptor::texture_at_slot(d_heap, d_idx.saturating_add(d_off)));
            let ok = light
                .as_ref()
                .is_some_and(|lt| crate::ambient::run(&l.list, &mut l.states, lt, depth.as_ref()));
            let n = SEEN.fetch_add(1, Relaxed) + 1;
            if n <= 4 || n == 60 {
                let ldesc = light.as_ref().map(|t| {
                    let d = unsafe { t.GetDesc() };
                    (d.Width, d.Height, d.Format.0, d.Flags.0)
                });
                tracing::warn!(target: "nova", n, ran = ok, has_loc = loc.is_some(), ?ldesc, has_depth = depth.is_some(), "nova ambient: probe resolve hook");
            }
            ok
        }
        crate::ambient::Role::Radiance => {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let (r_slot, r_off) = crate::ambient::RADIANCE_SLOT;
            let loc = r.table_loc.get(r_slot).copied().flatten();
            let rad = loc.and_then(|(h, idx, _, _)| crate::descriptor::texture_at_slot(h, idx.saturating_add(r_off)));
            let ok = rad.as_ref().is_some_and(|t| crate::ambient::run_radiance(&l.list, &mut l.states, t));
            let n = SEEN.fetch_add(1, Relaxed) + 1;
            if n <= 3 || n == 60 {
                let rdesc = rad.as_ref().map(|t| {
                    let d = unsafe { t.GetDesc() };
                    (d.Width, d.Height, d.Format.0)
                });
                tracing::warn!(target: "nova", n, ran = ok, ?rdesc, "nova ambient: radiance grid hook");
            }
            ok
        }
        crate::ambient::Role::Air => {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let (a_slot, a_off) = crate::ambient::AIR_SLOT;
            let loc = r.table_loc.get(a_slot).copied().flatten();
            let vol = loc.and_then(|(h, idx, _, _)| crate::descriptor::texture_at_slot(h, idx.saturating_add(a_off)));
            let ok = vol.as_ref().is_some_and(|v| crate::ambient::run_air(&l.list, &mut l.states, v));
            let n = SEEN.fetch_add(1, Relaxed) + 1;
            if n <= 3 || n == 60 {
                let vdesc = vol.as_ref().map(|t| {
                    let d = unsafe { t.GetDesc() };
                    (d.Width, d.Height, d.DepthOrArraySize, d.Format.0)
                });
                tracing::warn!(target: "nova", n, ran = ok, ?vdesc, "nova ambient: air volume clamp hook");
            }
            ok
        }
        crate::ambient::Role::Miss => {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let (m_slot, m_off) = crate::ambient::MISS_SLOT;
            let loc = r.table_loc.get(m_slot).copied().flatten();
            let img = loc.and_then(|(h, idx, _, _)| crate::descriptor::texture_at_slot(h, idx.saturating_add(m_off)));
            let ok = img.as_ref().is_some_and(|t| crate::ambient::run_reflect(&l.list, &mut l.states, t));
            let n = SEEN.fetch_add(1, Relaxed) + 1;
            if n <= 3 || n == 60 {
                let idesc = img.as_ref().map(|t| {
                    let d = unsafe { t.GetDesc() };
                    (d.Width, d.Height, d.Format.0)
                });
                tracing::warn!(target: "nova", n, ran = ok, ?idesc, "nova ambient: ray-miss reflection clamp hook");
            }
            ok
        }
    };
    if ran {
        l.draw.set_pipeline = 0;
        l.draw.set_root_sig = [0, 0];
        l.draw.set_root_views = [[0; 32]; 2];
        l.draw.set_root_consts[0].clear();
        l.draw.set_root_consts[1].clear();
        l.draw.set_heaps = [0, 0];
        l.draw.set_host_view_heap = 0;
        l.draw.uav_clean = true;
    }
}

/// Evaluated once per PSO at creation time (`pso::build`) so `skipped(l)` on the hot draw/dispatch path is a
/// single boolean field read with zero heap allocation or lock contention.
pub(crate) fn is_skipped_shaders(shaders: &[std::sync::Arc<nova_d3d12x::pipeline::Shader>]) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let v = std::env::var("NOVA_SKIP").unwrap_or_else(|_| DEFAULT_SKIP.to_string());
        let list: Vec<String> = v.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty() && s != "none").collect();
        tracing::warn!(target: "nova", ?list, "nova draws: NOVA_SKIP");
        list
    });
    if list.is_empty() {
        return false;
    }
    // Both names of each shader: Nova's (FNV) and Nova's (BLAKE3, as NVRT_LEAVE_OUT writes them). With the
    // FNV name alone, the default list's two Nova hashes (face relocation, heat haze) never matched.
    let name = format!("{shaders:?}");
    let both: Vec<String> = shaders.iter().map(|s| format!("{s:?} Nova {}", dump::NVRT_name(&s.bytes))).collect();
    let both = both.join(", ");
    let hit = list.iter().any(|h| both.contains(h.as_str()));
    if hit {
        static TOLD: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
        if !told.contains(&name) {
            told.push(name.clone());
            let what: Vec<String> = shaders
                .iter()
                .filter_map(|s| crate::pso::translated(s).map(|t| (s, t)))
                .map(|(s, t)| {
                    format!(
                        "{} {:016x}: {} bytes of DXIL, user data {:?}, root srv {:?} uav {:?} cbv {:?}, indexed views {}, used {}",
                        s.stage,
                        s.hash,
                        t.host.dxil.len(),
                        t.host.user_data.iter().map(|u| format!("{:?}{}", u.root, u.slot)).collect::<Vec<_>>(),
                        t.host.root_srvs,
                        t.host.root_uavs,
                        t.host.root_cbvs,
                        t.host.root_indexed_views.len(),
                        t.used.len()
                    )
                })
                .collect();
            tracing::warn!(target: "nova", pipeline = %name, ?what, "nova draws: a pipeline left out (NOVA_SKIP)");
            if let Some(dir) = std::env::var_os("NOVA_SHADER_SAVE") {
                let dir = std::path::PathBuf::from(dir);
                let _ = std::fs::create_dir_all(&dir);
                for s in shaders.iter() {
                    let stem = format!("{:016x}.{}", s.hash, s.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &s.bytes[..]);
                    if let Some(t) = crate::pso::translated(s) {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
            }
        }
    }
    hit
}

/// NOVA_SKIP=hash,hash: fast boolean check against the precomputed `HostPipeline::skipped` flag.
fn skipped(l: &NovaList) -> bool {
    crate::pso::ready(l.draw.pipeline as This).is_some_and(|hp| hp.skipped)
}

/// Under the debug layer, each pipeline object named once with its shaders (as DRED's markers): GPU-based validation
/// messages then say which pipeline (NOVA_GBV_FOCUS, present.rs).
fn name_pipeline(pipeline: usize, pso: &ID3D12PipelineState) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("NOVA_D3D12_DEBUG").is_ok_and(|v| v == "1")) {
        return;
    }
    static NAMED: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);
    if !NAMED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(pipeline) {
        return;
    }
    let name = nova_d3d12x::pipeline::pipeline(pipeline as This).map_or_else(|| "?".to_string(), |p| format!("{:?}", p.shaders));
    // SAFETY: a live pipeline object.
    let _ = unsafe { pso.SetName(&windows::core::HSTRING::from(name)) };
}

/// NOVA_INDIRECT: "none" leaves every ExecuteIndirect out, "nodispatch" the dispatches only, "empty" runs the
/// dispatches with no groups (everything else of the indirect path kept); anything else runs them all.
fn indirect_mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("NOVA_INDIRECT").unwrap_or_default().to_lowercase()).as_str()
}

/// NOVA_DRED=1: a marker naming the pipeline before each draw and dispatch (DRED 1.2 keeps the strings with its
/// breadcrumbs: the pipeline the GPU hung in, present.rs `dred_report`).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NOVA_DRED").is_ok_and(|v| v == "1"))
}

fn mark(l: &mut NovaList) {
    let key = l.draw.pipeline;
    mark_as(l, key);
}

/// `mark`, timed (NOVA_GPU_TIMES, gputime.rs) as `key`: the pipeline, or gputime::KEY_COPY.
fn mark_as(l: &mut NovaList, key: usize) {
    crate::gputime::stamp(&l.list, &mut l.times, key);
    if !dred_on() {
        return;
    }
    let name = nova_d3d12x::pipeline::pipeline(l.draw.pipeline as This).map_or_else(|| "?".to_string(), |p| format!("{:?}", p.shaders));
    // (Kept per list too: the n-th marker of a list names the n-th draw or dispatch, present.rs `dred_report`.)
    l.marks.push(name.clone());
    let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: an open list; a NUL-terminated UTF-16 string (metadata 0: unicode, as PIX's).
    unsafe { l.list.SetMarker(0, Some(wide.as_ptr().cast()), (wide.len() * 2) as u32) };
}

/// The first 40 draws into a target, in the log: what could keep them from writing a pixel (the probes saw every
/// target all zero, run temporal).
fn told(l: &NovaList, count: u32, instances: u32) {
    static N: AtomicU64 = AtomicU64::new(0);
    if l.draw.colour.is_empty() || N.fetch_add(1, Relaxed) >= 40 {
        return;
    }
    let target = l.draw.colour.first().map(|t| {
        // SAFETY: a live texture.
        let d = unsafe { t.GetDesc() };
        (d.Width, d.Height, d.Format.0)
    });
    let word = |b: &[u8], i: usize| b.get(i..i + 4).map_or(0, |w| u32::from_le_bytes(w.try_into().unwrap()));
    let state = nova_d3d12x::pipeline::pipeline(l.draw.pipeline as This).and_then(|p| p.graphics.as_deref().cloned()).map(|g| {
        format!(
            "blend rt0 on {} write mask {:#x} src {} dst {}, depth on {} write {} func {}, cull {} fill {}, topology type {}, targets {} {:?}, depth format {}",
            word(&g.blend, 8),
            g.blend.get(8 + 36).copied().unwrap_or(0),
            word(&g.blend, 16),
            word(&g.blend, 20),
            word(&g.depth_stencil, 0),
            word(&g.depth_stencil, 4),
            word(&g.depth_stencil, 8),
            word(&g.rasterizer, 4),
            word(&g.rasterizer, 0),
            g.topology_type,
            g.targets,
            &g.target_formats[..g.targets.min(8) as usize],
            g.depth_format
        )
    });
    // What the draw's shaders read: each table's first slots in the bound heap (descriptor.rs `kinds_of`: C constants,
    // c zero constants, B buffer, T texture, n null, X/x placed texture made/null, P/p placed buffer, U/u unordered,
    // `.` never written), and the root views' addresses.
    let mut tables: Vec<String> = Vec::new();
    if let Some(hp) = crate::pso::ready(l.draw.pipeline as This) {
        for stage in &hp.stages {
            let Some(t) = crate::pso::translated(&stage.shader) else {
                continue;
            };
            let mut seen: Vec<u8> = Vec::new();
            for u in &t.host.user_data {
                if !matches!(u.root, RootType::Table) || seen.contains(&u.slot) {
                    continue;
                }
                seen.push(u.slot);
                let handle = l.draw.roots[0].tables.get(usize::from(u.slot)).copied().unwrap_or(0);
                let what = match nova_d3d12x::heap::locate(handle) {
                    Some((heap, index)) => format!("@{index} {}", crate::descriptor::kinds_of(heap, index, 16)),
                    None if handle == 0 => "unset".into(),
                    None => format!("{handle:#x} in no heap"),
                };
                tables.push(format!("{} t{}: {what}", stage.shader.stage, u.slot));
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                let a = l.draw.roots[0].views.get(usize::from(slot)).copied().unwrap_or(0);
                tables.push(format!("{} root {slot}: {a:#x}", stage.shader.stage));
            }
        }
    }
    tracing::warn!(
        target: "nova",
        ?tables,
        count,
        instances,
        topology = l.draw.topology,
        viewport = ?l.draw.last_viewport,
        scissor = ?l.draw.last_scissor,
        ?target,
        depth_bound = l.draw.depth.is_some(),
        state = ?state,
        "nova draws: a draw into a target"
    );
}

#[inline]
fn resolve_gpu_address(l: &mut NovaList, a: u64) -> Option<(u64, u64)> {
    if a == 0 {
        return None;
    }
    if let Some(cached) = l.draw.gpu_va_cache.get(a) {
        return cached;
    }
    let resolved = crate::mem::gpu_address(a);
    l.draw.gpu_va_cache.insert(a, resolved);
    resolved
}

fn viewports(l: &mut NovaList, v: &[Viewport]) {
    l.draw.viewports = !v.is_empty();
    if v.len() <= 16 {
        let mut bits = [[0u32; 6]; 16];
        for (dst, src) in bits.iter_mut().zip(v.iter()) {
            *dst = [
                src.x.to_bits(),
                src.y.to_bits(),
                src.width.to_bits(),
                src.height.to_bits(),
                src.min_depth.to_bits(),
                src.max_depth.to_bits(),
            ];
        }
        let n = v.len() as u8;
        if let Some((prev, prev_n)) = &l.draw.set_viewports
            && *prev_n == n
            && prev[..v.len()] == bits[..v.len()]
        {
            return;
        }
        l.draw.set_viewports = Some((bits, n));
        let mut host = [D3D12_VIEWPORT::default(); 16];
        for (dst, src) in host.iter_mut().zip(v.iter()) {
            *dst = D3D12_VIEWPORT {
                TopLeftX: src.x,
                TopLeftY: src.y,
                Width: src.width,
                Height: src.height,
                MinDepth: src.min_depth,
                MaxDepth: src.max_depth,
            };
        }
        // SAFETY: an open list.
        unsafe { l.list.RSSetViewports(&host[..v.len()]) };
        return;
    }
    l.draw.set_viewports = None;
    let host: Vec<D3D12_VIEWPORT> = v
        .iter()
        .map(|v| D3D12_VIEWPORT {
            TopLeftX: v.x,
            TopLeftY: v.y,
            Width: v.width,
            Height: v.height,
            MinDepth: v.min_depth,
            MaxDepth: v.max_depth,
        })
        .collect();
    // SAFETY: an open list.
    unsafe { l.list.RSSetViewports(&host) };
}

fn scissors(l: &mut NovaList, r: &[Rect]) {
    if r.len() <= 16 {
        let mut rects = [[0i32; 4]; 16];
        for (dst, src) in rects.iter_mut().zip(r.iter()) {
            *dst = [src.left, src.top, src.right, src.bottom];
        }
        let n = r.len() as u8;
        if let Some((prev, prev_n)) = &l.draw.set_scissors
            && *prev_n == n
            && prev[..r.len()] == rects[..r.len()]
        {
            return;
        }
        l.draw.set_scissors = Some((rects, n));
        let mut host = [windows::Win32::Foundation::RECT::default(); 16];
        for (dst, src) in host.iter_mut().zip(r.iter()) {
            *dst = windows::Win32::Foundation::RECT { left: src.left, top: src.top, right: src.right, bottom: src.bottom };
        }
        // SAFETY: an open list.
        unsafe { l.list.RSSetScissorRects(&host[..r.len()]) };
        return;
    }
    l.draw.set_scissors = None;
    let host: Vec<windows::Win32::Foundation::RECT> = r
        .iter()
        .map(|r| windows::Win32::Foundation::RECT { left: r.left, top: r.top, right: r.right, bottom: r.bottom })
        .collect();
    // SAFETY: an open list.
    unsafe { l.list.RSSetScissorRects(&host) };
}

fn index_buffer(l: &mut NovaList, v: Option<IndexView>) {
    let Some(v) = v else {
        if l.draw.set_index == Some(None) {
            return;
        }
        l.draw.set_index = Some(None);
        // SAFETY: an open list.
        unsafe { l.list.IASetIndexBuffer(None) };
        return;
    };
    let Some((va, room)) = resolve_gpu_address(l, v.address)
        .or_else(|| crate::placed::cpu_buffer_copy(v.address, v.size, 16).map(|(_, _, va)| (va, u64::from(v.size))))
    else {
        COUNTS[6].fetch_add(1, Relaxed);
        return;
    };
    let size = (u64::from(v.size)).min(room) as u32;
    let fmt = v.format as i32;
    let key = (va, size, fmt);
    if l.draw.set_index == Some(Some(key)) {
        return;
    }
    l.draw.set_index = Some(Some(key));
    let view = D3D12_INDEX_BUFFER_VIEW {
        BufferLocation: va,
        SizeInBytes: size,
        Format: DXGI_FORMAT(fmt),
    };
    // SAFETY: an open list.
    unsafe { l.list.IASetIndexBuffer(Some(&raw const view)) };
}

fn vertex_buffers(l: &mut NovaList, start: u32, count: u32, views: Option<&[VertexView]>) {
    let n = views.map_or(count as usize, |v| v.len());
    if n <= 32 {
        let mut host = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        if let Some(v) = views {
            for (dst, src) in host.iter_mut().zip(v.iter()) {
                if let Some((va, room)) = resolve_gpu_address(l, src.address)
                    .or_else(|| crate::placed::cpu_buffer_copy(src.address, src.size, 16).map(|(_, _, va)| (va, u64::from(src.size))))
                {
                    *dst = D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: va,
                        SizeInBytes: u64::from(src.size).min(room) as u32,
                        StrideInBytes: src.stride,
                    };
                }
            }
        }
        let s = start as usize;
        if s + n <= 32 {
            let mut same = true;
            for i in 0..n {
                let k = (host[i].BufferLocation, host[i].SizeInBytes, host[i].StrideInBytes);
                if l.draw.set_vertex[s + i] != Some(k) {
                    same = false;
                    break;
                }
            }
            if same {
                return;
            }
            for i in 0..n {
                l.draw.set_vertex[s + i] = Some((host[i].BufferLocation, host[i].SizeInBytes, host[i].StrideInBytes));
            }
        } else {
            l.draw.set_vertex = [None; 32];
        }
        // SAFETY: an open list.
        unsafe { l.list.IASetVertexBuffers(start, Some(&host[..n])) };
        return;
    }
    l.draw.set_vertex = [None; 32];
    let host: Vec<D3D12_VERTEX_BUFFER_VIEW> = match views {
        Some(v) => v
            .iter()
            .map(|v| {
                match resolve_gpu_address(l, v.address)
                    .or_else(|| crate::placed::cpu_buffer_copy(v.address, v.size, 16).map(|(_, _, va)| (va, u64::from(v.size))))
                {
                    Some((va, room)) => D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: va,
                        SizeInBytes: u64::from(v.size).min(room) as u32,
                        StrideInBytes: v.stride,
                    },
                    None => D3D12_VERTEX_BUFFER_VIEW::default(),
                }
            })
            .collect(),
        None => vec![D3D12_VERTEX_BUFFER_VIEW::default(); count as usize],
    };
    // SAFETY: an open list.
    unsafe { l.list.IASetVertexBuffers(start, Some(&host)) };
}

fn set_targets(l: &mut NovaList, targets: &[Option<TargetRecord>], depth: Option<TargetRecord>) {
    let t0 = profiling().then(std::time::Instant::now);
    // (Nova binds targets with no barrier of their own: the textures are moved where the list wants them,
    // states.rs.)
    let mut handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
    let mut handle_len = 0usize;
    l.draw.colour.clear();
    for t in targets.iter().filter_map(|t| t.as_ref()) {
        let Some((h, tex)) = crate::present::rtv_of(t) else {
            continue;
        };
        if handle_len < handles.len() {
            handles[handle_len] = h;
            handle_len += 1;
        }
        l.states.want_batched(&l.list, &tex, D3D12_RESOURCE_STATE_RENDER_TARGET);
        l.draw.colour.push(tex);
    }
    let new_depth = depth.as_ref().and_then(dsv_of);
    if let Some((_, t, state)) = &new_depth {
        let how = if *state == D3D12_RESOURCE_STATE_DEPTH_WRITE { crate::twin::DepthUse::Write } else { crate::twin::DepthUse::Read };
        crate::twin::use_depth(l, t, how);
        l.states.want_batched(&l.list, t, *state);
    }
    l.states.flush(&l.list);
    let (dsv, depth_tex, depth_state) = match new_depth {
        Some((h, t, s)) => (Some(h), Some(t), s),
        None => (None, None, D3D12_RESOURCE_STATE_COMMON),
    };
    l.draw.depth = depth_tex;
    l.draw.depth_state = depth_state;
    // SAFETY: an open list; our slots.
    unsafe {
        l.list.OMSetRenderTargets(
            handle_len as u32,
            (handle_len > 0).then_some(handles.as_ptr()),
            false,
            dsv.as_ref().map(|h| h as *const _),
        )
    };
    if let Some(t) = t0 {
        l.draw.rec_ns[5] += t.elapsed().as_nanos() as u64;
    }
}

/// The host value of a user-data dword the host computes.
fn host_word(root: &Root, kind: u32, slot: u8, dword: u32) -> u32 {
    let view = root.views.get(usize::from(slot)).copied().unwrap_or(0);
    let _ = dword;
    match kind {
        USER_MEMORY_BASE => crate::memdir::base(),
        USER_DISPATCH_THREADS_X => 0,
        USER_ROOT_ADDRESS => view as u32,
        k if k == USER_ROOT_ADDRESS + 1 => (view >> 32) as u32,
        // Root views are root descriptors at the title's address exactly: no bias.
        USER_VIEW_BIAS => 0,
        // The title GPU address of a buffer view in a table (passed into `memdir` by shaders that read/write by pointer).
        k if k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1 => {
            let table = root.tables.get(usize::from(slot)).copied().unwrap_or(0);
            let addr = crate::descriptor::view_address(table, dword);
            if k == USER_VIEW_ADDRESS { addr as u32 } else { (addr >> 32) as u32 }
        }
        _ => 0,
    }
}

/// The byte offset of a table's first descriptor in its heap, in the console's units.
fn table_offset(handle: u64) -> u32 {
    let Some((heap, index)) = nova_d3d12x::heap::locate(handle) else {
        return 0;
    };
    // SAFETY: one of our heaps.
    let kind = unsafe { (*heap.cast::<nova_d3d12x::heap::DescriptorHeap>()).desc.kind };
    index.wrapping_mul(nova_d3d12x::heap::increment(kind).unwrap_or(32))
}

/// Sets the pipeline, root signature, heaps, user data and root views for a draw (`compute`: a dispatch); false:
/// the draw is left out.
fn needs_missing_dsv(l: &NovaList) -> bool {
    l.draw.depth.is_none() && l.draw.pipeline_has_depth
}

/// Waits for a pipeline whose host PSO is still compiling on worker threads according to `NOVA_PSO_WAIT`
/// (default: `graphics` — up to 2000 ms for graphics pipelines so geometry never disappears as black holes;
/// `0` disables waiting; `1` waits up to 2000 ms for both graphics and compute; `complete` waits until ready).
/// Never waits on `NOVA_SKIP`, `DeadRtSkipped`, disabled BVH builders, or pipelines that already failed.
fn ready_or_wait<'a>(p: This, compute: bool) -> Option<&'a crate::pso::HostPipeline> {
    if let Some(hp) = crate::pso::ready(p) {
        return Some(hp);
    }
    let policy = crate::pso::wait_policy();
    if !policy.waits_for(compute) || crate::pso::should_not_wait(p, compute) {
        return None;
    }
    static GAVE_UP: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);
    if policy.timeout().is_some()
        && GAVE_UP.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|g| g.contains(&(p as usize)))
    {
        return None;
    }
    crate::pso::wanted(p);
    let started = std::time::Instant::now();
    let timeout = policy.timeout();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1));
        if let Some(hp) = crate::pso::ready(p) {
            WAITED[0].fetch_add(1, Relaxed);
            WAITED[1].fetch_add(started.elapsed().as_millis() as u64, Relaxed);
            return Some(hp);
        }
        if crate::pso::is_finished(p) {
            return None;
        }
        if let Some(limit) = timeout
            && started.elapsed() >= limit
        {
            break;
        }
    }
    WAITED[2].fetch_add(1, Relaxed);
    GAVE_UP.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(p as usize);
    None
}

/// [draws that waited for their pipeline and got it, ms waited, pipelines given up on].
pub static WAITED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn bind(l: &mut NovaList, compute: bool) -> bool {
    if compute && l.draw.pipeline_dead_rt {
        return false;
    }
    let Some(hp) = ready_or_wait(l.draw.pipeline as This, compute) else {
        COUNTS[if compute { 3 } else { 1 }].fetch_add(1, Relaxed);
        return false;
    };
    // Bug 1 — recheck the builder guard AFTER the wait above, on the pipeline that is
    // actually about to be bound. The pre-bind check (builder_off, in Dispatch and in
    // Indirect) only saw the pipeline as it was before the wait: when it was not ready
    // yet, builder_off() returned false ("not a builder"), ready_or_wait() then waited
    // up to 2 s (NOVA_PSO_WAIT=1), and the pipeline that came back could be a builder
    // program — which bind() then issued as a dispatch. The first time a builder
    // program ran whole it wrote garbage over the title's objects (see builder_off).
    // This is the choke point: every compute dispatch (direct Dispatch and Indirect
    // kind 2) goes through bind(l, true), so one check here closes the race for both,
    // including the time Indirect spends in clamp() between its early check and bind().
    // Graphics binds are untouched (compute == false): a builder program is a compute
    // program (pso.rs builder_of requires a Cs stage; HostPipeline.compute is
    // Kind::Compute), and bind_mesh() already refuses compute pipelines.
    if compute && builder_blocked(hp) {
        return false;
    }
    if hp.skipped
        || hp.compute != compute
        || (!compute && hp.stages.first().is_some_and(|s| s.shader.stage == "mesh"))
        || (!compute && !l.draw.viewports)
        || (!compute && needs_missing_dsv(l))
    {
        COUNTS[5].fetch_add(1, Relaxed);
        return false;
    }
    set_common(l, hp, compute)
}

fn bind_mesh(l: &mut NovaList) -> bool {
    let Some(hp) = ready_or_wait(l.draw.pipeline as This, false) else {
        COUNTS[1].fetch_add(1, Relaxed);
        return false;
    };
    if hp.skipped || hp.compute || !hp.stages.first().is_some_and(|s| s.shader.stage == "mesh") || !l.draw.viewports || needs_missing_dsv(l) {
        COUNTS[5].fetch_add(1, Relaxed);
        return false;
    }
    set_common(l, hp, false)
}

/// Views brought in for root-indexed picks; stages that read title memory by address (SLOT_MEMORY, not served yet:
/// every such read gives 0); stages that use a table's buffer address as a pointer (USER_VIEW_ADDRESS, given 0).
pub static INDEXED_VIEWS: AtomicU64 = AtomicU64::new(0);
pub static MEMORY_USERS: AtomicU64 = AtomicU64::new(0);
pub static VIEW_ADDRESS_USERS: AtomicU64 = AtomicU64::new(0);
/// Root constant buffers not 256-aligned on the host, copied for their draw.
pub static ROOT_CB_COPIES: AtomicU64 = AtomicU64::new(0);

/// Dispatches of dead ray-tracing compute passes left out while the BVH builder is off
/// (`NOVA_RT_SKIP_DEAD`, on by default unless `NOVA_BVH_BUILDER=1` or `NOVA_RT_SKIP_DEAD=0`).
pub static RT_DEAD_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn dead_rt_off(l: &NovaList) -> bool {
    if l.draw.pipeline_dead_rt {
        RT_DEAD_SKIPPED.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

/// Dispatches of the ray-tracing structure builder left out (NOVA_BVH_BUILDER=1 runs them). As Nova, which keeps
/// the builder off by default (`NVRT_BVH_BUILDER`): its first whole run wrote garbage over the title's objects. With
/// memory by address served (memdir.rs) its stores reach the title's memory; the GPU went right after
/// (run skip, a dispatch, 80 s in).
pub static BUILDER_OFF: AtomicU64 = AtomicU64::new(0);

/// Whether the title's structure builder runs in this process (NOVA_BVH_BUILDER=1).
/// Off by default; read once. Note this is the nova-host switch — the old runtime's
/// NVRT_BVH_BUILDER is a different variable, read elsewhere (lib.rs install() only
/// consults NOVA_BVH_BUILDER for the NVRT_BVH_MISS default).
pub(crate) fn builder_enabled() -> bool {
    static RUNS: OnceLock<bool> = OnceLock::new();
    *RUNS.get_or_init(|| std::env::var_os("NOVA_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// True when `hp` is a builder pipeline and the builder is disabled: the dispatch must
/// be left out. Counts the refusal in BUILDER_OFF. Callers that already screened the
/// ready pipeline with builder_off() never reach here for it, so each dispatch attempt
/// is counted once.
fn builder_blocked(hp: &crate::pso::HostPipeline) -> bool {
    if hp.builder && !builder_enabled() {
        BUILDER_OFF.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

fn builder_off(l: &NovaList) -> bool {
    if builder_enabled() {
        return false;
    }
    let Some(hp) = crate::pso::ready(l.draw.pipeline as This) else {
        return false;
    };
    builder_blocked(hp)
}

/// Indirect executions run on the host, and left out (pipeline not ready, arguments outside memory the GPU reads).
pub static INDIRECT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The host's one-argument command signature of `kind` (PC numbering) and `stride`, made once (nvrt-gpu draw.rs
/// `host_signature`).
fn host_signature(kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    static MADE: std::sync::RwLock<Vec<((u32, u32), &'static ID3D12CommandSignature)>> = std::sync::RwLock::new(Vec::new());
    {
        let made = MADE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
            return Some(s);
        }
    }
    let mut made = MADE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s);
    }
    let g = gpu()?;
    let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32), ..Default::default() };
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: &argument, NodeMask: 0 };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    if let Err(e) = unsafe { g.device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut signature) } {
        tracing::warn!(target: "nova", error = %e, kind, stride, "nova draws: host command signature refused");
        return None;
    }
    let leaked: &'static ID3D12CommandSignature = Box::leak(Box::new(signature?));
    made.push(((kind, stride), leaked));
    Some(leaked)
}

#[inline]
fn host_signature_cached(l: &mut NovaList, kind: u32, stride: u32) -> Option<&'static ID3D12CommandSignature> {
    for &(k, s, sig) in &l.draw.sig_cache {
        if k == kind && s == stride && let Some(sig) = sig {
            return Some(sig);
        }
    }
    let sig = host_signature(kind, stride)?;
    let idx = l.draw.sig_next;
    l.draw.sig_cache[idx] = (kind, stride, Some(sig));
    l.draw.sig_next = (idx + 1) & 3;
    Some(sig)
}

/// Runs an indirect execution with its state already bound: the records and the count read by the GPU straight from
/// the title's memory (where earlier dispatches of the frame wrote them), after a barrier on every unordered access.
/// shortcut: the buffers are not moved to INDIRECT_ARGUMENT (promoted from COMMON; one a dispatch of the same
/// submission wrote stays UNORDERED_ACCESS: the debug layer would say so).
fn indirect(l: &mut NovaList, kind: u32, stride: u32, c: &crate::clamp::Clamped) -> bool {
    let Some(signature) = host_signature_cached(l, kind, stride) else {
        return false;
    };
    mark(l);
    crate::clamp::execute(&l.list, signature, c);
    true
}

/// The unclamped way (kept for reference: garbage records reset the display driver).
#[allow(dead_code)]
fn indirect_raw(l: &mut NovaList, kind: u32, stride: u32, max: u32, arguments: u64, count: Option<u64>) -> bool {
    if stride == 0 || max == 0 {
        return false;
    }
    let Some(signature) = host_signature_cached(l, kind, stride) else {
        return false;
    };
    let Some((res, off, room)) = crate::mem::buffer_at(arguments) else {
        return false;
    };
    // Not past the memory behind the records.
    let max = max.min(u32::try_from(room / u64::from(stride)).unwrap_or(u32::MAX));
    if max == 0 {
        return false;
    }
    let counter = match count {
        Some(at) => match crate::mem::buffer_at(at) {
            Some((r, o, room)) if room >= 4 => Some((r, o)),
            _ => return false,
        },
        None => None,
    };
    mark(l);
    // SAFETY: an open list with its state set; the title's memory outlives the list; the signature is kept.
    unsafe {
        if !l.draw.uav_clean {
            let b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()) },
                ..Default::default()
            };
            l.list.ResourceBarrier(&[b]);
            l.draw.uav_clean = true;
        }
        l.list.ExecuteIndirect(signature, max, &res, off, counter.as_ref().map(|(r, _)| r), counter.as_ref().map_or(0, |(_, o)| *o));
    }
    true
}

fn set_common(l: &mut NovaList, hp: &crate::pso::HostPipeline, compute: bool) -> bool {
    let Some((_, zero)) = zeros() else {
        return false;
    };
    let sink = sink().map_or(zero, |s| s.1);
    // SAFETY (all): an open list; live host objects.
    unsafe {
        // Bind descriptor heaps BEFORE setting a root signature with *_HEAP_DIRECTLY_INDEXED (D3D12 error 1419).
        if l.draw.set_heaps != l.draw.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut n = 0usize;
            let mut host_view_heap = 0usize;
            for (idx, &h) in l.draw.heaps.iter().enumerate() {
                if h != 0
                    && let Some(vis) = crate::descriptor::visible_of(h as This)
                {
                    if idx == 0 {
                        host_view_heap = vis.as_raw() as usize;
                    }
                    heaps[n] = Some(vis);
                    n += 1;
                }
            }
            if n > 0 {
                l.list.SetDescriptorHeaps(&heaps[..n]);
            }
            l.draw.set_heaps = l.draw.heaps;
            l.draw.set_host_view_heap = host_view_heap;
            // Changing descriptor heaps invalidates root signature bindings; re-set the root and pipeline below.
            l.draw.set_pipeline = 0;
            l.draw.set_root_sig = [0, 0];
            l.draw.set_root_views = [[0; 32]; 2];
            l.draw.set_root_consts[0].clear();
            l.draw.set_root_consts[1].clear();
        }
        let r_idx = root_of(compute);
        if l.draw.set_pipeline != l.draw.pipeline {
            let root_raw = hp.root.as_raw() as usize;
            if l.draw.set_root_sig[r_idx] != root_raw {
                if compute {
                    l.list.SetComputeRootSignature(&hp.root);
                } else {
                    l.list.SetGraphicsRootSignature(&hp.root);
                }
                l.draw.set_root_sig[r_idx] = root_raw;
                l.draw.set_root_views[r_idx] = [0; 32];
                l.draw.set_root_consts[r_idx].clear();
            }
            l.list.SetPipelineState(&hp.pso);
            name_pipeline(l.draw.pipeline, &hp.pso);
            l.draw.set_pipeline = l.draw.pipeline;
        }
        let prof = profiling();
        for stage in &hp.stages {
            let Some(t) = crate::pso::translated(&stage.shader) else {
                continue;
            };
            // Check whether any descriptor table used by this stage lies past the 1M visible heap cap and needs
            // relocation into the dynamic ring (fixes hangs like compute 2cd36caebbbb63b7).
            let t_rel = prof.then(std::time::Instant::now);
            let mut relocated = [None::<u32>; SLOTS];
            let mut ran_reloc = [false; SLOTS];
            let mut reloc_texs = std::mem::take(&mut l.draw.reloc_texs);
            reloc_texs.clear();
            let transition_tex = |l: &mut NovaList, tex: &ID3D12Resource, is_uav: bool| {
                let raw = tex.as_raw();
                if !compute
                    && (l.draw.colour.iter().any(|c| c.as_raw() == raw)
                        || l.draw.depth.as_ref().is_some_and(|d| d.as_raw() == raw))
                {
                    return;
                }
                if is_uav {
                    crate::twin::use_colour(l, tex);
                    litwatch::touch(&l.list, tex, || format!("written through unordered access by [{}]", litwatch::name_of(l.draw.pipeline)));
                    note_writer(tex, hp);
                } else {
                    crate::twin::use_depth(l, tex, crate::twin::DepthUse::Read);
                }
                let wanted = if is_uav {
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                } else if compute {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                } else {
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                };
                l.states.want_batched(&l.list, tex, wanted);
            };
            for &table in t.tables.iter() {
                let s = usize::from(table.slot);
                let Some((heap, index, kind, direct_cap)) = l.draw.roots[r_idx].table_loc[s] else {
                    continue;
                };
                let (span, want_tex) = table.for_heap(kind);
                let handle = l.draw.roots[r_idx].tables[s];
                let (ch, cspan, cres) = l.draw.roots[r_idx].table_reloc[s];
                if ch == handle && span <= cspan {
                    relocated[s] = cres;
                } else if index.saturating_add(span) <= direct_cap {
                    l.draw.roots[r_idx].table_reloc[s] = (handle, span, None);
                } else if let Some(cached_slot) = l.draw.roots[r_idx].find_recent_reloc(handle, span) {
                    relocated[s] = Some(cached_slot);
                    l.draw.roots[r_idx].table_reloc[s] = (handle, span, Some(cached_slot));
                } else {
                    let mut placed_uses = std::mem::take(&mut l.placed_uses);
                    let mut refreshed_cbs = std::mem::take(&mut l.draw.refreshed_cbs);
                    let mut saw_uav = false;
                    let mut saw_tex = false;
                    let res = crate::descriptor::relocate_table(heap, index, span, want_tex, &mut placed_uses, &mut refreshed_cbs, |tex, is_uav| {
                        saw_tex = true;
                        if is_uav {
                            saw_uav = true;
                        }
                        transition_tex(l, tex, is_uav);
                    });
                    l.draw.refreshed_cbs = refreshed_cbs;
                    l.placed_uses = placed_uses;
                    relocated[s] = res;
                    l.draw.roots[r_idx].table_reloc[s] = (handle, span, res);
                    if let Some(new_slot) = res {
                        ran_reloc[s] = true;
                        l.draw.roots[r_idx].push_recent_reloc(handle, span, new_slot);
                        // Only cache read-only tables as prepped: tables containing UAVs (e.g. depth-stencil
                        // twins or ping-pong lighting/post-process targets) must re-run `transition_tex` on every
                        // bind so `twin::use_colour` and UAV barriers are never skipped.
                        if !saw_uav {
                            let flags = if want_tex {
                                PREP_CHECKED_TEX | if saw_tex { PREP_HAS_TEX } else { 0 }
                            } else {
                                0
                            };
                            l.draw.roots[r_idx].set_table_prepped(s, handle, span, flags);
                            l.draw.roots[r_idx].push_recent_prepped(handle, span, flags);
                        }
                    }
                }
            }
            if let Some(t) = t_rel {
                l.draw.rec_ns[0] += t.elapsed().as_nanos() as u64;
            }
            // Batch `prepare_table` ONCE per table slot `s`, skipping unchanged or recently prepared tables in this list.
            let t_prep = prof.then(std::time::Instant::now);
            for &table in t.tables.iter() {
                let s = usize::from(table.slot);
                if ran_reloc[s] {
                    continue;
                }
                let Some((heap, index, kind, _)) = l.draw.roots[r_idx].table_loc[s] else {
                    continue;
                };
                let (span, want_textures) = table.for_heap(kind);
                let handle = l.draw.roots[r_idx].tables[s];
                let (ph, pspan, pflags) = l.draw.roots[r_idx].table_prepped[s];
                if ph == handle && span <= pspan && (!want_textures || (pflags & PREP_CHECKED_TEX) != 0) {
                    continue;
                }
                if let Some((rspan, rflags)) = l.draw.roots[r_idx].find_recent_prepped(handle, span, want_textures) {
                    l.draw.roots[r_idx].set_table_prepped(s, handle, rspan, rflags);
                    continue;
                }
                let do_ensure = relocated[s].is_none();
                let mut saw_uav = false;
                let mut saw_tex = false;
                if do_ensure || want_textures {
                    reloc_texs.clear();
                    let mut placed_uses = std::mem::take(&mut l.placed_uses);
                    let mut refreshed_cbs = std::mem::take(&mut l.draw.refreshed_cbs);
                    crate::descriptor::prepare_table(heap, index, span, do_ensure, want_textures, &mut reloc_texs, &mut placed_uses, &mut refreshed_cbs, |tex, is_uav| {
                        saw_tex = true;
                        if is_uav {
                            saw_uav = true;
                        }
                        transition_tex(l, tex, is_uav);
                    });
                    l.draw.refreshed_cbs = refreshed_cbs;
                    l.placed_uses = placed_uses;
                }
                if !saw_uav {
                    let flags = if want_textures {
                        PREP_CHECKED_TEX | if saw_tex { PREP_HAS_TEX } else { 0 }
                    } else {
                        0
                    };
                    l.draw.roots[r_idx].set_table_prepped(s, handle, span, flags);
                    l.draw.roots[r_idx].push_recent_prepped(handle, span, flags);
                } else {
                    l.draw.roots[r_idx].table_prepped[s] = (0, 0, 0);
                }
            }
            l.draw.reloc_texs = reloc_texs;
            if let Some(t) = t_prep {
                l.draw.rec_ns[1] += t.elapsed().as_nanos() as u64;
            }
            // Views the program picks from a table by a root constant (nvrt-shader RootIndexedView: byte offset +
            // constant << shift from the table's start; nvrt-gpu draw.rs brings them into its fresh tables the same
            // way). Without this a material or bindless index read whatever the slot held: null for slots the title
            // filled by memcpy.
            let t_bl = prof.then(std::time::Instant::now);
            let mut indexed_n = 0u64;
            if !t.host.root_indexed_views.is_empty() {
                let mut placed_uses = std::mem::take(&mut l.placed_uses);
                let mut refreshed_cbs = std::mem::take(&mut l.draw.refreshed_cbs);
                for v in &t.host.root_indexed_views {
                    let ts = usize::from(v.table_slot);
                    let loc = l.draw.roots[r_idx]
                        .table_loc
                        .get(ts)
                        .copied()
                        .flatten()
                        .map(|(heap, index, _, _)| (heap, index))
                        .or_else(|| {
                            let &handle = l.draw.roots[r_idx].tables.get(ts)?;
                            (handle != 0).then(|| nova_d3d12x::heap::locate(handle)).flatten()
                        });
                    if let Some((heap, index)) = loc {
                        let constant = l.draw.roots[r_idx]
                            .constants
                            .get(usize::from(v.constant_slot))
                            .and_then(|c| c.get(v.constant_dword as usize))
                            .copied()
                            .unwrap_or(0);
                        let byte = v.byte_offset.wrapping_add(constant.wrapping_shl(u32::from(v.shift)));
                        let slot = index.wrapping_add(byte / 32);
                        crate::descriptor::ensure_slot_and_collect_placed(
                            heap,
                            slot,
                            &mut placed_uses,
                            &mut refreshed_cbs,
                            |tex, is_uav| transition_tex(l, tex, is_uav),
                        );
                        indexed_n += 1;
                    }
                }
                l.draw.refreshed_cbs = refreshed_cbs;
                l.placed_uses = placed_uses;
            }
            if indexed_n > 0 {
                l.draw.indexed_views += indexed_n;
            }
            if t.host.root_srvs.contains(&SLOT_STRIDES) && l.draw.heaps[0] != 0 {
                crate::descriptor::ensure_bindless(l.draw.heaps[0] as This);
            }
            if let Some(t) = t_bl {
                l.draw.rec_ns[2] += t.elapsed().as_nanos() as u64;
            }
            let t_views = prof.then(std::time::Instant::now);
            if t.host.root_srvs.contains(&SLOT_MEMORY) {
                l.draw.mem_users += 1;
            }
            if let Some((param, n)) = stage.user_data {
                let draw = &mut l.draw;
                let root = &draw.roots[r_idx];
                let view_addr_cache = &mut draw.view_addr_cache;
                let mut stack_words = [0u32; 64];
                let mut heap_words: Vec<u32>;
                let words: &mut [u32] = if (n as usize) <= 64 {
                    &mut stack_words[..n as usize]
                } else {
                    heap_words = vec![0u32; n as usize];
                    &mut heap_words[..]
                };
                let mut last_view_addr: Option<((u8, u32), u64)> = None;
                let mut saw_view_addr = false;
                for u in &t.host.user_data {
                    let s = usize::from(u.slot);
                    let value = match u.root {
                        RootType::Constants => root.constants.get(s).and_then(|c| c.get(u.dword as usize)).copied().unwrap_or(0),
                        RootType::Table => match relocated.get(s).copied().flatten() {
                            Some(new_idx) => new_idx.wrapping_mul(32),
                            None => match root.table_loc.get(s).copied().flatten() {
                                Some((_, index, kind, _)) => index.wrapping_mul(if kind == 1 { 16 } else { 32 }),
                                None => root.tables.get(s).map_or(0, |&h| if h == 0 { 0 } else { table_offset(h) }),
                            },
                        },
                        RootType::Descriptor => {
                            let a = root.views.get(s).copied().unwrap_or(0);
                            if u.dword == 0 { a as u32 } else { (a >> 32) as u32 }
                        }
                        RootType::Other(kind) if kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1 => {
                            saw_view_addr = true;
                            let addr = match last_view_addr {
                                Some((k, a)) if k == (u.slot, u.dword) => a,
                                _ => {
                                    let table = root.tables.get(s).copied().unwrap_or(0);
                                    let a = if table == 0 {
                                        0
                                    } else {
                                        let at = table.wrapping_add(u64::from(u.dword) * 4);
                                        let heap_hint = root.table_loc.get(s).copied().flatten().map_or(0, |(h, _, _, _)| h as usize);
                                        if let Some((src, write)) = nova_d3d12x::view::tag_at(at)
                                            && src != 0
                                        {
                                            match view_addr_cache.get(src, write) {
                                                Some(cached) => cached,
                                                None => {
                                                    let resolved = crate::descriptor::view_address_hint(heap_hint, src);
                                                    view_addr_cache.insert(src, write, resolved);
                                                    resolved
                                                }
                                            }
                                        } else {
                                            crate::descriptor::view_address_hint(heap_hint, at)
                                        }
                                    };
                                    last_view_addr = Some(((u.slot, u.dword), a));
                                    a
                                }
                            };
                            if kind == USER_VIEW_ADDRESS { addr as u32 } else { (addr >> 32) as u32 }
                        }
                        RootType::Other(kind) => host_word(root, kind, u.slot, u.dword),
                        _ => 0,
                    };
                    if let Some(w) = words.get_mut(u.index as usize) {
                        *w = value;
                    }
                }
                if saw_view_addr {
                    draw.view_addr_users += 1;
                }
                if !draw.set_root_consts[r_idx].unchanged(param, words) {
                    if compute {
                        l.list.SetComputeRoot32BitConstants(param, n, words.as_ptr().cast(), 0);
                    } else {
                        l.list.SetGraphicsRoot32BitConstants(param, n, words.as_ptr().cast(), 0);
                    }
                }
            }
            for (list, kind) in [(&stage.root_cbvs, RootView::Constants), (&stage.root_srvs, RootView::Resource), (&stage.root_uavs, RootView::Unordered)] {
                for &(slot, param) in list {
                    let ours = matches!(slot, SLOT_STRIDES | SLOT_TABLE_STRIDES | SLOT_MEMORY | SLOT_FAULTS);
                    let strides = matches!(slot, SLOT_STRIDES | SLOT_TABLE_STRIDES);
                    let va = if strides {
                        // The bound view heap's table of buffer strides (descriptor.rs): cached on `SetDescriptorHeaps`.
                        if l.draw.strides_va != 0 {
                            l.draw.strides_va
                        } else {
                            crate::descriptor::strides_of(l.draw.heaps[0] as This).unwrap_or(zero)
                        }
                    } else if ours {
                        // Memory by address (memdir.rs): the directory and the faults; without them zeros and the sink.
                        match (slot, memdir_addresses()) {
                            (SLOT_MEMORY, Some((directory, _))) => directory,
                            (SLOT_FAULTS, Some((_, faults))) => faults,
                            (SLOT_FAULTS, None) => sink,
                            _ => zero,
                        }
                    } else if matches!(kind, RootView::Resource)
                        && (nvrt_shader::emit::SLOT_TLAS_BASE..=nvrt_shader::emit::SLOT_TLAS_MAX).contains(&slot)
                    {
                        let console_va = t
                            .host
                            .ray_queries
                            .tlas_srvs
                            .iter()
                            .find(|&&(tlas_slot, _, _)| tlas_slot == slot)
                            .map_or(0, |&(_, table_slot, table_dword)| {
                                let ts = usize::from(table_slot);
                                let root = &l.draw.roots[r_idx];
                                let table = root.tables.get(ts).copied().unwrap_or(0);
                                if table == 0 {
                                    0
                                } else {
                                    let at = table.wrapping_add(u64::from(table_dword) * 4);
                                    let heap_hint = root.table_loc.get(ts).copied().flatten().map_or(0, |(h, _, _, _)| h as usize);
                                    let src = nova_d3d12x::view::tag_at(at).map(|(s, _)| s).filter(|&s| s != 0).unwrap_or(at);
                                    crate::descriptor::view_address_hint(heap_hint, src)
                                }
                            });
                        crate::hwrt::tlas_gpu_va(l, console_va)
                    } else {
                        let a = l.draw.roots[r_idx].views.get(usize::from(slot)).copied().unwrap_or(0);
                        if a == 0 {
                            COUNTS[6].fetch_add(1, Relaxed);
                            if matches!(kind, RootView::Unordered) { sink } else { zero }
                        } else {
                            let host_va = match l.draw.gpu_va_cache.get(a) {
                                Some(cached) => cached.map(|(va, _)| va),
                                None => {
                                    let resolved = crate::mem::gpu_address(a);
                                    l.draw.gpu_va_cache.insert(a, resolved);
                                    resolved.map(|(va, _)| va)
                                }
                            };
                            match host_va {
                                // D3D12 reads a root constant buffer from its address rounded down to 256: a copy of ours
                                // instead (the console takes 16-byte aligned ones; nvrt-gpu draw.rs `root_view`).
                                // shortcut: 16 KiB of it (Nova takes 64 KiB, cut at the buffer's end).
                                Some(va) if va % 256 != 0 && matches!(kind, RootView::Constants) => {
                                    if let Some(copied) = l.draw.root_cb_cache.get(a) {
                                        copied
                                    } else {
                                        l.draw.root_cb_copies += 1;
                                        let copied = crate::placed::root_constant_copy(a, 16 << 10).unwrap_or(zero);
                                        if copied != zero {
                                            l.draw.root_cb_cache.insert(a, copied);
                                        }
                                        copied
                                    }
                                }
                                Some(va) => va,
                                None if !matches!(kind, RootView::Unordered) => {
                                    crate::placed::cpu_buffer_copy(a, 16 << 10, 256).map_or_else(
                                        || {
                                            COUNTS[6].fetch_add(1, Relaxed);
                                            zero
                                        },
                                        |(_, _, va)| va,
                                    )
                                }
                                None => {
                                    COUNTS[6].fetch_add(1, Relaxed);
                                    sink
                                }
                            }
                        }
                    };
                    let p = param as usize;
                    if p < 32 && va != 0 && l.draw.set_root_views[r_idx][p] == va {
                        continue;
                    }
                    if p < 32 {
                        l.draw.set_root_views[r_idx][p] = va;
                    }
                    match (kind, compute) {
                        (RootView::Constants, false) => l.list.SetGraphicsRootConstantBufferView(param, va),
                        (RootView::Constants, true) => l.list.SetComputeRootConstantBufferView(param, va),
                        (RootView::Resource, false) => l.list.SetGraphicsRootShaderResourceView(param, va),
                        (RootView::Resource, true) => l.list.SetComputeRootShaderResourceView(param, va),
                        (RootView::Unordered, false) => l.list.SetGraphicsRootUnorderedAccessView(param, va),
                        (RootView::Unordered, true) => l.list.SetComputeRootUnorderedAccessView(param, va),
                    }
                }
            }
            if let Some(t) = t_views {
                l.draw.rec_ns[3] += t.elapsed().as_nanos() as u64;
            }
        }
        // Flush all stage texture transitions in a single batched `ResourceBarrier` call per draw/dispatch.
        let t_flush = prof.then(std::time::Instant::now);
        l.states.flush(&l.list);
        if let Some(t) = t_flush {
            l.draw.rec_ns[1] += t.elapsed().as_nanos() as u64;
        }
    }
    dump::bound(l, hp, compute);
    snap::bound(l, hp);
    if !compute && writers_on() {
        for c in l.draw.colour.clone() {
            note_writer(&c, hp);
        }
    }
    if compute && let Some(st) = hp.stages.first() {
        l.recent_compute.rotate_left(1);
        l.recent_compute[3] = st.shader.hash;
        // (Local diagnostic: the last compute stages recorded on any list, for the readback copies' log.)
        if READBACK_LOGS_LEFT.load(Relaxed) > 0 {
            let mut r = RECENT_COMPUTE.lock().unwrap_or_else(|e| e.into_inner());
            if r.last() != Some(&st.shader.hash) {
                if r.len() >= 12 {
                    r.remove(0);
                }
                r.push(st.shader.hash);
            }
        }
    }
    true
}

static RECENT_COMPUTE: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// NOVA_WRITERS=1 (local diagnostic): the pipelines that wrote each host texture (through unordered access, or as a
/// render target), for the readback copies' log: which pass made what the title reads back.
fn writers_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NOVA_WRITERS").is_ok_and(|v| v == "1"))
}

static WRITERS: std::sync::Mutex<Option<std::collections::HashMap<usize, Vec<String>>>> = std::sync::Mutex::new(None);

fn note_writer(tex: &ID3D12Resource, hp: &crate::pso::HostPipeline) {
    if !writers_on() {
        return;
    }
    let Some(st) = hp.stages.last() else {
        return;
    };
    let name = format!("{} {:016x}", st.shader.stage, st.shader.hash);
    snap::note_written(tex);
    note_lit_writer(tex, &name, &st.shader.bytes);
    let mut w = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
    let v = w.get_or_insert_with(Default::default).entry(tex.as_raw() as usize).or_default();
    if v.last() != Some(&name) {
        v.retain(|n| n != &name);
        if v.len() >= 6 {
            v.remove(0);
        }
        v.push(name);
    }
}

/// Every 300th frame, in order, the pipelines that write a large R16G16B16A16_FLOAT texture (the lit scene), with how
/// many binds in a row: which passes make the lit image ("nova writers: the lit target's writers in one frame").
static LIT_WRITERS: std::sync::Mutex<(u64, Vec<(usize, String, u32)>)> = std::sync::Mutex::new((0, Vec::new()));

fn note_lit_writer(tex: &ID3D12Resource, name: &str, bytes: &[u8]) {
    let frame = nova_d3d12x::frame::frames();
    let mut g = LIT_WRITERS.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 != frame {
        if g.0 % 300 == 0 && !g.1.is_empty() {
            let list: Vec<String> = g.1.iter().map(|(t, n, k)| format!("{n} x{k} @{:x}", t & 0xffff)).collect();
            tracing::warn!(target: "nova", frame = g.0, writers = ?list, "nova writers: the lit target's writers in one frame");
        }
        *g = (frame, Vec::new());
    }
    if frame % 300 != 0 {
        return;
    }
    // SAFETY: a live texture.
    let d = unsafe { tex.GetDesc() };
    if d.Format.0 != 10 || d.Width < 1280 {
        return;
    }
    let raw = tex.as_raw() as usize;
    match g.1.last_mut() {
        Some((t, n, k)) if *t == raw && n.starts_with(name) => *k += 1,
        // With Nova's name (BLAKE3), to match the reference's capture ops; hashed once per shader.
        _ => {
            static NAMES: std::sync::Mutex<Option<std::collections::HashMap<String, String>>> = std::sync::Mutex::new(None);
            let full = NAMES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Default::default)
                .entry(name.to_string())
                .or_insert_with(|| format!("{name} Nova {}", dump::NVRT_name(bytes)))
                .clone();
            g.1.push((raw, full, 1));
        }
    }
}

/// A host texture released (present.rs `forget`): its writers go too, so a later texture at the same pointer starts
/// with none.
pub(crate) fn forget_writers(tex: &ID3D12Resource) {
    if writers_on()
        && let Some(w) = WRITERS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        w.remove(&(tex.as_raw() as usize));
    }
}

fn writers_of(tex: &ID3D12Resource) -> Vec<String> {
    WRITERS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|w| w.get(&(tex.as_raw() as usize)).cloned()).unwrap_or_default()
}
static READBACK_LOGS_LEFT: AtomicU64 = AtomicU64::new(24);
