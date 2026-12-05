//! The title's graphics memory on the host (Windows): nova-gpu's XMem (tested in benches t3/t4) over the shared
//! host device. Heaps the CPU maps (GPU upload heaps), reserved buffers with their tiles, PC memory; tile mappings
//! on the one queue the title's lists run on. And the lookup the lists need: a title address â†’ the host GPU address.
//!
//! nvrt-hle's xmem routes its graphics calls here under `NVRT_RENDERER=nova` (XMemVirtualAlloc and the title's
//! VirtualFree on these regions, physical pages, their mappings, DirectStorage's writes into pages).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use nova_gpu::memory::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Memory::{
    MEM_RELEASE as W_RELEASE, MEM_RESERVE as W_RESERVE, PAGE_NOACCESS,
    VirtualAlloc, VirtualFree,
};

use crate::present::gpu;

const TILE: u64 = 64 << 10;
/// Maximum bytes per host reserved buffer slice (2 GiB, safely below D3D12's 4 GiB per-resource buffer view limit so
/// views anywhere in the 16 GiB GPU-only reservation succeed).
const RESERVED_SLICE: u64 = 2 << 30;
const RESERVED_SLICE_TILES: u32 = (RESERVED_SLICE / TILE) as u32;

enum Blk {
    /// A heap with a buffer over it; `gpu_va`: cached GPU virtual address; `ptr`: where the CPU maps it.
    Heap { _heap: ID3D12Heap, buf: ID3D12Resource, gpu_va: u64, ptr: Option<*mut u8> },
    /// Reserved buffer slices `(res, gpu_va, width)` (each <= 2 GiB), and the CPU reservation holding the title's addresses.
    Reserved { slices: Vec<(ID3D12Resource, u64, u64)>, va: *mut c_void },
    /// PC memory.
    Ram { va: *mut c_void },
    /// Address space for pages of pools (a placeholder, split into 64 KB pieces as pages are shown).
    Placeholder { va: *mut c_void, len: u64 },
    /// A pagefile section of pages, and the host's own view of it whole.
    Pool { section: ws::Foundation::HANDLE, view: *mut c_void },
}

/// Raw Win32 (windows-sys) for placeholders and views: the calls Nova's xmem makes for its physical pages.
mod ws {
    pub use windows_sys::Win32::Foundation;
    pub use windows_sys::Win32::System::Memory::*;
    pub use windows_sys::Win32::System::Threading::GetCurrentProcess;
}

/// VirtualFree's MEM_COALESCE_PLACEHOLDERS (0x1; not in windows-sys 0.61).
const MEM_COALESCE_PLACEHOLDERS_W: u32 = 0x1;

/// Where the nova puts the title's memory: from 4 GB to 40 bits, as Nova's xmem (`address_range`, decision
/// 0001). The console's GPU addresses have 40 bits; the title's ray-tracing builder refuses a destination above
/// ("DestAccelerationStructureData can not have more than 40b of address set").
const LOWEST: u64 = 1 << 32;
const HIGHEST: u64 = (1 << 40) - 1;

/// Address space of ours: at `at` if given (the title chose it), else between [`LOWEST`] and [`HIGHEST`].
/// SAFETY: plain reservation or commit of new memory.
unsafe fn low_alloc(at: Option<u64>, bytes: u64, kind: u32, protect: u32) -> *mut c_void {
    unsafe {
        let p = ws::GetCurrentProcess();
        if let Some(a) = at {
            let got = ws::VirtualAlloc2(p, a as *const c_void, bytes as usize, kind, protect, std::ptr::null_mut(), 0);
            if !got.is_null() {
                return got;
            }
        }
        let mut req = ws::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: LOWEST as *mut c_void,
            HighestEndingAddress: HIGHEST as *mut c_void,
            Alignment: 0,
        };
        let mut param: ws::MEM_EXTENDED_PARAMETER = std::mem::zeroed();
        param.Anonymous1._bitfield = ws::MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&raw mut req).cast();
        ws::VirtualAlloc2(p, std::ptr::null(), bytes as usize, kind, protect, &mut param, 1)
    }
}

/// Runs `f` (which makes the driver choose a CPU address: a GPU upload heap's Map) with every free hole of address
/// space above 40 bits reserved, so the driver can only choose below; the holes are free again after.
/// Taken for writing while [`below_40_bits`] holds the address space above 40 bits, for reading by everything else that
/// makes the driver allocate (pipelines, textures, descriptor heaps, command lists): the driver's own allocations must
/// not happen while that space is held (8 pipeline threads made pipelines during the loads' heap mappings from the
/// build of 20:11 on, and the device went in the first submissions of every run since).
static VA: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// For the driver's allocations outside [`below_40_bits`] (call after `gpu()`: the device is made inside it).
pub(crate) fn driver_allocates() -> std::sync::RwLockReadGuard<'static, ()> {
    VA.read().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn below_40_bits<T>(f: impl FnOnce() -> T) -> T {
    let _only_us = VA.write().unwrap_or_else(|e| e.into_inner());
    let mut held: Vec<*mut c_void> = Vec::new();
    let mut at: u64 = 1 << 40;
    // SAFETY: queries, and reservations of free address space of ours released below.
    unsafe {
        let mut info: ws::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        while at < 0x7fff_ffff_0000
            && ws::VirtualQuery(at as *const c_void, &mut info, size_of::<ws::MEMORY_BASIC_INFORMATION>()) != 0
        {
            let base = info.BaseAddress as u64;
            let end = base + info.RegionSize as u64;
            if info.State == ws::MEM_FREE {
                let start = base.next_multiple_of(TILE);
                let len = end.saturating_sub(start) & !(TILE - 1);
                if len > 0 {
                    let r = VirtualAlloc(Some(start as *const c_void), len as usize, W_RESERVE, PAGE_NOACCESS);
                    if !r.is_null() {
                        held.push(r);
                    }
                }
            }
            at = end.max(at + 0x1000);
        }
    }
    let r = f();
    for h in held {
        // SAFETY: reservations made above.
        let _ = unsafe { VirtualFree(h, 0, W_RELEASE) };
    }
    r
}

/// NOVA_ALL_RAM=1 (test): memory the CPU maps lives in PC memory instead of card memory (the GPU reads none of it
/// while the nova draws nothing): measures what CPU reads across the bus cost the title.
fn all_ram() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("NOVA_ALL_RAM").is_ok_and(|v| v == "1");
        if on {
            tracing::warn!(target: "nova", "nova memory: NOVA_ALL_RAM=1: card memory the CPU maps is PC memory (test)");
        }
        on
    })
}

fn warn_high(what: &str, at: u64) {
    if at > HIGHEST {
        static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::warn!(target: "nova", at = format_args!("{at:#x}"), "nova memory: {what} above 40 bits");
        }
    }
}

pub struct CardHost {
    next: u32,
    blocks: HashMap<BlockId, Blk>,
    pub tile_calls: u64,
    /// PC memory pools made, and views of their pages shown now.
    pub pools: u64,
    pub views: i64,
}

// SAFETY: D3D12 objects are free-threaded; the pointers are addresses of memory of ours. Used under the RwLock.
unsafe impl Send for CardHost {}
unsafe impl Sync for CardHost {}

fn err(e: windows::core::Error) -> HostError {
    HostError(format!("{e}"))
}

fn buffer_desc(bytes: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

impl CardHost {
    fn id(&mut self) -> BlockId {
        self.next += 1;
        BlockId(self.next)
    }

    fn heap(&mut self, bytes: u64, kind: D3D12_HEAP_TYPE, cpu: bool) -> Result<HostBlock, HostError> {
        self.heap_with(bytes, D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, cpu)
    }

    fn heap_with(&mut self, bytes: u64, properties: D3D12_HEAP_PROPERTIES, cpu: bool) -> Result<HostBlock, HostError> {
        let g = gpu().ok_or_else(|| HostError("no host device".into()))?;
        let bytes = bytes.next_multiple_of(TILE);
        // SAFETY: plain creation; the buffer stays mapped for good (the title's memory).
        below_40_bits(|| unsafe {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: bytes,
                Properties: properties,
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            g.device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut heap).map_err(err)?;
            let heap = heap.ok_or_else(|| HostError("no heap".into()))?;
            let mut buf: Option<ID3D12Resource> = None;
            g.device
                .CreatePlacedResource(&heap, 0, &buffer_desc(bytes), D3D12_RESOURCE_STATE_COMMON, None, &mut buf)
                .map_err(err)?;
            let buf = buf.ok_or_else(|| HostError("no buffer".into()))?;
            let ptr = if cpu {
                let mut data = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut data)).map_err(err)?;
                Some(data.cast::<u8>())
            } else {
                None
            };
            let gpu_va = buf.GetGPUVirtualAddress();
            let id = self.id();
            let at = ptr.map_or(0, |p| p as u64);
            warn_high("a heap the CPU maps", at);
            self.blocks.insert(id, Blk::Heap { _heap: heap, buf, gpu_va, ptr });
            Ok(HostBlock { id, at, bytes })
        })
    }

    /// Zero-COM-call GPU virtual address lookup returning `(gpu_va, room, span_start, span_end, span_gpu_base)`
    /// so `mem::gpu_address()` can cache the linear `(span_start..span_end) -> span_gpu_base` mapping thread-locally.
    fn gpu_va_span(
        &self,
        id: BlockId,
        at: u64,
        offset: u64,
        region_start: u64,
        region_end: u64,
    ) -> Option<(u64, u64, u64, u64, u64)> {
        match self.blocks.get(&id)? {
            Blk::Heap { gpu_va, .. } => {
                let va = gpu_va + offset;
                let room = region_end.saturating_sub(at);
                let base_gpu = va - (at - region_start);
                Some((va, room, region_start, region_end, base_gpu))
            }
            Blk::Reserved { slices, .. } => {
                let idx = (offset / RESERVED_SLICE) as usize;
                let local = offset % RESERVED_SLICE;
                let &(_, gpu_va, width) = slices.get(idx)?;
                let slice_room = width.saturating_sub(local);
                let room = region_end.saturating_sub(at).min(slice_room);
                let slice_va_start = at - local;
                let span_start = slice_va_start.max(region_start);
                let span_end = at.saturating_add(room);
                let base_gpu = gpu_va + (span_start - slice_va_start);
                Some((gpu_va + local, room, span_start, span_end, base_gpu))
            }
            Blk::Ram { .. } | Blk::Placeholder { .. } | Blk::Pool { .. } => None,
        }
    }

    /// The host resource of a block at `offset`, returning `(res, local_offset, room, span_start, span_end, base_local)`
    /// so `mem::buffer_at()` can cache the linear `(span_start..span_end) -> (base_local, res)` mapping thread-locally.
    fn resource_span(
        &self,
        id: BlockId,
        at: u64,
        offset: u64,
        region_start: u64,
        region_end: u64,
    ) -> Option<(ID3D12Resource, u64, u64, u64, u64, u64)> {
        match self.blocks.get(&id)? {
            Blk::Heap { buf, .. } => {
                let room = region_end.saturating_sub(at);
                let base_local = offset.saturating_sub(at - region_start);
                Some((buf.clone(), offset, room, region_start, region_end, base_local))
            }
            Blk::Reserved { slices, .. } => {
                let idx = (offset / RESERVED_SLICE) as usize;
                let local = offset % RESERVED_SLICE;
                let (r, _, width) = slices.get(idx)?;
                let slice_room = width.saturating_sub(local);
                let room = region_end.saturating_sub(at).min(slice_room);
                let slice_va_start = at - local;
                let span_start = slice_va_start.max(region_start);
                let span_end = at.saturating_add(room);
                let base_local = span_start - slice_va_start;
                Some((r.clone(), local, room, span_start, span_end, base_local))
            }
            Blk::Ram { .. } | Blk::Placeholder { .. } | Blk::Pool { .. } => None,
        }
    }

    fn l0_write_back() -> D3D12_HEAP_PROPERTIES {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        }
    }

    /// Tries a `GPU_UPLOAD` (ReBAR/SAM) heap first, falling back to `CUSTOM / WRITE_BACK / L0` when the adapter or
    /// BIOS does not support `D3D12_HEAP_TYPE_GPU_UPLOAD` (fixes `E_INVALIDARG 0x80070057` on AMD/NVIDIA without ReBAR).
    fn gpu_upload_or_l0(&mut self, bytes: u64, cpu: bool) -> Result<HostBlock, HostError> {
        match self.heap(bytes, D3D12_HEAP_TYPE_GPU_UPLOAD, cpu) {
            Ok(b) => Ok(b),
            Err(first_err) => {
                static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(
                        target: "nova",
                        mb = bytes >> 20,
                        error = ?first_err,
                        "nova memory: GPU_UPLOAD heap failed; falling back to CUSTOM/WRITE_BACK/L0"
                    );
                }
                self.heap_with(bytes, Self::l0_write_back(), cpu)
            }
        }
    }
}

impl Host for CardHost {
    fn card_mapped(&mut self, bytes: u64, low: bool) -> Result<HostBlock, HostError> {
        if all_ram() {
            return self.ram(None, bytes.next_multiple_of(TILE), low);
        }
        self.gpu_upload_or_l0(bytes, true)
    }

    fn cpu_cached(&mut self, bytes: u64, low: bool) -> Result<HostBlock, HostError> {
        if all_ram() {
            return self.ram(None, bytes.next_multiple_of(TILE), low);
        }
        if std::env::var("NOVA_CACHED_ARENA").is_ok_and(|v| v == "0") {
            return self.gpu_upload_or_l0(bytes, true);
        }
        let b = self.heap_with(bytes, Self::l0_write_back(), true);
        tracing::warn!(target: "nova", mb = bytes >> 20, ok = b.is_ok(), "nova memory: a graphics placeholder in PC memory the GPU reads (CUSTOM, WRITE_BACK, L0)");
        b
    }

    fn card_reserved(&mut self, at: Option<u64>, bytes: u64) -> Result<HostBlock, HostError> {
        let g = gpu().ok_or_else(|| HostError("no host device".into()))?;
        let bytes = bytes.next_multiple_of(TILE);
        // SAFETY: plain creation; the reservation (no CPU access) is released in `release`.
        unsafe {
            let mut slices = Vec::new();
            let mut rem = bytes;
            while rem > 0 {
                let len = rem.min(RESERVED_SLICE);
                let mut res: Option<ID3D12Resource> = None;
                g.device
                    .CreateReservedResource(&buffer_desc(len), D3D12_RESOURCE_STATE_COMMON, None, &mut res)
                    .map_err(err)?;
                let r = res.ok_or_else(|| HostError("no reserved buffer".into()))?;
                let gpu_va = r.GetGPUVirtualAddress();
                slices.push((r, gpu_va, len));
                rem -= len;
            }
            let va = low_alloc(at, bytes, ws::MEM_RESERVE, ws::PAGE_NOACCESS);
            warn_high("a GPU-only reservation", va as u64);
            if va.is_null() {
                return Err(HostError("no address space for a GPU-only reservation".into()));
            }
            let id = self.id();
            self.blocks.insert(id, Blk::Reserved { slices, va });
            Ok(HostBlock { id, at: va as u64, bytes })
        }
    }

    fn page_heap(&mut self, tiles: u32, cpu_view: bool) -> Result<HostBlock, HostError> {
        if cpu_view && all_ram() {
            return self.ram(None, u64::from(tiles) * TILE, false);
        }
        let bytes = u64::from(tiles) * TILE;
        if cpu_view {
            static L0: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *L0.get_or_init(|| std::env::var("NOVA_MIRRORS_L0").is_ok_and(|v| v == "1")) {
                return self.heap_with(bytes, Self::l0_write_back(), true);
            }
            self.gpu_upload_or_l0(bytes, true)
        } else {
            self.heap(bytes, D3D12_HEAP_TYPE_DEFAULT, false)
        }
    }

    fn ram(&mut self, at: Option<u64>, bytes: u64, _low: bool) -> Result<HostBlock, HostError> {
        // SAFETY: new memory of ours, released in `release`.
        let va = unsafe { low_alloc(at, bytes, ws::MEM_RESERVE | ws::MEM_COMMIT, ws::PAGE_READWRITE) };
        warn_high("PC memory", va as u64);
        if va.is_null() {
            return Err(HostError("VirtualAlloc of PC memory refused".into()));
        }
        let id = self.id();
        self.blocks.insert(id, Blk::Ram { va });
        Ok(HostBlock { id, at: va as u64, bytes })
    }

    fn ram_reserved(&mut self, at: Option<u64>, bytes: u64, _low: bool) -> Result<HostBlock, HostError> {
        let bytes = bytes.next_multiple_of(TILE);
        // SAFETY: new address space of ours (no memory), released in `release`.
        let va = unsafe { low_alloc(at, bytes, ws::MEM_RESERVE | ws::MEM_RESERVE_PLACEHOLDER, ws::PAGE_NOACCESS) };
        warn_high("a placeholder", va as u64);
        if va.is_null() {
            return Err(HostError(format!("placeholder of {} MB refused: {}", bytes >> 20, std::io::Error::last_os_error())));
        }
        let id = self.id();
        self.blocks.insert(id, Blk::Placeholder { va, len: bytes });
        Ok(HostBlock { id, at: va as u64, bytes })
    }

    fn ram_pool(&mut self, pages: u32) -> Result<HostBlock, HostError> {
        let bytes = u64::from(pages) * TILE;
        // SAFETY: a new pagefile section and a view of it of ours, kept for good (the title's pages).
        unsafe {
            let section = ws::CreateFileMappingW(
                ws::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                ws::PAGE_READWRITE | ws::SEC_COMMIT,
                (bytes >> 32) as u32,
                bytes as u32,
                std::ptr::null(),
            );
            if section.is_null() {
                return Err(HostError(format!("section of {} MB refused: {}", bytes >> 20, std::io::Error::last_os_error())));
            }
            let view = ws::MapViewOfFile3(
                section,
                ws::GetCurrentProcess(),
                std::ptr::null(),
                0,
                bytes as usize,
                0,
                ws::PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            if view.Value.is_null() {
                let e = std::io::Error::last_os_error();
                ws::Foundation::CloseHandle(section);
                return Err(HostError(format!("view of a section refused: {e}")));
            }
            let id = self.id();
            self.blocks.insert(id, Blk::Pool { section, view: view.Value });
            self.pools += 1;
            Ok(HostBlock { id, at: view.Value as u64, bytes })
        }
    }

    fn show_ram(&mut self, pool: BlockId, slot: u32, at: u64) -> Result<(), HostError> {
        let Some(Blk::Pool { section, .. }) = self.blocks.get(&pool) else {
            return Err(HostError("no such pool".into()));
        };
        let base = at as *mut c_void;
        // SAFETY: `at` is a 64 KB piece of a placeholder of ours (the title's mappable PC memory); the section page
        // is ours. Splitting fails harmlessly when the piece already is a placeholder of its own.
        unsafe {
            let p = ws::GetCurrentProcess();
            let map = || {
                ws::MapViewOfFile3(
                    *section,
                    p,
                    base,
                    u64::from(slot) * TILE,
                    TILE as usize,
                    ws::MEM_REPLACE_PLACEHOLDER,
                    ws::PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            let mut view = map();
            if view.Value != base {
                ws::VirtualFree(base, TILE as usize, ws::MEM_RELEASE | ws::MEM_PRESERVE_PLACEHOLDER);
                view = map();
            }
            if view.Value != base {
                return Err(HostError(format!("view at {at:#x} refused: {}", std::io::Error::last_os_error())));
            }
        }
        self.views += 1;
        Ok(())
    }

    fn hide_ram(&mut self, at: u64) {
        // SAFETY: a view we mapped over a placeholder piece; it becomes that piece again.
        let ok = unsafe {
            ws::UnmapViewOfFile2(
                ws::GetCurrentProcess(),
                ws::MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void },
                ws::MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if ok != 0 {
            self.views -= 1;
        }
    }

    fn release(&mut self, block: BlockId) {
        match self.blocks.remove(&block) {
            Some(Blk::Reserved { va, .. } | Blk::Ram { va }) => {
                // SAFETY: reservations of ours.
                let _ = unsafe { VirtualFree(va, 0, W_RELEASE) };
            }
            Some(Blk::Placeholder { va, len }) => {
                // SAFETY: address space of ours whose views are gone (XMem hides them first): its pieces merged back
                // into one placeholder, then released.
                unsafe {
                    ws::VirtualFree(va, len as usize, ws::MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS_W);
                    ws::VirtualFree(va, 0, ws::MEM_RELEASE);
                }
            }
            // (Pools stay: their pages keep their bytes; a page freed gives its slot again.)
            Some(b @ Blk::Pool { .. }) => {
                self.blocks.insert(block, b);
            }
            _ => {}
        }
    }

    fn map_tiles(&mut self, reserved: BlockId, runs: &[TileRun]) {
        let Some(g) = gpu() else {
            return;
        };
        let Some(Blk::Reserved { slices, .. }) = self.blocks.get(&reserved) else {
            return;
        };
        let slices: Vec<ID3D12Resource> = slices.iter().map(|(r, ..)| r.clone()).collect();
        // Split runs across 2 GiB slice boundaries, then group by (slice_idx, source heap).
        let mut by_slice_heap: Vec<(usize, BlockId, Vec<TileRun>)> = Vec::new();
        let mut nulls: Vec<(usize, TileRun)> = Vec::new();
        for &r in runs {
            let mut dest = r.dest;
            let mut rem = r.count;
            let mut src_off = 0u32;
            while rem > 0 {
                let sidx = (dest / RESERVED_SLICE_TILES) as usize;
                if sidx >= slices.len() {
                    break;
                }
                let local_dest = dest % RESERVED_SLICE_TILES;
                let take = rem.min(RESERVED_SLICE_TILES - local_dest);
                let part = TileRun {
                    dest: local_dest,
                    count: take,
                    src: r.src.map(|(b, t)| (b, t + src_off)),
                };
                match part.src {
                    Some((b, _)) => match by_slice_heap.iter_mut().find(|e| e.0 == sidx && e.1 == b) {
                        Some(e) => e.2.push(part),
                        None => by_slice_heap.push((sidx, b, vec![part])),
                    },
                    None => nulls.push((sidx, part)),
                }
                dest += take;
                rem -= take;
                src_off += take;
            }
        }
        for (sidx, part) in nulls {
            if let Some(e) = by_slice_heap.iter_mut().find(|e| e.0 == sidx) {
                e.2.push(part);
            } else if let Some((&b, _)) = self.blocks.iter().find(|(_, v)| matches!(v, Blk::Heap { .. })) {
                by_slice_heap.push((sidx, b, vec![part]));
            }
        }
        for (sidx, b, rs) in &by_slice_heap {
            let Some(Blk::Heap { _heap: heap, .. }) = self.blocks.get(b) else {
                continue;
            };
            let res = &slices[*sidx];
            let (mut coords, mut sizes, mut flags, mut starts, mut counts) = (vec![], vec![], vec![], vec![], vec![]);
            for r in rs {
                coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: r.dest, Y: 0, Z: 0, Subresource: 0 });
                sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: r.count, ..Default::default() });
                match r.src {
                    Some((_, tile)) => {
                        flags.push(D3D12_TILE_RANGE_FLAG_NONE);
                        starts.push(tile);
                    }
                    None => {
                        flags.push(D3D12_TILE_RANGE_FLAG_NULL);
                        starts.push(0);
                    }
                }
                counts.push(r.count);
            }
            let n = rs.len() as u32;
            // SAFETY: five arrays of `n`, alive for the call; regions inside the reserved buffer slice, ranges inside
            // the heap. On the queue the title's lists run on: in their order.
            unsafe {
                g.queue.UpdateTileMappings(
                    res,
                    n,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    heap,
                    n,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            self.tile_calls += 1;
        }
    }

    fn copy_to_tile(&mut self, block: BlockId, tile: u32, from: u64) {
        let dense = MIRROR_DENSE.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(sample) = self.copy_tile_sampled(block, tile, from, dense, |_| {}) {
            record_mirror_hash_value(from, sample);
        }
    }
}

impl CardHost {
    /// Copies one 64 KiB CPU-RAM page into `block:tile` through a 4 KiB stack snapshot, returning
    /// the sampled hash over the bytes written to the tile. The submitting texture path can also
    /// hash each snapshot to deduplicate later detiles.
    fn copy_tile_sampled(
        &self,
        block: BlockId,
        tile: u32,
        from: u64,
        dense: bool,
        observe_chunk: impl FnMut(&[u8]),
    ) -> Option<u64> {
        let dst = match self.blocks.get(&block)? {
            Blk::Ram { va } => {
                // SAFETY: `tile` is inside our RAM block.
                unsafe { va.cast::<u8>().add(tile as usize * TILE as usize) }
            }
            Blk::Heap { ptr: Some(p), .. } => {
                // SAFETY: `tile` is inside the persistently mapped mirror heap.
                unsafe { p.add(tile as usize * TILE as usize) }
            }
            _ => return None,
        };
        // SAFETY: `from` is a committed 64 KiB `Blk::Pool` page; `dst` is a 64 KiB tile.
        Some(unsafe { copy_page_sampled(from as *const u8, dst, dense, observe_chunk) })
    }
}

/// Four-lane 128-bit streaming hasher covering every byte of a page or buffer (no stride blind spots).
pub(crate) struct FullHasher {
    h0: u64,
    h1: u64,
    h2: u64,
    h3: u64,
    len: u64,
}

impl FullHasher {
    pub(crate) fn new() -> Self {
        Self {
            h0: 0x243f_6a88_85a3_08d3,
            h1: 0x1319_8a2e_0370_7344,
            h2: 0xa409_3822_299f_31d0,
            h3: 0x082e_fa98_ec4e_6c89,
            len: 0,
        }
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        self.len = self.len.wrapping_add(bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(32);
        for c in &mut chunks {
            let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
            let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
            let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
            let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
            self.h0 = (self.h0 ^ w0).wrapping_mul(0x9e37_79b1_85eb_ca87).rotate_left(27);
            self.h1 = (self.h1 ^ w1).wrapping_mul(0xc2b2_ae3d_27d4_eb4f).rotate_left(31);
            self.h2 = (self.h2 ^ w2).wrapping_mul(0x1656_67b1_9e37_79f9).rotate_left(29);
            self.h3 = (self.h3 ^ w3).wrapping_mul(0x85eb_ca77_c2b2_ae63).rotate_left(33);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 32];
            tail[..rem.len()].copy_from_slice(rem);
            let w0 = u64::from_le_bytes(tail[0..8].try_into().unwrap());
            let w1 = u64::from_le_bytes(tail[8..16].try_into().unwrap());
            let w2 = u64::from_le_bytes(tail[16..24].try_into().unwrap());
            let w3 = u64::from_le_bytes(tail[24..32].try_into().unwrap());
            self.h0 = (self.h0 ^ w0 ^ (rem.len() as u64)).wrapping_mul(0x9e37_79b1_85eb_ca87).rotate_left(27);
            self.h1 = (self.h1 ^ w1).wrapping_mul(0xc2b2_ae3d_27d4_eb4f).rotate_left(31);
            self.h2 = (self.h2 ^ w2).wrapping_mul(0x1656_67b1_9e37_79f9).rotate_left(29);
            self.h3 = (self.h3 ^ w3).wrapping_mul(0x85eb_ca77_c2b2_ae63).rotate_left(33);
        }
    }

    pub(crate) fn finish(self) -> u128 {
        let mix = |mut x: u64| {
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^ (x >> 33)
        };
        let lo = mix(self.h0 ^ self.h2.rotate_left(19) ^ self.len);
        let hi = mix(self.h1 ^ self.h3.rotate_left(23) ^ self.len.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        u128::from(lo) | (u128::from(hi) << 64)
    }
}

/// Full-page 128-bit hash of a 64 KiB committed `Blk::Pool` page (every byte covered).
/// SAFETY: `at..at + 64 KiB` must be readable committed memory.
unsafe fn full_page_hash(at: u64) -> u128 {
    // SAFETY: caller guarantees `at..at + 65536` is readable.
    let slice = unsafe { std::slice::from_raw_parts(at as *const u8, TILE as usize) };
    let mut hasher = FullHasher::new();
    hasher.update(slice);
    hasher.finish()
}

/// Single-pass 64 KiB page copy through a 4 KiB L1-resident stack buffer.
/// Hashes the sparse/dense sample from the exact bytes written to `dst`. The optional work
/// performed on each chunk sees the same snapshot used for the copy.
/// SAFETY: `src` and `dst` must be valid, non-overlapping 64 KiB regions.
unsafe fn copy_page_sampled(src: *const u8, dst: *mut u8, dense: bool, mut observe_chunk: impl FnMut(&[u8])) -> u64 {
    const CHUNK: usize = 4096;
    let mut buf = [0u8; CHUNK];
    let mut s_h = 0xcbf2_9ce4_8422_2325u64;
    let mut s_h2 = 0x8422_2325_cbf2_9ce4u64;
    let mut off = 0usize;
    while off < TILE as usize {
        // SAFETY: `off + CHUNK <= 65536`, non-overlapping `src` and `dst`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(off), buf.as_mut_ptr(), CHUNK);
        }
        observe_chunk(&buf);
        if dense {
            let mut inner = 0usize;
            while inner < CHUNK {
                let w0 = u64::from_le_bytes(buf[inner..inner + 8].try_into().unwrap());
                let w1 = u64::from_le_bytes(buf[inner + 128..inner + 136].try_into().unwrap());
                s_h = (s_h ^ w0).wrapping_mul(0x0000_0100_0000_01b3);
                s_h2 = (s_h2 ^ w1).wrapping_mul(0x0000_0100_0000_01b3);
                inner += 256;
            }
        } else if off % 16384 == 0 {
            let w = u64::from_le_bytes(buf[0..8].try_into().unwrap());
            s_h = (s_h ^ w).wrapping_mul(0x0000_0100_0000_01b3);
        }
        // SAFETY: `off + CHUNK <= 65536`.
        unsafe {
            std::ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(off), CHUNK);
        }
        off += CHUNK;
    }
    if dense { s_h ^ s_h2.rotate_left(17) } else { s_h }
}

/// Page hash across a 64 KiB `Blk::Pool` page.
/// The dense sample hashes two `u64` per 256 bytes. The sparse sample hashes four words
/// over the page (one per 16 KiB). Submission-time consumers that need exact byte change
/// detection use `full_page_hash`.
/// SAFETY: `at` is always inside a live `Blk::Pool` view (`MapViewOfFile3`, `SEC_COMMIT | PAGE_READWRITE`),
/// which stays mapped for the lifetime of the process.
fn sample_page_hash(at: u64, dense: bool) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let p = at as *const u8;
    // SAFETY: `at..at + 64 KiB` is a committed pool page.
    unsafe {
        if dense {
            let mut h2 = 0x8422_2325_cbf2_9ce4u64;
            let mut off = 0usize;
            while off < 65536 {
                let w0 = p.add(off).cast::<u64>().read_unaligned();
                let w1 = p.add(off + 128).cast::<u64>().read_unaligned();
                h = (h ^ w0).wrapping_mul(0x0000_0100_0000_01b3);
                h2 = (h2 ^ w1).wrapping_mul(0x0000_0100_0000_01b3);
                off += 256;
            }
            h ^ h2.rotate_left(17)
        } else {
            for k in 0..4usize {
                let w = p.add(k * 16384).cast::<u64>().read_unaligned();
                h ^= w;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }
    }
}

struct MirrorScanState {
    shard: usize,
    offset: usize,
    epoch: u64,
    dense: bool,
    cached: Vec<(u64, u64, BlockId, u32, bool)>,
}

static MIRROR_HASHES: Mutex<Option<crate::states::FastMap<u64, u64>>> = Mutex::new(None);
static MIRROR_SCAN: Mutex<MirrorScanState> = Mutex::new(MirrorScanState {
    shard: 0,
    offset: 0,
    epoch: u64::MAX,
    dense: true,
    cached: Vec::new(),
});
static MIRROR_DENSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static MIRROR_DIRTY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MIRROR_CPU: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAPPING_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static REGION_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIRTY_HINT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Monotonic epoch bumped whenever physical page mappings or allocations change (O(1) remap check).
pub fn mapping_epoch() -> u64 {
    MAPPING_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

fn record_mirror_hash_value(at: u64, h: u64) {
    let mut m = MIRROR_HASHES.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(crate::states::FastMap::default).insert(at, h);
}

/// Outcome of synchronizing the CPU-RAM mirrored pages of a placed texture before detile/submission.
pub struct MirrorSyncResult {
    /// True if at least one page in the ordered page list currently has a GPU mirror tile.
    pub any_mirrored: bool,
    /// True if any mirrored page was copied (or its slot layout changed relative to `prev_hashes`).
    pub changed: bool,
    /// Full-page 128-bit digests aligned 1:1 with `mapped_pages` (only populated when `any_mirrored`).
    pub hashes: Vec<Option<u128>>,
}

/// Synchronizes CPU-RAM mirrored pages for a placed texture about to be detiled/consumed.
///
/// - Inspects all 65,536 bytes of each mirrored page outside the `MEM` write lock so no byte change falls between
///   sample points.
/// - Invokes `wait_in_flight` before overwriting any mirror tile in place so an in-flight GPU detile never reads
///   torn bytes.
/// - Copies only changed/dirty pages in a single 4 KiB-buffered pass and returns the exact hashes of the bytes
///   actually copied to the mirror tiles.
pub fn sync_mirror_pages(
    mapped_pages: &[Option<u64>],
    prev_hashes: &[Option<u128>],
    wait_in_flight: impl FnOnce(),
) -> MirrorSyncResult {
    let mode = mirrors_mode();
    if mapped_pages.is_empty() {
        return MirrorSyncResult { any_mirrored: false, changed: false, hashes: Vec::new() };
    }
    let entries: Vec<Option<(u64, u64, BlockId, u32, bool)>> = with_read(|x| {
        mapped_pages
            .iter()
            .map(|opt| opt.and_then(|page| x.mirror_info(page).map(|(at, blk, tile, dirty)| (page, at, blk, tile, dirty))))
            .collect()
    });
    let any_mirrored = entries.iter().any(Option::is_some);
    if !any_mirrored {
        return MirrorSyncResult { any_mirrored: false, changed: false, hashes: Vec::new() };
    }
    if mode == 0 {
        return MirrorSyncResult { any_mirrored: true, changed: false, hashes: prev_hashes.to_vec() };
    }
    let mut hashes: Vec<Option<u128>> = vec![None; mapped_pages.len()];
    let mut due: Vec<(usize, u64, u64, BlockId, u32)> = Vec::new();
    let mut shape_changed = prev_hashes.len() != mapped_pages.len();
    for (idx, entry) in entries.iter().enumerate() {
        match *entry {
            None => {
                if prev_hashes.get(idx).copied().flatten().is_some() {
                    shape_changed = true;
                }
            }
            Some((page, at, block, tile, is_dirty)) => {
                if is_dirty {
                    due.push((idx, page, at, block, tile));
                } else if mode >= 2 {
                    // When no prior digest exists for this slot (e.g. first detile of a newly streamed texture),
                    // skip the wasted pre-copy full_page_hash and go straight to the single-pass copy+hash.
                    if let Some(prev) = prev_hashes.get(idx).copied().flatten() {
                        // SAFETY: `at` is inside a permanent committed `Blk::Pool` view.
                        let now = unsafe { full_page_hash(at) };
                        if prev != now {
                            due.push((idx, page, at, block, tile));
                        } else {
                            hashes[idx] = Some(now);
                        }
                    } else {
                        due.push((idx, page, at, block, tile));
                    }
                } else {
                    hashes[idx] = prev_hashes.get(idx).copied().flatten();
                }
            }
        }
    }
    if due.is_empty() {
        return MirrorSyncResult { any_mirrored: true, changed: shape_changed, hashes };
    }
    wait_in_flight();
    let dense = MIRROR_DENSE.load(std::sync::atomic::Ordering::Relaxed);
    let copied = with(|x| {
        x.copy_validated_mirrors(&due, |host, block, tile, at| {
            let mut full = FullHasher::new();
            host.copy_tile_sampled(block, tile, at, dense, |bytes| full.update(bytes))
                .map(|sample| (at, full.finish(), sample))
        })
    });
    let mut updated_samples: Vec<(u64, u64)> = Vec::with_capacity(copied.len());
    let mut copied_count = 0u64;
    for (idx, _page, res) in copied {
        if let Some((at, full, sample)) = res {
            hashes[idx] = Some(full);
            updated_samples.push((at, sample));
            copied_count += 1;
        }
    }
    if !updated_samples.is_empty() {
        MIRROR_CPU.fetch_add(copied_count, std::sync::atomic::Ordering::Relaxed);
        let mut m = MIRROR_HASHES.lock().unwrap_or_else(|e| e.into_inner());
        let map = m.get_or_insert_with(crate::states::FastMap::default);
        for (at, sample) in updated_samples {
            map.insert(at, sample);
        }
    }
    MirrorSyncResult { any_mirrored: true, changed: copied_count > 0 || shape_changed, hashes }
}

/// NOVA_MIRRORS: which mirror refreshes run. `all` (the default): DirectStorage-dirty pages and the CPU scan;
/// `dirty`: only DirectStorage-dirty pages; `off`: neither (mirrors are copied once, when mapped).
fn mirrors_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let m = match std::env::var("NOVA_MIRRORS").as_deref() {
            Ok("off") | Ok("0") => 0,
            Ok("dirty") | Ok("1") => 1,
            _ => 2, // "all", "2", or default
        };
        tracing::warn!(target: "nova", mode = m, "nova memory: NOVA_MIRRORS (0 off, 1 dirty, 2 all)");
        m
    })
}

/// O(dirty) refresh of mirrored pages written by DirectStorage (`write_physical`) after they were mapped into `V`.
pub fn refresh_dirty_mirrors() -> u64 {
    if mirrors_mode() == 0 || !DIRTY_HINT.load(std::sync::atomic::Ordering::Acquire) {
        return 0;
    }
    let n = with(|x| {
        let n = x.refresh_dirty_mirrors();
        DIRTY_HINT.store(false, std::sync::atomic::Ordering::Release);
        n
    });
    if n > 0 {
        MIRROR_DIRTY.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    n
}

/// Current number of CPU-mirrored physical pages (O(1) read lock).
pub fn mirrored_page_count() -> u64 {
    MEM.read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |x| x.report.mirrored_pages)
}

/// Targeted O(`pages.len()`) refresh of mirrored pages for a texture about to be detiled, so CPU-decoded video
/// planes and UI atlases in mirrored PC-RAM always reach their GPU mirror tiles in the exact frame they are drawn.
pub fn refresh_mirrors_for_pages(pages: &[u64]) -> u64 {
    if mirrors_mode() == 0 || pages.is_empty() {
        return 0;
    }
    let n = with(|x| x.refresh_mirrors_for_pages(pages));
    if n > 0 {
        MIRROR_CPU.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    n
}

/// Whether any page in `pages` is backed by a CPU-cached PC-RAM mirror (vs uncached WC VRAM).
pub fn has_mirrored_page(pages: &[u64]) -> bool {
    !pages.is_empty() && with_read(|x| x.has_mirrored_page(pages))
}

/// Full (unbounded) scan of mirrored pages to catch CPU writes that bypassed `write_physical`.
/// Used only by explicit `NOVA_SWEEP_EACH_SUBMIT=1` debugging; normal frames use `refresh_cpu_mirrors_budgeted`.
pub fn refresh_cpu_mirrors() -> u64 {
    refresh_cpu_mirrors_budgeted(usize::MAX, u64::MAX)
}

/// Time- and page-budgeted scan of mirrored pages to catch CPU writes (and CPU-VA DirectStorage writes /
/// recycled video planes) that bypassed `write_physical`, without stalling submission or present frames.
/// Hashes pages **outside** the global `MEM` write lock, advancing a persistent `(shard, offset)` cursor across
/// `MIRROR_SCAN_SHARDS` shards and capping per-call tile copies so WC VRAM writes never cause frame spikes.
pub fn refresh_cpu_mirrors_budgeted(max_pages: usize, max_us: u64) -> u64 {
    if mirrors_mode() < 2 {
        return 0;
    }
    // Serialize global scans so overlapping sweeps never detach and clobber `MIRROR_HASHES`.
    let Ok(mut state) = MIRROR_SCAN.try_lock() else {
        return 0;
    };
    let unbounded = max_pages == usize::MAX && max_us == u64::MAX;
    let started = (!unbounded).then(std::time::Instant::now);
    let over_budget = || started.is_some_and(|t| t.elapsed().as_micros() as u64 >= max_us);

    if unbounded {
        with_read(|x| {
            let dense = x.report.mirrored_pages <= 2048;
            let s = (!dense).then_some(state.shard % MIRROR_SCAN_SHARDS);
            state.shard = state.shard.wrapping_add(1);
            state.offset = 0;
            state.epoch = u64::MAX;
            state.dense = dense;
            state.cached = x.collect_mirrors_slice(s);
        });
        if state.cached.is_empty() {
            return 0;
        }
    } else {
        let cur_epoch = mapping_epoch();
        if state.cached.is_empty() || state.epoch != cur_epoch {
            // Never stall `present()` waiting behind a writer on `MEM`: skip this frame if write-locked.
            let Ok(guard) = MEM.try_read() else {
                return 0;
            };
            let Some(x) = guard.as_ref() else {
                return 0;
            };
            let dense = x.report.mirrored_pages <= 2048;
            let shard = state.shard % MIRROR_SCAN_SHARDS;
            state.cached = x.collect_mirrors_slice(Some(shard));
            state.dense = dense;
            state.epoch = cur_epoch;
            if state.offset >= state.cached.len() {
                state.offset = 0;
            }
            drop(guard);
            if state.cached.is_empty() {
                state.shard = (state.shard + 1) % MIRROR_SCAN_SHARDS;
                state.offset = 0;
                return 0;
            }
            if over_budget() {
                return 0;
            }
        }
    }

    let dense = state.dense;
    let prev_dense = MIRROR_DENSE.swap(dense, std::sync::atomic::Ordering::Relaxed);
    let mut prev = {
        let mut h = MIRROR_HASHES.lock().unwrap_or_else(|e| e.into_inner());
        if prev_dense != dense {
            h.take();
            crate::states::FastMap::default()
        } else {
            h.take().unwrap_or_default()
        }
    };
    let start = if unbounded || state.offset >= state.cached.len() { 0 } else { state.offset };
    const MAX_BUDGETED_COPIES: usize = 16;
    let mut copied_pages: Vec<u64> = Vec::new();
    let mut scanned = 0usize;
    let mut next_idx = start;
    for (idx, &(page, at, block, tile, is_dirty)) in state.cached.iter().enumerate().skip(start) {
        if !unbounded {
            if scanned >= max_pages || copied_pages.len() >= MAX_BUDGETED_COPIES {
                break;
            }
            if (scanned & 31) == 0 && over_budget() {
                break;
            }
        }
        let needs_copy = if is_dirty {
            true
        } else {
            let now = sample_page_hash(at, dense);
            prev.get(&at).copied() != Some(now)
        };
        if needs_copy {
            if !unbounded && over_budget() {
                break;
            }
            // Copy under `MEM.read()` (revalidating the mirror entry) instead of `MEM.write()`, so recording threads
            // stay unblocked and budgeted frames never stall behind writers.
            let guard = if unbounded {
                MEM.read().unwrap_or_else(|e| e.into_inner())
            } else {
                let Ok(g) = MEM.try_read() else {
                    break;
                };
                g
            };
            if let Some(x) = guard.as_ref()
                && let Some((cur_at, cur_blk, cur_tile, _)) = x.mirror_info(page)
                && (cur_at, cur_blk, cur_tile) == (at, block, tile)
                && let Some(sample) = x.host.copy_tile_sampled(block, tile, at, dense, |_| {})
            {
                prev.insert(at, sample);
                copied_pages.push(page);
            }
            drop(guard);
            scanned += 1;
            next_idx = idx + 1;
            if !unbounded && over_budget() {
                break;
            }
        } else {
            scanned += 1;
            next_idx = idx + 1;
        }
    }
    if !unbounded {
        if next_idx >= state.cached.len() {
            state.shard = (state.shard + 1) % MIRROR_SCAN_SHARDS;
            state.offset = 0;
            state.cached.clear();
        } else {
            state.offset = next_idx;
        }
    }
    {
        let mut h = MIRROR_HASHES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(updated) = h.take() {
            prev.extend(updated);
        }
        *h = Some(prev);
    }
    if !copied_pages.is_empty() {
        let n = copied_pages.len() as u64;
        MIRROR_CPU.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        crate::placed::pages_written(&copied_pages);
        n
    } else {
        0
    }
}

static MEM: std::sync::RwLock<Option<XMem<CardHost>>> = std::sync::RwLock::new(None);

fn with<T>(f: impl FnOnce(&mut XMem<CardHost>) -> T) -> T {
    let mut m = MEM.write().unwrap_or_else(|e| e.into_inner());
    let x = m.get_or_insert_with(|| {
        let mut x = XMem::new(CardHost { next: 0, blocks: HashMap::new(), tile_calls: 0, pools: 0, views: 0 });
        // Pages first shown where only the GPU reads get tiles the CPU maps too: DirectStorage writes them.
        x.page_heap_cpu_view = true;
        x
    });
    f(x)
}

fn with_read<T>(f: impl FnOnce(&XMem<CardHost>) -> T) -> T {
    {
        let m = MEM.read().unwrap_or_else(|e| e.into_inner());
        if let Some(x) = m.as_ref() {
            return f(x);
        }
    }
    with(|x| f(x))
}

fn noted(what: &str, e: &MemError) {
    static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 32 || n.is_power_of_two() {
        tracing::warn!(target: "nova", n, error = ?e, "nova memory: {what} refused");
    }
}

// ---------- what nvrt-hle's xmem calls under NVRT_RENDERER=nova ----------

/// XMemVirtualAlloc: the address, or None (refused).
pub fn virtual_alloc(at: u64, len: u64, kind: u32, flags: u64, protect: u32) -> Option<u64> {
    let got = with(|x| {
        let r = x.virtual_alloc(at, len, kind, flags, protect);
        if r.is_ok() {
            REGION_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        let shown = r.as_ref().ok().and_then(|&a| x.region(a).map(|g| (g.start, g.backing, g.compromise)));
        (r, shown)
    });
    static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 64 || len >= 64 << 20 {
        tracing::warn!(
            target: "nova",
            n,
            asked = format_args!("{at:#x}"),
            mb = len >> 20,
            len,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            protect = format_args!("{protect:#x}"),
            got = ?got.0.as_ref().map(|a| format!("{a:#x}")),
            region = ?got.1,
            "nova memory: XMemVirtualAlloc"
        );
    }
    got.0.map_err(|e| noted("XMemVirtualAlloc", &e)).ok()
}

/// The title's VirtualFree on nova memory.
pub fn virtual_free(at: u64, len: u64, kind: u32) -> bool {
    let (r, freed_len) = with(|x| {
        let span = if len == 0 {
            x.region(at).map_or(0, |g| g.len)
        } else {
            len
        };
        let r = x.virtual_free(at, len, kind);
        if r.is_ok() {
            REGION_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        (r, span)
    });
    if r.is_ok() && freed_len > 0 {
        crate::hwrt::title_memory_freed(at, freed_len);
    }
    r.map_err(|e| noted("VirtualFree", &e)).is_ok()
}

/// Whether `at` lies in nova memory (a region or a placeholder of the nova's).
pub fn ours(at: u64) -> bool {
    with_read(|x| x.region(at).is_some() || x.placeholder_at(at))
}

pub fn allocate_physical_pages(count: u64) -> Vec<u64> {
    with(|x| x.allocate_physical_pages(count))
}

pub fn free_physical_pages(pages: &[u64]) {
    with(|x| x.free_physical_pages(pages));
    if !pages.is_empty() {
        MAPPING_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// XMemMapPhysicalPages (None: unmap).
pub fn map_physical_pages(at: u64, count: u64, pages: Option<&[u64]>) -> bool {
    // Drain pending async submits before taking `MEM`'s write lock: `XMem::map_physical_pages` may
    // call `CardHost::map_tiles` (`UpdateTileMappings` directly on `g.queue`), which must not
    // overtake earlier guest submissions still queued on `nova-send`. Draining before `with()`
    // avoids an AB-BA deadlock with `nova-send` acquiring `MEM` inside `placed::record_for_submit`.
    if count > 0 {
        crate::present::flush_submit_queue();
    }
    let (r, region, is_reserved) = with(|x| {
        let region = x.region(at).map(|g| (g.start, g.len, g.backing));
        let is_reserved = x.reserved_tile(at).is_ok();
        (x.map_physical_pages(at, count, pages), region, is_reserved)
    });
    if r.is_ok() && count > 0 {
        MAPPING_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    if r.is_ok() && count > 0 && pages.is_none_or(|p| p.iter().all(|&n| n == 0)) {
        let start = at & !(TILE - 1);
        let bytes = count.saturating_mul(TILE);
        if is_reserved {
            crate::placed::unmap_range(start, bytes);
        }
        crate::hwrt::title_memory_freed(start, bytes);
    }
    static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 48 || (r.is_err() && n < 400) {
        let first: Vec<String> = pages.map(|p| p.iter().take(6).map(|x| format!("{x:#x}")).collect()).unwrap_or_default();
        let distinct = pages.map(|p| p.iter().collect::<std::collections::BTreeSet<_>>().len()).unwrap_or(0);
        tracing::warn!(
            target: "nova",
            n,
            at = format_args!("{at:#x}"),
            count,
            distinct,
            ?first,
            region = ?region.map(|(s, l, b)| (format!("{s:#x}"), l >> 20, b)),
            result = ?r.as_ref().err(),
            "nova memory: XMemMapPhysicalPages"
        );
    }
    r.map_err(|e| noted("XMemMapPhysicalPages", &e)).is_ok()
}

/// Whether the title owns all these page numbers (DirectStorage's destination lists).
pub fn pages_known(pages: &[u64]) -> bool {
    with_read(|x| x.pages_known(pages))
}

/// DirectStorage into physical pages.
pub fn write_physical(pages: &[u64], offset: u64, data: &[u8]) -> bool {
    let ok = with(|x| {
        let r = x.write_physical(pages, offset, data);
        if r.is_ok() && !data.is_empty() && x.report.mirrored_pages > 0 {
            DIRTY_HINT.store(true, std::sync::atomic::Ordering::Release);
        }
        r
    })
    .map_err(|e| noted("a DirectStorage write", &e))
    .is_ok();
    // The pages written, for textures placed on them (placed.rs: detiled again at their next view).
    if ok && !data.is_empty() {
        let first = (offset / 0x1_0000) as usize;
        let last = ((offset + data.len() as u64 - 1) / 0x1_0000) as usize;
        if let Some(written) = pages.get(first..=last.min(pages.len().saturating_sub(1))) {
            crate::placed::pages_written(written);
        }
    }
    ok
}

/// The physical pages title memory `at..at + len` shows (None for a 64 KB page with none mapped).
pub fn pages_of(at: u64, len: u64) -> Vec<Option<u64>> {
    let first = at & !0xffff;
    let n = (at + len - first).div_ceil(0x1_0000);
    with_read(|x| (0..n).map(|k| x.page_at(first + k * 0x1_0000)).collect())
}

/// Whether the CPU can touch title memory there (deferred GPU writes and copies).
pub fn cpu_reaches(at: u64, len: u64) -> bool {
    with_read(|x| x.cpu_reaches(at, len))
}

/// A region for VirtualQuery: (start, length, protection the title asked).
pub fn region_of(at: u64) -> Option<(u64, u64, u32)> {
    with_read(|x| x.region(at).map(|r| (r.start, r.len, r.protect.0)))
}

struct GpuVaCache {
    epoch: u64,
    len: usize,
    next: usize,
    entries: [(u64, u64, u64); 8],
}

thread_local! {
    static GPU_VA_CACHE: std::cell::RefCell<GpuVaCache> = const {
        std::cell::RefCell::new(GpuVaCache {
            epoch: u64::MAX,
            len: 0,
            next: 0,
            entries: [(0, 0, 0); 8],
        })
    };
}

/// The host GPU address of title address `at` (card memory), and the bytes of its region from there.
pub fn gpu_address(at: u64) -> Option<(u64, u64)> {
    let epoch = REGION_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let hit = GPU_VA_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if cache.epoch != epoch {
            cache.epoch = epoch;
            cache.len = 0;
            cache.next = 0;
            return None;
        }
        for &(s, e, base) in &cache.entries[..cache.len] {
            if at >= s && at < e {
                return Some((base + (at - s), e - at));
            }
        }
        None
    });
    if hit.is_some() {
        return hit;
    }
    let (res, snap_epoch) = with_read(|x| {
        let ep = REGION_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        let r = x.region(at)?;
        let v = x.gpu_address(at).ok()?;
        let span = x.host.gpu_va_span(v.at.resource, at, v.at.offset, r.start, r.start + r.len)?;
        Some((span, ep))
    })?;
    let (gpu_va, room, s, e, base) = res;
    if s < e {
        GPU_VA_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            if cache.epoch != snap_epoch {
                cache.epoch = snap_epoch;
                cache.len = 0;
                cache.next = 0;
            }
            let slot = if cache.len < cache.entries.len() {
                let i = cache.len;
                cache.len += 1;
                i
            } else {
                let i = cache.next;
                cache.next = (i + 1) % cache.entries.len();
                i
            };
            cache.entries[slot] = (s, e, base);
        });
    }
    Some((gpu_va, room))
}

struct BufferAtCache {
    epoch: u64,
    len: usize,
    next: usize,
    entries: [Option<(u64, u64, u64, ID3D12Resource)>; 8],
}

thread_local! {
    static BUFFER_AT_CACHE: std::cell::RefCell<BufferAtCache> = const {
        std::cell::RefCell::new(BufferAtCache {
            epoch: u64::MAX,
            len: 0,
            next: 0,
            entries: [const { None }; 8],
        })
    };
}

/// The host buffer behind title address `at` (card memory, or PC memory the GPU reads), the offset there, and the
/// bytes of its region from there.
pub fn buffer_at(at: u64) -> Option<(ID3D12Resource, u64, u64)> {
    let epoch = REGION_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let hit = BUFFER_AT_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if cache.epoch != epoch {
            cache.epoch = epoch;
            let n = cache.len;
            for ent in &mut cache.entries[..n] {
                *ent = None;
            }
            cache.len = 0;
            cache.next = 0;
            return None;
        }
        for entry in &cache.entries[..cache.len] {
            if let Some((s, e, base_local, res)) = entry
                && at >= *s
                && at < *e
            {
                return Some((res.clone(), base_local + (at - s), e - at));
            }
        }
        None
    });
    if hit.is_some() {
        return hit;
    }
    let (res, snap_epoch) = with_read(|x| {
        let ep = REGION_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        let r = x.region(at)?;
        let v = x.gpu_address(at).ok()?;
        let region_end = (r.start + r.len).min(at.saturating_add(v.room));
        let span = x.host.resource_span(v.at.resource, at, v.at.offset, r.start, region_end)?;
        Some((span, ep))
    })?;
    let (buf, local, room, s, e, base_local) = res;
    if s < e {
        BUFFER_AT_CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            if cache.epoch != snap_epoch {
                cache.epoch = snap_epoch;
                let n = cache.len;
                for ent in &mut cache.entries[..n] {
                    *ent = None;
                }
                cache.len = 0;
                cache.next = 0;
            }
            let slot = if cache.len < cache.entries.len() {
                let i = cache.len;
                cache.len += 1;
                i
            } else {
                let i = cache.next;
                cache.next = (i + 1) % cache.entries.len();
                i
            };
            cache.entries[slot] = Some((s, e, base_local, buf.clone()));
        });
    }
    Some((buf, local, room))
}

/// CopyPageMappingsBatchX: maps 64 KiB page ranges from `pool` into GPU-only reserved slices via UpdateTileMappings.
pub fn copy_page_mappings(pool: u64, batches: &[(u64, &[(u32, u32, u32)])]) {
    // Drain pending async submits before taking `MEM`'s write lock so `CardHost::map_tiles`
    // (`UpdateTileMappings` directly on `g.queue`) cannot overtake earlier guest submissions still
    // queued on `nova-send`, without deadlocking `nova-send`'s `MEM` lookups in `placed`.
    if !batches.is_empty() {
        crate::present::flush_submit_queue();
    }
    let mut unmapped: Vec<(u64, u64)> = Vec::new();
    with(|x| {
        for &(dest_va, ranges) in batches {
            let Ok((block, first)) = x.reserved_tile(dest_va) else {
                continue;
            };
            let mut runs: Vec<TileRun> = Vec::new();
            let mut dest = first;
            let push = |runs: &mut Vec<TileRun>, next: TileRun| {
                if let Some(last) = runs.last_mut()
                    && last.dest + last.count == next.dest
                {
                    let same = match (last.src, next.src) {
                        (None, None) => true,
                        (Some((lb, lt)), Some((nb, nt))) => lb == nb && lt + last.count == nt,
                        _ => false,
                    };
                    if same {
                        last.count += next.count;
                        return;
                    }
                }
                runs.push(next);
            };
            let mut dest_page_va = dest_va & !(TILE - 1);
            for &(kind, start, count) in ranges {
                match kind {
                    0 => {
                        // INCREMENTING_PAGE_INDICES
                        for k in 0..count {
                            let va = pool.wrapping_add(u64::from(start + k) * TILE);
                            x.set_gpu_page(dest_page_va.wrapping_add(u64::from(k) * TILE), x.page_at(va));
                            if let Ok(src) = x.gpu_tile_for_cpu(va) {
                                push(&mut runs, TileRun { dest: dest + k, count: 1, src: Some(src) });
                            }
                        }
                        dest += count;
                        dest_page_va = dest_page_va.wrapping_add(u64::from(count) * TILE);
                    }
                    1 => {
                        // CONSTANT_PAGE_INDEX
                        let va = pool.wrapping_add(u64::from(start) * TILE);
                        let p = x.page_at(va);
                        for k in 0..count {
                            x.set_gpu_page(dest_page_va.wrapping_add(u64::from(k) * TILE), p);
                        }
                        if let Ok(src) = x.gpu_tile_for_cpu(va) {
                            for k in 0..count {
                                push(&mut runs, TileRun { dest: dest + k, count: 1, src: Some(src) });
                            }
                        }
                        dest += count;
                        dest_page_va = dest_page_va.wrapping_add(u64::from(count) * TILE);
                    }
                    2 => {
                        // NULL_PAGES
                        for k in 0..count {
                            x.set_gpu_page(dest_page_va.wrapping_add(u64::from(k) * TILE), None);
                        }
                        if count > 0 {
                            unmapped.push((dest_page_va, u64::from(count) * TILE));
                        }
                        push(&mut runs, TileRun { dest, count, src: None });
                        dest += count;
                        dest_page_va = dest_page_va.wrapping_add(u64::from(count) * TILE);
                    }
                    3 => {
                        // SKIP_RANGE
                        dest += count;
                        dest_page_va = dest_page_va.wrapping_add(u64::from(count) * TILE);
                    }
                    _ => {}
                }
            }
            if !runs.is_empty() {
                x.report.tile_runs += runs.len() as u64;
                x.host.map_tiles(block, &runs);
            }
        }
    });
    if !batches.is_empty() {
        MAPPING_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for (start, len) in unmapped {
        crate::placed::unmap_range(start, len);
        crate::hwrt::title_memory_freed(start, len);
    }
}

/// For the log: the memory report.
pub fn report() -> String {
    let dirty = MIRROR_DIRTY.load(std::sync::atomic::Ordering::Relaxed);
    let cpu = MIRROR_CPU.load(std::sync::atomic::Ordering::Relaxed);
    with(|x| format!("{:?}; tile calls {}; PC pools {}, views {}; mirror_dirty {}, mirror_cpu {}", x.report, x.host.tile_calls, x.host.pools, x.host.views, dirty, cpu))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_page_hash_detects_single_unsampled_byte_change() {
        let mut page = vec![0x5Au8; TILE as usize];
        let at = page.as_ptr() as u64;
        // SAFETY: `page` is 64 KiB readable memory.
        let h0 = unsafe { full_page_hash(at) };
        let s0_sparse = sample_page_hash(at, false);
        let s0_dense = sample_page_hash(at, true);

        // Offset 0x31 sits outside both the 16 KiB sparse stride and the 128-byte dense stride.
        page[0x31] ^= 0x01;
        // SAFETY: `page` is 64 KiB readable memory.
        let h1 = unsafe { full_page_hash(at) };
        assert_eq!(sample_page_hash(at, false), s0_sparse, "sparse hash misses offset 0x31");
        assert_eq!(sample_page_hash(at, true), s0_dense, "dense hash misses offset 0x31");
        assert_ne!(h1, h0, "full_page_hash must detect any single-byte modification");
    }

    #[test]
    fn copy_page_hashes_match_copied_bytes_for_both_densities() {
        let mut src = vec![0u8; TILE as usize];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 5)) & 0xff) as u8;
        }
        let mut dst = vec![0u8; TILE as usize];
        for dense in [false, true] {
            dst.fill(0);
            // SAFETY: non-overlapping 64 KiB buffers.
            let mut full = FullHasher::new();
            let sample =
                unsafe { copy_page_sampled(src.as_ptr(), dst.as_mut_ptr(), dense, |bytes| full.update(bytes)) };
            assert_eq!(dst, src);
            // SAFETY: `dst` is 64 KiB readable memory.
            assert_eq!(full.finish(), unsafe { full_page_hash(dst.as_ptr() as u64) });
            assert_eq!(sample, sample_page_hash(dst.as_ptr() as u64, dense));
            dst.fill(0);
            // SAFETY: non-overlapping 64 KiB buffers.
            let sample_only = unsafe { copy_page_sampled(src.as_ptr(), dst.as_mut_ptr(), dense, |_| {}) };
            assert_eq!(dst, src);
            assert_eq!(sample_only, sample);
        }
    }
}
