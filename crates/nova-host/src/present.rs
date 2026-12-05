//! The host side (Windows): the host device, the host lists the title's lists record into, the host textures of the
//! title's resources, and the window. Stage 2, step 2: render targets are host textures the lists clear; PresentX
//! copies the title's back buffer's host texture into the window (a colour of the frame while it has none).
//!
//! States: a host texture rests in COMMON between uses, each use moves it there and back in the same list, so the
//! order lists are recorded and run in does not matter (to be replaced by tracked states when lists draw).
//! Queues: one direct queue for all; ExecuteCommandLists submits and returns (no wait): what the GPU's completion
//! decides (the title's fence values, what its lists would write to title memory) runs on a completion thread once
//! the host fence passes the submission (`after_gpu`); a list's allocator is reused only once its last submission ran.

use std::collections::HashMap;
use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::sync::{Mutex, OnceLock};

use nova_d3d12x::host::{HostList, TargetRecord};
use nova_d3d12x::object::This;
use nova_d3d12x::resource::{Resource, ResourceDesc};
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, GetCurrentProcessId};
use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, GetClassNameW, GetClientRect, GetWindowThreadProcessId, IsWindowVisible, SetWindowTextW};
use windows::core::{Interface, PCWSTR};

const BUFFERS: u32 = 8;
/// Render target views of ours, a ring (lists run and finish before it wraps: execution waits).
const TARGET_VIEWS: u32 = 16384;

pub(crate) struct Gpu {
    factory: IDXGIFactory4,
    adapter: Option<IDXGIAdapter3>,
    pub(crate) device: ID3D12Device,
    pub(crate) queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    #[allow(dead_code)]
    event: HANDLE,
    value: Mutex<u64>,
    pub name: String,
    rtv: ID3D12DescriptorHeap,
    rtv_step: u32,
    rtv_next: std::sync::atomic::AtomicU32,
}

// SAFETY: D3D12 and DXGI objects are free-threaded; the event is only waited on under `value`'s lock.
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Sync for Gpu {}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

pub(crate) fn gpu() -> Option<&'static Gpu> {
    // (Made with the address space above 40 bits held: the driver may reserve where it maps upload heaps now.)
    GPU.get_or_init(|| match crate::mem::below_40_bits(Gpu::new) {
        Ok(g) => {
            tracing::warn!(target: "nova", adapter = %g.name, "nova: host device made");
            Some(g)
        }
        Err(e) => {
            tracing::error!(target: "nova", error = %e, "nova: no host device; nothing will be drawn");
            None
        }
    })
    .as_ref()
}

impl Gpu {
    fn new() -> windows::core::Result<Gpu> {
        crate::osd::load_saved_settings();
        // SAFETY (all): plain creation calls with out pointers of ours.
        unsafe {
            // NOVA_DRED=1: DRED alone (breadcrumbs and the page fault's address when the device goes; cheap, no
            // debug layer), to tell a GPU that faulted on an address from one that ran too long.
            let debug_on = std::env::var("NOVA_D3D12_DEBUG").is_ok_and(|v| v == "1");
            if !debug_on && std::env::var("NOVA_DRED").is_ok_and(|v| v == "1") {
                let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
                if D3D12GetDebugInterface(&mut dred).is_ok()
                    && let Some(d) = dred
                {
                    d.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    d.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    // DRED 1.2: the markers' strings with the breadcrumbs (draw.rs names each draw's and dispatch's
                    // pipeline in a marker under NOVA_DRED=1: the one the GPU hung in).
                    if let Ok(d1) = d.cast::<ID3D12DeviceRemovedExtendedDataSettings1>() {
                        d1.SetBreadcrumbContextEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    }
                    tracing::warn!(target: "nova", "nova: DRED on (no debug layer)");
                }
            }
            // NOVA_D3D12_DEBUG=1: the D3D12 debug layer (slow), its messages in the log (`debug_messages`).
            if debug_on {
                let mut debug: Option<ID3D12Debug> = None;
                // DRED: the operations each list ran and the GPU address of a page fault, read when the device goes.
                let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
                if D3D12GetDebugInterface(&mut dred).is_ok()
                    && let Some(d) = dred
                {
                    d.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    d.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                    tracing::warn!(target: "nova", "nova: DRED on");
                }
                match D3D12GetDebugInterface(&mut debug) {
                    Ok(()) if debug.is_some() => {
                        let debug = debug.unwrap();
                        debug.EnableDebugLayer();
                        // NOVA_GBV=1: GPU-based validation too (very slow): descriptors of the wrong type, states
                        // and out-of-bounds reads as the GPU meets them.
                        let gbv = std::env::var("NOVA_GBV").is_ok_and(|v| v == "1");
                        if gbv && let Ok(d1) = debug.cast::<ID3D12Debug1>() {
                            d1.SetEnableGPUBasedValidation(true);
                            // Without resource state tracking (NOVA_GBV_STATES=1 keeps it): with it, validation makes
                            // and runs a list of its own at each resource the title's ~40,000 textures make, and one of
                            // those failed to close in every run, which removed the device while loading
                            // ("Command lists must be successfully closed", raised inside CreateCommittedResource from
                            // placed.rs make_texture, run-20261201-011629). Descriptor types and bounds are still checked.
                            let states = std::env::var("NOVA_GBV_STATES").is_ok_and(|v| v == "1");
                            if !states && let Ok(d3) = debug.cast::<ID3D12Debug3>() {
                                d3.SetGPUBasedValidationFlags(D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING);
                            }
                        }
                        tracing::warn!(target: "nova", gbv, "nova: D3D12 debug layer on");
                    }
                    r => tracing::error!(
                        target: "nova",
                        error = ?r.err(),
                        "nova: no D3D12 debug layer (Windows: Settings > System > Optional features > Graphics Tools)"
                    ),
                }
            }
            // NOVA_PIX=1: PIX's GPU capturer, loaded before the device (PIX then attaches to the process and takes GPU
            // captures: every draw's inputs and outputs). The newest PIX under Program Files.
            if std::env::var("NOVA_PIX").is_ok_and(|v| v == "1") {
                let dir = std::path::Path::new(r"C:\Program Files\Microsoft PIX");
                let newest = std::fs::read_dir(dir).ok().and_then(|d| d.flatten().map(|e| e.path()).filter(|p| p.join("WinPixGpuCapturer.dll").exists()).max());
                match newest {
                    Some(p) => {
                        let path: Vec<u16> = p.join("WinPixGpuCapturer.dll").as_os_str().encode_wide().chain(Some(0)).collect();
                        let loaded = windows::Win32::System::LibraryLoader::LoadLibraryW(windows::core::PCWSTR(path.as_ptr()));
                        tracing::warn!(target: "nova", dir = %p.display(), loaded = loaded.is_ok(), "nova: PIX GPU capturer");
                    }
                    None => tracing::error!(target: "nova", "nova: NOVA_PIX=1 but no PIX under C:\\Program Files\\Microsoft PIX"),
                }
            }
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let mut best: Option<(IDXGIAdapter1, String, usize)> = None;
            for i in 0.. {
                let Ok(adapter) = factory.EnumAdapters1(i) else {
                    break;
                };
                let desc = adapter.GetDesc1()?;
                if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    continue;
                }
                let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_string();
                if best.as_ref().is_none_or(|b| desc.DedicatedVideoMemory > b.2) {
                    best = Some((adapter, name, desc.DedicatedVideoMemory));
                }
            }
            let (adapter, name, _) = best.ok_or_else(windows::core::Error::empty)?;
            let adapter3 = adapter.cast::<IDXGIAdapter3>().ok();
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            let device = device.ok_or_else(windows::core::Error::empty)?;
            if debug_on {
                message_callback(&device);
            }
            crate::streamline::device_made(&device);
            let queue_desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
            let queue: ID3D12CommandQueue = match crate::streamline::proxied_queue(&device, &queue_desc) {
                Some((native, _proxy)) => native,
                None => device.CreateCommandQueue(&queue_desc)?,
            };
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            let rtv: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: TARGET_VIEWS + BUFFERS,
                ..Default::default()
            })?;
            let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            Ok(Gpu {
                factory,
                adapter: adapter3,
                device,
                queue,
                fence,
                event,
                value: Mutex::new(0),
                name,
                rtv,
                rtv_step,
                rtv_next: std::sync::atomic::AtomicU32::new(0),
            })
        }
    }

    /// Submits `lists` with the queue's lock held, no wait: signals the pre-reserved fence value `v`.
    fn run_in_at(&self, value: &mut u64, v: u64, lists: &[Option<ID3D12CommandList>]) -> windows::core::Result<u64> {
        *value = v;
        // SAFETY: closed lists of ours; our fence.
        unsafe {
            if !lists.is_empty() {
                self.queue.ExecuteCommandLists(lists);
                if let Err(e) = self.device.GetDeviceRemovedReason() {
                    tracing::error!(target: "nova", error = %e, lists = lists.len(), "nova: the device went right after this submission's lists (title lists, preludes, or the present list)");
                }
            }
            self.queue.Signal(&self.fence, v)?;
            self.device.GetDeviceRemovedReason()?;
        }
        Ok(v)
    }

    /// The last fence value reserved/submitted.
    pub(crate) fn submitted(&self) -> u64 {
        SUBMIT_RESERVED.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The fence value the GPU has reached (all of them once the device is gone).
    pub(crate) fn done(&self) -> u64 {
        // SAFETY: our fence.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Live DXGI video memory info `(local_used, local_budget, shared_used, shared_budget)` in bytes.
    pub(crate) fn vram_info(&self) -> Option<(u64, u64, u64, u64)> {
        let a = self.adapter.as_ref()?;
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: live IDXGIAdapter3, node 0.
        unsafe {
            a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local).ok()?;
            let _ = a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared);
        }
        Some((local.CurrentUsage, local.Budget, shared.CurrentUsage, shared.Budget))
    }

    /// Blocks until the GPU reached `v` (first ensuring any async submit worker has signaled `v`).
    pub(crate) fn wait_for(&self, v: u64) {
        if v == 0 {
            return;
        }
        wait_submitted(v);
        if self.done() < v {
            // SAFETY: our fence.
            let _ = unsafe { self.fence.SetEventOnCompletion(v, HANDLE::default()) };
        }
    }

    /// Runs `lists` with their textures' preludes (states.rs, Nova's): in submission order, each list preceded by
    /// a list of ours that brings its textures to the states it starts with.
    fn run_tracked(&self, lists: &[(&ID3D12CommandList, &crate::states::ListStates)]) -> windows::core::Result<u64> {
        let v = reserve_fence();
        let r = self.run_tracked_after_at(v, None, lists);
        mark_submitted(v);
        r
    }

    /// [`Gpu::run_tracked`], with `first` (the textures' detiles, placed.rs) submitted on its own before the lists
    /// at pre-reserved monotonic fence value `v`.
    fn run_tracked_after_at(
        &self,
        v: u64,
        first: Option<&ID3D12CommandList>,
        lists: &[(&ID3D12CommandList, &crate::states::ListStates)],
    ) -> windows::core::Result<u64> {
        // Enforce strict monotonic Signal order on `self.queue`: `v - 1` must be signaled before `v`.
        if v > 1 {
            wait_submitted(v - 1);
        }
        // Prelude lists and the fence value of their last submission (reused once the GPU passed it).
        static PRELUDES: Mutex<Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>> = Mutex::new(Vec::new());
        // (The queue's own order: preludes worked out and submitted under the queue's lock.)
        let order = self.value.lock().unwrap_or_else(|e| e.into_inner());
        let next = v;
        let done = self.done();
        let mut pool = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        let mut all = Vec::new();
        let mut barriers = Vec::new();
        for &(list, states) in lists {
            crate::states::prelude(states, &mut barriers);
            if !barriers.is_empty() {
                let free = match pool.iter().position(|p| p.2 <= done) {
                    Some(i) => i,
                    None => {
                        let _va = crate::mem::driver_allocates();
                        // SAFETY: plain creation.
                        unsafe {
                            let a: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                            let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)?;
                            l.Close()?;
                            pool.push((a, l, 0));
                        }
                        pool.len() - 1
                    }
                };
                pool[free].2 = next;
                let (a, l, _) = &pool[free];
                // SAFETY: a prelude list of ours whose last submission the GPU passed.
                unsafe {
                    a.Reset()?;
                    l.Reset(a, None)?;
                    l.ResourceBarrier(&barriers);
                    l.Close()?;
                }
                all.push(Some(ID3D12CommandList::clone(l)));
            }
            all.push(Some(list.clone()));
        }
        let mut order = order;
        if let Some(f) = first {
            // SAFETY: a closed list of ours.
            unsafe { self.queue.ExecuteCommandLists(&[Some(f.clone())]) };
            // SAFETY: a plain query.
            if let Err(e) = unsafe { self.device.GetDeviceRemovedReason() } {
                tracing::error!(target: "nova", error = %e, "nova: the device went right after the detile list (placed.rs)");
            }
        }
        let r = self.run_in_at(&mut order, v, &all);
        drop(pool);
        r
    }


    /// A render target view slot of ours (ring; index `TARGET_VIEWS..` are the window's buffers).
    fn target_slot(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let i = self.rtv_next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % TARGET_VIEWS;
        self.slot(i)
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live heap.
        let mut h = unsafe { self.rtv.GetCPUDescriptorHandleForHeapStart() };
        h.ptr += (i * self.rtv_step) as usize;
        h
    }
}

type Work = Box<dyn FnOnce() + Send>;

/// Work for after the GPU, in order: (the fence value submitted when it was asked for, the work).
fn completions() -> Option<&'static Mutex<std::sync::mpsc::Sender<(u64, Work)>>> {
    static C: OnceLock<Option<Mutex<std::sync::mpsc::Sender<(u64, Work)>>>> = OnceLock::new();
    C.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<(u64, Work)>();
        std::thread::Builder::new()
            .name("nova completion".into())
            .spawn(move || {
                for (v, work) in rx {
                    if let Some(g) = gpu() {
                        g.wait_for(v);
                        // SAFETY: a plain query.
                        if let Err(e) = unsafe { g.device.GetDeviceRemovedReason() } {
                            static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                            if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                tracing::error!(target: "nova", error = %e, "nova: the host device failed running the title's lists");
                                debug_messages();
                                dred_report();
                            }
                        }
                    }
                    work();
                }
            })
            .ok()?;
        Some(Mutex::new(tx))
    })
    .as_ref()
}

/// Runs `work` once the GPU ran everything submitted so far, after the work asked for before (at once without a
/// host device).
pub fn after_gpu(work: Work) {
    let (Some(g), Some(c)) = (gpu(), completions()) else {
        work();
        return;
    };
    let v = g.submitted();
    if let Err(std::sync::mpsc::SendError((_, work))) = c.lock().unwrap_or_else(|e| e.into_inner()).send((v, work)) {
        work();
    }
}

pub(crate) fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a copy of the pointer without AddRef; ManuallyDrop keeps it from a Release; `r` outlives it.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
        ..Default::default()
    }
}

const CASTABLE_MARK: windows::core::GUID = windows::core::GUID::from_u128(0x5f3c_2a71_9d4e_4b08_a6c1_0e7b_93d2_4f15);
const CASTABLE_32: [u32; 4] = [42, 43, 41, 67]; // R32_UINT, R32_SINT, R32_FLOAT, R9G9B9E5_SHAREDEXP

fn relaxed_casting_supported(device: &ID3D12Device) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("NOVA_ALIAS_SHARE").is_some_and(|v| v == "0") {
            return false;
        }
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: plain CheckFeatureSupport query.
        let ok = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o12).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
                .is_ok()
                && o12.RelaxedFormatCastingSupported.as_bool()
        };
        tracing::warn!(target: "nova", relaxed = ok, "nova: relaxed format casting (R32 <-> R9G9B9E5)");
        ok
    })
}

/// Whether `res` was created with `CreateCommittedResource3` castable 32-bit HDR formats (`CASTABLE_32`).
pub(crate) fn is_castable_32(res: &ID3D12Resource) -> bool {
    let mut size = 1u32;
    let mut mark = 0u8;
    // SAFETY: live resource, 1-byte buffer.
    unsafe { res.GetPrivateData(&CASTABLE_MARK, &mut size, Some((&raw mut mark).cast())).is_ok() && mark == 1 }
}

/// Tries `ID3D12Device10::CreateCommittedResource3` with `CASTABLE_32` castable formats so HDR `R9G9B9E5_SHAREDEXP`
/// SRVs can directly view `R32_UINT`/`R32_TYPELESS` UAV textures without misinterpreting packed bits as `R32_FLOAT`.
fn try_committed_castable_32(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    host_format: u32,
) -> Option<ID3D12Resource> {
    if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        || desc.SampleDesc.Count > 1
        || !matches!(host_format, 39 | 41 | 42 | 43 | 67)
        || !relaxed_casting_supported(device)
    {
        return None;
    }
    let device10: ID3D12Device10 = device.cast().ok()?;
    let castable: Vec<DXGI_FORMAT> = CASTABLE_32
        .iter()
        .copied()
        .filter(|&f| f != host_format)
        .map(|f| DXGI_FORMAT(f as i32))
        .collect();
    let d1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: valid device10, desc1, castable list, and out pointer.
    unsafe {
        device10
            .CreateCommittedResource3::<Option<&ID3D12ProtectedResourceSession>, ID3D12Resource>(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                None,
                None,
                Some(&castable),
                &mut out,
            )
            .ok()?;
        if let Some(ref t) = out {
            let one = 1u8;
            let _ = t.SetPrivateData(&CASTABLE_MARK, 1, Some((&raw const one).cast()));
        }
    }
    out
}

// ---------- host textures of the title's resources ----------

#[derive(Clone)]
struct HostTexture {
    texture: ID3D12Resource,
    /// The host texture's format (typeless for an sRGB one written with unordered access), and the format the
    /// title gave it (its views' when they name none).
    format: u32,
    view: u32,
    vram_bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostTexture {}

struct HostEntry {
    info: HostTexture,
    paged: Option<crate::vram_pages::PagedTexture>,
}

static TEXTURES: Mutex<Option<HashMap<usize, HostEntry>>> = Mutex::new(None);
static TEXTURES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOST_TEX_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOST_TEX_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns `(live_host_texture_count, live_host_texture_mb)` for render targets, depth, and UAV host textures.
pub fn host_texture_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (HOST_TEX_COUNT.load(Relaxed), HOST_TEX_BYTES.load(Relaxed) >> 20)
}

/// The host texture of a title texture (made on first use), as the title described it.
fn host_texture(resource: This) -> Option<HostTexture> {
    let g = gpu()?;
    {
        let all = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = all.as_ref().and_then(|m| m.get(&(resource as usize))) {
            return Some(entry.info.clone());
        }
    }
    // SAFETY: one of our resource objects (target records and present planes name only those).
    let (d, console_addr) = unsafe {
        let r = &*resource.cast::<Resource>();
        (r.desc, r.address())
    };
    if d.dimension < 2 {
        return None;
    }
    // An sRGB texture the title writes with unordered access: typeless, so its unordered access views can be the
    // linear format (D3D12 has none in sRGB; the title names the linear one: a view of format 28 on a texture of 29
    // removed the device, run step3) and its other views sRGB.
    let wanted = if d.flags & 0x5 != 0 { nova_d3d12x::format::target_format(d.format) } else { nova_d3d12x::format::pc_format(d.format) };
    let host_format = if d.flags & 2 != 0 {
        nova_d3d12x::format::depth_typeless_of(wanted).unwrap_or(wanted)
    } else if d.flags & 4 != 0 {
        nova_d3d12x::format::typeless_of(wanted).unwrap_or(wanted)
    } else {
        wanted
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
        Alignment: 0,
        Width: d.width,
        Height: d.height,
        DepthOrArraySize: d.depth_or_array_size.max(1),
        MipLevels: d.mip_levels,
        // Render targets and unordered access in a format the host does those in (stand-ins, nova_d3d12x::format).
        Format: DXGI_FORMAT(host_format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: d.sample_count.max(1), Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        // The title's flags are the PC's: render target 1, depth 2, unordered access 4.
        // D3D12 refuses ALLOW_DEPTH_STENCIL combined with ALLOW_RENDER_TARGET or ALLOW_UNORDERED_ACCESS (error 599):
        // keep depth-only when depth is requested (dsv_of handles typeless depth formats and states.rs tracks depth).
        Flags: D3D12_RESOURCE_FLAGS(if d.flags & 2 != 0 { 2 } else { (d.flags & 0x5) as i32 }),
    };
    let mut paged_backing: Option<crate::vram_pages::PagedTexture> = None;
    let mut texture: Option<ID3D12Resource> = None;
    let made = {
        let castable = {
            let _va = crate::mem::driver_allocates();
            try_committed_castable_32(&g.device, &desc, host_format)
        };
        if let Some(t) = castable {
            texture = Some(t);
            Ok(())
        } else if let Some(paged) = crate::vram_pages::try_create_paged_texture(
            g,
            console_addr,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
        ) {
            texture = Some(paged.resource.clone());
            paged_backing = Some(paged);
            Ok(())
        } else {
            let _va = crate::mem::driver_allocates();
            // SAFETY: plain creation.
            unsafe {
                g.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut texture,
                )
            }
        }
    };
    match (made, texture) {
        (Ok(()), Some(texture)) => {
            let vram_bytes = if paged_backing.is_some() {
                0
            } else {
                // SAFETY: valid D3D12 device and resource desc.
                let alloc_bytes = unsafe { g.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
                if alloc_bytes == u64::MAX { 0 } else { alloc_bytes }
            };
            let n = TEXTURES_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(target: "nova", n, width = d.width, height = d.height, format = d.format, flags = d.flags, paged = paged_backing.is_some(), "nova: host texture made");
            }
            let t = HostTexture { texture, format: desc.Format.0 as u32, view: wanted, vram_bytes };
            let mut all_guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            let all = all_guard.get_or_insert_with(HashMap::new);
            if let Some(existing) = all.get(&(resource as usize)) {
                let existing_info = existing.info.clone();
                drop(all_guard);
                if let Some(paged) = paged_backing {
                    crate::vram_pages::release_paged(paged);
                }
                return Some(existing_info);
            }
            if d.flags & 2 != 0 && (118..=120).contains(&d.format) {
                crate::twin::note_depth16(&t.texture);
            }
            all.insert(resource as usize, HostEntry { info: t.clone(), paged: paged_backing });
            HOST_TEX_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            HOST_TEX_BYTES.fetch_add(vram_bytes, std::sync::atomic::Ordering::Relaxed);
            Some(t)
        }
        (r, _) => {
            if let Some(paged) = paged_backing {
                crate::vram_pages::release_paged(paged);
            }
            static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                tracing::warn!(target: "nova", ?d, result = ?r.err(), "nova: no host texture for a title texture");
            }
            None
        }
    }
}

/// A render target view of ours for the title's view record (its words are the PC's: format, dimension, then the
/// dimension's), and the texture it names.
pub(crate) fn rtv_of(view: &TargetRecord) -> Option<(D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource)> {
    let g = gpu()?;
    let t = host_texture(view.resource())?;
    // A view D3D12 would refuse removes the device: only textures made for it.
    if !has_flag(&t.texture, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    let slot = g.target_slot();
    let mut desc = D3D12_RENDER_TARGET_VIEW_DESC::default();
    let typeless = t.format != t.view;
    if view.described != 0 {
        // SAFETY: both 24 bytes, the same layout.
        unsafe { std::ptr::copy_nonoverlapping(view.desc.as_ptr().cast::<u8>(), (&raw mut desc).cast::<u8>(), 24) };
        desc.Format = if desc.Format.0 == 0 {
            DXGI_FORMAT(t.view as i32)
        } else {
            DXGI_FORMAT(nova_d3d12x::format::target_format(desc.Format.0 as u32) as i32)
        };
    } else if typeless {
        // (A typeless texture's view must name a format: the title's own, mip 0.)
        desc.Format = DXGI_FORMAT(t.view as i32);
        // SAFETY: a live texture.
        let td = unsafe { t.texture.GetDesc() };
        let layers = u32::from(td.DepthOrArraySize);
        let samples = td.SampleDesc.Count > 1;
        if td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            if layers > 1 {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
            } else {
                desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
            }
        } else if td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: 0, FirstWSlice: 0, WSize: layers };
        } else if samples && layers > 1 {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
            desc.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV { FirstArraySlice: 0, ArraySize: layers };
        } else if samples {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
        } else if layers > 1 {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers, PlaneSlice: 0 };
        } else {
            desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
        }
    }
    let described = view.described != 0 || typeless;
    // SAFETY: a live texture; a slot of ours.
    unsafe { g.device.CreateRenderTargetView(&t.texture, described.then_some(&raw const desc), slot) };
    gone_after("render target view", &t.texture, || format!("format={} dimension={} described={} record={:?}", desc.Format.0, desc.ViewDimension.0, view.described, view.desc));
    Some((slot, t.texture))
}

/// The first render target or depth view after which the device is gone, said once (the views' kind of fault,
/// run step7).
pub(crate) fn gone_after(what: &str, texture: &ID3D12Resource, view: impl FnOnce() -> String) {
    static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(g) = gpu() else {
        return;
    };
    // SAFETY: plain queries.
    if let Err(e) = unsafe { g.device.GetDeviceRemovedReason() }
        && !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        let d = unsafe { texture.GetDesc() };
        let view = view();
        tracing::error!(target: "nova", error = %e, what, view, texture = ?d, "nova: the device went right after this view");
    }
}

/// Render target and depth views not made: their texture is not one D3D12 makes such views of.
pub static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn has_flag(r: &ID3D12Resource, f: D3D12_RESOURCE_FLAGS) -> bool {
    // SAFETY: a live resource.
    unsafe { r.GetDesc() }.Flags.0 & f.0 != 0
}

/// The host texture of a title texture ONLY if it already exists in `TEXTURES` (never allocates an empty one).
pub(crate) fn existing_texture_of(resource: This) -> Option<ID3D12Resource> {
    if resource.is_null() {
        return None;
    }
    TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|all| all.get(&(resource as usize)).map(|t| t.info.texture.clone()))
}

/// The host texture of a title texture (made on first use).
pub(crate) fn texture_of(resource: This) -> Option<ID3D12Resource> {
    if !resource.is_null() {
        // SAFETY: one of our resource objects.
        let r = unsafe { &*resource.cast::<Resource>() };
        if r.desc.flags & 0x7 == 0 {
            let addr = r.address();
            if let Some(t) = crate::placed::texture_at(addr) {
                return Some(t);
            }
        }
    }
    host_texture(resource).map(|t| t.texture)
}

pub fn forget(resource: usize) {
    let removed = TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|all| all.remove(&resource));
    if let Some(entry) = removed {
        HOST_TEX_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        HOST_TEX_BYTES.fetch_sub(entry.info.vram_bytes, std::sync::atomic::Ordering::Relaxed);
        crate::twin::forget(&entry.info.texture);
        crate::draw::forget_writers(&entry.info.texture);
        crate::states::forget(&entry.info.texture);
        if let Some(paged) = entry.paged {
            after_gpu(Box::new(move || {
                crate::vram_pages::release_paged(paged);
            }));
        }
    }
}

// ---------- host lists ----------

pub struct NovaList {
    alloc: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Cached `QueryInterface` casts of `list` (avoiding per-command `cast()` on `DepthBounds`/`DispatchMesh`).
    pub(crate) list1: Option<ID3D12GraphicsCommandList1>,
    pub(crate) list6: Option<ID3D12GraphicsCommandList6>,
    pub(crate) open: bool,
    /// Whether the list recorded anything for the GPU since its reset (lists with nothing are not run).
    pub(crate) work: bool,
    /// What the list names, kept alive until it is reset.
    pub(crate) held: Vec<ID3D12Resource>,
    /// The title's state as the list records it (draw.rs).
    pub(crate) draw: crate::draw::State,
    /// The states its textures start in and are left in (states.rs).
    pub(crate) states: crate::states::ListStates,
    /// The fence value of the allocator's last submission (0: none).
    pub(crate) last: u64,
    /// Allocators a submission may still be on, with that submission's fence value and what it names.
    retired: Vec<(ID3D12CommandAllocator, u64, Vec<ID3D12Resource>)>,
    /// NOVA_DRED=1: the pipeline of each draw and dispatch recorded, in order (draw.rs `mark`).
    pub(crate) marks: Vec<String>,
    /// NOVA_GPU_TIMES=1: its timestamps (gputime.rs).
    pub(crate) times: crate::gputime::ListTimes,
    /// Texture-to-buffer copies into the title's own memory, done on the CPU once the list ran (draw.rs).
    pub(crate) readbacks: Vec<crate::draw::Readback>,
    /// Dynamic placed-texture addresses referenced by draws in the current list piece (checked at submit time).
    pub(crate) placed_uses: Vec<u64>,
    /// Depth/depth-stencil twins written by the current command on this list, published right after it (twin.rs).
    pub(crate) written_twins: Vec<std::sync::Arc<crate::twin::Twin>>,
    /// (Local diagnostic.) The last compute stages bound in this list (FNV names), newest last.
    pub(crate) recent_compute: [u64; 4],
    /// Its last Close succeeded and it was not reset since: only such a list is run (running one D3D12 did not close
    /// removes the device: the debug layer's "Command lists must be successfully closed before execution").
    closed_ok: bool,
    /// The parts recorded before the title's waits for memory values (`cut`), each its own closed host list, run
    /// apart (nova-d3d12x queue.rs); what is recorded now is the last part.
    parts: Vec<Part>,
    /// Host lists of parts, to record parts into again.
    spare: Vec<ID3D12GraphicsCommandList>,
}

/// A part of a title's list cut at a wait (`NovaList::cut`): what it recorded, closed.
struct Part {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    work: bool,
    closed_ok: bool,
    held: Vec<ID3D12Resource>,
    states: crate::states::ListStates,
    last: u64,
    marks: Vec<String>,
    times: crate::gputime::ListTimes,
    readbacks: Vec<crate::draw::Readback>,
    placed_uses: Vec<u64>,
}

/// One part of a list as `execute` runs it.
struct Piece<'a> {
    list: &'a ID3D12GraphicsCommandList,
    work: &'a mut bool,
    closed_ok: bool,
    open: bool,
    states: &'a mut crate::states::ListStates,
    last: &'a mut u64,
    marks: &'a Vec<String>,
    times: &'a crate::gputime::ListTimes,
    readbacks: &'a mut Vec<crate::draw::Readback>,
    placed_uses: &'a [u64],
}

impl NovaList {
    /// Part `i` (the last: what is being recorded).
    fn piece(&mut self, i: usize) -> Piece<'_> {
        match self.parts.get_mut(i) {
            Some(p) => Piece {
                list: &p.list,
                work: &mut p.work,
                closed_ok: p.closed_ok,
                open: false,
                states: &mut p.states,
                last: &mut p.last,
                marks: &p.marks,
                times: &p.times,
                readbacks: &mut p.readbacks,
                placed_uses: &p.placed_uses,
            },
            None => Piece {
                list: &self.list,
                work: &mut self.work,
                closed_ok: self.closed_ok,
                open: self.open,
                states: &mut self.states,
                last: &mut self.last,
                marks: &self.marks,
                times: &self.times,
                readbacks: &mut self.readbacks,
                placed_uses: &self.placed_uses,
            },
        }
    }
}

/// Lists the title ran that were not closed successfully (left out), and Resets D3D12 refused.
pub static UNCLOSED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl NovaList {
    /// Resets the list onto its allocator; a refused Reset is told and tried once more after a Close.
    /// SAFETY: an allocator the GPU is done with.
    unsafe fn reopen(&mut self) {
        // SAFETY: as the caller says.
        unsafe {
            let _ = self.alloc.Reset();
            let mut r = self.list.Reset(&self.alloc, None);
            if let Err(e) = &r {
                let n = UNCLOSED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 8 {
                    tracing::error!(target: "nova", error = %e, "nova: a host list's Reset was refused; closing it and trying again");
                }
                let _ = self.list.Close();
                r = self.list.Reset(&self.alloc, None);
            }
            self.open = r.is_ok();
        }
        self.closed_ok = false;
    }
}

/// NOVA_DRED=1: the marks of the lists submitted lately (list, its marks), for `dred_report`.
static SUBMITTED: Mutex<std::collections::VecDeque<(usize, Vec<String>)>> = Mutex::new(std::collections::VecDeque::new());

// SAFETY: one thread records a list at a time (the title's rule); D3D12 objects are free-threaded.
unsafe impl Send for NovaList {}

pub fn new_list() -> Option<Box<dyn HostList>> {
    let g = gpu()?;
    let _va = crate::mem::driver_allocates();
    // SAFETY: plain creation; the list begins open, as the title's does.
    unsafe {
        let alloc: ID3D12CommandAllocator = g.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList = g.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).ok()?;
        let list1 = list.cast::<ID3D12GraphicsCommandList1>().ok();
        let list6 = list.cast::<ID3D12GraphicsCommandList6>().ok();
        Some(Box::new(NovaList {
            alloc,
            list,
            list1,
            list6,
            open: true,
            work: false,
            held: Vec::new(),
            draw: Default::default(),
            states: Default::default(),
            last: 0,
            retired: Vec::new(),
            marks: Vec::new(),
            times: Default::default(),
            readbacks: Vec::new(),
            placed_uses: Vec::new(),
            written_twins: Vec::new(),
            recent_compute: [0; 4],
            closed_ok: false,
            parts: Vec::new(),
            spare: Vec::new(),
        }))
    }
}

impl HostList for NovaList {
    fn reset(&mut self) {
        // Ensure `nova-send` has finished passing this list (and any parts) to ExecuteCommandLists
        // before we call `list.Reset(...)`. Fast-path is a single atomic load (always satisfied on next frame).
        let mut max_last = self.last;
        for p in &self.parts {
            max_last = max_last.max(p.last);
        }
        if max_last > SUBMIT_SENT.load(std::sync::atomic::Ordering::Acquire) {
            wait_submitted(max_last);
        }
        if self.open {
            // SAFETY: an open list of ours.
            let _ = unsafe { self.list.Close() };
        }
        self.work = false;
        self.closed_ok = false;
        crate::streamline::discard_pending(self.list.as_raw() as u64);
        crate::hwrt::list_reset(self.list.as_raw() as usize);
        crate::twin::list_reset(self);
        self.draw = Default::default();
        self.marks.clear();
        self.times.clear();
        self.readbacks.clear();
        self.placed_uses.clear();
        self.recent_compute = [0; 4];
        let done = gpu().map_or(u64::MAX, |g| g.done());
        // The parts: their allocators wait for their submissions with what they name; their lists are kept.
        for mut p in std::mem::take(&mut self.parts) {
            crate::streamline::discard_pending(p.list.as_raw() as u64);
            crate::hwrt::list_reset(p.list.as_raw() as usize);
            let mut held = std::mem::take(&mut p.held);
            held.extend(p.states.take_textures());
            if p.last > done {
                self.retired.push((p.alloc, p.last, held));
            } else {
                self.retired.push((p.alloc, 0, Vec::new()));
            }
            self.spare.push(p.list);
        }
        let mut held = std::mem::take(&mut self.held);
        held.extend(self.states.take_textures());
        for r in self.retired.iter_mut().filter(|r| r.1 <= done) {
            r.2.clear();
        }
        if self.last > done {
            // The GPU may still be on this allocator (D3D12 lets the list be reset, not its allocator): it waits with
            // what it names, and the list records into one the GPU is done with, or a new one.
            let free = match self.retired.iter().position(|r| r.1 <= done) {
                Some(i) => Some(self.retired.swap_remove(i).0),
                None => gpu().and_then(|g| {
                    let _va = crate::mem::driver_allocates();
                    // SAFETY: plain creation.
                    unsafe { g.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.ok()
                }),
            };
            let Some(free) = free else {
                // (No allocator to be had: wait for this one.)
                if let Some(g) = gpu() {
                    g.wait_for(self.last);
                }
                drop(held);
                self.last = 0;
                // SAFETY: the GPU passed its last submission.
                unsafe { self.reopen() };
                return;
            };
            let old = std::mem::replace(&mut self.alloc, free);
            self.retired.push((old, self.last, held));
        } else {
            drop(held);
        }
        self.last = 0;
        // SAFETY: an allocator the GPU is done with.
        unsafe { self.reopen() };
    }

    fn close(&mut self) {
        self.written_twins.clear();
        crate::draw::closing(self);
        if self.open {
            crate::gputime::closing(&self.list, &mut self.times);
            // SAFETY: an open list of ours.
            let closed = unsafe { self.list.Close() };
            self.closed_ok = closed.is_ok();
            if let Err(e) = closed {
                // A list D3D12 refused is never run (running it removes the device).
                self.work = false;
                static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    tracing::error!(target: "nova", error = %e, "nova: a host list was refused at Close; not run");
                }
                debug_messages();
            }
            self.open = false;
        }
    }

    fn clear_target(&mut self, view: &TargetRecord, color: [f32; 4]) {
        if !self.open {
            return;
        }
        let Some((slot, texture)) = rtv_of(view) else {
            return;
        };
        self.states.want(&self.list, &texture, D3D12_RESOURCE_STATE_RENDER_TARGET);
        crate::draw::litwatch::touch(&self.list, &texture, || format!("clear render target to {color:?}"));
        // NOVA_CLEAR_TEST=1: the title's clears in magenta (whether a cleared target reaches the screen at all).
        static TEST: OnceLock<bool> = OnceLock::new();
        let color = if *TEST.get_or_init(|| std::env::var("NOVA_CLEAR_TEST").is_ok_and(|v| v == "1")) { [1.0, 0.0, 1.0, 1.0] } else { color };
        // A clear rewrites the texture: root tables prepped against its old contents are stale from
        // here on (same invalidation Targets/Copy/ClearUav/Barrier do in command_inner, draw.rs).
        // Via draw::clear_prepped: State.roots is private to draw.rs.
        crate::draw::clear_prepped(self);
        // SAFETY: an open list; the texture in RENDER_TARGET from here on (states.rs); our slot.
        unsafe { self.list.ClearRenderTargetView(slot, &color, None) };
        self.held.push(texture);
        self.work = true;
    }

    fn clear_depth(&mut self, view: &TargetRecord, flags: u32, depth: f32, stencil: u8) {
        crate::draw::clear_depth(self, view, flags, depth, stencil);
    }

    fn cut(&mut self) -> bool {
        if !self.open {
            return false;
        }
        let Some(g) = gpu() else {
            return false;
        };
        let done = g.done();
        // An allocator the GPU is done with, or a new one, and a host list on it.
        let alloc = match self.retired.iter().position(|r| r.1 <= done) {
            Some(i) => self.retired.swap_remove(i).0,
            None => {
                let _va = crate::mem::driver_allocates();
                // SAFETY: plain creation.
                match unsafe { g.device.CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT) } {
                    Ok(a) => a,
                    Err(_) => return false,
                }
            }
        };
        // SAFETY: an allocator the GPU is done with; a closed list of ours (spare) or a new one.
        let list = unsafe {
            let _ = alloc.Reset();
            match self.spare.pop() {
                Some(l) if l.Reset(&alloc, None).is_ok() => Some(l),
                _ => {
                    let _va = crate::mem::driver_allocates();
                    g.device.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).ok()
                }
            }
        };
        let Some(list) = list else {
            self.retired.push((alloc, 0, Vec::new()));
            return false;
        };
        // What was recorded so far: closed, a part of its own.
        crate::draw::closing(self);
        crate::gputime::closing(&self.list, &mut self.times);
        // SAFETY: an open list of ours.
        let closed_ok = unsafe { self.list.Close() }.is_ok();
        let part = Part {
            alloc: std::mem::replace(&mut self.alloc, alloc),
            list: std::mem::replace(&mut self.list, list),
            work: std::mem::take(&mut self.work) && closed_ok,
            closed_ok,
            held: std::mem::take(&mut self.held),
            states: std::mem::take(&mut self.states),
            last: 0,
            marks: std::mem::take(&mut self.marks),
            times: std::mem::take(&mut self.times),
            readbacks: std::mem::take(&mut self.readbacks),
            placed_uses: std::mem::take(&mut self.placed_uses),
        };
        self.list1 = self.list.cast::<ID3D12GraphicsCommandList1>().ok();
        self.list6 = self.list.cast::<ID3D12GraphicsCommandList6>().ok();
        self.written_twins.clear();
        self.parts.push(part);
        self.closed_ok = false;
        self.open = true;
        // The title's state, set again on the new list.
        crate::draw::after_cut(self);
        true
    }

    fn parts(&mut self) -> usize {
        self.parts.len() + 1
    }

    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn command(&mut self, c: &nova_d3d12x::host::Command<'_>) {
        if crate::draw::profiling() {
            let t0 = std::time::Instant::now();
            crate::draw::command(self, c);
            self.draw.rec_total_ns += t0.elapsed().as_nanos() as u64;
        } else {
            crate::draw::command(self, c);
        }
    }
}

/// Time spent in [`execute`] (ns), executions that ran on the GPU, and those with nothing for it.
pub static EXEC: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Sub-timings inside `execute()` (nanoseconds, only populated when `NOVA_PROFILE=1`):
/// `[0]` = `placed::record_for_submit`, `[1]` = `run_tracked_after`, `[2]` = mirror refresh inside `execute()`.
pub static EXEC_PROF: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// CPU timing (ns): [0] previous compose fence, [1] mirror scan, [2] texture watch, [3] recording, [4] DXGI Present.
pub static TIMING: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Async submission worker (`NOVA_SUBMIT_SPLIT`, default ON; set `NOVA_SUBMIT_SPLIT=0` for synchronous submit).
fn submit_split_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("NOVA_SUBMIT_SPLIT").is_some_and(|v| v == "0"))
}

struct SubmitJob {
    v: u64,
    used_placed: Vec<u64>,
    run: Vec<(ID3D12CommandList, crate::states::ListStates)>,
    readbacks: Vec<crate::draw::Readback>,
}

// SAFETY: D3D12 command lists & resources are free-threaded; ListStates and Readback are Send.
unsafe impl Send for SubmitJob {}

struct SubmitQueue {
    jobs: std::collections::VecDeque<SubmitJob>,
    sent: u64,
}

static SUBMIT_RESERVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUBMIT_SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUBMIT_STATE: OnceLock<(Mutex<SubmitQueue>, std::sync::Condvar)> = OnceLock::new();

fn submit_state() -> &'static (Mutex<SubmitQueue>, std::sync::Condvar) {
    SUBMIT_STATE.get_or_init(|| {
        let pair = (
            Mutex::new(SubmitQueue { jobs: std::collections::VecDeque::new(), sent: 0 }),
            std::sync::Condvar::new(),
        );
        if submit_split_on() {
            let _ = std::thread::Builder::new().name("nova-send".into()).spawn(|| {
                // SAFETY: raising priority of our own dedicated submission thread.
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
                }
                submit_worker_loop();
            });
        }
        pair
    })
}

fn reserve_fence() -> u64 {
    SUBMIT_RESERVED.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1
}

fn mark_submitted(v: u64) {
    let (lock, cv) = submit_state();
    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
    if v > q.sent {
        q.sent = v;
        SUBMIT_SENT.store(v, std::sync::atomic::Ordering::Release);
        cv.notify_all();
    }
}

fn wait_submitted(v: u64) {
    if v == 0 || SUBMIT_SENT.load(std::sync::atomic::Ordering::Acquire) >= v {
        return;
    }
    let (lock, cv) = submit_state();
    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
    while q.sent < v {
        q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

pub(crate) fn flush_submit_queue() {
    let target = SUBMIT_RESERVED.load(std::sync::atomic::Ordering::Acquire);
    wait_submitted(target);
}

fn submit_worker_loop() {
    use std::sync::atomic::Ordering::Relaxed;
    let (lock, cv) = submit_state();
    loop {
        let job = {
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            while q.jobs.is_empty() {
                q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.jobs.pop_front().unwrap()
        };
        let Some(g) = gpu() else {
            mark_submitted(job.v);
            continue;
        };
        let prof = crate::draw::profiling();
        let t_det = prof.then(std::time::Instant::now);
        let detiles = crate::placed::record_for_submit(&job.used_placed);
        if let Some(t) = t_det {
            EXEC_PROF[0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        let refs: Vec<(&ID3D12CommandList, &crate::states::ListStates)> =
            job.run.iter().map(|(l, s)| (l, s)).collect();
        if refs.is_empty() && detiles.is_none() {
            EXEC[2].fetch_add(1, Relaxed);
            // Still signal `job.v` so the monotonic fence sequence has no gaps.
            let _ = g.run_tracked_after_at(job.v, None, &[]);
            mark_submitted(job.v);
            continue;
        }
        EXEC[1].fetch_add(1, Relaxed);
        let t_sub = prof.then(std::time::Instant::now);
        let result = g.run_tracked_after_at(job.v, detiles.as_ref().map(|d| &d.list), &refs);
        if let Some(t) = t_sub {
            EXEC_PROF[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        if let Some(d) = detiles {
            crate::placed::submitted(d, result.as_ref().ok().copied());
        }
        mark_submitted(job.v);
        let SubmitJob { v, run, readbacks, .. } = job;
        if result.is_ok() {
            if !run.is_empty() || !readbacks.is_empty() {
                if let Some(c) = completions() {
                    let work: Work = Box::new(move || {
                        drop(run);
                        if !readbacks.is_empty() {
                            crate::draw::read_back(readbacks);
                        }
                    });
                    if let Err(std::sync::mpsc::SendError((_, work))) =
                        c.lock().unwrap_or_else(|e| e.into_inner()).send((v, work))
                    {
                        work();
                    }
                } else {
                    drop(run);
                    if !readbacks.is_empty() {
                        crate::draw::read_back(readbacks);
                    }
                }
            }
        } else {
            dred_report();
            if let Err(e) = result {
                static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !TOLD.swap(true, Relaxed) {
                    tracing::error!(target: "nova", error = %e, "nova: the host device failed running the title's lists");
                }
            }
        }
        debug_messages();
        crate::gputime::drain();
    }
}

/// ExecuteCommandLists: the host sides with work (parts of them: `NovaList::cut`), run and waited for (none: nothing
/// to wait for).
pub fn execute(lists: &mut [(&mut Box<dyn HostList>, usize)]) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let Some(g) = gpu() else {
        return;
    };
    let started = std::time::Instant::now();
    let mut run_owned: Vec<(ID3D12CommandList, crate::states::ListStates)> = Vec::new();
    let mut used_placed: Vec<u64> = Vec::new();
    for (l, i) in lists.iter_mut() {
        if let Some(n) = l.as_any().downcast_mut::<NovaList>() {
            if *i >= n.parts.len() {
                n.close();
            }
            let p = n.piece(*i);
            if *p.work && !p.closed_ok {
                let k = UNCLOSED[0].fetch_add(1, Relaxed);
                if k < 8 {
                    tracing::error!(target: "nova", open = p.open, "nova: the title ran a host list that was not closed successfully; left out");
                }
                continue;
            }
            if *p.work {
                // NOVA_SNAP (draw/snap.rs): its copies get their place in the GPU's order.
                crate::draw::snap_submitted(p.list.as_raw() as usize);
                crate::draw::litwatch::submitted(p.list.as_raw() as usize);
                for &addr in p.placed_uses {
                    if !used_placed.contains(&addr) {
                        used_placed.push(addr);
                    }
                }
                let cl: ID3D12CommandList = ID3D12CommandList::clone(p.list);
                let st = std::mem::take(p.states);
                run_owned.push((cl, st));
            }
        }
    }
    let prof = crate::draw::profiling();
    let t_em = prof.then(std::time::Instant::now);
    // Refresh GPU mirror tiles for any PC-RAM pages written by DirectStorage (O(dirty), ~0 ns when empty).
    crate::mem::refresh_dirty_mirrors();
    // Never run a full CPU mirror scan inside `execute()` during active rendering (scanning thousands of mirrored
    // pages stalled submissions by 50+ ms/frame): placed textures sync their own mirrors on demand in
    // `placed::record_for_submit()`, and `present()` runs a small time-budgeted slice each frame.
    // NOVA_SWEEP_EACH_SUBMIT=1 (local test): full CPU mirror sweep before every submission.
    static SWEEP_EACH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SWEEP_EACH.get_or_init(|| std::env::var("NOVA_SWEEP_EACH_SUBMIT").is_ok_and(|v| v == "1")) {
        let f = PRESENT_FRAME.load(Relaxed);
        MIRROR_SWEEP_FRAME.store(f, Relaxed);
        crate::mem::refresh_cpu_mirrors();
    } else {
        // During loading screens (when `present()` is not being called), run a small time-budgeted CPU mirror slice
        // periodically so CPU-VA writes still land without stalling submission.
        static LAST_FALLBACK_SCAN: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let no_recent_present = LAST_PRESENT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(500));
        if no_recent_present {
            let due = {
                let mut last = LAST_FALLBACK_SCAN.lock().unwrap_or_else(|e| e.into_inner());
                if last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(250)) {
                    *last = Some(std::time::Instant::now());
                    true
                } else {
                    false
                }
            };
            if due {
                crate::mem::refresh_cpu_mirrors_budgeted(512, 1_500);
            }
        }
    }
    if let Some(t) = t_em {
        EXEC_PROF[2].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }

    if submit_split_on() {
        // Backpressure guard: keep at most 32 submissions queued ahead of `nova-send`.
        let (lock, cv) = submit_state();
        let reserved = SUBMIT_RESERVED.load(Acquire);
        if reserved.saturating_sub(SUBMIT_SENT.load(Acquire)) >= 32 {
            wait_submitted(reserved.saturating_sub(16));
        }
        let mut readbacks = Vec::new();
        for (l, i) in lists.iter_mut() {
            if let Some(n) = l.as_any().downcast_mut::<NovaList>()
                && let p = n.piece(*i)
                && *p.work
            {
                readbacks.append(p.readbacks);
            }
        }
        // Reserve `v` while holding `q` so `q.jobs` is strictly ordered by monotonic `v` even if
        // multiple title threads call `execute()` concurrently (eliminates out-of-order `wait_submitted`).
        let v = {
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            let v = reserve_fence();
            q.jobs.push_back(SubmitJob { v, used_placed, run: run_owned, readbacks });
            cv.notify_one();
            v
        };
        for (l, i) in lists.iter_mut() {
            if let Some(n) = l.as_any().downcast_mut::<NovaList>()
                && let p = n.piece(*i)
                && *p.work
            {
                *p.last = v;
                crate::gputime::submitted(v, p.times);
                crate::streamline::submitted(p.list.as_raw() as u64);
                crate::streamline::hudless_submitted(p.list.as_raw() as u64);
                crate::hwrt::list_submitted(p.list.as_raw() as usize);
                if crate::draw::dred_on() {
                    let mut s = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
                    s.push_back((p.list.as_raw() as usize, p.marks.clone()));
                    while s.len() > 1024 {
                        s.pop_front();
                    }
                }
            }
        }
        EXEC[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        return;
    }

    // Synchronous fallback (`NOVA_SUBMIT_SPLIT=0`).
    static SUBMIT_ORDER: Mutex<()> = Mutex::new(());
    let result = {
        let _submit = SUBMIT_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        let t_det = prof.then(std::time::Instant::now);
        let detiles = crate::placed::record_for_submit(&used_placed);
        if let Some(t) = t_det {
            EXEC_PROF[0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        if run_owned.is_empty() && detiles.is_none() {
            EXEC[2].fetch_add(1, Relaxed);
            EXEC[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            return;
        }
        EXEC[1].fetch_add(1, Relaxed);
        let v = reserve_fence();
        let refs: Vec<(&ID3D12CommandList, &crate::states::ListStates)> =
            run_owned.iter().map(|(l, s)| (l, s)).collect();
        let t_sub = prof.then(std::time::Instant::now);
        let result = g.run_tracked_after_at(v, detiles.as_ref().map(|d| &d.list), &refs);
        if let Some(t) = t_sub {
            EXEC_PROF[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        if let Some(d) = detiles {
            crate::placed::submitted(d, result.as_ref().ok().copied());
        }
        mark_submitted(v);
        result
    };
    if let Ok(v) = result {
        let mut readbacks = Vec::new();
        for (l, i) in lists.iter_mut() {
            if let Some(n) = l.as_any().downcast_mut::<NovaList>()
                && let p = n.piece(*i)
                && *p.work
            {
                *p.last = v;
                readbacks.append(p.readbacks);
                crate::gputime::submitted(v, p.times);
                crate::streamline::submitted(p.list.as_raw() as u64);
                crate::streamline::hudless_submitted(p.list.as_raw() as u64);
                crate::hwrt::list_submitted(p.list.as_raw() as usize);
                if crate::draw::dred_on() {
                    let mut s = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
                    s.push_back((p.list.as_raw() as usize, p.marks.clone()));
                    while s.len() > 1024 {
                        s.pop_front();
                    }
                }
            }
        }
        if !run_owned.is_empty() || !readbacks.is_empty() {
            after_gpu(Box::new(move || {
                drop(run_owned);
                if !readbacks.is_empty() {
                    crate::draw::read_back(readbacks);
                }
            }));
        }
    }
    debug_messages();
    crate::gputime::drain();
    EXEC[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    if result.is_err() {
        dred_report();
    }
    if let Err(e) = result {
        static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !TOLD.swap(true, Relaxed) {
            tracing::error!(target: "nova", error = %e, "nova: the host device failed running the title's lists");
        }
    }
}

/// After the device went: what DRED saw (NOVA_D3D12_DEBUG=1), once: the page fault's address and the operations of
/// the lists that had not finished, with the last one done.
pub(crate) fn dred_report() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(g) = gpu() else {
            return;
        };
        let Ok(d) = windows::core::Interface::cast::<ID3D12DeviceRemovedExtendedData>(&g.device) else {
            tracing::warn!(target: "nova", "nova: DRED: no data (NOVA_D3D12_DEBUG=1 turns it on)");
            return;
        };
        // SAFETY: DRED's own outputs, read while the device object lives.
        unsafe {
            if let Ok(pf) = d.GetPageFaultAllocationOutput() {
                let name = |mut n: *const D3D12_DRED_ALLOCATION_NODE| {
                    let mut v = Vec::new();
                    while !n.is_null() && v.len() < 8 {
                        let node = &*n;
                        let text = if node.ObjectNameA.is_null() { String::new() } else { std::ffi::CStr::from_ptr(node.ObjectNameA.cast()).to_string_lossy().into_owned() };
                        v.push(format!("{}:{}", node.AllocationType.0, text));
                        n = node.pNext;
                    }
                    v
                };
                tracing::error!(
                    target: "nova",
                    page_fault_va = format_args!("{:#x}", pf.PageFaultVA),
                    existing = ?name(pf.pHeadExistingAllocationNode),
                    freed = ?name(pf.pHeadRecentFreedAllocationNode),
                    "nova: DRED page fault"
                );
            }
            // DRED 1.2: the unfinished lists' markers (the pipeline of each draw and dispatch, draw.rs), around the
            // operation the GPU was on.
            if let Ok(d1) = d.cast::<ID3D12DeviceRemovedExtendedData1>()
                && let Ok(b) = d1.GetAutoBreadcrumbsOutput1()
            {
                let mut node = b.pHeadAutoBreadcrumbNode;
                let mut k = 0;
                while !node.is_null() && k < 1_000_000 {
                    let n = &*node;
                    let done = if n.pLastBreadcrumbValue.is_null() { 0 } else { *n.pLastBreadcrumbValue };
                    if done < n.BreadcrumbCount && n.BreadcrumbContextsCount > 0 && !n.pBreadcrumbContexts.is_null() {
                        let contexts = std::slice::from_raw_parts(n.pBreadcrumbContexts, n.BreadcrumbContextsCount as usize);
                        let near: Vec<String> = contexts
                            .iter()
                            .filter(|c| c.BreadcrumbIndex + 3 >= done && c.BreadcrumbIndex <= done + 1)
                            .map(|c| format!("{}: {}", c.BreadcrumbIndex, c.pContextString.to_string().unwrap_or_default()))
                            .collect();
                        tracing::error!(target: "nova", done, count = n.BreadcrumbCount, ?near, "nova: DRED markers around the operation the GPU was on");
                    }
                    node = n.pNext;
                    k += 1;
                }
            }
            if let Ok(b) = d.GetAutoBreadcrumbsOutput() {
                // Every list DRED kept (the first 16 were all finished, run dred): the
                // unfinished ones, with the operations around the last one done.
                let mut node = b.pHeadAutoBreadcrumbNode;
                let (mut lists, mut unfinished) = (0u32, 0u32);
                while !node.is_null() && lists < 1_000_000 {
                    let n = &*node;
                    let done = if n.pLastBreadcrumbValue.is_null() { 0 } else { *n.pLastBreadcrumbValue };
                    let count = n.BreadcrumbCount;
                    if done < count {
                        unfinished += 1;
                        // The pipeline it was on: the list's marks (NOVA_DRED=1), the n-th for the n-th marker before
                        // the operation.
                        if done > 0 && !n.pCommandHistory.is_null() {
                            let markers = (0..done.min(count)).filter(|&i| (*n.pCommandHistory.add(i as usize)).0 == 0).count();
                            let raw = n.pCommandList.as_ref().map_or(0, |l| l.as_raw() as usize);
                            // A list object is recorded again while the GPU is still behind: the recording that hung is
                            // the one with as many markers as this node has, not simply the latest of that list.
                            let total = (0..count).filter(|&i| (*n.pCommandHistory.add(i as usize)).0 == 0).count();
                            let submitted = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
                            let same: Vec<Vec<String>> = submitted.iter().rev().filter(|(l, m)| *l == raw && m.len() == total).map(|(_, m)| m.clone()).collect();
                            let mut names: Vec<String> =
                                same.iter().filter_map(|m| markers.checked_sub(1).and_then(|k| m.get(k)).cloned()).collect();
                            names.dedup();
                            let around: Vec<String> = same
                                .first()
                                .map(|m| (markers.saturating_sub(3)..(markers + 2).min(m.len())).map(|k| format!("{}: {}", k + 1, m[k])).collect())
                                .unwrap_or_default();
                            let latest = submitted.iter().rev().find(|(l, _)| *l == raw).map(|(_, m)| m.len());
                            drop(submitted);
                            tracing::error!(target: "nova", done, markers, total, recordings = same.len(), latest_marks = ?latest, pipeline = ?names, ?around, "nova: DRED the pipeline the GPU was on");
                        }
                        if unfinished <= 8 {
                            let from = done.saturating_sub(8);
                            let to = (done + 8).min(count);
                            let ops: Vec<i32> = (from..to).map(|i| (*n.pCommandHistory.add(i as usize)).0).collect();
                            tracing::error!(
                                target: "nova",
                                done,
                                count,
                                ops_from = from,
                                ?ops,
                                "nova: DRED list not finished (ops: D3D12_AUTO_BREADCRUMB_OP; op `done` is the one the GPU was on)"
                            );
                        }
                    }
                    node = n.pNext;
                    lists += 1;
                }
                tracing::error!(target: "nova", lists, unfinished, "nova: DRED breadcrumbs");
            }
        }
    });
}

/// The debug layer's errors/corruptions since the last call (NOVA_D3D12_DEBUG=1), into the log (up to 5 per message ID,
/// 400 total; warnings/info skipped so one noisy warning does not hide later errors).
/// Under the debug layer: each error message as it is raised, on the thread whose call raised it, with that call's
/// stack (nova's frames) for the first few of each kind. The stored messages (`debug_messages`) come only at the next
/// submission, too late to tell which call or list was at fault ("Command lists must be successfully closed").
fn message_callback(device: &ID3D12Device) {
    unsafe extern "system" fn told(
        _category: D3D12_MESSAGE_CATEGORY,
        severity: D3D12_MESSAGE_SEVERITY,
        id: D3D12_MESSAGE_ID,
        text: windows::core::PCSTR,
        _context: *mut c_void,
    ) {
        if severity.0 > 1 {
            return;
        }
        static BY_ID: Mutex<Option<std::collections::HashMap<i32, u32>>> = Mutex::new(None);
        let n = {
            let mut map = BY_ID.lock().unwrap_or_else(|e| e.into_inner());
            let c = map.get_or_insert_with(Default::default).entry(id.0).or_insert(0);
            *c += 1;
            *c
        };
        if n > 3 {
            return;
        }
        // SAFETY: the runtime's NUL-terminated string, valid during the call.
        let text = unsafe { text.to_string() }.unwrap_or_default();
        let stack = std::backtrace::Backtrace::force_capture().to_string();
        let ours: Vec<&str> = stack.lines().map(str::trim).filter(|l| l.contains("nova")).take(24).collect();
        tracing::error!(target: "nova", id = id.0, severity = severity.0, n, stack = ?ours, "nova: D3D12 raised: {text}");
    }
    let Ok(q) = windows::core::Interface::cast::<ID3D12InfoQueue1>(device) else {
        tracing::warn!(target: "nova", "nova: no ID3D12InfoQueue1 (no message callback)");
        return;
    };
    let mut cookie = 0u32;
    // SAFETY: a plain function with no context; the cookie is ours.
    let r = unsafe { q.RegisterMessageCallback(Some(told), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie) };
    tracing::warn!(target: "nova", ok = r.is_ok(), "nova: D3D12 message callback");
}

pub(crate) fn debug_messages() {
    let Some(g) = gpu() else {
        return;
    };
    static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static BY_ID: std::sync::Mutex<Option<std::collections::HashMap<i32, u32>>> = std::sync::Mutex::new(None);
    let Ok(q) = windows::core::Interface::cast::<ID3D12InfoQueue>(&g.device) else {
        return;
    };
    // SAFETY: the info queue's own calls; each message read into a buffer of its size.
    unsafe {
        let n = q.GetNumStoredMessages();
        for i in 0..n {
            let mut len = 0usize;
            if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                continue;
            }
            let mut buf = vec![0u8; len];
            let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(m), &mut len).is_ok() && (*m).Severity.0 <= 2 {
                let id = (*m).ID.0;
                let text = std::ffi::CStr::from_ptr((*m).pDescription.cast()).to_string_lossy();
                // NOVA_GBV_FOCUS=<hash>,...: messages naming those pipelines (draw.rs names each pipeline object
                // under the debug layer) all logged, up to 2000, apart from the per-kind cap.
                static FOCUS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
                static FOCUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let focus = FOCUS.get_or_init(|| {
                    std::env::var("NOVA_GBV_FOCUS").unwrap_or_default().split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect()
                });
                let focused = focus.iter().any(|f| text.contains(f.as_str()));
                let show = if focused {
                    FOCUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2000
                } else {
                    let mut map = BY_ID.lock().unwrap_or_else(|e| e.into_inner());
                    let entry = map.get_or_insert_with(std::collections::HashMap::new).entry(id).or_insert(0);
                    *entry += 1;
                    *entry <= 30 && TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3000
                };
                if show {
                    tracing::warn!(target: "nova", id, severity = (*m).Severity.0, focused, "nova: D3D12 says: {text}");
                }
            }
        }
        q.ClearStoredMessages();
    }
}

// ---------- the window ----------

struct Presenter {
    hwnd: HWND,
    swap: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    allocs: [ID3D12CommandAllocator; BUFFERS as usize],
    list: ID3D12GraphicsCommandList,
    /// Per-back-buffer fence value of the present list's last submission using `allocs[slot]`.
    last: [u64; BUFFERS as usize],
}

// SAFETY: used under its lock only.
unsafe impl Send for Presenter {}

static PRESENTER: Mutex<Option<Presenter>> = Mutex::new(None);
static PRESENT_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The title's window: a visible window of this process with a client area, not one of the host's own. Nova's
/// runtime also makes a `NovaBackdrop` popup (nvrt-hle lifecycle.rs), and a process started under a
/// pseudoconsole owns a `PseudoConsoleWindow`; the first visible window was sometimes one of those, and the swap
/// chain went to it (as Nova's `pick_title_window` found). Of what is left, the largest.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: plain queries of a window handle EnumWindows gives.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == GetCurrentProcessId() && IsWindowVisible(hwnd).as_bool() {
                let mut class = [0u16; 64];
                let n = GetClassNameW(hwnd, &mut class).max(0) as usize;
                let class = String::from_utf16_lossy(&class[..n]);
                let ours = class == "NovaBackdrop" || class == "PseudoConsoleWindow";
                let mut area = RECT::default();
                if !ours && GetClientRect(hwnd, &mut area).is_ok() && area.right > area.left && area.bottom > area.top {
                    let size = (area.right - area.left) as i64 * (area.bottom - area.top) as i64;
                    (*(found.0 as *mut Vec<(usize, i64)>)).push((hwnd.0 as usize, size));
                }
            }
        }
        true.into()
    }
    let mut found: Vec<(usize, i64)> = Vec::new();
    // SAFETY: the callback writes into `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found.iter().max_by_key(|w| w.1).map(|&(h, _)| HWND(h as *mut c_void))
}

/// A swap-chain format for the back buffer's (flip swap chains take these four).
fn swap_format(format: u32) -> DXGI_FORMAT {
    match format {
        9..=10 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        23..=26 => DXGI_FORMAT_R10G10B10A2_UNORM,
        87..=93 => DXGI_FORMAT_B8G8R8A8_UNORM,
        _ => DXGI_FORMAT_R8G8B8A8_UNORM,
    }
}

/// Whether a texture of `format` copies into a swap chain of `swap` (the same typeless family).
fn copies_into(format: u32, swap: DXGI_FORMAT) -> bool {
    let family = |f: u32| match f {
        9..=14 => 1,
        23..=26 => 2,
        27..=32 => 3,
        87..=93 => 4,
        _ => 0,
    };
    let f = family(format);
    f != 0 && f == family(swap.0 as u32)
}

fn make_presenter(g: &Gpu, width: u32, height: u32, format: DXGI_FORMAT) -> windows::core::Result<Presenter> {
    let hwnd = title_window().ok_or_else(windows::core::Error::empty)?;
    // SAFETY: plain creation calls.
    unsafe {
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: BUFFERS,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            ..Default::default()
        };
        let factory2: IDXGIFactory2 = g.factory.cast()?;
        let swap: IDXGISwapChain3 = if let Some((proxy_factory, proxy_queue)) = crate::streamline::swap_chain_factory(&factory2) {
            let swap: IDXGISwapChain3 = proxy_factory.CreateSwapChainForHwnd(&proxy_queue, hwnd, &desc, None, None)?.cast()?;
            crate::streamline::swap_chain_made(true, &swap);
            swap
        } else {
            let swap: IDXGISwapChain3 = g.factory.CreateSwapChainForHwnd(&g.queue, hwnd, &desc, None, None)?.cast()?;
            crate::streamline::swap_chain_made(false, &swap);
            crate::streamline::present_hooked(swap)
        };
        let _ = g.factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        let mut allocs = Vec::with_capacity(BUFFERS as usize);
        for _ in 0..BUFFERS {
            allocs.push(g.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?);
        }
        let allocs: [ID3D12CommandAllocator; BUFFERS as usize] = allocs.try_into().expect("BUFFERS allocators");
        let list: ID3D12GraphicsCommandList = g.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocs[0], None)?;
        list.Close()?;
        tracing::warn!(target: "nova", width, height, format = format.0, adapter = %g.name, "nova: presenting to the title's window");
        set_window_title(hwnd, "Nova");
        Ok(Presenter { hwnd, swap, width, height, format, allocs, list, last: [0; BUFFERS as usize] })
    }
}

fn set_window_title(hwnd: HWND, text: &str) {
    // Calling `SetWindowTextW` synchronously from the render thread deadlocks Win32 if the window's UI thread is
    // waiting on the render thread (classic `WM_SETTEXT` cross-thread AB-BA deadlock). Dispatch on a dedicated worker.
    static TX: OnceLock<std::sync::mpsc::SyncSender<(usize, String)>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, String)>(4);
        let _ = std::thread::Builder::new().name("nova-title".into()).spawn(move || {
            while let Ok((h, s)) = rx.recv() {
                let wide: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
                // SAFETY: valid HWND and null-terminated UTF-16 string.
                let _ = unsafe { SetWindowTextW(HWND(h as *mut c_void), PCWSTR(wide.as_ptr())) };
            }
        });
        tx
    });
    let _ = tx.try_send((hwnd.0 as usize, text.to_owned()));
}

fn update_title_hud(hwnd: HWND, frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static HUD: Mutex<Option<(std::time::Instant, u64, u64, u64, u64)>> = Mutex::new(None);
    let mut hud = HUD.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let exec_ns = EXEC[0].load(Relaxed);
    let psos = crate::pso::COUNTS[2].load(Relaxed);
    let no_pso = crate::draw::COUNTS[1].load(Relaxed);
    match *hud {
        Some((prev_t, prev_f, prev_exec, prev_psos, prev_no_pso)) => {
            let dt = now.duration_since(prev_t).as_secs_f64();
            if dt >= 0.5 {
                let df = frame.saturating_sub(prev_f);
                let fps = df as f64 / dt;
                let frame_ms = if df > 0 { (dt * 1000.0) / df as f64 } else { 0.0 };
                let exec_ms = if df > 0 { exec_ns.saturating_sub(prev_exec) as f64 / 1e6 / df as f64 } else { 0.0 };
                let (_, vram_mb) = crate::placed::live_stats();
                let shaders_done = crate::pso::COUNTS[0].load(Relaxed);
                let shaders_refused = crate::pso::COUNTS[1].load(Relaxed);
                let shaders_total = nova_d3d12x::pipeline::KEPT[0].load(Relaxed);
                let building_shaders = shaders_done + shaders_refused < shaders_total;
                let pending_psos = crate::pso::pending_count();
                let building_psos = pending_psos > 0 || psos > prev_psos || no_pso > prev_no_pso;
                let vram_str = if let Some((used, budget, _, _)) = gpu().and_then(|g| g.vram_info()) {
                    format!(
                        "VRAM {:.2}/{:.2} GB (Tex {:.2} GB)",
                        used as f64 / (1024.0 * 1024.0 * 1024.0),
                        budget as f64 / (1024.0 * 1024.0 * 1024.0),
                        vram_mb as f64 / 1024.0
                    )
                } else {
                    format!("Tex VRAM {:.2} GB", vram_mb as f64 / 1024.0)
                };
                let mut title = format!(
                    "Nova  |  {fps:.1} FPS ({frame_ms:.1} ms)  |  Exec {exec_ms:.1} ms  |  {vram_str}"
                );
                if building_shaders {
                    title.push_str(&format!("  |  Shaders {shaders_done}/{shaders_total}"));
                }
                if pending_psos > 0 {
                    title.push_str(&format!("  |  PSOs {psos} (building, {pending_psos} queued)"));
                } else if building_psos {
                    title.push_str(&format!("  |  PSOs {psos} (building)"));
                } else {
                    title.push_str(&format!("  |  PSOs {psos}"));
                }
                set_window_title(hwnd, &title);
                *hud = Some((now, frame, exec_ns, psos, no_pso));
            }
        }
        None => {
            set_window_title(hwnd, "Nova");
            *hud = Some((now, frame, exec_ns, psos, no_pso));
        }
    }
}

/// One frame: the title's back buffer's host texture copied into the next buffer, or a colour of the frame while it
/// has none.
/// The console's second present plane (the interface, drawn at 3840x2160 with alpha over the 1920x1080 scene plane:
/// run show, the menu's draws all went there): its image, noted each frame (lib.rs
/// `planes_seen`). The display hardware puts it over the first; here a pass of ours does (`overlay`).
static PLANE1: Mutex<usize> = Mutex::new(0);

pub(crate) fn note_planes(planes: &[nova_d3d12x::queue::PlaneSeen]) {
    *PLANE1.lock().unwrap_or_else(|e| e.into_inner()) = planes.get(1).map_or(0, |p| p.0 as usize);
}

/// The interface plane's pass: a full-window triangle sampling it, blended over the scene (premultiplied alpha).
struct Overlay {
    root: ID3D12RootSignature,
    heap: ID3D12DescriptorHeap,
    step: u32,
    ps: ID3DBlob,
    vs: ID3DBlob,
    psos: Mutex<HashMap<i32, ID3D12PipelineState>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Overlay {}
// SAFETY: as above.
unsafe impl Sync for Overlay {}

const OVERLAY_HLSL: &str = r#"
struct V { float4 p : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint id : SV_VertexID) {
    V o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.uv = uv;
    o.p = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
Texture2D t : register(t0);
SamplerState s : register(s0);
float4 ps(V i) : SV_Target { return t.Sample(s, i.uv); }
"#;

fn compile(entry: windows::core::PCSTR, target: windows::core::PCSTR) -> Option<ID3DBlob> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: our source; out pointers of ours.
    let r = unsafe {
        D3DCompile(
            OVERLAY_HLSL.as_ptr().cast(),
            OVERLAY_HLSL.len(),
            windows::core::s!("nova overlay"),
            None,
            None::<&windows::Win32::Graphics::Direct3D::ID3DInclude>,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = r {
        let text = errors.map(|b| unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned()
        });
        tracing::error!(target: "nova", error = %e, ?text, "nova present: the overlay shader does not compile");
    }
    code
}

fn overlay(g: &Gpu) -> Option<&'static Overlay> {
    static O: OnceLock<Option<Overlay>> = OnceLock::new();
    O.get_or_init(|| {
        let vs = compile(windows::core::s!("vs"), windows::core::s!("vs_5_0"))?;
        let ps = compile(windows::core::s!("ps"), windows::core::s!("ps_5_0"))?;
        // SAFETY (all): plain creation from data of ours.
        unsafe {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let sampler = D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..Default::default()
            };
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &param,
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).ok()?;
            let blob = blob?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = g.device.CreateRootSignature(0, bytes).ok()?;
            let heap: ID3D12DescriptorHeap = g
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 128,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            let step = g.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            tracing::warn!(target: "nova", "nova present: interface plane pass ready");
            Some(Overlay { root, heap, step, ps, vs, psos: Mutex::new(HashMap::new()) })
        }
    })
    .as_ref()
}

fn overlay_pso(g: &Gpu, o: &Overlay, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
    let mut psos = o.psos.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = psos.get(&format.0) {
        return Some(p.clone());
    }
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        LogicOpEnable: false.into(),
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(&o.root) },
        // SAFETY: live blobs.
        VS: unsafe { D3D12_SHADER_BYTECODE { pShaderBytecode: o.vs.GetBufferPointer(), BytecodeLength: o.vs.GetBufferSize() } },
        PS: unsafe { D3D12_SHADER_BYTECODE { pShaderBytecode: o.ps.GetBufferPointer(), BytecodeLength: o.ps.GetBufferSize() } },
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    desc.RTVFormats[0] = format;
    // SAFETY: a description of live parts.
    let pso: ID3D12PipelineState = unsafe { g.device.CreateGraphicsPipelineState(&desc) }.ok()?;
    psos.insert(format.0, pso.clone());
    Some(pso)
}

fn planes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("NOVA_PLANES").is_ok_and(|v| v == "0"))
}

/// The target drawn into most in the frame (present), probed with the planes.
static BUSIEST: Mutex<Option<ID3D12Resource>> = Mutex::new(None);
/// Top render targets (>= 1280x720) drawn into in the probed frame (G-Buffer / lighting diagnostics).
static EXTRA_PROBES: Mutex<Vec<(String, ID3D12Resource)>> = Mutex::new(Vec::new());
/// The render targets of NOVA_DUMP's draws (draw/dump.rs), probed with the rest every 150 frames.
pub(crate) static DUMP_PROBES: Mutex<Vec<(String, ID3D12Resource)>> = Mutex::new(Vec::new());

pub(crate) struct Probe {
    pub(crate) name: String,
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    row_bytes: u64,
    width: u32,
    format: i32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Probe {}

/// Records a copy of `t`'s first level into a readback buffer (`list` open; `t` in COPY_SOURCE by then).
pub(crate) fn probe(g: &Gpu, list: &ID3D12GraphicsCommandList, name: impl Into<String>, t: &ID3D12Resource) -> Option<Probe> {
    // SAFETY (all): plain queries and creation; a copy into a buffer of ours.
    unsafe {
        let d = t.GetDesc();
        if d.SampleDesc.Count != 1 {
            return None;
        }
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        g.device.GetCopyableFootprints(&d, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        if total == 0 || total == u64::MAX || rows == 0 || row_bytes == 0 {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut b: Option<ID3D12Resource> = None;
        g.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut b,
            )
            .ok()?;
        let b = b?;
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&b),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(t),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        Some(Probe { name: name.into(), buffer: b, footprint: fp, rows, row_bytes, width: d.Width as u32, format: d.Format.0 })
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal
            let val = (mant as f32) * (2.0f32).powi(-24);
            return if sign != 0 { -val } else { val };
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f)
}

fn f11_to_f32(bits: u32) -> f32 {
    let exp = (bits >> 6) & 0x1F;
    let mant = bits & 0x3F;
    if exp == 0 {
        (mant as f32) * (2.0f32).powi(-20)
    } else if exp == 31 {
        0.0
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 17))
    }
}

fn f10_to_f32(bits: u32) -> f32 {
    let exp = (bits >> 5) & 0x1F;
    let mant = bits & 0x1F;
    if exp == 0 {
        (mant as f32) * (2.0f32).powi(-19)
    } else if exp == 31 {
        0.0
    } else {
        f32::from_bits(((exp + 112) << 23) | (mant << 18))
    }
}

/// What a probe saw: pixels with any byte not zero, RGB not zero, and mean colour (0..255 scale for UNORM, float for HDR).
pub(crate) fn probe_report(p: Probe, frame: u64) {
    // SAFETY: a readback buffer the GPU finished writing; read within its size.
    unsafe {
        let mut at: *mut std::ffi::c_void = std::ptr::null_mut();
        if p.buffer.Map(0, None, Some(&mut at)).is_err() || at.is_null() {
            return;
        }
        let base = at.cast::<u8>().add(p.footprint.Offset as usize);
        let pitch = p.footprint.Footprint.RowPitch as usize;
        let bpp = (p.row_bytes as usize / p.width.max(1) as usize).max(1);
        let (mut seen, mut lit, mut rgb_lit, mut alpha) = (0u64, 0u64, 0u64, 0u64);
        let mut sum_f = [0.0f64; 3];
        // A large R16G16B16A16_FLOAT target (the lit scene): a 40x18 map of where its RGB is exactly zero.
        const MAP_W: usize = 40;
        const MAP_H: usize = 18;
        let mapping = p.format == 10 && bpp == 8 && p.width >= 1280;
        let mut cells = vec![(0u32, 0u32); MAP_W * MAP_H];
        // With the map: the mean luminance in full precision, and a sum of the sampled pixels' bits (any change to
        // what a pass leaves shows as a different sum).
        let (mut lum_sum, mut bits_sum) = (0.0f64, 0u64);
        for y in (0..p.rows as usize).step_by(4) {
            let row = base.add(y * pitch);
            for x in (0..p.width as usize).step_by(4) {
                let px = std::slice::from_raw_parts(row.add(x * bpp), bpp);
                seen += 1;
                if px.iter().any(|&b| b != 0) {
                    lit += 1;
                }
                match (p.format, bpp) {
                    // R11G11B10_FLOAT
                    (26, 4) => {
                        let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        let r = f11_to_f32(v & 0x7FF);
                        let g = f11_to_f32((v >> 11) & 0x7FF);
                        let b = f10_to_f32((v >> 22) & 0x3FF);
                        if r > 0.0 || g > 0.0 || b > 0.0 {
                            rgb_lit += 1;
                        }
                        if r.is_finite() { sum_f[0] += f64::from(r.min(100.0)) * 255.0; }
                        if g.is_finite() { sum_f[1] += f64::from(g.min(100.0)) * 255.0; }
                        if b.is_finite() { sum_f[2] += f64::from(b.min(100.0)) * 255.0; }
                    }
                    // R10G10B10A2_TYPELESS / UNORM / UINT
                    (23 | 24 | 25, 4) => {
                        let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        let r = v & 0x3FF;
                        let g = (v >> 10) & 0x3FF;
                        let b = (v >> 20) & 0x3FF;
                        let a = (v >> 30) & 0x3;
                        if r != 0 || g != 0 || b != 0 {
                            rgb_lit += 1;
                        }
                        if a != 0 {
                            alpha += 1;
                        }
                        sum_f[0] += f64::from(r) * (255.0 / 1023.0);
                        sum_f[1] += f64::from(g) * (255.0 / 1023.0);
                        sum_f[2] += f64::from(b) * (255.0 / 1023.0);
                    }
                    // R16G16B16A16_FLOAT
                    (10, 8) => {
                        let r = f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                        let g = f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                        let b = f16_to_f32(u16::from_le_bytes([px[4], px[5]]));
                        let a = f16_to_f32(u16::from_le_bytes([px[6], px[7]]));
                        if mapping {
                            let c = &mut cells[(y * MAP_H / p.rows as usize) * MAP_W + x * MAP_W / p.width as usize];
                            c.0 += 1;
                            if px[..6].iter().all(|&b| b == 0) {
                                c.1 += 1;
                            }
                            if r.is_finite() && g.is_finite() && b.is_finite() {
                                lum_sum += 0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b);
                            }
                            bits_sum = bits_sum.wrapping_mul(31).wrapping_add(u64::from_le_bytes([px[0], px[1], px[2], px[3], px[4], px[5], px[6], px[7]]));
                        }
                        if r.abs() > 1e-5 || g.abs() > 1e-5 || b.abs() > 1e-5 {
                            rgb_lit += 1;
                        }
                        if a.abs() > 1e-5 {
                            alpha += 1;
                        }
                        if r.is_finite() { sum_f[0] += f64::from(r.clamp(-10.0, 100.0)) * 255.0; }
                        if g.is_finite() { sum_f[1] += f64::from(g.clamp(-10.0, 100.0)) * 255.0; }
                        if b.is_finite() { sum_f[2] += f64::from(b.clamp(-10.0, 100.0)) * 255.0; }
                    }
                    // Generic 4-byte (R8G8B8A8 / B8G8R8A8 / etc.)
                    (_, 4) => {
                        if px[0] != 0 || px[1] != 0 || px[2] != 0 {
                            rgb_lit += 1;
                        }
                        if px[3] != 0 {
                            alpha += 1;
                        }
                        for c in 0..3 {
                            sum_f[c] += f64::from(px[c]);
                        }
                    }
                    // Generic 8-byte (R16G16B16A16_UNORM etc.)
                    (_, 8) => {
                        let r = u16::from_le_bytes([px[0], px[1]]);
                        let g = u16::from_le_bytes([px[2], px[3]]);
                        let b = u16::from_le_bytes([px[4], px[5]]);
                        let a = u16::from_le_bytes([px[6], px[7]]);
                        if r != 0 || g != 0 || b != 0 {
                            rgb_lit += 1;
                        }
                        if a != 0 {
                            alpha += 1;
                        }
                        sum_f[0] += f64::from(r) / 257.0;
                        sum_f[1] += f64::from(g) / 257.0;
                        sum_f[2] += f64::from(b) / 257.0;
                    }
                    _ => {}
                }
            }
        }
        // Small R11G11B10 / R16_FLOAT targets (NOVA_DUMP's, the exposure chain's): every pixel, the black ones and where.
        if u64::from(p.width) * u64::from(p.rows) <= 1 << 17 && matches!((p.format, bpp), (26, 4) | (54, 2)) {
            let (mut zero, mut special, mut min_lit) = (0u64, 0u64, f32::MAX);
            let mut boxed = (u32::MAX, u32::MAX, 0u32, 0u32);
            let mut first = Vec::new();
            for y in 0..p.rows as usize {
                let row = base.add(y * pitch);
                for x in 0..p.width as usize {
                    let px = std::slice::from_raw_parts(row.add(x * bpp), bpp);
                    let (v, odd) = if p.format == 26 {
                        let w = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                        let odd = (w >> 6) & 0x1F == 31 || (w >> 17) & 0x1F == 31 || (w >> 27) & 0x1F == 31;
                        (0.2126 * f11_to_f32(w & 0x7FF) + 0.7152 * f11_to_f32((w >> 11) & 0x7FF) + 0.0722 * f10_to_f32((w >> 22) & 0x3FF), odd)
                    } else {
                        let h = u16::from_le_bytes([px[0], px[1]]);
                        (f16_to_f32(h), (h >> 10) & 0x1F == 31)
                    };
                    if odd {
                        special += 1;
                    } else if v <= 0.0 {
                        zero += 1;
                        let (x, y) = (x as u32, y as u32);
                        boxed = (boxed.0.min(x), boxed.1.min(y), boxed.2.max(x), boxed.3.max(y));
                        if first.len() < 8 {
                            first.push((x, y));
                        }
                    } else {
                        min_lit = min_lit.min(v);
                    }
                }
            }
            tracing::warn!(target: "nova", frame, what = %p.name, width = p.width, height = p.rows, format = p.format, zero, inf_or_nan = special, min_not_zero = min_lit, zero_box = ?boxed, ?first, "nova probe: black pixels of a small target");
        }
        p.buffer.Unmap(0, None);
        if mapping {
            // ' ' under 10% of the cell's pixels zero, '.' under 50%, '+' under 90%, '#' the rest.
            let rows: Vec<String> = cells
                .chunks(MAP_W)
                .map(|row| {
                    row.iter()
                        .map(|&(n, z)| {
                            let f = f64::from(z) / f64::from(n.max(1));
                            if f < 0.1 { ' ' } else if f < 0.5 { '.' } else if f < 0.9 { '+' } else { '#' }
                        })
                        .collect::<String>()
                })
                .map(|r| format!("|{r}|"))
                .collect();
            let mean_lum = lum_sum / f64::from(cells.iter().map(|c| c.0).sum::<u32>().max(1));
            tracing::warn!(target: "nova", frame, what = %p.name, mean_lum = %format!("{mean_lum:.3e}"), bits = %format!("{bits_sum:016x}"), map = %rows.join("
"), "nova probe: where the lit target's RGB is zero");
        }
        let denom = seen.max(1) as f64;
        let mean: Vec<i64> = sum_f.iter().map(|s| (*s / denom).round() as i64).collect();
        tracing::warn!(
            target: "nova",
            frame,
            what = %p.name,
            width = p.width,
            height = p.rows,
            format = p.format,
            bpp,
            pixels_seen = seen,
            not_zero = lit,
            rgb_not_zero = rgb_lit,
            with_alpha = alpha,
            ?mean,
            "nova probe: a target's pixels"
        );
    }
}

fn sync_interval() -> u32 {
    static INTERVAL: OnceLock<u32> = OnceLock::new();
    *INTERVAL.get_or_init(|| {
        let interval = u32::from(!std::env::var("NOVA_VSYNC").is_ok_and(|v| v == "0"));
        tracing::info!(target: "nova", interval, "nova present: DXGI sync interval");
        interval
    })
}

fn show(g: &Gpu, p: &mut Presenter, back: Option<HostTexture>, ui: Option<HostTexture>, frame: u64) -> windows::core::Result<()> {
    // Live F11 borderless fullscreen toggle + saved preference restore.
    crate::splash::poll_hotkeys(p.hwnd);
    crate::osd::poll_hotkeys();
    let interval = crate::osd::vsync_interval().unwrap_or_else(sync_interval);
    let startup_overlay = if crate::splash::active() {
        let overlay = overlay(g).and_then(|o| overlay_pso(g, o, p.format).map(|pso| (o, pso)));
        if overlay.is_none() {
            crate::splash::dismiss();
        }
        overlay
    } else {
        None
    };
    // NOVA_SNAP (draw/snap.rs): mid-frame copies whose lists ran by now are reported.
    crate::draw::snap_flush();
    // Every 150 frames: the title's waits between queues (nova-d3d12x queue.rs) as honoured since the start.
    if frame % 150 == 2 && nova_d3d12x::queue::waits_on() {
        let w: Vec<u64> = nova_d3d12x::queue::WAIT_COUNTS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
        tracing::info!(target: "nova", frame, cut = w[0], uncut = w[1], held = w[2], forced_present = w[4], forced_fence = w[5], most_held = w[6], fence_waits = w[7], "nova queue waits");
    }
    // Every 150 frames: what the planes and the top render targets hold.
    let probing = frame % 150 == 1;
    let probe_back = back.as_ref().map(|b| b.texture.clone()).filter(|_| probing);
    let probe_ui = ui.as_ref().map(|u| u.texture.clone()).filter(|_| probing);
    let probe_busy = if probing { BUSIEST.lock().unwrap_or_else(|e| e.into_inner()).take() } else { None };
    let probe_extra = if probing { std::mem::take(&mut *EXTRA_PROBES.lock().unwrap_or_else(|e| e.into_inner())) } else { Vec::new() };
    let t = (frame % 180) as f32 / 180.0 * std::f32::consts::TAU;
    let color = [0.15 + 0.15 * t.sin(), 0.25 + 0.2 * (t + 2.1).sin(), 0.35 + 0.2 * (t + 4.2).sin(), 1.0];
    // Wait only for the allocator slot of the current swap-chain back buffer (BUFFERS frames behind)
    // instead of stalling every present on the immediately preceding frame's GPU fence.
    // SAFETY: `p.swap` is valid.
    let i = unsafe { p.swap.GetCurrentBackBufferIndex() };
    let slot = (i as usize) % p.allocs.len();
    let t_wait = std::time::Instant::now();
    g.wait_for(p.last[slot]);
    TIMING[0].fetch_add(t_wait.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: our device, list and swap chain; this slot's last submission ran.
    unsafe {
        let buffer: ID3D12Resource = p.swap.GetBuffer(i)?;
        p.allocs[slot].Reset()?;
        p.list.Reset(&p.allocs[slot], None)?;
        let mut states = crate::states::ListStates::default();
        let handle = g.slot(TARGET_VIEWS + i);
        g.device.CreateRenderTargetView(&buffer, None, handle);
        let mut now = match back.as_ref().filter(|b| copies_into(b.format, p.format)) {
            Some(b) => {
                // (The title's texture from wherever its last list left it: the prelude, states.rs.)
                states.want(&p.list, &b.texture, D3D12_RESOURCE_STATE_COPY_SOURCE);
                p.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
                p.list.CopyResource(&buffer, &b.texture);
                D3D12_RESOURCE_STATE_COPY_DEST
            }
            None => {
                p.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                p.list.ClearRenderTargetView(handle, &color, None);
                D3D12_RESOURCE_STATE_RENDER_TARGET
            }
        };
        // The interface plane over it, as the console's display does.
        if let Some(u) = ui.as_ref()
            && let Some(o) = overlay(g)
            && let Some(pso) = overlay_pso(g, o, p.format)
        {
            if now != D3D12_RESOURCE_STATE_RENDER_TARGET {
                p.list.ResourceBarrier(&[transition(&buffer, now, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                now = D3D12_RESOURCE_STATE_RENDER_TARGET;
            }
            states.want(&p.list, &u.texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            let k = (frame % 64) as usize * o.step as usize;
            let mut cpu = o.heap.GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += k;
            let mut gpu_at = o.heap.GetGPUDescriptorHandleForHeapStart();
            gpu_at.ptr += k as u64;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(nova_d3d12x::format::typed_of(u.format) as i32),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            };
            g.device.CreateShaderResourceView(&u.texture, Some(&raw const srv), cpu);
            p.list.SetDescriptorHeaps(&[Some(o.heap.clone())]);
            p.list.SetGraphicsRootSignature(&o.root);
            p.list.SetPipelineState(&pso);
            p.list.SetGraphicsRootDescriptorTable(0, gpu_at);
            p.list.RSSetViewports(&[D3D12_VIEWPORT { Width: p.width as f32, Height: p.height as f32, MaxDepth: 1.0, ..Default::default() }]);
            p.list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: p.width as i32, bottom: p.height as i32 }]);
            p.list.OMSetRenderTargets(1, Some(&raw const handle), false, None);
            p.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            p.list.DrawInstanced(3, 1, 0, 0);
        }
        // Startup shader/pipeline pre-build prompt & progress screen (before the menu).
        if let Some((o, pso)) = &startup_overlay
            && let Some(stex) = crate::splash::step_and_upload(g, &p.list)
        {
            if now != D3D12_RESOURCE_STATE_RENDER_TARGET {
                p.list.ResourceBarrier(&[transition(&buffer, now, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                now = D3D12_RESOURCE_STATE_RENDER_TARGET;
            }
            let k = (64 + (frame % 64) as usize) * o.step as usize;
            let mut cpu = o.heap.GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += k;
            let mut gpu_at = o.heap.GetGPUDescriptorHandleForHeapStart();
            gpu_at.ptr += k as u64;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            };
            g.device.CreateShaderResourceView(&stex, Some(&raw const srv), cpu);
            p.list.SetDescriptorHeaps(&[Some(o.heap.clone())]);
            p.list.SetGraphicsRootSignature(&o.root);
            p.list.SetPipelineState(pso);
            p.list.SetGraphicsRootDescriptorTable(0, gpu_at);
            p.list.RSSetViewports(&[D3D12_VIEWPORT { Width: p.width as f32, Height: p.height as f32, MaxDepth: 1.0, ..Default::default() }]);
            p.list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: p.width as i32, bottom: p.height as i32 }]);
            p.list.OMSetRenderTargets(1, Some(&raw const handle), false, None);
            p.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            p.list.DrawInstanced(3, 1, 0, 0);
        }
        if crate::osd::is_open() {
            if now != D3D12_RESOURCE_STATE_COPY_DEST {
                p.list.ResourceBarrier(&[transition(&buffer, now, D3D12_RESOURCE_STATE_COPY_DEST)]);
                now = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            crate::osd::draw(g, &p.list, &buffer, p.width, p.height, p.format, frame);
        }
        p.list.ResourceBarrier(&[transition(&buffer, now, D3D12_RESOURCE_STATE_PRESENT)]);
        let mut probes = Vec::new();
        for (name, t) in [("scene plane", probe_back), ("interface plane", probe_ui), ("busiest target", probe_busy)] {
            if let Some(t) = t {
                states.want(&p.list, &t, D3D12_RESOURCE_STATE_COPY_SOURCE);
                probes.extend(probe(g, &p.list, name, &t));
            }
        }
        // NOVA_PROBE_DUMP_EVERY=n (local): the dumped passes' textures every n frames, not every 150.
        static DUMP_EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let dump_every = *DUMP_EVERY.get_or_init(|| std::env::var("NOVA_PROBE_DUMP_EVERY").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(150));
        let probing_dumped = probing || frame % dump_every == 1;
        let probe_dumped: Vec<(String, ID3D12Resource)> = if probing_dumped { DUMP_PROBES.lock().unwrap_or_else(|e| e.into_inner()).clone() } else { Vec::new() };
        for (name, t) in probe_extra.into_iter().chain(probe_dumped) {
            states.want(&p.list, &t, D3D12_RESOURCE_STATE_COPY_SOURCE);
            probes.extend(probe(g, &p.list, name, &t));
        }
        p.list.Close()?;
        p.last[slot] = g.run_tracked(&[(&p.list, &states)])?;
        if !probes.is_empty() {
            after_gpu(Box::new(move || {
                for pr in probes {
                    probe_report(pr, frame);
                }
            }));
        }
        let planes = crate::streamline::Planes {
            base: match &back {
                Some(b) => (&b.texture, states.current(&b.texture).unwrap_or(D3D12_RESOURCE_STATE_COMMON).0 as u32),
                None => (&buffer, D3D12_RESOURCE_STATE_PRESENT.0 as u32),
            },
            overlay: ui.as_ref().map(|u| {
                (&u.texture, states.current(&u.texture).unwrap_or(D3D12_RESOURCE_STATE_COMMON).0 as u32)
            }),
            size: [p.width, p.height],
        };
        let presenting = crate::streamline::present_begins(frame, planes, false);
        let present_interval = if crate::streamline::framegen_active() { 0 } else { interval };
        let t_pres = std::time::Instant::now();
        let presented = p.swap.Present(present_interval, DXGI_PRESENT(0));
        TIMING[4].fetch_add(t_pres.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        crate::streamline::present_ends(presenting);
        presented.ok()?;
    }
    // If the user chose to pre-build pipelines before the menu, keep refreshing the progress bar
    // at ~30 Hz until the queues drain or ESC is pressed.
    if crate::splash::is_building() {
        let mut tick = frame.wrapping_add(1);
        while crate::splash::is_building() {
            crate::splash::poll_hotkeys(p.hwnd);
            std::thread::sleep(std::time::Duration::from_millis(33));
            // SAFETY: `p.swap` is valid.
            let i = unsafe { p.swap.GetCurrentBackBufferIndex() };
            let slot = (i as usize) % p.allocs.len();
            g.wait_for(p.last[slot]);
            unsafe {
                let buffer: ID3D12Resource = p.swap.GetBuffer(i)?;
                p.allocs[slot].Reset()?;
                p.list.Reset(&p.allocs[slot], None)?;
                let handle = g.slot(TARGET_VIEWS + i);
                g.device.CreateRenderTargetView(&buffer, None, handle);
                p.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                if let Some((o, pso)) = &startup_overlay
                    && let Some(stex) = crate::splash::step_and_upload(g, &p.list)
                {
                    let k = (64 + (tick % 64) as usize) * o.step as usize;
                    let mut cpu = o.heap.GetCPUDescriptorHandleForHeapStart();
                    cpu.ptr += k;
                    let mut gpu_at = o.heap.GetGPUDescriptorHandleForHeapStart();
                    gpu_at.ptr += k as u64;
                    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
                    };
                    g.device.CreateShaderResourceView(&stex, Some(&raw const srv), cpu);
                    p.list.SetDescriptorHeaps(&[Some(o.heap.clone())]);
                    p.list.SetGraphicsRootSignature(&o.root);
                    p.list.SetPipelineState(pso);
                    p.list.SetGraphicsRootDescriptorTable(0, gpu_at);
                    p.list.RSSetViewports(&[D3D12_VIEWPORT { Width: p.width as f32, Height: p.height as f32, MaxDepth: 1.0, ..Default::default() }]);
                    p.list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: p.width as i32, bottom: p.height as i32 }]);
                    p.list.OMSetRenderTargets(1, Some(&raw const handle), false, None);
                    p.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    p.list.DrawInstanced(3, 1, 0, 0);
                }
                p.list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)]);
                p.list.Close()?;
                let states = crate::states::ListStates::default();
                p.last[slot] = g.run_tracked(&[(&p.list, &states)])?;
                p.swap.Present(interval, DXGI_PRESENT(0)).ok()?;
            }
            tick = tick.wrapping_add(1);
        }
    }
    Ok(())
}

/// PresentX's host side.
/// Draws into each render target since the last present (draw.rs), to say in the log where the frame's drawing went
/// and, with NOVA_SHOW=busiest, to show the target drawn into most instead of the title's back buffer (the screen
/// stayed black with draws running: run temporal).
static DRAWN: Mutex<Option<HashMap<usize, (ID3D12Resource, u64)>>> = Mutex::new(None);

pub(crate) fn drawn_into(t: &ID3D12Resource) {
    // Only record target draw counts on the frame that will be logged/probed (every 150 frames) or when
    // NOVA_SHOW=busiest is active; avoids global mutex contention across all recording threads on every draw.
    if !show_busiest() && PRESENT_FRAME.load(std::sync::atomic::Ordering::Relaxed) % 150 != 0 {
        return;
    }
    let mut m = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(HashMap::new).entry(t.as_raw() as usize).or_insert_with(|| (t.clone(), 0)).1 += 1;
}

fn show_busiest() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("NOVA_SHOW").is_ok_and(|v| v == "busiest"))
}

static LAST_PRESENT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
/// Incremented once per `present()` call (used by `descriptor::ensure_bindless` to scan once per frame).
pub static PRESENT_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Frame number for which `execute()` already ran `refresh_cpu_mirrors()` (avoids triple-sweeping in menu/video).
static MIRROR_SWEEP_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Periodic (5 s) VRAM telemetry log emitted when `NOVA_PROFILE=1`: DXGI local/shared usage vs budget,
/// placed textures, host render-target/depth textures, detile staging pool, and mirrored pages.
fn log_vram_profile(frame: u64) {
    if !crate::draw::profiling() {
        return;
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let due = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5)) {
            *last = Some(std::time::Instant::now());
            true
        } else {
            false
        }
    };
    if !due {
        return;
    }
    let (vram_used_mb, vram_budget_mb, vram_pct, shared_used_mb) =
        if let Some((used, budget, shared, _)) = gpu().and_then(|g| g.vram_info()) {
            let pct = if budget > 0 { used as f64 * 100.0 / budget as f64 } else { 0.0 };
            (used >> 20, budget >> 20, pct, shared >> 20)
        } else {
            (0, 0, 0.0, 0)
        };
    let (placed_tex, placed_mb) = crate::placed::live_stats();
    let (host_tex, host_mb) = host_texture_stats();
    let (paged_targets, unique_pool_mb, saved_mb) = crate::vram_pages::stats();
    let (twin_tex, twin_mb) = crate::twin::live_stats();
    let (detile_slots, detile_pool_mb) = crate::placed::detile_pool_stats();
    let mirrored_pages = crate::mem::mirrored_page_count();
    let mirrored_mb = mirrored_pages >> 4;
    tracing::warn!(
        target: "nova",
        frame,
        vram_used_mb,
        vram_budget_mb,
        vram_pct = format_args!("{vram_pct:.1}"),
        shared_used_mb,
        placed_tex,
        placed_mb,
        host_tex,
        host_mb,
        paged_targets,
        unique_pool_mb,
        saved_mb,
        twin_tex,
        twin_mb,
        detile_slots,
        detile_pool_mb,
        mirrored_pages,
        mirrored_mb,
        "nova profile: VRAM"
    );
}

pub fn present(back: Option<(This, ResourceDesc)>, frame: u64) {
    // Ensure all async-queued submissions for this frame have landed on `g.queue` before present composes.
    flush_submit_queue();
    let cur_frame = PRESENT_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    *LAST_PRESENT.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    // Pages shaders found empty in memory by address, there from the next frame on (memdir.rs).
    crate::memdir::service();
    // Refresh a small time-budgeted slice of CPU-mirrored pages each frame (skip if `NOVA_SWEEP_EACH_SUBMIT=1`
    // already ran a full sweep in `execute()`; DirectStorage writes go through O(dirty) `refresh_dirty_mirrors()`
    // every submission and placed textures sync on demand before detile).
    if MIRROR_SWEEP_FRAME.load(std::sync::atomic::Ordering::Relaxed) != cur_frame {
        let t_mir = std::time::Instant::now();
        crate::mem::refresh_cpu_mirrors_budgeted(1024, 1_500);
        TIMING[1].fetch_add(t_mir.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    // Check live DXGI VRAM budget periodically during active 3D gameplay (skip menus/loading screens with few draws
    // so loading artwork isn't evicted while the world streams in behind it).
    if cur_frame % 15 == 0 {
        static PREV_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let cur_draws = crate::draw::COUNTS[0].load(std::sync::atomic::Ordering::Relaxed);
        let prev = PREV_DRAWS.swap(cur_draws, std::sync::atomic::Ordering::Relaxed);
        if cur_draws.saturating_sub(prev) >= 200 {
            crate::placed::evict_vram_budget();
        }
    }
    // Shrink oversized detile staging/table pools once post-burst idle window passes.
    if cur_frame % 60 == 0 {
        crate::placed::shrink_detile_pools();
    }
    log_vram_profile(frame);
    // Refresh CPU-rewritten single-mip placed textures (Bink video planes, UI/glyph atlases) at frame end so
    // multi-buffered video frames stay strictly in order.
    {
        let t_tex = std::time::Instant::now();
        crate::placed::refresh_cpu_textures();
        TIMING[2].fetch_add(t_tex.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    if PRESENT_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Some(g) = gpu() else {
        return;
    };
    let (mut width, mut height, mut format) = match back {
        Some((_, d)) if d.width > 0 && d.height > 0 => (d.width as u32, d.height, swap_format(d.format)),
        _ => (1920, 1080, DXGI_FORMAT_R8G8B8A8_UNORM),
    };
    let known = back.is_some_and(|(r, _)| {
        TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&(r as usize)))
    });
    let mut texture = back.and_then(|(r, _)| known.then(|| host_texture(r)).flatten());
    // Where the frame's drawing went (the targets drawn into since the last present).
    let drawn = DRAWN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let back_draws = texture.as_ref().and_then(|t| drawn.get(&(t.texture.as_raw() as usize))).map_or(0, |e| e.1);
    let busiest = drawn
        .values()
        .filter_map(|(t, n)| {
            // SAFETY: a live texture.
            let d = unsafe { t.GetDesc() };
            let f = d.Format.0 as u32;
            let swap = swap_format(nova_d3d12x::format::typed_of(f));
            (d.Width >= 640 && d.Height >= 360 && d.DepthOrArraySize == 1 && copies_into(f, swap)).then(|| (t, *n, d, swap))
        })
        .max_by_key(|e| e.1);
    if frame % 150 == 1 {
        tracing::warn!(
            target: "nova",
            frame,
            back_known = known,
            back_draws,
            targets_drawn = drawn.len(),
            busiest = ?busiest.as_ref().map(|(_, n, d, _)| (d.Width, d.Height, d.Format.0, *n)),
            "nova present: where the frame's draws went"
        );
    }
    if frame % 150 == 1 {
        *BUSIEST.lock().unwrap_or_else(|e| e.into_inner()) = busiest.as_ref().map(|(t, ..)| (*t).clone());
        let back_raw = texture.as_ref().map(|t| t.texture.as_raw() as usize);
        let mut top: Vec<(u64, u64, u32, i32, ID3D12Resource)> = if drawn.len() >= 10 {
            drawn
                .values()
                .filter_map(|(t, n)| {
                    if Some(t.as_raw() as usize) == back_raw {
                        return None;
                    }
                    // SAFETY: a live texture.
                    let d = unsafe { t.GetDesc() };
                    let is_depth = (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != D3D12_RESOURCE_FLAG_NONE;
                    if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.DepthOrArraySize == 1
                        && d.SampleDesc.Count == 1
                        && !is_depth
                        && d.Width >= 1280
                        && d.Height >= 720
                    {
                        Some((*n, d.Width, d.Height, d.Format.0, t.clone()))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        top.sort_by(|a, b| b.0.cmp(&a.0));
        top.truncate(8);
        *EXTRA_PROBES.lock().unwrap_or_else(|e| e.into_inner()) = top
            .into_iter()
            .enumerate()
            .map(|(i, (n, w, h, f, t))| (format!("rt#{i} draws={n} {w}x{h} fmt={f}"), t))
            .collect();
    }
    if show_busiest()
        && let Some((t, _, d, swap)) = busiest
    {
        width = d.Width as u32;
        height = d.Height;
        format = swap;
        texture = Some(HostTexture { texture: t.clone(), format: d.Format.0 as u32, view: d.Format.0 as u32, vram_bytes: 0 });
    }
    let mut lock = PRESENTER.lock().unwrap_or_else(|e| e.into_inner());
    if lock.as_ref().is_none_or(|p| p.width != width || p.height != height || p.format != format) {
        if lock.is_some() {
            crate::streamline::resizing();
        }
        // (Its list and buffers may still be on the GPU.)
        g.wait_for(g.submitted());
        *lock = None;
        match make_presenter(g, width, height, format) {
            Ok(p) => *lock = Some(p),
            Err(e) => {
                if frame.is_power_of_two() {
                    tracing::warn!(target: "nova", frame, error = %e, "nova: no swap chain yet");
                }
                return;
            }
        }
    }
    // The interface plane (the second), when the scene plane is what is shown.
    let ui = if planes_on() && !show_busiest() {
        let r = *PLANE1.lock().unwrap_or_else(|e| e.into_inner());
        let known = r != 0 && TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.contains_key(&r));
        known.then(|| host_texture(r as This)).flatten()
    } else {
        None
    };
    let p = lock.as_mut().expect("made above");
    update_title_hud(p.hwnd, frame);
    if let Err(e) = show(g, p, texture, ui, frame) {
        tracing::error!(target: "nova", error = %e, "nova: a present failed; nothing more will be shown");
        crate::splash::dismiss();
        PRESENT_FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}
