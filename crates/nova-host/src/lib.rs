//! nova-host: what the nova's D3D12.X objects do on the host. The nvrt-hle module `d3d12x` hands the title
//! [`create_device`] instead of the Nova layer's when `NVRT_RENDERER=nova` (nova docs/d3d12x.md).
//!
//! Stage 1 (2026-11-29): the title runs on the nova's objects with nothing drawn; stage 2 step 1: PresentX shows a
//! colour that changes every frame in the title's window (present.rs): queues, fences, lists, heaps,
//! resources (memory from the title's allocator), pipelines kept, frames paced. Methods not written report their
//! slot once (target `nova`); a status line every 5 seconds says how far the title got.

use std::ffi::c_void;
use std::sync::{Once, OnceLock};

#[cfg(windows)]
pub mod mem;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
pub mod hwrt;
#[cfg(windows)]
pub mod vram_pages;
#[cfg(windows)]
mod present;
#[cfg(windows)]
mod descriptor;
#[cfg(windows)]
mod clamp;
mod memdir;
mod draw;
#[cfg(windows)]
mod pso;
#[cfg(windows)]
mod states;
#[cfg(windows)]
mod shader_cache;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod placed;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod gputime;
#[cfg(windows)]
mod splash;
#[cfg(windows)]
mod twin;
pub mod i18n;
pub mod osd;

use nova_d3d12x::device::{self, Backend};
use nova_d3d12x::object::{HRESULT, Iid, NOTE, REPORT, This};

/// The title's general allocator (XMemAlloc / XMemFree), named by the runtime.
pub type Alloc = extern "system" fn(usize, u64) -> *mut c_void;
pub type Free = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: OnceLock<(Alloc, Free)> = OnceLock::new();

/// Committed resources take their memory from the title's allocator, as on the console.
pub fn use_allocator(alloc: Alloc, free: Free) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// XMem allocation attributes of a resource's memory: the graphics allocator, 64 KiB or 2 MiB pages, the alignment,
/// GPU-only or CPU-visible memory.
fn resource_attributes(size: u64, align: u64, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(align.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

fn report(kind: &'static str, offset: usize) {
    tracing::warn!(target: "nova", object = kind, slot = format_args!("{offset:#x}"), "nova: method not written yet");
}

fn note(text: &str) {
    tracing::warn!(target: "nova", "nova: {text}");
}

struct Host;

impl Backend for Host {
    fn user_space(&self) -> (u64, u64) {
        #[cfg(windows)]
        {
            use windows::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
            let mut info = SYSTEM_INFO::default();
            // SAFETY: a valid out pointer.
            unsafe { GetSystemInfo(&mut info) };
            (info.lpMinimumApplicationAddress as u64, info.lpMaximumApplicationAddress as u64)
        }
        #[cfg(not(windows))]
        (0x1_0000, 0x7fff_fffe_ffff)
    }

    fn present(&self, back_buffer: Option<(This, nova_d3d12x::resource::ResourceDesc)>, frame: u64) {
        #[cfg(windows)]
        present::present(back_buffer, frame);
        #[cfg(not(windows))]
        let _ = (back_buffer, frame);
    }

    fn new_list(&self) -> Option<Box<dyn nova_d3d12x::host::HostList>> {
        #[cfg(windows)]
        return present::new_list();
        #[cfg(not(windows))]
        None
    }

    fn execute(&self, lists: &mut [(&mut Box<dyn nova_d3d12x::host::HostList>, usize)]) {
        #[cfg(windows)]
        present::execute(lists);
        #[cfg(not(windows))]
        let _ = lists;
    }

    fn heap_made(&self, heap: This) {
        #[cfg(windows)]
        descriptor::made(heap);
        #[cfg(not(windows))]
        let _ = heap;
    }

    fn heap_gone(&self, heap: This) {
        #[cfg(windows)]
        descriptor::gone(heap);
        #[cfg(not(windows))]
        let _ = heap;
    }

    fn view_written(&self, handle: u64, view: &nova_d3d12x::view::View) {
        #[cfg(windows)]
        descriptor::written(handle, view);
        #[cfg(not(windows))]
        let _ = (handle, view);
    }

    fn views_copied(&self, dst: u64, src: u64, count: u32, _kind: u32) {
        #[cfg(windows)]
        descriptor::copied(dst, src, count);
        #[cfg(not(windows))]
        let _ = (dst, src, count);
    }

    fn pipeline_made(&self, pipeline: This) {
        #[cfg(windows)]
        pso::made(pipeline);
        #[cfg(not(windows))]
        let _ = pipeline;
    }

    fn cpu_reaches(&self, at: u64, len: u64) -> bool {
        #[cfg(windows)]
        return mem::cpu_reaches(at, len);
        #[cfg(not(windows))]
        {
            let _ = (at, len);
            true
        }
    }

    fn resource_made(&self, resource: This) {
        #[cfg(windows)]
        placed::resource_made(resource);
        #[cfg(not(windows))]
        let _ = resource;
    }

    fn copy_page_mappings(&self, pool: u64, batches: &[(u64, &[(u32, u32, u32)])]) {
        #[cfg(windows)]
        mem::copy_page_mappings(pool, batches);
        #[cfg(not(windows))]
        let _ = (pool, batches);
    }

    fn forget_resource(&self, resource: usize) {
        #[cfg(windows)]
        placed::resource_gone(resource);
        #[cfg(windows)]
        present::forget(resource);
        #[cfg(not(windows))]
        let _ = resource;
    }

    fn set_event(&self, event: usize) {
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::HANDLE;
            use windows::Win32::System::Threading::SetEvent;
            // SAFETY: an event handle the title passed.
            let _ = unsafe { SetEvent(HANDLE(event as *mut c_void)) };
        }
        #[cfg(not(windows))]
        let _ = event;
    }

    fn planes_seen(&self, frame: u64, planes: &[nova_d3d12x::queue::PlaneSeen]) {
        #[cfg(windows)]
        present::note_planes(planes);
        if frame % 150 == 1 {
            let said: Vec<String> = planes
                .iter()
                .map(|(r, d, rect, flags)| {
                    format!("{:p} {}x{} format {} layout {:#x} flags {:#x} source {:?} plane flags {:#x}", *r, d.width, d.height, d.format, d.layout, d.flags, rect, flags)
                })
                .collect();
            tracing::warn!(target: "nova", frame, count = planes.len(), planes = ?said, "nova present: the planes PresentX named");
        }
    }

    fn after_gpu(&self, work: Box<dyn FnOnce() + Send>) {
        #[cfg(windows)]
        present::after_gpu(work);
        #[cfg(not(windows))]
        work();
    }

    fn alloc_resource(&self, size: u64, align: u64, heap_kind: u32) -> Option<u64> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return self.alloc(size, align);
        };
        let p = alloc(size as usize, resource_attributes(size, align, heap_kind));
        if p.is_null() {
            return None;
        }
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { p.cast::<u8>().write_bytes(0, size as usize) };
        Some(p as u64)
    }

    fn free_resource(&self, at: u64, size: u64, align: u64, heap_kind: u32) {
        match ALLOCATOR.get() {
            Some(&(_, free)) => free(at as *mut c_void, resource_attributes(size, align, heap_kind)),
            None => self.free(at, size, align),
        }
    }
}

/// Every 5 seconds: frames begun, lists executed and closed, signals, presents, resources and pipelines made.
fn status() {
    use std::sync::atomic::Ordering::Relaxed;
    use nova_d3d12x::{frame, list, queue, resource, things};
    std::thread::spawn(|| {
        let (mut frames_then, mut exec_then) = (0u64, 0u64);
        let mut t_then = [0u64; 5];
        let mut r_then = [0u64; 6];
        let mut ep_then = [0u64; 3];
        #[cfg(windows)]
        let mut detile_then = placed::DetileProfile::default();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(5));
            let frames_now = frame::frames();
            #[cfg(windows)]
            let (exec_now, gpu_runs, empty_runs, t_now, r_now, ep_now) = (
                present::EXEC[0].load(Relaxed),
                present::EXEC[1].load(Relaxed),
                present::EXEC[2].load(Relaxed),
                [
                    present::TIMING[0].load(Relaxed),
                    present::TIMING[1].load(Relaxed),
                    present::TIMING[2].load(Relaxed),
                    present::TIMING[3].load(Relaxed),
                    present::TIMING[4].load(Relaxed),
                ],
                [
                    draw::REC_TIME[0].load(Relaxed),
                    draw::REC_TIME[1].load(Relaxed),
                    draw::REC_TIME[2].load(Relaxed),
                    draw::REC_TIME[3].load(Relaxed),
                    draw::REC_TIME[4].load(Relaxed),
                    draw::REC_TIME[5].load(Relaxed),
                ],
                [
                    present::EXEC_PROF[0].load(Relaxed),
                    present::EXEC_PROF[1].load(Relaxed),
                    present::EXEC_PROF[2].load(Relaxed),
                ],
            );
            #[cfg(not(windows))]
            let (exec_now, gpu_runs, empty_runs, t_now, r_now, ep_now) = (0u64, 0u64, 0u64, [0u64; 5], [0u64; 6], [0u64; 3]);
            let df = (frames_now - frames_then).max(1) as f64;
            let fps = (frames_now - frames_then) as f64 / 5.0;
            // Milliseconds of the title's submission thread spent in our ExecuteCommandLists, per frame.
            let exec_ms_per_frame = (exec_now - exec_then) as f64 / 1e6 / df;
            let exec_detile_ms = (ep_now[0] - ep_then[0]) as f64 / 1e6 / df;
            let exec_submit_ms = (ep_now[1] - ep_then[1]) as f64 / 1e6 / df;
            let exec_mirror_ms = (ep_now[2] - ep_then[2]) as f64 / 1e6 / df;
            let present_fence_ms = (t_now[0] - t_then[0]) as f64 / 1e6 / df;
            let dxgi_present_ms = (t_now[4] - t_then[4]) as f64 / 1e6 / df;
            let gpu_wait_ms = present_fence_ms + dxgi_present_ms;
            let mirror_ms = (t_now[1] - t_then[1]) as f64 / 1e6 / df;
            let tex_watch_ms = (t_now[2] - t_then[2]) as f64 / 1e6 / df;
            let record_ms = (t_now[3] - t_then[3]) as f64 / 1e6 / df;
            let reloc_ms = (r_now[0] - r_then[0]) as f64 / 1e6 / df;
            let prep_ms = (r_now[1] - r_then[1]) as f64 / 1e6 / df;
            let bindless_ms = (r_now[2] - r_then[2]) as f64 / 1e6 / df;
            let views_ms = (r_now[3] - r_then[3]) as f64 / 1e6 / df;
            let clamp_ms = (r_now[4] - r_then[4]) as f64 / 1e6 / df;
            let targets_ms = (r_now[5] - r_then[5]) as f64 / 1e6 / df;
            (frames_then, exec_then, t_then, r_then, ep_then) = (frames_now, exec_now, t_now, r_now, ep_now);
            tracing::warn!(
                target: "nova",
                fps = format_args!("{fps:.1}"),
                exec_ms_per_frame = format_args!("{exec_ms_per_frame:.2}"),
                exec_detile_ms = format_args!("{exec_detile_ms:.2}"),
                exec_submit_ms = format_args!("{exec_submit_ms:.2}"),
                exec_mirror_ms = format_args!("{exec_mirror_ms:.2}"),
                gpu_wait_ms = format_args!("{gpu_wait_ms:.2}"),
                present_fence_ms = format_args!("{present_fence_ms:.2}"),
                dxgi_present_ms = format_args!("{dxgi_present_ms:.2}"),
                mirror_ms = format_args!("{mirror_ms:.2}"),
                tex_watch_ms = format_args!("{tex_watch_ms:.2}"),
                record_ms = format_args!("{record_ms:.2}"),
                rec_reloc_ms = format_args!("{reloc_ms:.2}"),
                rec_prep_ms = format_args!("{prep_ms:.2}"),
                rec_bindless_ms = format_args!("{bindless_ms:.2}"),
                rec_views_ms = format_args!("{views_ms:.2}"),
                rec_clamp_ms = format_args!("{clamp_ms:.2}"),
                rec_targets_ms = format_args!("{targets_ms:.2}"),
                gpu_runs,
                empty_runs,
                frames = frames_now,
                executed = queue::COUNTS[0].load(Relaxed),
                signals = queue::COUNTS[1].load(Relaxed),
                presents = queue::COUNTS[2].load(Relaxed),
                closed = list::COUNTS[0].load(Relaxed),
                clears = list::COUNTS[2].load(Relaxed),
                draws = list::COUNTS[3].load(Relaxed),
                dispatches = list::COUNTS[4].load(Relaxed),
                deferred_done = list::COUNTS[5].load(Relaxed),
                texture_copies_not_yet = list::COUNTS[6].load(Relaxed),
                indirect_not_yet = list::COUNTS[7].load(Relaxed),
                resets = list::COUNTS[1].load(Relaxed),
                resources = resource::MADE[0].load(Relaxed),
                resource_mb = resource::MADE[1].load(Relaxed) >> 20,
                pipelines = things::PIPELINES.load(Relaxed),
                "nova (stage 1): status"
            );
            #[cfg(windows)]
            if draw::profiling() {
                let now = placed::detile_profile();
                let ms = |value: u64, previous: u64| value.saturating_sub(previous) as f64 / 1e6 / df;
                tracing::warn!(
                    target: "nova",
                    frames = frames_now,
                    prepare_ms = format_args!("{:.2}", ms(now.prepare_ns, detile_then.prepare_ns)),
                    pool_ms = format_args!("{:.2}", ms(now.pool_ns, detile_then.pool_ns)),
                    record_ms = format_args!("{:.2}", ms(now.record_ns, detile_then.record_ns)),
                    "nova detile profile: CPU phases per frame"
                );
                for (class, current, previous) in [
                    ("urgent", now.urgent, detile_then.urgent),
                    ("background", now.background, detile_then.background),
                ] {
                    tracing::warn!(
                        target: "nova",
                        frames = frames_now,
                        class,
                        sync_ms = format_args!("{:.2}", ms(current.sync_ns, previous.sync_ns)),
                        fence_ms = format_args!("{:.2}", ms(current.wait_ns, previous.wait_ns)),
                        waits = current.wait_count - previous.wait_count,
                        mirror_slots = current.mirror_slots - previous.mirror_slots,
                        selected_jobs = current.selected_jobs - previous.selected_jobs,
                        selected_staging_bytes = current.selected_staging_bytes - previous.selected_staging_bytes,
                        "nova detile profile: per-frame time and interval work counts"
                    );
                }
                detile_then = now;
            }
            #[cfg(windows)]
            tracing::warn!(target: "nova", "nova memory: {}", mem::report());
            #[cfg(windows)]
            {
                // The pipelines stored since the last tick, to disk.
                library::save();
                let c = |i: usize| pso::COUNTS[i].load(Relaxed);
                tracing::warn!(
                    target: "nova",
                    shaders_kept = nova_d3d12x::pipeline::KEPT[0].load(Relaxed),
                    shaders_translated = c(0),
                    shaders_refused = c(1),
                    pipelines_made = c(2),
                    pipelines_refused = c(3),
                    amplification_left_out = c(4),
                    translate_s = c(5) / 1_000_000_000,
                    make_s = c(6) / 1_000_000_000,
                    pipelines_loaded = library::COUNTS[0].load(Relaxed),
                    pipelines_stored = library::COUNTS[1].load(Relaxed),
                    pipelines_load_failed = library::COUNTS[2].load(Relaxed),
                    library_saves = library::COUNTS[3].load(Relaxed),
                    from_disk = shader_cache::COUNTS[0].load(Relaxed),
                    written_to_disk = shader_cache::COUNTS[1].load(Relaxed),
                    unknown_subobjects = nova_d3d12x::pipeline::UNKNOWN_SUBOBJECTS.load(Relaxed),
                    "nova pipelines"
                );
                let w = |i: usize| descriptor::WHY[i].load(Relaxed);
                tracing::warn!(
                    target: "nova",
                    cbv_no_address = w(0),
                    cbv_unaligned = w(1),
                    cbv_past_region = w(2),
                    srv_buffer_refused = w(3),
                    srv_depth = w(4),
                    srv_nothing = w(5),
                    uav_buffer_refused = w(6),
                    uav_no_flag = w(7),
                    uav_nothing = w(8),
                    placed_left = w(9),
                    "nova descriptors: why null"
                );
                let t = |i: usize| placed::COUNTS[i].load(Relaxed);
                tracing::warn!(
                    target: "nova",
                    textures_made = t(0),
                    placed_views_made = t(1),
                    detiles_queued = t(3),
                    detiles_run = t(4),
                    detiled_mb = t(5) >> 20,
                    live_tex = placed::live_stats().0,
                    live_mb = placed::live_stats().1,
                    evict_overlap = placed::EVICT_OVERLAP.load(Relaxed),
                    evict_unmap = placed::EVICT_UNMAP.load(Relaxed),
                    evict_vram = placed::EVICT_VRAM.load(Relaxed),
                    detile_pool_hits = placed::DETILE_POOL_HITS.load(Relaxed),
                    detile_pool_allocs = placed::DETILE_POOL_ALLOCS.load(Relaxed),
                    detile_mips_skipped = placed::DETILE_MIPS_SKIPPED.load(Relaxed),
                    detiles_left_out = t(6),
                    textures_replaced = t(7),
                    constant_copies = placed::CB_COUNT.load(Relaxed),
                    slots_brought_in = descriptor::ENSURED.load(Relaxed),
                    indexed_views = draw::INDEXED_VIEWS.load(Relaxed),
                    memory_by_address_stages = draw::MEMORY_USERS.load(Relaxed),
                    view_address_stages = draw::VIEW_ADDRESS_USERS.load(Relaxed),
                    constants_refreshed = descriptor::REFRESHED.load(Relaxed),
                    root_constant_copies = draw::ROOT_CB_COPIES.load(Relaxed),
                    ring_restarts = placed::CB_RESTARTS.load(Relaxed),
                    indirect_run = draw::INDIRECT[0].load(Relaxed),
                    indirect_left_out = draw::INDIRECT[1].load(Relaxed),
                    gpu_copies = draw::COPIES[0].load(Relaxed),
                    cpu_copies_at_record = draw::COPIES[1].load(Relaxed),
                    copies_dropped = draw::COPIES[2].load(Relaxed),
                    tex_buf_copies = draw::TEX_COPIES[0].load(Relaxed),
                    tex_tex_copies = draw::TEX_COPIES[1].load(Relaxed),
                    tex_copies_dropped = draw::TEX_COPIES[2].load(Relaxed),
                    tex_to_buf_copies = draw::TEX_COPIES[3].load(Relaxed),
                    tex_read_back = draw::READ_BACK.load(Relaxed),
                    tables_relocated = descriptor::RELOCATED.load(Relaxed),
                    ring_waits = descriptor::RING_WAITS.load(Relaxed),
                    cpu_ring_mb = placed::CPU_RING_BYTES.load(Relaxed) >> 20,
                    cpu_ring_wraps = placed::CPU_RING_WRAPS.load(Relaxed),
                    cpu_ring_waits = placed::CPU_RING_WAITS.load(Relaxed),
                    cb_ring_wraps = placed::CB_RING_WRAPS.load(Relaxed),
                    memory_pages_filled = memdir::COUNTS[0].load(Relaxed),
                    memory_faults = memdir::COUNTS[1].load(Relaxed),
                    memory_pages_unbacked = memdir::COUNTS[2].load(Relaxed),
                    memory_copies = memdir::COUNTS[3].load(Relaxed),
                    memory_copies_refused = memdir::COUNTS[4].load(Relaxed),
                    builder_dispatches_off = draw::BUILDER_OFF.load(Relaxed),
                    indirect_clamped = clamp::COUNTS[0].load(Relaxed),
                    indirect_clamp_refused = clamp::COUNTS[1].load(Relaxed),
                    mesh_indirect = ?clamp::mesh_stats(),
                    fonts_watched = placed::FONT_WATCH[0].load(Relaxed),
                    fonts_changed = placed::FONT_WATCH[1].load(Relaxed),
                    fonts_ms = placed::FONT_WATCH[2].load(Relaxed) / 1000,
                    aliased_srv = placed::ALIASED[0].load(Relaxed),
                    aliased_uav = placed::ALIASED[1].load(Relaxed),
                    aliased_none = placed::ALIASED[2].load(Relaxed),
                    submit_sync_checked = placed::SUBMIT_SYNC[0].load(Relaxed),
                    submit_sync_mirror = placed::SUBMIT_SYNC[1].load(Relaxed),
                    submit_sync_cpu = placed::SUBMIT_SYNC[2].load(Relaxed),
                    "nova textures"
                );
                draw::log_mesh_stats();
                gputime::report();
                let v = |i: usize| nova_d3d12x::view::COUNTS[i].load(Relaxed);
                let d = |i: usize| descriptor::COUNTS[i].load(Relaxed);
                tracing::warn!(
                    target: "nova",
                    cbv = v(0),
                    srv = v(1),
                    uav = v(2),
                    placed_srv = v(3),
                    placed_uav = v(4),
                    samplers = v(5),
                    samplers_x = v(6),
                    copies = v(7),
                    copied_slots = v(8),
                    outside_heaps = v(9),
                    host_made = d(0),
                    host_null = d(1),
                    placed_null = d(2),
                    samplers_x_default = d(3),
                    outside_host_slots = d(4),
                    heaps = d(5),
                    "nova descriptors"
                );
                let w = |i: usize| draw::COUNTS[i].load(Relaxed);
                tracing::warn!(
                    target: "nova",
                    draws_run = w(0),
                    draws_no_pipeline = w(1),
                    pipeline_waits = draw::WAITED[0].load(Relaxed),
                    pipeline_wait_ms = draw::WAITED[1].load(Relaxed),
                    pipeline_waits_given_up = draw::WAITED[2].load(Relaxed),
                    depth_twins = twin::COUNTS[0].load(Relaxed),
                    twin_copies_in = twin::COUNTS[1].load(Relaxed),
                    twin_copies_out = twin::COUNTS[2].load(Relaxed),
                    twin_left_null = twin::COUNTS[3].load(Relaxed),
                    dispatches_run = w(2),
                    dispatches_left_out = w(3),
                    mesh_run = w(4),
                    left_out_state = w(5),
                    root_views_unmapped = w(6),
                    target_views_refused = present::REFUSED_VIEWS.load(Relaxed),
                    "nova draws"
                );
                if let Some(s) = streamline::line() {
                    tracing::warn!(target: "nova", "{s}");
                }
                if let Some(s) = hwrt::report_line() {
                    tracing::warn!(target: "nova", "nova hwrt: {s}");
                }
            }
        }
    });
}

fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // Default shader-translator safety & perf switches on (matching Nova defaults) unless
        // explicitly overridden by the user:
        // - NVRT_NAN_SCRUB=1: zeroes NaN/Inf color writes at emit time so they cannot expand into black
        //   blobs through TAA/bloom or collapse auto-exposure.
        // - NVRT_BVH_MISS=1 (when BVH builder is off): forces ray-tracing loops to miss cleanly instead
        //   of reading uninitialized memory.
        // - NVRT_EARLY_DEPTH=1: preserves console early-Z tests in translated pixel shaders.
        // SAFETY: called once at startup before any shader translation threads are spawned.
        unsafe {
            if std::env::var_os("NVRT_NAN_SCRUB").is_none() {
                std::env::set_var("NVRT_NAN_SCRUB", "1");
            }
            if std::env::var_os("NVRT_EARLY_DEPTH").is_none() {
                std::env::set_var("NVRT_EARLY_DEPTH", "1");
            }
            #[cfg(windows)]
            let hwrt_on = hwrt::requested();
            #[cfg(not(windows))]
            let hwrt_on = false;
            if std::env::var_os("NVRT_BVH_MISS").is_none()
                && !std::env::var_os("NOVA_BVH_BUILDER").is_some_and(|v| v == "1")
                && !hwrt_on
            {
                std::env::set_var("NVRT_BVH_MISS", "1");
            }
        }
        *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = Some(report);
        *NOTE.lock().unwrap_or_else(|e| e.into_inner()) = Some(note);
        device::use_backend(Box::new(Host));
        status();
        tracing::warn!(target: "nova", "nova renderer (stage 1): the title runs on the nova's objects, nothing drawn yet");
    });
}

/// `d3d12_xs!D3D12XboxCreateDevice`.
pub extern "system" fn create_device(adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut This) -> HRESULT {
    install();
    let hr = device::create(adapter, parameters, iid, out);
    // SAFETY: the title passes its parameters (checked in `create`).
    let version = if parameters.is_null() { 0 } else { unsafe { parameters.read() } };
    tracing::warn!(target: "nova", version = format_args!("{version:#x}"), hr = format_args!("{hr:#x}"), newer = device::newer(), "nova: device created");
    hr
}

/// `d3d12_xs!D3D12ConfigureVirtualMemoryX`.
pub extern "system" fn configure_virtual_memory(config: *mut device::VirtualMemory) -> HRESULT {
    install();
    device::configure_virtual_memory(config)
}

/// The device's interface id, imported by the title as data.
pub fn device_iid() -> *const Iid {
    &raw const device::IID
}
