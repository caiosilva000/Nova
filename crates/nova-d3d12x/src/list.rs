//! The command list's header as the title's inlined code reads it.
//!
//! The inlined code writes a packet into the list's memory only while the put pointer plus the packet stays below a
//! limit, and calls the list's method otherwise. The nova keeps the put pointer and every limit at zero: every
//! command reaches the table as a call (as on the console with a list out of room), and is recorded into a host list
//! there. Fields the inlined code keeps its own state in (root headers, the pipeline it copies 32 bytes of) are kept
//! as room, untouched by us; the size of the newer titles' header is not known, so the room runs past what they were
//! seen to write (+0x544..+0x564 in this title's state flush).

use crate::object::Object;

#[repr(C)]
pub struct ListHeader {
    pub object: Object,
    /// D3D12_COMMAND_LIST_TYPE.
    pub kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits: all zero.
    pub put: [u64; 5],
    pub reserved: [u32; 64],
    pub graphics_root_headers: [u32; 128],
    pub compute_root_headers: [u32; 128],
    pub pipeline_shadow: [u32; 8],
    pub newer: [u32; 256],
}

impl ListHeader {
    pub const fn new(object: Object, kind: u32) -> Self {
        ListHeader {
            object,
            kind,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
        }
    }
}

/// A command allocator: nothing of its own in stage 1 (the lists keep their memory).
#[repr(C)]
pub struct Allocator {
    pub object: crate::object::Object,
    pub kind: u32,
}

/// A command list: the console header, then ours.
#[repr(C)]
pub struct List {
    pub header: ListHeader,
    /// Memory handed out by AllocateUploadX, kept until the list is reset (the title writes into it).
    uploads: std::sync::Mutex<Vec<Box<[u8]>>>,
    /// The host list the commands record into.
    host: std::sync::Mutex<Option<Box<dyn crate::host::HostList>>>,
    /// What runs on the CPU when the list has run, in order: the title's memory writes and copies.
    deferred: std::sync::Mutex<Vec<Deferred>>,
    /// Where the list was cut at a wait for a memory value (queue.rs): the wait, and how many deferred entries came
    /// before it (they belong to the parts before the cut).
    cuts: std::sync::Mutex<Vec<Cut>>,
}

/// A wait for a memory value (Wait32BitValueX / Wait64BitValueX): the comparison codes are taken to be the
/// comparison functions' (1 never .. 8 always, the value against the reference), as VIctory's victory-gpu list.rs
/// `ValueWait` takes them; one not known counts as met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWait {
    pub address: u64,
    pub comparison: u32,
    pub reference: u64,
    pub wide: bool,
}

impl ValueWait {
    /// Whether `value` (the memory's) meets the wait.
    pub fn holds_for(&self, value: u64) -> bool {
        let (value, reference) =
            if self.wide { (value, self.reference) } else { (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF) };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }

    /// The value in title memory now (None: the CPU does not reach it).
    pub fn read(&self) -> Option<u64> {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 || !crate::device::backend().cpu_reaches(self.address, bytes) {
            return None;
        }
        // SAFETY: title memory the CPU reaches (checked).
        Some(unsafe {
            if self.wide { (self.address as *const u64).read_unaligned() } else { u64::from((self.address as *const u32).read_unaligned()) }
        })
    }
}

/// A list cut: the wait that stands before the next part, and the deferred entries of the parts before it.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub wait: ValueWait,
    pub deferred_before: usize,
}

/// The list's cuts since its reset, taken at submission.
pub fn take_cuts(this: This) -> Vec<Cut> {
    std::mem::take(&mut *list(this).cuts.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Wait32BitValueX / Wait64BitValueX: the list is cut here (queue.rs holds what follows until the value is met).
fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    if !crate::queue::waits_on() {
        return;
    }
    let wait = ValueWait { address, comparison, reference, wide };
    let cut = host_of(this).as_mut().is_some_and(|h| h.cut());
    if cut {
        let before = list(this).deferred.lock().unwrap_or_else(|e| e.into_inner()).len();
        list(this).cuts.lock().unwrap_or_else(|e| e.into_inner()).push(Cut { wait, deferred_before: before });
        crate::queue::WAIT_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::queue::WAIT_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}

extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// Work of a list the nova does on the CPU after the list ran (the GPU's own writes and copies of title memory, which
/// the title polls or reads: GPU addresses are CPU addresses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Deferred {
    /// `bytes` (4 or 8) of `value` at `at`; `what` 1: the GPU timestamp instead, 2: the system timestamp.
    Write { at: u64, value: u64, bytes: u8, what: u32 },
    Copy { dst: u64, src: u64, len: u64 },
}

/// Runs a list's deferred work (the queue, once the list ran); returns how many were done.
pub fn run_deferred(this: This) -> usize {
    run_work(&take_deferred(this))
}

/// What a list's GPU would write to title memory, taken at submission (the title may reset and record the list again
/// before its GPU work is done).
pub fn take_deferred(this: This) -> Vec<Deferred> {
    std::mem::take(&mut *list(this).deferred.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Does what [`take_deferred`] took, now that the GPU ran the list.
pub fn run_work(work: &[Deferred]) -> usize {
    let mut done = 0;
    for d in work {
        match *d {
            Deferred::Write { at, value, bytes, what } => {
                if !crate::device::backend().cpu_reaches(at, u64::from(bytes)) {
                    continue;
                }
                let value = match what {
                    1 => gpu_timestamp(),
                    2 => system_timestamp(),
                    _ => value,
                };
                // SAFETY: title memory the CPU reaches (checked), `bytes` of it at `at`.
                unsafe {
                    if bytes == 8 {
                        (at as *mut u64).write_unaligned(value);
                    } else {
                        (at as *mut u32).write_unaligned(value as u32);
                    }
                }
                done += 1;
            }
            Deferred::Copy { dst, src, len } => {
                let b = crate::device::backend();
                if len == 0 || !b.cpu_reaches(dst, len) || !b.cpu_reaches(src, len) {
                    continue;
                }
                // SAFETY: title memory the CPU reaches (checked), `len` bytes each; overlap tolerated.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
                done += 1;
            }
        }
    }
    COUNTS[5].fetch_add(done as u64, std::sync::atomic::Ordering::Relaxed);
    done
}

fn started() -> std::time::Instant {
    static AT: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    *AT.get_or_init(std::time::Instant::now)
}

/// At the rate the queue tells the title ([`crate::queue::TIMESTAMP_FREQUENCY`]).
pub fn gpu_timestamp() -> u64 {
    let ns = started().elapsed().as_nanos() as u64;
    ns / (1_000_000_000 / crate::queue::TIMESTAMP_FREQUENCY)
}

/// 100 ns units (the system's timestamp rate).
fn system_timestamp() -> u64 {
    started().elapsed().as_nanos() as u64 / 100
}

fn defer(this: This, d: Deferred) {
    list(this).deferred.lock().unwrap_or_else(|e| e.into_inner()).push(d);
}

/// The host side of one of our lists, locked (for the queue).
pub fn host_of<'a>(this: This) -> std::sync::MutexGuard<'a, Option<Box<dyn crate::host::HostList>>> {
    list(this).host.lock().unwrap_or_else(|e| e.into_inner())
}

use crate::object::{child_table, hand_out, Iid, Table, This, ALLOCATOR, E_INVALIDARG, HRESULT, LIST, S_OK};

/// Device method CreateCommandAllocator(kind, iid, out).
pub extern "system" fn create_allocator(_: This, kind: u32, _iid: *const Iid, out: *mut This) -> HRESULT {
    hand_out(Box::new(Allocator { object: crate::object::Object::new(&ALLOCATOR_FUNCTIONS), kind }), out)
}

fn new_list(kind: u32, allocator: This, out: *mut This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let table = if crate::device::newer() { &NEWER_FUNCTIONS } else { &FUNCTIONS };
    let list = Box::new(List {
        header: ListHeader::new(crate::object::Object::new(table), kind),
        uploads: std::sync::Mutex::new(Vec::new()),
        host: std::sync::Mutex::new(crate::device::backend().new_list()),
        deferred: std::sync::Mutex::new(Vec::new()),
        cuts: std::sync::Mutex::new(Vec::new()),
    });
    hand_out(list, out)
}

/// Device method CreateCommandList(nodes, kind, allocator, pipeline, iid, out).
pub extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    _pipeline: This,
    _iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, out)
}

/// CreateCommandListX's description.
#[repr(C)]
pub struct ListDesc {
    pub kind: u32,
    pub flags: u32,
    pub nodes: u32,
    pub barrier_batch: u32,
}

/// Device method CreateCommandListX(desc, allocator, pipeline, iid, out).
pub extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    _pipeline: This,
    _iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title's (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    new_list(desc.kind, allocator, out)
}

fn list<'a>(this: This) -> &'a List {
    // SAFETY: list methods only.
    unsafe { &*this.cast::<List>() }
}

extern "system" fn list_type(this: This) -> u32 {
    list(this).header.kind
}

/// Counters for the log: lists closed, resets, render target clears, draws, dispatches, deferred work done, copies
/// the nova does not do yet (textures, video memory), indirect executions dropped.
pub static COUNTS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn count(i: usize) {
    COUNTS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

extern "system" fn close(this: This) -> HRESULT {
    COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = host_of(this).as_mut() {
        h.close();
    }
    S_OK
}

/// ClearRenderTargetView(view handle, colour, rectangle count, rectangles): the whole view.
extern "system" fn clear_target(this: This, view: u64, color: *const [f32; 4], _count: u32, _rects: *const u8) {
    COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Some(record) = crate::host::target_at(view) else {
        return;
    };
    // SAFETY: the title passes a colour (null tolerated).
    let color = unsafe { color.as_ref() }.copied().unwrap_or([0.0; 4]);
    if let Some(h) = host_of(this).as_mut() {
        h.clear_target(&record, color);
    }
}

extern "system" fn clear_uav_uint(
    this: This,
    gpu_handle: u64,
    cpu_handle: u64,
    resource: This,
    values: *const [u32; 4],
    num_rects: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes 4 uints (null tolerated).
    let values = unsafe { values.as_ref() }.copied().unwrap_or([0; 4]);
    record(this, Command::ClearUavUint { gpu_handle, cpu_handle, resource, values, rects: items(rects, num_rects) });
}

extern "system" fn clear_uav_float(
    this: This,
    gpu_handle: u64,
    cpu_handle: u64,
    resource: This,
    values: *const [f32; 4],
    num_rects: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes 4 floats (null tolerated).
    let values = unsafe { values.as_ref() }.copied().unwrap_or([0.0; 4]);
    record(this, Command::ClearUavFloat { gpu_handle, cpu_handle, resource, values, rects: items(rects, num_rects) });
}

extern "system" fn reset(this: This, allocator: This, _pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Parts of it a queue still holds (queue.rs) run before it is recorded again.
    crate::queue::flush_list(this);
    list(this).uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    list(this).deferred.lock().unwrap_or_else(|e| e.into_inner()).clear();
    list(this).cuts.lock().unwrap_or_else(|e| e.into_inner()).clear();
    if let Some(h) = host_of(this).as_mut() {
        h.reset();
    }
    S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// AllocateUploadX(size, alignment): list-owned memory, aligned, until the list is reset.
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    let mut block = vec![0u8; len].into_boxed_slice();
    let base = block.as_mut_ptr();
    let at = (base as usize).next_multiple_of(align) as *mut u8;
    list(this).uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

// ---------- state and work ----------

use crate::host::{Command, CopyLocation, IndexView, Rect, RootView, VertexView, Viewport};

fn record(this: This, c: Command<'_>) {
    if let Some(h) = host_of(this).as_mut() {
        h.command(&c);
    }
}

/// `count` items at `items`, or none.
fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items, count as usize) }
}

extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    count(3);
    record(this, Command::Draw { vertices, instances, first, first_instance });
}
extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    count(3);
    record(this, Command::DrawIndexed { indices, instances, first, base, first_instance });
}
extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    count(4);
    record(this, Command::Dispatch { x, y, z });
}
/// DispatchMesh(x, y, z) (the PC method of List6; the title's mesh programs take x groups only).
extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    count(3);
    record(this, Command::DispatchMesh { x: x * y.max(1) * z.max(1) });
}
/// DispatchMeshX(x, flags, indirect arguments, payload): those whose count is in GPU memory not yet (counted).
extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, indirect: u64, _payload: u64) {
    if indirect != 0 {
        count(7);
        return;
    }
    count(3);
    record(this, Command::DispatchMesh { x });
}
/// DispatchX(x, y, z, flags).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, _flags: u32) {
    dispatch(this, x, y, z);
}
extern "system" fn topology(this: This, t: u32) {
    record(this, Command::Topology(t));
}
extern "system" fn viewports(this: This, n: u32, v: *const Viewport) {
    record(this, Command::Viewports(items(v, n)));
}
extern "system" fn scissors(this: This, n: u32, r: *const Rect) {
    record(this, Command::Scissors(items(r, n)));
}
extern "system" fn blend_factor(this: This, f: *const [f32; 4]) {
    // SAFETY: four floats or null.
    record(this, Command::BlendFactor(unsafe { f.as_ref() }.copied().unwrap_or([1.0; 4])));
}
extern "system" fn stencil_ref(this: This, r: u32) {
    record(this, Command::StencilRef(r));
}
extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    record(this, Command::DepthBounds(min, max));
}
extern "system" fn set_pipeline(this: This, p: This) {
    record(this, Command::Pipeline(p));
}
extern "system" fn heaps(this: This, n: u32, h: *const This) {
    record(this, Command::Heaps(items(h, n)));
}
extern "system" fn compute_root(this: This, signature: This) {
    record(this, Command::RootSignature { compute: true, signature });
}
extern "system" fn graphics_root(this: This, signature: This) {
    record(this, Command::RootSignature { compute: false, signature });
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    record(this, Command::Table { compute: true, slot, handle });
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    record(this, Command::Table { compute: false, slot, handle });
}
extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    record(this, Command::Constants { compute: true, slot, offset, values: &[value] });
}
extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    record(this, Command::Constants { compute: false, slot, offset, values: &[value] });
}
extern "system" fn compute_constants(this: This, slot: u32, n: u32, values: *const u32, offset: u32) {
    record(this, Command::Constants { compute: true, slot, offset, values: items(values, n) });
}
extern "system" fn graphics_constants(this: This, slot: u32, n: u32, values: *const u32, offset: u32) {
    record(this, Command::Constants { compute: false, slot, offset, values: items(values, n) });
}
macro_rules! root_view {
    ($name:ident, $compute:expr, $kind:expr) => {
        extern "system" fn $name(this: This, slot: u32, address: u64) {
            record(this, Command::View { compute: $compute, kind: $kind, slot, address });
        }
    };
}
root_view!(compute_cbv, true, RootView::Constants);
root_view!(graphics_cbv, false, RootView::Constants);
root_view!(compute_srv, true, RootView::Resource);
root_view!(graphics_srv, false, RootView::Resource);
root_view!(compute_uav, true, RootView::Unordered);
root_view!(graphics_uav, false, RootView::Unordered);

extern "system" fn index_buffer(this: This, v: *const IndexView) {
    // SAFETY: a view or null.
    record(this, Command::IndexBuffer(unsafe { v.as_ref() }.copied()));
}
extern "system" fn vertex_buffers(this: This, start: u32, n: u32, v: *const VertexView) {
    let views = (!v.is_null()).then(|| items(v, n));
    record(this, Command::VertexBuffers { start, count: n, views });
}
/// OMSetRenderTargets(count, handles, one range, depth): with one range the handles follow the first at the render
/// target view size (128 bytes).
extern "system" fn targets(this: This, n: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
        // SAFETY: the title passes the first handle.
        let first = unsafe { *handles };
        (0..u64::from(n)).map(|i| first + 128 * i).collect()
    } else {
        items(handles, n).to_vec()
    };
    let records: Vec<_> = handles.iter().map(|&h| crate::host::target_at(h)).collect();
    // SAFETY: a handle or null.
    let depth = unsafe { depth.as_ref() }.and_then(|&h| crate::host::target_at(h));
    record(this, Command::Targets { targets: &records, depth });
}
/// ClearDepthStencilView(view, flags, depth, stencil, rectangle count, rectangles): the whole view.
extern "system" fn clear_depth(this: This, view: u64, flags: u32, depth: f32, stencil: u8, _n: u32, _r: *const u8) {
    count(2);
    let Some(record) = crate::host::target_at(view) else {
        return;
    };
    if let Some(h) = host_of(this).as_mut() {
        h.clear_depth(&record, flags, depth, stencil);
    }
}
/// ResourceBarrier(count, barriers): returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, n: u32, _b: *const u8) -> u32 {
    if n > 0 {
        record(this, Command::Barrier);
    }
    0
}
extern "system" fn barrier_groups(this: This, n: u32, _g: *const u8) {
    if n > 0 {
        record(this, Command::Barrier);
    }
}
/// The bottom-of-pipe value writes `(address, value, flush, flags)`: done once the list ran, as the GPU would.
extern "system" fn write32(this: This, at: u64, value: u32, _flush: u32, flags: u32) {
    defer(this, Deferred::Write { at, value: u64::from(value), bytes: 4, what: flags & 3 });
}
extern "system" fn write64(this: This, at: u64, value: u64, _flush: u32, flags: u32) {
    defer(this, Deferred::Write { at, value, bytes: 8, what: flags & 3 });
}
/// CopyMemoryX(dst, src, len, flags): title memory to title memory, once the list ran.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    gpu_copy(this, dst, src, len);
}
/// A title memory copy at its place in the list (the GPU does it in order, later dispatches read what it wrote). Only
/// a list without a host list (none to record into) keeps the old way: on the CPU once the list ran.
fn gpu_copy(this: This, dst: u64, src: u64, len: u64) {
    let recorded = match host_of(this).as_mut() {
        Some(h) => {
            h.command(&Command::Copy { dst, src, len });
            true
        }
        None => false,
    };
    if !recorded {
        defer(this, Deferred::Copy { dst, src, len });
    }
}
fn buffer_at(r: This) -> Option<(u64, u64)> {
    if r.is_null() {
        return None;
    }
    // SAFETY: one of our resource objects.
    let r = unsafe { &*r.cast::<crate::resource::Resource>() };
    (r.desc.dimension == 1).then(|| (r.address(), r.desc.width))
}
/// CopyBufferRegion(dst, dst offset, src, src offset, bytes).
extern "system" fn copy_buffer_region(this: This, dst: This, dst_off: u64, src: This, src_off: u64, len: u64) {
    match (buffer_at(dst), buffer_at(src)) {
        (Some((d, _)), Some((s, _))) => gpu_copy(this, d + dst_off, s + src_off, len),
        _ => count(6),
    }
}
/// CopyResource(dst, src) (and CopyResourceX with flags): buffers via Copy, textures via CopyResourceTex.
extern "system" fn copy_resource(this: This, dst: This, src: This) {
    match (buffer_at(dst), buffer_at(src)) {
        (Some((d, dl)), Some((s, sl))) => gpu_copy(this, d, s, dl.min(sl)),
        (None, None) if !dst.is_null() && !src.is_null() => record(this, Command::CopyResourceTex { dst, src }),
        _ => count(6),
    }
}
extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}
/// CopyTextureRegion(dst, x, y, z, src, src_box) (and CopyTextureRegionX with flags).
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    src_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations and an optional box (null tolerated).
    let (Some(&dst), Some(&src)) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }) else {
        count(6);
        return;
    };
    let src_box = unsafe { src_box.as_ref() }.copied();
    record(this, Command::CopyTexture { dst, x, y, z, src, src_box });
}
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    src_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, src_box);
}
/// Other texture copies (ResolveSubresource, CopyTiles): not yet (counted).
extern "system" fn copy_not_yet(_: This) {
    count(6);
}
/// ExecuteIndirect: not yet (counted).
#[allow(dead_code)]
extern "system" fn indirect_not_yet(_: This) {
    count(7);
}

/// ExecuteIndirect(signature, max count, arguments, offset, count buffer, offset). The title's signatures hold one
/// argument each (VIctory list.rs, title+0x2479466): draw (stride 16), indexed draw (20), dispatch (12), mesh dispatch
/// (12) and the console's single-pass dispatch, type 105 (stride 12, run as a plain dispatch). The host runs them
/// with its own ExecuteIndirect over the title's memory (draw.rs). Others are dropped (counted).
/// shortcut: signatures that change root arguments are dropped.
extern "system" fn execute_indirect(this: This, signature: This, max: u32, arguments: This, offset: u64, counter: This, count_offset: u64) {
    const DISPATCH_SINGLE: u32 = 105;
    let Some((stride, args)) = crate::things::signature_layout(signature) else {
        count(7);
        return;
    };
    let address = buffer_at(arguments).map(|(a, _)| a + offset);
    let at_count = buffer_at(counter).map(|(a, _)| a + count_offset);
    match (args.as_slice(), address) {
        ([[kind, ..]], Some(address)) if counter.is_null() || at_count.is_some() => {
            let kind = if *kind == DISPATCH_SINGLE { 2 } else { *kind };
            if matches!(kind, 0 | 1 | 2 | 10) {
                count(if kind == 2 { 4 } else { 3 });
                record(this, Command::Indirect { kind, stride, max, arguments: address, count: at_count });
            } else {
                count(7);
            }
        }
        _ => count(7),
    }
}
/// Pipeline syncs at the top and bottom of the pipe `(flags, control, address, size)`: the console's wait for earlier
/// work and its cache flushes. The host orders nothing between dispatches by itself, so what earlier shaders wrote is
/// waited for here as at the title's barriers: a UAV barrier on every unordered access, as VIctory-NVIDIA's list.rs
/// `sync` does. Ignored before, compute passes the title separates only with these overlapped on the host.
extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    SYNCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    record(this, Command::Barrier);
}
/// Pipeline syncs recorded as barriers.
pub static SYNCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// ResolveQueryData(heap, type, first, count, buffer, offset): each query's result written into the buffer once the
/// list has run, as VIctory-NVIDIA's list.rs `resolve_queries` does without VICTORY_QUERIES: occlusion visible
/// (1 << 20), binary occlusion 1, timestamps the GPU clock, pipeline statistics (88 bytes) and other types (16 bytes)
/// zero. Before this the slot was ignored and the title read whatever its buffer held.
extern "system" fn resolve_queries(this: This, _heap: This, kind: u32, _first: u32, count: u32, buffer: This, offset: u64) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = buffer_at(buffer) else {
        return;
    };
    // (first piece's value, its kind of write, bytes per query)
    let (value, what, bytes) = match kind {
        OCCLUSION => (1 << 20, 0, 8),
        BINARY => (1, 0, 8),
        TIMESTAMP => (0, 1, 8),
        PIPELINE_STATISTICS => (0, 0, 88),
        _ => (0, 0, 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    QUERIES_RESOLVED.fetch_add(u64::from(count), std::sync::atomic::Ordering::Relaxed);
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            let at = data + offset + i * bytes + piece * 8;
            let (value, what) = if piece == 0 { (value, what) } else { (0, 0) };
            defer(this, Deferred::Write { at, value, bytes: 8, what });
        }
    }
}
/// Queries resolved (ResolveQueryData).
pub static QUERIES_RESOLVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// State the nova does not need (markers, queries, sync points, shading rate, depth order, driver hints).
extern "system" fn ignored(_: This) -> u64 {
    0
}

extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

static ALLOCATOR_FUNCTIONS: Table<16> = {
    let mut f = child_table::<Allocator, ALLOCATOR, 16>();
    f[8] = allocator_reset as *const (); // 0x40 Reset
    f[9] = crate::object::nothing as *const (); // 0x48 allocation callback
    Table(f)
};

/// Slots in the older (2020) layout (VIctory's victory-gpu list.rs table); newer titles' lists have two more from
/// slot 59 on.
const METHODS: [(usize, *const ()); 68] = [
    (8, list_type as *const ()),          // 0x40
    (9, close as *const ()),              // 0x48
    (10, reset as *const ()),             // 0x50
    (11, ignored as *const ()),           // 0x58 ClearState
    (12, draw as *const ()),              // 0x60
    (13, draw_indexed as *const ()),      // 0x68
    (14, dispatch as *const ()),          // 0x70
    (15, copy_buffer_region as *const ()),  // 0x78
    (16, copy_texture_region as *const ()), // 0x80 CopyTextureRegion
    (17, copy_resource as *const ()),       // 0x88
    (18, copy_not_yet as *const ()),      // 0x90 CopyTiles
    (19, copy_not_yet as *const ()),      // 0x98 ResolveSubresource
    (20, topology as *const ()),          // 0xa0
    (21, viewports as *const ()),         // 0xa8
    (22, scissors as *const ()),          // 0xb0
    (23, blend_factor as *const ()),      // 0xb8
    (24, stencil_ref as *const ()),       // 0xc0
    (25, set_pipeline as *const ()),      // 0xc8
    (26, barrier as *const ()),           // 0xd0
    (27, ignored as *const ()),           // 0xd8 ExecuteBundle
    (28, ignored as *const ()),           // 0xe0 BeginQuery
    (29, ignored as *const ()),           // 0xe8 EndQuery
    (30, resolve_queries as *const ()),   // 0xf0 ResolveQueryData
    (31, ignored as *const ()),           // 0xf8 SetPredication
    (32, heaps as *const ()),             // 0x100
    (33, compute_root as *const ()),      // 0x108
    (34, graphics_root as *const ()),     // 0x110
    (35, compute_table as *const ()),     // 0x118
    (36, graphics_table as *const ()),    // 0x120
    (37, compute_constant as *const ()),  // 0x128
    (38, graphics_constant as *const ()), // 0x130
    (39, compute_constants as *const ()), // 0x138
    (40, graphics_constants as *const ()), // 0x140
    (41, compute_cbv as *const ()),       // 0x148
    (42, graphics_cbv as *const ()),      // 0x150
    (43, compute_srv as *const ()),       // 0x158
    (44, graphics_srv as *const ()),      // 0x160
    (45, compute_uav as *const ()),       // 0x168
    (46, graphics_uav as *const ()),      // 0x170
    (47, index_buffer as *const ()),      // 0x178
    (48, vertex_buffers as *const ()),    // 0x180
    (49, ignored as *const ()),           // 0x188 SOSetTargets
    (50, targets as *const ()),           // 0x190
    (51, clear_depth as *const ()),       // 0x198
    (52, clear_target as *const ()),      // 0x1a0
    (53, clear_uav_uint as *const ()),    // 0x1a8 ClearUnorderedAccessViewUint
    (54, clear_uav_float as *const ()),   // 0x1b0 ClearUnorderedAccessViewFloat
    (55, ignored as *const ()),           // 0x1b8 DiscardResource
    (56, ignored as *const ()),           // 0x1c0 SetMarker
    (57, ignored as *const ()),           // 0x1c8 BeginEvent
    (58, ignored as *const ()),           // 0x1d0 EndEvent
    (59, execute_indirect as *const ()),  // 0x1d8 ExecuteIndirect
    (60, copy_memory as *const ()),       // 0x1e0
    (68, depth_bounds as *const ()),      // 0x220
    (69, write32 as *const ()),           // 0x228
    (70, write64 as *const ()),           // 0x230
    (71, wait_value as *const ()),        // 0x238 wait value (0x248 newer): the list is cut, queue.rs holds the rest
    (72, wait_value64 as *const ()),      // 0x240 wait value, 64 bits (0x250 newer)
    (73, ignored as *const ()),           // 0x248 pixel shader depth order
    (78, dispatch_x as *const ()),        // 0x270
    (83, copy_texture_region_x as *const ()), // 0x298 CopyTextureRegionX
    (84, copy_resource_x as *const ()),       // 0x2a0
    (98, dispatch_mesh_x as *const ()),   // 0x310 DispatchMeshX
    (99, ignored as *const ()),           // 0x318 driver hint
    (124, ignored as *const ()),          // 0x3e0 shading rate
    (127, dispatch_mesh as *const ()),    // 0x3f8 DispatchMesh
    (129, sync as *const ()),             // 0x408 sync, top of pipe
    (130, sync as *const ()),             // 0x410 sync, bottom of pipe
];
/// The list's own methods at the end (ResetX), outside [`METHODS`] for readability.
const RESET_X: (usize, *const ()) = (137, reset_x as *const ()); // 0x448 (older)
/// Slots only newer lists have, at their newer place: 0x470 (unknown, result unused), the barrier groups,
/// AllocateUploadX.
const NEWER_ONLY: [(usize, *const ()); 3] =
    [(142, ignored as *const ()), (146, barrier_groups as *const ()), (148, allocate_upload as *const ())];

const fn table(newer: bool) -> [*const (); 160] {
    let mut f = child_table::<List, LIST, 160>();
    let mut i = 0;
    while i <= METHODS.len() {
        let (slot, m) = if i < METHODS.len() { METHODS[i] } else { RESET_X };
        f[if newer && slot >= 59 { slot + 2 } else { slot }] = m;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_ONLY.len() {
        f[NEWER_ONLY[i].0] = NEWER_ONLY[i].1;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<160> = Table(table(false));
static NEWER_FUNCTIONS: Table<160> = Table(table(true));

/// Where the title's inlined code reads the put pointer and the limits it checks.
pub const PUT: usize = 0x18;
pub const DRAW_LIMIT: usize = 0x28;
pub const API_LIMIT: usize = 0x30;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::missing_table;

    static T: Table<4> = Table(missing_table::<LIST, 4>());

    #[test]
    fn lists_close_reset_and_hand_out_upload_memory() {
        let version = [crate::device::CHECKED_VERSION];
        let mut d: This = std::ptr::null();
        crate::device::create(std::ptr::null(), version.as_ptr(), &crate::device::LEVEL_IIDS[8], &mut d);
        let (mut a, mut l): (This, This) = (std::ptr::null(), std::ptr::null());
        assert_eq!(create_allocator(d, 0, std::ptr::null(), &mut a), S_OK);
        assert_eq!(create_list(d, 0, 0, a, std::ptr::null(), std::ptr::null(), &mut l), S_OK);
        use crate::object::slot;
        let put = unsafe { (l as *const u8).add(PUT).cast::<u64>().read() };
        assert_eq!(put, 0);
        let close: extern "system" fn(This) -> HRESULT = unsafe { slot(l, 0x48) };
        assert_eq!(close(l), S_OK);
        let up: extern "system" fn(This, u64, u64) -> *mut u8 = unsafe { slot(l, 148 * 8) };
        let p = up(l, 40, 0x100);
        assert!(!p.is_null() && (p as usize) % 0x100 == 0);
        unsafe { p.write_bytes(0xab, 40) };
        assert!(up(l, 8, 0x30).is_null());
        let reset_x: extern "system" fn(This, This, This, u32) -> HRESULT = unsafe { slot(l, 139 * 8) };
        assert_eq!(reset_x(l, a, std::ptr::null(), 0), S_OK);
        assert!(list(l).uploads.lock().unwrap().is_empty());
    }

    #[test]
    fn state_reaches_the_host_list_and_writes_land_after_execution() {
        use crate::host::{Command, HostList, TargetRecord, Viewport};
        use crate::object::slot;
        // A host list that records what it got.
        struct Seen(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
        impl HostList for Seen {
            fn reset(&mut self) {}
            fn close(&mut self) {}
            fn clear_target(&mut self, _: &TargetRecord, _: [f32; 4]) {}
            fn as_any(&mut self) -> &mut dyn std::any::Any {
                self
            }
            fn command(&mut self, c: &Command<'_>) {
                self.0.lock().unwrap().push(format!("{c:?}"));
            }
        }
        let version = [crate::device::CHECKED_VERSION];
        let mut d: This = std::ptr::null();
        crate::device::create(std::ptr::null(), version.as_ptr(), &crate::device::LEVEL_IIDS[8], &mut d);
        let (mut a, mut l): (This, This) = (std::ptr::null(), std::ptr::null());
        create_allocator(d, 0, std::ptr::null(), &mut a);
        create_list(d, 0, 0, a, std::ptr::null(), std::ptr::null(), &mut l);
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        *host_of(l) = Some(Box::new(Seen(seen.clone())));
        // Newer layout: slots from 59 on are two later.
        let vp = [Viewport { x: 0.0, y: 0.0, width: 1920.0, height: 1080.0, min_depth: 0.0, max_depth: 1.0 }];
        unsafe {
            slot::<extern "system" fn(This, u32)>(l, 0xa0)(l, 4);
            slot::<extern "system" fn(This, u32, *const Viewport)>(l, 0xa8)(l, 1, vp.as_ptr());
            slot::<extern "system" fn(This, u32, u32, *const u32, u32)>(l, 0x140)(l, 2, 2, [7u32, 8].as_ptr(), 1);
            slot::<extern "system" fn(This, u32, u32, i32, u32, u32)>(l, 0x68)(l, 36, 1, 0, 0, 0) ;
        }
        let got = seen.lock().unwrap().clone();
        assert_eq!(got.len(), 4, "{got:?}");
        assert_eq!(got[0], "Topology(4)");
        assert!(got[2].contains("Constants { compute: false, slot: 2, offset: 1, values: [7, 8] }"));
        assert!(got[3].starts_with("DrawIndexed { indices: 36"));
        // A value write (0x238 newer) lands only when the list has run; a memory copy (0x1f0 newer) goes to the host
        // list at its place (the GPU does it in order).
        let mut fence = Box::new(0u64);
        let src = Box::new([1u8, 2, 3, 4]);
        let mut dst = Box::new([0u8; 4]);
        unsafe {
            slot::<extern "system" fn(This, u64, u32, u32, u32)>(l, 0x238)(l, &mut *fence as *mut u64 as u64, 42, 0, 0);
            slot::<extern "system" fn(This, u64, u64, u64, u32)>(l, 0x1f0)(l, dst.as_mut_ptr() as u64, src.as_ptr() as u64, 4, 0);
        }
        assert_eq!(*fence, 0);
        assert!(seen.lock().unwrap().last().unwrap().starts_with("Copy { dst: "));
        assert_eq!(run_deferred(l), 1);
        assert_eq!(*fence, 42);
        assert_eq!(*dst, [0; 4]);
        // Without a host list the copy waits for the list to run, as before.
        *host_of(l) = None;
        unsafe {
            slot::<extern "system" fn(This, u64, u64, u64, u32)>(l, 0x1f0)(l, dst.as_mut_ptr() as u64, src.as_ptr() as u64, 4, 0);
        }
        assert_eq!(*dst, [0; 4]);
        assert_eq!(run_deferred(l), 1);
        assert_eq!(*dst, [1, 2, 3, 4]);
    }

    #[test]
    fn the_inline_checks_always_fail() {
        assert_eq!(std::mem::offset_of!(ListHeader, put), PUT);
        let l = ListHeader::new(Object::new(&T), 0);
        let at = |o: usize| unsafe { (&l as *const ListHeader).cast::<u8>().add(o).cast::<u64>().read() };
        let (put, draw, api) = (at(PUT), at(DRAW_LIMIT), at(API_LIMIT));
        // The inlined code writes a packet only while put + size <= limit: never, with a nonzero size.
        assert!(put >= draw && put >= api);
        // The state the inlined code writes (title +0x32786: 32 bytes at +0x544) lies inside the header.
        assert!(std::mem::size_of::<ListHeader>() >= 0x564);
    }
}
