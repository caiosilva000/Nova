//! Colour twins of depth textures the title also writes as unordered access (Nova's nvrt-gpu resource.rs
//! `Twin`). The console allows both on one texture; D3D12 refuses ALLOW_DEPTH_STENCIL with ALLOW_UNORDERED_ACCESS
//! (error 599), so the host texture is depth only and its unordered access views were null: the title's compute
//! passes that write depth (the 1920x1080 depth buffer, the 16-bit shadow maps) wrote nothing. Here those views name a
//! colour texture of the same size and typeless format instead, and one is copied into the other when a side is used
//! after the other was written (whole textures, in the recording list).
//!
//! A depth-stencil texture (R24G8 or R32G8X24 typeless) gets a twin per plane, as Nova's nvrt-gpu resource.rs
//! `Twin` does: the title's tiled lighting (compute f0c91b4d2578f5bf) writes each pixel's material class into the
//! depth plane and masks into the stencil plane, then draws each class with the depth test "equal" (some 150 draws
//! that light the scene). The stencil plane's twin (R8) is copied to and from the plane through a buffer; the depth
//! plane's (R32, read as R32_FLOAT) is drawn into the plane by a pass of ours (`publish`, right after the draw or
//! dispatch that wrote it). Without them those views were null, every "equal" draw failed its test, and the world
//! went black. NOVA_DEPTH_STENCIL_TWINS=0 makes none (the views stay null, as before).
//! shortcut: which side is newer is kept in recording order, not submission order. Unordered access is taken as a
//! write. The depth plane is not copied into its twin (nothing but the pass writes that plane in the title,
//! Nova run 29); the pass covers mip 0..n and every slice.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, ID3DInclude};

use crate::present::NovaList;

/// Which side holds the newest contents.
const SAME: u8 = 0;
const DEPTH_NEWER: u8 = 1;
const TWIN_NEWER: u8 = 2;

pub(crate) struct Twin {
    depth: ID3D12Resource,
    /// The colour twin; of a depth-stencil texture, the twin of its stencil plane (R8 typeless).
    colour: ID3D12Resource,
    newer: AtomicU8,
    /// Of a depth-stencil texture: its depth plane's twin and what copies and draws it.
    plane: Option<Plane>,
    /// Total host VRAM bytes allocated for this twin (`colour` + optional `plane.texture` + `plane.through`).
    vram_bytes: u64,
}

struct Plane {
    /// The depth plane's twin: R32 typeless, written through unordered access as R32_FLOAT.
    texture: ID3D12Resource,
    /// The buffer the stencil plane and its twin are copied through (no colour format shares a family with a
    /// depth-stencil format, but the host copies between a buffer and one plane).
    through: ID3D12Resource,
    /// A shader-visible heap of R32_FLOAT views of `texture`, one per mip and slice, for the pass.
    views: ID3D12DescriptorHeap,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Plane {}
// SAFETY: as above.
unsafe impl Sync for Plane {}

#[derive(Default)]
struct Twins {
    /// By the depth texture's pointer.
    by_depth: HashMap<usize, Arc<Twin>>,
    /// By the twin's pointer.
    by_colour: HashMap<usize, Arc<Twin>>,
}

static TWINS: RwLock<Option<Twins>> = RwLock::new(None);
/// Host depth-stencil textures created from console 16-bit depth-stencil formats (`118..=120`),
/// whose depth-plane twins use `R16_TYPELESS` and publish via `PASS_PS_STEPS`.
static DEPTH16: RwLock<Option<HashSet<usize>>> = RwLock::new(None);
/// Any twin made: lookups are skipped until then.
static ANY: AtomicBool = AtomicBool::new(false);

/// Records that host depth-stencil texture `depth` originated from console 16-bit depth-stencil
/// format `118..=120`.
pub fn note_depth16(depth: &ID3D12Resource) {
    DEPTH16
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(depth.as_raw() as usize);
}

fn is_depth16(depth: &ID3D12Resource) -> bool {
    DEPTH16
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(depth.as_raw() as usize)))
}

/// [twins made, copies depth -> twin, copies twin -> depth, views left null (not single-plane depth)].
pub static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Depth-stencil twins: [made, depth planes drawn by the pass, passes with no pipeline, depth uses that found the
/// twin newer and unpublished].
pub static PLANES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Live twin count and total committed VRAM bytes currently held in `TWINS`.
static LIVE_COUNT: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns `(live_twin_count, live_twin_mb)` currently resident in `TWINS`.
pub fn live_stats() -> (u64, u64) {
    (LIVE_COUNT.load(Relaxed), LIVE_BYTES.load(Relaxed) >> 20)
}

fn stencil_twins_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("NOVA_DEPTH_STENCIL_TWINS").is_ok_and(|v| v == "0"))
}

fn pick(t: &Twin, stencil: bool) -> ID3D12Resource {
    match &t.plane {
        Some(p) if !stencil => p.texture.clone(),
        _ => t.colour.clone(),
    }
}

fn committed(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    let r = unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    };
    if let Err(e) = r {
        tracing::warn!(target: "nova", width = desc.Width, height = desc.Height, format = desc.Format.0, error = %e, "nova twins: a twin texture or buffer refused");
    }
    made
}

fn alloc_bytes(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> u64 {
    // SAFETY: plain query on a live device.
    let bytes = unsafe { device.GetResourceAllocationInfo(0, &[*desc]) }.SizeInBytes;
    if bytes == u64::MAX { 0 } else { bytes }
}

/// The depth plane's twin of depth-stencil texture `d`, its copy buffer, its views, and total VRAM bytes.
/// Console 16-bit depth-stencil formats (`118..=120`) use `R16_TYPELESS` (`R16_UINT` views for `PASS_PS_STEPS`),
/// while 24/32-bit depth-stencil formats use `R32_TYPELESS` (`R32_FLOAT` views for `PASS_PS`).
fn plane_for(device: &ID3D12Device, d: &D3D12_RESOURCE_DESC, depth16: bool) -> Option<(Plane, u64)> {
    let plane_fmt = if depth16 { DXGI_FORMAT_R16_TYPELESS } else { DXGI_FORMAT_R32_TYPELESS };
    let tex_desc = D3D12_RESOURCE_DESC { Format: plane_fmt, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, Alignment: 0, ..*d };
    let texture = committed(device, &tex_desc)?;
    // The stencil plane's subresources follow the depth plane's.
    let planes = u32::from(d.MipLevels.max(1)) * u32::from(d.DepthOrArraySize.max(1));
    let mut bytes = 0u64;
    // SAFETY: a plain query.
    unsafe { device.GetCopyableFootprints(d, planes, planes, 0, None, None, None, Some(&mut bytes)) };
    if bytes == 0 || bytes == u64::MAX {
        return None;
    }
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let through = committed(device, &buf_desc)?;
    let vram_bytes = alloc_bytes(device, &tex_desc).saturating_add(alloc_bytes(device, &buf_desc));
    let mips = u32::from(d.MipLevels.max(1));
    // SAFETY: plain creation; each view in its own slot.
    let views = unsafe {
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: planes,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .ok()?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let start = heap.GetCPUDescriptorHandleForHeapStart();
        for slot in 0..planes {
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: if depth16 { DXGI_FORMAT_R16_UINT } else { DXGI_FORMAT_R32_FLOAT },
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: slot % mips, MipLevels: 1, FirstArraySlice: slot / mips, ArraySize: 1, ..Default::default() },
                },
            };
            device.CreateShaderResourceView(&texture, Some(&raw const view), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot as usize * step });
        }
        heap
    };
    Some((Plane { texture, through, views }, vram_bytes))
}

fn with<R>(f: impl FnOnce(&mut Twins) -> R) -> R {
    f(TWINS.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default))
}

fn with_read<R: Default>(f: impl FnOnce(&Twins) -> R) -> R {
    TWINS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map_or_else(R::default, f)
}

/// The colour twin of host depth texture `depth` an unordered access view names, made at the first such view: of a
/// depth-stencil texture, its stencil plane's twin (`stencil`: the view names plane 1 or a stencil format) or its
/// depth plane's. `None` for a multisampled texture or another format.
pub fn colour_for(device: &ID3D12Device, depth: &ID3D12Resource, stencil: bool) -> Option<ID3D12Resource> {
    let key = depth.as_raw() as usize;
    if let Some(t) = with_read(|all| all.by_depth.get(&key).cloned()) {
        return Some(pick(&t, stencil));
    }
    // SAFETY: a live resource.
    let d = unsafe { depth.GetDesc() };
    let with_stencil = matches!(d.Format, DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_R32G8X24_TYPELESS) && stencil_twins_on();
    if !(with_stencil || matches!(d.Format, DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R32_TYPELESS)) || d.SampleDesc.Count > 1 {
        COUNTS[3].fetch_add(1, Relaxed);
        return None;
    }
    let format = if with_stencil { DXGI_FORMAT_R8_TYPELESS } else { d.Format };
    let desc = D3D12_RESOURCE_DESC { Format: format, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, Alignment: 0, ..d };
    let Some(colour) = committed(device, &desc) else {
        COUNTS[3].fetch_add(1, Relaxed);
        return None;
    };
    let (plane, plane_bytes) = if with_stencil {
        let depth16 = is_depth16(depth);
        let Some((p, pb)) = plane_for(device, &d, depth16) else {
            COUNTS[3].fetch_add(1, Relaxed);
            return None;
        };
        (Some(p), pb)
    } else {
        (None, 0)
    };
    let vram_bytes = alloc_bytes(device, &desc).saturating_add(plane_bytes);
    // The depth side may already hold contents: the first unordered access copies them over.
    let twin = Arc::new(Twin { depth: depth.clone(), colour, newer: AtomicU8::new(DEPTH_NEWER), plane, vram_bytes });
    let (inserted, out) = with(|all| {
        if let Some(existing) = all.by_depth.get(&key) {
            return (false, pick(existing, stencil));
        }
        all.by_depth.insert(key, twin.clone());
        all.by_colour.insert(twin.colour.as_raw() as usize, twin.clone());
        if let Some(p) = &twin.plane {
            all.by_colour.insert(p.texture.as_raw() as usize, twin.clone());
        }
        LIVE_COUNT.fetch_add(1, Relaxed);
        LIVE_BYTES.fetch_add(vram_bytes, Relaxed);
        ANY.store(true, Relaxed);
        (true, pick(&twin, stencil))
    });
    if inserted {
        let n = COUNTS[0].fetch_add(1, Relaxed);
        if twin.plane.is_some() {
            PLANES[0].fetch_add(1, Relaxed);
            tracing::warn!(target: "nova", width = d.Width, height = d.Height, layers = d.DepthOrArraySize, mips = d.MipLevels, format = d.Format.0, vram_mb = vram_bytes >> 20, "nova twins: stencil and depth plane twins made for a depth-stencil texture with unordered access");
        } else if n < 8 {
            tracing::warn!(target: "nova", n, width = d.Width, height = d.Height, layers = d.DepthOrArraySize, mips = d.MipLevels, format = d.Format.0, vram_mb = vram_bytes >> 20, "nova twins: colour twin made for a depth texture with unordered access");
        }
    }
    Some(out)
}

/// The title let host depth texture `depth` go: its twin goes too (dropped after in-flight GPU work completes).
pub fn forget(depth: &ID3D12Resource) {
    let key = depth.as_raw() as usize;
    if let Some(set) = DEPTH16.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        set.remove(&key);
    }
    if !ANY.load(Relaxed) {
        return;
    }
    let removed = with(|all| {
        let t = all.by_depth.remove(&key)?;
        all.by_colour.remove(&(t.colour.as_raw() as usize));
        crate::states::forget(&t.colour);
        if let Some(p) = &t.plane {
            all.by_colour.remove(&(p.texture.as_raw() as usize));
            crate::states::forget(&p.texture);
            crate::states::forget(&p.through);
        }
        LIVE_COUNT.fetch_sub(1, Relaxed);
        LIVE_BYTES.fetch_sub(t.vram_bytes, Relaxed);
        Some(t)
    });
    if let Some(t) = removed {
        crate::present::after_gpu(Box::new(move || drop(t)));
    }
}

/// What a use does to the depth side.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DepthUse {
    /// Sampled, or a read-only depth target.
    Read,
    /// A depth target that writes.
    Write,
    /// Cleared whole: what the twin holds no longer matters.
    Overwrite,
}

/// `depth` is about to be used in list `l`: if its twin was written since, the twin is copied into it first.
pub fn use_depth(l: &mut NovaList, depth: &ID3D12Resource, how: DepthUse) {
    if !ANY.load(Relaxed) {
        return;
    }
    let Some(t) = with_read(|all| all.by_depth.get(&(depth.as_raw() as usize)).cloned()) else {
        return;
    };
    if how != DepthUse::Overwrite && t.newer.load(Relaxed) == TWIN_NEWER {
        if t.plane.is_some() {
            // Published right after the command that wrote it (`publish`); a pass cannot run in the middle of
            // binding a draw. Counted, and the stencil plane copied at least.
            PLANES[3].fetch_add(1, Relaxed);
            copy_stencil(l, &t, false);
        } else {
            copy(l, &t.depth, &t.colour);
        }
        COUNTS[2].fetch_add(1, Relaxed);
        t.newer.store(SAME, Relaxed);
    }
    if how != DepthUse::Read {
        t.newer.store(DEPTH_NEWER, Relaxed);
    }
}

/// `colour` is about to be used as unordered access in list `l`: if it is a twin whose depth texture was written
/// since, the depth texture is copied into it first. It is then the newer side.
pub fn use_colour(l: &mut NovaList, colour: &ID3D12Resource) {
    if !ANY.load(Relaxed) {
        return;
    }
    let Some(t) = with_read(|all| all.by_colour.get(&(colour.as_raw() as usize)).cloned()) else {
        return;
    };
    if t.newer.load(Relaxed) == DEPTH_NEWER {
        if t.plane.is_some() {
            copy_stencil(l, &t, true);
        } else {
            copy(l, &t.colour, &t.depth);
        }
        COUNTS[1].fetch_add(1, Relaxed);
    }
    t.newer.store(TWIN_NEWER, Relaxed);
    // Track ALL twins written by this list (both depth-stencil plane twins and single-plane R32/R16
    // depth/HiZ/shadow twins) so `publish(l)` copies `colour -> depth` on the writer's own command list
    // right after the dispatch, ensuring bindless readers and parallel-recorded lists never see stale depth.
    if !l.written_twins.iter().any(|x| Arc::ptr_eq(x, &t)) {
        l.written_twins.push(t);
    }
}

/// After a draw or dispatch in list `l`: all depth twins it wrote go into their depth textures (single-plane twins
/// via `CopyResource`, depth-stencil twins via stencil buffer copy + full-screen depth-plane pass). True when a
/// graphics pass was recorded: the list's pipeline, root signature, heaps, targets, viewports and scissors are then
/// ours, and the caller sets the title's again.
pub fn publish(l: &mut NovaList) -> bool {
    if l.written_twins.is_empty() {
        return false;
    }
    let mut mine = std::mem::take(&mut l.written_twins);
    let mut passed = false;
    for t in &mine {
        if t.plane.is_some() {
            // Always publish any depth-stencil twin written by this list: another worker thread recording
            // a different list in parallel may have flipped `t.newer` to `DEPTH_NEWER`/`SAME`, and
            // skipping `copy_stencil` + `pass` here leaves the material-class depth-stencil texture stale
            // so tiled-lighting depth-equal draws fail and black out large screen regions.
            copy_stencil(l, t, false);
            passed |= pass(l, t);
        } else {
            // Single-plane depth twin (e.g. 1280x720 R32 depth/HiZ or 16-bit shadow map): copy back to
            // `t.depth` immediately on this list so bindless readers and parallel-recorded lists never
            // read an empty/stale depth texture. `CopyResource` leaves pipeline/root/targets intact.
            copy(l, &t.depth, &t.colour);
        }
        COUNTS[2].fetch_add(1, Relaxed);
        t.newer.store(SAME, Relaxed);
    }
    mine.clear();
    l.written_twins = mine;
    passed
}

/// The list `l` is gone or reset: its unpublished twins are forgotten (what they hold is published by the next
/// writer, or stays in the twin).
pub fn list_reset(l: &mut NovaList) {
    l.written_twins.clear();
}

/// The stencil plane of `t.depth` into its twin (`into_twin`) or back, through the buffer: every mip and slice,
/// whole subresources both ways (Nova's host.rs `record_twin_copy`).
fn copy_stencil(l: &mut NovaList, t: &Twin, into_twin: bool) {
    let Some(p) = &t.plane else {
        return;
    };
    let Some(g) = crate::present::gpu() else {
        return;
    };
    // SAFETY: a live texture.
    let d = unsafe { t.depth.GetDesc() };
    let planes = u32::from(d.MipLevels.max(1)) * u32::from(d.DepthOrArraySize.max(1));
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe { g.device.GetCopyableFootprints(&d, planes, planes, 0, Some(rows.as_mut_ptr()), None, None, None) };
    let (from, to, first_from, first_to) = if into_twin { (&t.depth, &t.colour, planes, 0) } else { (&t.colour, &t.depth, 0, planes) };
    let sub = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&p.through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *row },
    };
    l.states.want(&l.list, from, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l.states.want(&l.list, &p.through, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: an open list, the states set above; the buffer as big as these footprints.
    unsafe {
        for (i, row) in rows.iter().enumerate() {
            l.list.CopyTextureRegion(&placed(row), 0, 0, 0, &sub(from, first_from + i as u32), None);
        }
    }
    l.states.want(&l.list, &p.through, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l.states.want(&l.list, to, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: as above.
    unsafe {
        for (i, row) in rows.iter().enumerate() {
            l.list.CopyTextureRegion(&sub(to, first_to + i as u32), 0, 0, 0, &placed(row), None);
        }
    }
    l.work = true;
    restore_depth_state(l, &t.depth, &t.colour);
}

/// The pass's root signature and pipeline per kind of twin (`steps`: `R16_TYPELESS` vs `R32_TYPELESS`) and
/// depth-stencil format, made when first needed (`None`: refused).
fn pass_pipeline(steps: bool, format: DXGI_FORMAT) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    type Made = Vec<(bool, i32, Option<(ID3D12RootSignature, ID3D12PipelineState)>)>;
    static MADE: Mutex<Made> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, p)) = made.iter().find(|(s, f, _)| *s == steps && *f == format.0) {
        return p.clone();
    }
    let p = make_pass(steps, format);
    if p.is_none() {
        tracing::warn!(target: "nova", steps, format = format.0, "nova twins: no pipeline to draw a depth plane from its twin");
    }
    made.push((steps, format.0, p.clone()));
    p
}

/// A full-screen triangle (Nova's PLANE_CORNERS).
const PASS_VS: &str = "float4 corner(uint i : SV_VertexID) : SV_Position { return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0); }";
/// The twin's 16-bit step, scaled by `1/65535` (`asfloat(0x37800080)`) into depth (PLANE_STEPS).
const PASS_PS_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth { return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080); }
"#;
/// The twin's float, as the depth (Nova's PLANE_FLOATS).
const PASS_PS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth { return twin.Load(int4(int2(p.xy), 0, 0)); }
"#;

fn compile(source: &str, entry: windows::core::PCSTR, target: windows::core::PCSTR) -> Option<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: our own source and NUL-terminated names.
    let r = unsafe {
        D3DCompile(source.as_ptr().cast(), source.len(), windows::core::s!("nova depth plane"), None, None::<&ID3DInclude>, entry, target, 0, 0, &mut code, Some(&mut errors))
    };
    if let Err(e) = r {
        // SAFETY: the compiler's message blob.
        let text = errors.map(|b| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned() });
        tracing::error!(target: "nova", error = %e, ?text, "nova twins: the depth plane pass does not compile");
        return None;
    }
    code
}

fn make_pass(steps: bool, format: DXGI_FORMAT) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let g = crate::present::gpu()?;
    let vs = compile(PASS_VS, windows::core::s!("corner"), windows::core::s!("vs_5_1"))?;
    let ps = compile(if steps { PASS_PS_STEPS } else { PASS_PS }, windows::core::s!("plane"), windows::core::s!("ps_5_1"))?;
    // SAFETY: plain creation from our own blobs; the description outlives the call.
    unsafe {
        let bytes = |b: &ID3DBlob| std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize());
        let root: ID3D12RootSignature = g.device.CreateRootSignature(0, bytes(&ps)).ok()?;
        let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE { pShaderBytecode: b.GetBufferPointer(), BytecodeLength: b.GetBufferSize() };
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(&vs),
            PS: code(&ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
            // Every texel written; stencil left alone.
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC { DepthEnable: true.into(), DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL, DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS, ..Default::default() },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            DSVFormat: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = g.device.CreateGraphicsPipelineState(&desc).ok()?;
        Some((root, pso))
    }
}

/// Draws the depth plane's twin of `t` into its depth plane, every mip and slice (Nova's host.rs
/// `record_plane_pass`). False: nothing recorded.
fn pass(l: &mut NovaList, t: &Twin) -> bool {
    let Some(p) = &t.plane else {
        return false;
    };
    let Some(g) = crate::present::gpu() else {
        return false;
    };
    // SAFETY: live textures.
    let (d, twin_desc) = unsafe { (t.depth.GetDesc(), p.texture.GetDesc()) };
    let steps = twin_desc.Format == DXGI_FORMAT_R16_TYPELESS;
    let format = if d.Format == DXGI_FORMAT_R32G8X24_TYPELESS { DXGI_FORMAT_D32_FLOAT_S8X24_UINT } else { DXGI_FORMAT_D24_UNORM_S8_UINT };
    let Some((root, pso)) = pass_pipeline(steps, format) else {
        PLANES[2].fetch_add(1, Relaxed);
        return false;
    };
    l.states.want(&l.list, &t.depth, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    l.states.want(&l.list, &p.texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    let mips = u32::from(d.MipLevels.max(1));
    // SAFETY (all): an open list; our heap, pipeline and slots; live textures in the states set above.
    unsafe {
        let step = u64::from(g.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV));
        let base = p.views.GetGPUDescriptorHandleForHeapStart();
        l.list.SetDescriptorHeaps(&[Some(p.views.clone())]);
        l.list.SetGraphicsRootSignature(&root);
        l.list.SetPipelineState(&pso);
        l.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        for slice in 0..u32::from(d.DepthOrArraySize.max(1)) {
            for mip in 0..mips {
                let Some(dsv) = crate::draw::dsv_slot() else {
                    return false;
                };
                let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                    Flags: D3D12_DSV_FLAG_NONE,
                    Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 } },
                };
                g.device.CreateDepthStencilView(&t.depth, Some(&raw const view), dsv);
                let (w, h) = ((d.Width >> mip).max(1) as u32, (d.Height >> mip).max(1));
                l.list.SetGraphicsRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base.ptr + u64::from(slice * mips + mip) * step });
                l.list.OMSetRenderTargets(0, None, false, Some(&raw const dsv));
                l.list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
                l.list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 }]);
                l.list.DrawInstanced(3, 1, 0, 0);
                PLANES[1].fetch_add(1, Relaxed);
            }
        }
    }
    l.held.push(t.depth.clone());
    l.held.push(p.texture.clone());
    l.work = true;
    restore_depth_state(l, &t.depth, &p.texture);
    true
}

/// A depth texture still bound as the target goes back to where the draws want it.
fn restore_depth_state(l: &mut NovaList, a: &ID3D12Resource, b: &ID3D12Resource) {
    if l.draw.depth.as_ref().is_some_and(|d| d.as_raw() == a.as_raw() || d.as_raw() == b.as_raw()) {
        let d = l.draw.depth.clone();
        if let Some(d) = d {
            let state = l.draw.depth_state;
            l.states.want(&l.list, &d, state);
        }
    }
}

/// Whether `t` is a twin.
pub fn is_twin(t: &ID3D12Resource) -> bool {
    ANY.load(Relaxed) && with_read(|all| all.by_colour.contains_key(&(t.as_raw() as usize)))
}

/// The twin of host depth texture `depth`, if one was made.
pub fn twin_of(depth: &ID3D12Resource) -> Option<ID3D12Resource> {
    if !ANY.load(Relaxed) {
        return None;
    }
    with_read(|all| all.by_depth.get(&(depth.as_raw() as usize)).map(|t| t.colour.clone()))
}

fn copy(l: &mut NovaList, dst: &ID3D12Resource, src: &ID3D12Resource) {
    l.states.want(&l.list, src, D3D12_RESOURCE_STATE_COPY_SOURCE);
    l.states.want(&l.list, dst, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: an open list; same size and typeless format, the states set above.
    unsafe { l.list.CopyResource(dst, src) };
    l.work = true;
    // A depth texture still bound as the target goes back to where the draws want it.
    if l.draw.depth.as_ref().is_some_and(|d| d.as_raw() == dst.as_raw() || d.as_raw() == src.as_raw()) {
        let d = l.draw.depth.clone();
        if let Some(d) = d {
            let state = l.draw.depth_state;
            l.states.want(&l.list, &d, state);
        }
    }
}
