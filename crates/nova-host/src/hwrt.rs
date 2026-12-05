//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores) for `nova-host`.
//!
//! Gated behind `NOVA_HW_RT=1` or `NVRT_HW_RT=1`. When enabled and the host GPU
//! supports `D3D12_RAYTRACING_TIER_1_1`, `nvrt-hle` intercepts `XboxBvhBuilder.dll`
//! and routes its exports here. We build native host BLASes and TLASes keyed by
//! console GPU VA, remap TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure`
//! addresses on the GPU with a compute shader (`REMAP_HLSL`), sanitise triangle
//! indices/vertices on the GPU (`SANITIZE_HLSL`), throttle per-frame BLAS build
//! bursts (`BlasQueue`), and bound BLAS VRAM via an LRU budget (`BlasLru` +
//! `Feedback`, 10% of DXGI `local.Budget` clamped to `256 MiB..=1536 MiB`, or
//! `NOVA_HW_RT_BLAS_MB`).
//!
//! Adapted from `nvrt-gpu::hwrt` (originally Leslie-d-a/Nova-HWRT and
//! dakisback2/Nova-Linux, GPL-3.0) to `nova-host`'s `mem::buffer_at`,
//! `placed::cpu_buffer_copy`, `present::NovaList`, and `present::after_gpu`.

// The `XboxBvhBuilder` entry points take the title's pointers directly as the DLL does.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use nova_d3d12x::format::pc_format;
use nova_d3d12x::object::{E_INVALIDARG, HRESULT, S_OK, This};
use nvrt_shader::emit::RayQueries;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{ID3DBlob, ID3DInclude};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::present::{NovaList, after_gpu, gpu, transition};

/// `NOVA_HW_RT=1` or `NVRT_HW_RT=1` (off by default): hardware ray tracing.
/// When enabled, `nvrt-hle` intercepts `XboxBvhBuilder.dll` and `nvrt-shader`
/// lifts console BVH traversal loops to DXR 1.1 `RayQuery`.
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let nova_on = std::env::var_os("NOVA_HW_RT").is_some_and(|v| v == "1");
        let nvrt_on = std::env::var_os("NVRT_HW_RT").is_some_and(|v| v == "1");
        let on = nova_on || nvrt_on;
        if on {
            set_on_tlas_alloc(crate::descriptor::refresh_tlas_views);
        }
        if on && !nvrt_on {
            // Ensure `nvrt_shader::emit::hw_rt()` and `shader_cache::fingerprint()` see it.
            // SAFETY: called once at startup (HLE module registration) before shader worker threads run.
            unsafe { std::env::set_var("NVRT_HW_RT", "1") };
        }
        if on && std::env::var_os("NVRT_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                target: "nova",
                "NOVA_HW_RT/NVRT_HW_RT=1 with NVRT_BVH_BUILDER=1: hardware ray tracing kept, software builder off"
            );
            // SAFETY: startup initialization before builder checks.
            unsafe { std::env::set_var("NVRT_BVH_BUILDER", "0") };
        }
        if on && std::env::var_os("NOVA_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                target: "nova",
                "NOVA_HW_RT/NVRT_HW_RT=1 with NOVA_BVH_BUILDER=1: hardware ray tracing kept, software builder off"
            );
            // SAFETY: startup initialization before builder checks.
            unsafe { std::env::set_var("NOVA_BVH_BUILDER", "0") };
        }
        if on && !nvrt_shader::emit::hw_rt_lift() {
            tracing::warn!(
                target: "nova",
                "NVRT_HW_RT_LIFT=0 (diagnostic): structures built as usual, no traversal loop lifted, every ray misses"
            );
        }
        on
    })
}

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are enabled
/// (on by default; set `NVRT_HW_RT_REFIT=0` to force full BLAS rebuilds).
fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NVRT_HW_RT_REFIT").is_none_or(|v| v != "0"))
}

/// Queries the host D3D12 device's DXR raytracing tier.
#[allow(dead_code)]
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5`).
#[allow(dead_code)]
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
#[allow(dead_code)]
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

/// Optional callback invoked when a new host TLAS buffer is allocated for a console VA.
static ON_TLAS_ALLOC: OnceLock<fn(u64, u64, &ID3D12Resource)> = OnceLock::new();

/// Registers a callback invoked whenever a new host TLAS buffer is allocated for `console_va`
/// (used by `descriptor.rs` to refresh cached TLAS SRVs if needed).
pub(crate) fn set_on_tlas_alloc(f: fn(u64, u64, &ID3D12Resource)) {
    let _ = ON_TLAS_ALLOC.set(f);
}

/// Defers dropping `item` until the GPU has completed all submissions queued so far.
fn retire<T: Send + 'static>(item: T) {
    after_gpu(Box::new(move || drop(item)));
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned build descriptions
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
struct OwnedBuild {
    dest_va: u64,
    source_va: u64,
    is_tlas: bool,
    is_rehydrate: bool,
    flags: u32,
    num_descs: u32,
    instance_descs_va: u64,
    geometries: Vec<OwnedGeometry>,
    postbuild: Vec<(u64, u32)>,
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions, preserving `GeometryIndex` for null entries.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs { flags: 0, count: 0, start_address: 0, stride: 0 };
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// Title-specific geometry formats (from `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D positions
///   (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)` header at `vb - 0x20`.
const TITLE_MESHLET_IFMT: u32 = 53;
const TITLE_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match pc_format(console_fmt) {
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT => 12,
        DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM => 8,
        DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM => 4,
        DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R8G8_SNORM => 2,
        _ => 12,
    }
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at `addr`
/// (capped at `max_bytes`).
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    use windows_sys::Win32::System::Memory as mem;
    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    let mut cur = addr;
    let end = addr.saturating_add(max_bytes);
    while cur < end {
        // SAFETY: zeroed `MEMORY_BASIC_INFORMATION` out buffer for `VirtualQuery`.
        let mut mbi: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: plain `VirtualQuery` on a process VA.
        let got = unsafe {
            mem::VirtualQuery(cur as *const c_void, &mut mbi, size_of::<mem::MEMORY_BASIC_INFORMATION>())
        };
        if got == 0 || mbi.State != mem::MEM_COMMIT {
            break;
        }
        if (mbi.Protect & 0xFF) == mem::PAGE_NOACCESS || (mbi.Protect & mem::PAGE_GUARD) != 0 {
            break;
        }
        let next = (mbi.BaseAddress as u64).saturating_add(mbi.RegionSize as u64);
        if next <= cur {
            break;
        }
        cur = next.min(end);
    }
    cur.saturating_sub(addr)
}

fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

/// Resolves a title GPU buffer for reading (`mem::buffer_at` first, falling back to
/// `placed::cpu_buffer_copy` for CPU-only RAM buffers): `(resource, offset, gpu_va)`.
fn find_gpu_buffer_read(va: u64, bytes: u64, align: u64) -> Option<(ID3D12Resource, u64, u64)> {
    if let Some((res, off, room)) = crate::mem::buffer_at(va)
        && room >= bytes
    {
        // SAFETY: live resource returned by `mem::buffer_at`.
        let gpu_va = unsafe { res.GetGPUVirtualAddress() }.checked_add(off)?;
        return Some((res, off, gpu_va));
    }
    if bytes > 0 && bytes <= (16 << 20) {
        return crate::placed::cpu_buffer_copy(va, bytes as u32, align);
    }
    None
}

/// Resolves a title GPU buffer for writing (postbuild info): `(resource, offset, gpu_va)`.
fn find_gpu_buffer_write(va: u64, bytes: u64) -> Option<(ID3D12Resource, u64, u64)> {
    let (res, off, room) = crate::mem::buffer_at(va)?;
    if room < bytes {
        return None;
    }
    // SAFETY: live resource returned by `mem::buffer_at`.
    let gpu_va = unsafe { res.GetGPUVirtualAddress() }.checked_add(off)?;
    Some((res, off, gpu_va))
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// Decodes the title's meshlet-compressed index buffer (`IndexFormat == 53`)
/// into standard `DXGI_FORMAT_R16_UINT` indices appended into `stage`.
fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 || !title_readable(ib, 12) {
        return None;
    }
    // SAFETY: `title_readable(ib, 12)` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if !title_readable(ib, vertex_indices_off) {
        return None;
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let max_vi_u16s = readable_len(vi_addr, (0x1_FFFF + 0x7F + 1) * 2) / 2;
    if max_vi_u16s == 0 {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let base_ptr = ib as *const u8;
    let packed_ptr = (ib + packed_tris_off) as *const u32;
    let vi_ptr = vi_addr as *const u16;
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `title_readable(ib, vertex_indices_off)` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let m_off = 12usize + (meshlet_id as usize) * 16;
        // SAFETY: `meshlet_id < num_meshlets` is inside `[12, packed_tris_off)`.
        let (m0, m1) = unsafe {
            let mp = base_ptr.add(m_off).cast::<u32>();
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        let base_vi = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        // SAFETY: `base_vi + max_loc < max_vi_u16s` verified by `readable_len`.
        let (mut v0, v1, mut v2) = unsafe {
            (
                vi_ptr.add((base_vi + i0_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i1_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i2_loc) as usize).read_unaligned(),
            )
        };
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                target: "nova",
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "nova hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3))
}

/// Decodes the title's 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`)
/// into standard `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 || !title_readable(vb_va - 0x20, 0x20) {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    if !title_readable(vb_va, vbytes) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// Input sanitization (indices in range, sane positions)
// ---------------------------------------------------------------------------

/// `1e10f32.to_bits()`: components with magnitude above this (or Inf/NaN) become quiet NaN.
const FAR_BITS: u32 = 0x5015_02F9;
/// Quiet NaN: makes a DXR triangle inactive.
const NAN_BITS: u32 = 0x7FC0_0000;

fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) { [0; 3] } else { t }
}

/// GPU-side BLAS input sanitization (`clamp_ib` and `copy_vb`).
const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

const SANITIZE_MOST: u32 = 65_535 * 64;

// ---------------------------------------------------------------------------
// LeasePool (per-list scratch / instance / upload / readback buffers)
// ---------------------------------------------------------------------------

const LEASE_MIN: u64 = 64 << 10;
const LEASE_SPARE: u64 = 256 << 20;

struct LeasePool<T> {
    free: Vec<(u64, T)>,
    free_bytes: u64,
}

impl<T> LeasePool<T> {
    const fn new() -> Self {
        Self { free: Vec::new(), free_bytes: 0 }
    }

    fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    fn take(&mut self, bucket: u64) -> Option<T> {
        let i = self.free.iter().rposition(|(b, _)| *b == bucket)?;
        let (b, piece) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some(piece)
    }

    fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        if self.free_bytes + bucket > LEASE_SPARE {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, piece));
        None
    }
}

#[derive(Clone, Copy)]
enum LeaseKind {
    DefaultUav,
    Upload,
}

struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
    kind: LeaseKind,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let over = match manager() {
            Some(mgr) => {
                let pool = match self.kind {
                    LeaseKind::DefaultUav => &mgr.leases,
                    LeaseKind::Upload => &mgr.upload_leases,
                };
                pool.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, buffer)
            }
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire(buffer);
        }
    }
}

#[derive(Default)]
struct BlasRefs {
    #[allow(dead_code)]
    held: Vec<ID3D12Resource>,
    #[allow(dead_code)]
    memory: Vec<Arc<BlasMemory>>,
    slots: Vec<u64>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

// ---------------------------------------------------------------------------
// BLAS memory budget, LRU eviction, and GPU feedback
// ---------------------------------------------------------------------------

const BLAS_BUDGET_SHARE: u64 = 10;
const BLAS_BUDGET_MOST: u64 = 1536 << 20;
const BLAS_BUDGET_LEAST: u64 = 256 << 20;
const BLAS_EVICT_DOWN_TO: u64 = 90;
const BLAS_KEEP_FRAMES: u64 = 120;
const BLAS_EVICT_PER_FRAME: usize = 512;
const FEEDBACK_LOST_FRAMES: u64 = 600;
const BUDGET_LOOK_FRAMES: u64 = 300;

/// Pure BLAS budget calculation: `override_mb` (if positive) wins; otherwise
/// `10%` of `local` (DXGI `local.Budget`), clamped to `256 MiB..=1536 MiB`.
fn blas_budget_for(local: u64, override_mb: Option<u64>) -> u64 {
    if let Some(mb) = override_mb.filter(|&m| m > 0) {
        return mb.saturating_mul(1 << 20);
    }
    (local / 100 * BLAS_BUDGET_SHARE).clamp(BLAS_BUDGET_LEAST, BLAS_BUDGET_MOST)
}

fn blas_budget_override_mb() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("NOVA_HW_RT_BLAS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
    })
}

fn blas_budget(local: u64) -> u64 {
    blas_budget_for(local, blas_budget_override_mb())
}

#[derive(Default)]
struct Ledger {
    alive: AtomicU64,
    freed: AtomicU64,
    freed_evicted: AtomicU64,
}

static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

struct BlasMemory {
    bytes: u64,
    evicted: AtomicBool,
    ledger: &'static Ledger,
}

impl BlasMemory {
    fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory { bytes, evicted: AtomicBool::new(false), ledger }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger.freed_evicted.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

struct LiveBlas {
    keys: Vec<u64>,
    bytes: u64,
}

struct BlasLru {
    keep: u64,
    last: HashMap<u64, u64>,
    recipes: HashMap<u64, OwnedBuild>,
    evicted: HashMap<u64, OwnedBuild>,
    in_flight: BTreeMap<u32, u64>,
    stamp: u32,
    wanted: Vec<u64>,
    rebuilding: HashSet<u64>,
}

impl BlasLru {
    fn new(keep: u64) -> Self {
        BlasLru {
            keep,
            last: HashMap::new(),
            recipes: HashMap::new(),
            evicted: HashMap::new(),
            in_flight: BTreeMap::new(),
            stamp: 0,
            wanted: Vec::new(),
            rebuilding: HashSet::new(),
        }
    }

    fn asked(&mut self, b: &OwnedBuild, frame: u64) {
        let key = b.dest_va;
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        let mut recipe = b.clone();
        recipe.flags &= !(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        recipe.source_va = 0;
        recipe.postbuild = Vec::new();
        self.recipes.insert(key, recipe);
    }

    fn copied(&mut self, dest: u64, src: u64, frame: u64) {
        let recipe = self.recipes.get(&src).or_else(|| self.evicted.get(&src)).cloned();
        self.evicted.remove(&dest);
        match recipe {
            Some(mut r) => {
                r.dest_va = dest;
                self.recipes.insert(dest, r);
            }
            None => {
                self.recipes.remove(&dest);
            }
        }
        self.last.insert(dest, frame);
    }

    fn forget(&mut self, gone: impl Fn(u64) -> bool) {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        self.evicted.retain(|&k, _| !gone(k));
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
    }

    fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else { return };
        for key in used {
            if key == 0 {
                continue;
            }
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if self.evicted.contains_key(&key) && !self.rebuilding.contains(&key) && !self.wanted.contains(&key) {
                self.wanted.push(key);
            }
        }
    }

    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight.retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight.values().copied().min().map_or(now, |f| f.min(now))
    }

    fn victims(&mut self, now: u64, live: &[LiveBlas], excess: u64, most: usize, skip: impl Fn(u64) -> bool) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b.keys.iter().map(|k| self.last.get(k).copied().unwrap_or(0)).max().unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            self.evicted.insert(key, recipe);
        }
    }

    fn take_wanted(&mut self) -> Vec<(u64, OwnedBuild)> {
        let wanted = std::mem::take(&mut self.wanted);
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(recipe) = self.evicted.remove(&key) {
                self.rebuilding.insert(key);
                self.recipes.insert(key, recipe.clone());
                out.push((key, recipe));
            }
        }
        out
    }
}

/// 0 evicted, 1 evicted bytes, 2 rebuilt after eviction, 3 named again, 4 budget bytes, 5 feedback read, 6 lost.
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    table: Option<Arc<BlasRefs>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.slots.len());
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: n * 4 };
            // SAFETY: readback buffer of at least `cap` words, dropped after GPU completion.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped above, `n` words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked(marks, self.stamp, &table.slots);
                // SAFETY: mapped above; nothing written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).complete(self.stamp, used);
        drop(table);
        if let Some(rb) = self.readback.take()
            && let Some(over) = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, rb)
        {
            retire(over);
        }
    }
}

#[derive(Default)]
struct Work {
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    touched: Vec<ID3D12Resource>,
}

// ---------------------------------------------------------------------------
// Per-frame BLAS build throttling (BlasQueue)
// ---------------------------------------------------------------------------

const BUILDS_PER_FRAME: u32 = 256;
const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
const REFITS_PER_FRAME: u32 = 2048;
const CHUNK_BUILDS: usize = 64;
const CHUNK_BYTES: u64 = 16 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
struct Caps {
    builds: u32,
    bytes: u64,
    refits: u32,
}

const CAPS: Caps = Caps { builds: BUILDS_PER_FRAME, bytes: BUILD_BYTES_PER_FRAME, refits: REFITS_PER_FRAME };

#[derive(Debug)]
struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
    deferred: u32,
}

impl Budget {
    fn new(caps: Caps) -> Self {
        Budget { caps, frame: u64::MAX, builds: 0, bytes: 0, refits: 0, deferred: 0 }
    }

    fn roll(&mut self, frame: u64) -> Option<(u32, u32)> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some((self.builds, self.deferred));
        *self = Budget { frame, ..Budget::new(self.caps) };
        ended
    }

    fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
}

struct Backlog<T> {
    order: VecDeque<u64>,
    items: HashMap<u64, Waiting<T>>,
}

impl<T> Backlog<T> {
    fn new() -> Self {
        Backlog { order: VecDeque::new(), items: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().copied()
    }

    fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes };
            return false;
        }
        self.order.push_back(key);
        self.items.insert(key, Waiting { item, job, bytes });
        true
    }

    fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        self.order.retain(|&k| k != key);
        Some((w.item, w.job, w.bytes))
    }

    fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = VecDeque::with_capacity(self.order.len());
        while let Some(key) = self.order.pop_front() {
            if builds_stopped && refits_stopped {
                kept.push_back(key);
                continue;
            }
            let (job, bytes) = match self.items.get(&key) {
                Some(w) => (w.job, w.bytes),
                None => continue,
            };
            let stopped = if job == BlasJob::Refit { &mut refits_stopped } else { &mut builds_stopped };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back(key);
            }
        }
        self.order = kept;
        out
    }

    fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|k| items.contains_key(k));
        before - self.items.len()
    }
}

fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles { index_format, index_count, vertex_format, vertex_count, vertex_stride, .. } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let stride = if vertex_format == TITLE_QUANT24_VFMT { 12 } else { (vertex_stride & 0x7FFF).max(12) };
                u64::from(index_count)
                    .saturating_mul(index)
                    .saturating_add(u64::from(vertex_count).saturating_mul(stride))
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.saturating_mul(stride.max(24)),
        })
        .fold(0u64, u64::saturating_add)
}

struct BlasQueue {
    budget: Budget,
    waiting: Backlog<OwnedBuild>,
}

/// 0 deferred builds, 1 rehydrates, 2 refits, 3 backlog frames, 4 chunks, 5 forced,
/// 6 peak given/frame, 7 peak deferred/frame, 8 peak waiting, 9 masked not-ready snapshot.
static BUDGET: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn table_entries(cap: u32, live: &[(u64, u64)], waiting: &HashSet<u64>) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut entries = vec![[0u64, 0u64]; cap as usize];
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::new();
    let mut put = |entries: &mut Vec<[u64; 2]>, key: u64, host: u64| -> bool {
        if inserted >= limit {
            return false;
        }
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            if entries[slot][0] == 0 {
                entries[slot] = [key, host];
                inserted += 1;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    };
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            put(&mut entries, key, 0);
        } else if put(&mut entries, key, host) {
            named.push(i);
        }
    }
    if !waiting.is_empty() {
        let known: HashSet<u64> = live.iter().map(|&(k, _)| k).collect();
        for &key in waiting {
            if key != 0 && !known.contains(&key) {
                put(&mut entries, key, 0);
            }
        }
    }
    (entries, named)
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    uint stamp;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Compiles an HLSL shader entry point via `D3DCompile`.
fn compile_hlsl(source: &str, entry: PCSTR, target: PCSTR) -> windows::core::Result<Vec<u8>> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: valid HLSL source, entry/target strings, and out pointers.
    let r = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            None,
            None,
            None::<&ID3DInclude>,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = r {
        if let Some(err) = errors {
            // SAFETY: valid error blob returned by `D3DCompile`.
            let text = unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(
                    err.GetBufferPointer().cast::<u8>(),
                    err.GetBufferSize(),
                ))
                .into_owned()
            };
            tracing::error!(target: "nova", error = %e, %text, "nova hwrt: HLSL compile failed");
        }
        return Err(e);
    }
    let blob = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: valid bytecode blob returned by `D3DCompile`.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
    };
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], topology: &[u64]) -> Vec<GeomKey> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs { flags: g.Flags.0, count: aabb.AABBCount }
            }
        })
        .collect()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
    refs: Mutex<Option<Arc<BlasRefs>>>,
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.size, Ordering::Relaxed);
        match self.memory.take() {
            Some(memory) => retire((self.buffer.clone(), memory)),
            None => retire(self.buffer.clone()),
        }
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    entries: Vec<[u64; 2]>,
    refs: Option<Arc<BlasRefs>>,
}

struct DecodedIb {
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire(self.buffer.clone());
    }
}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    inactive: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    upload_leases: Mutex<LeasePool<ID3D12Resource>>,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<HashMap<u64, Arc<HostAs>>>,
    as_map_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    decoded_ibs: RwLock<HashMap<(u64, u32, u32, bool), Arc<DecodedIb>>>,
    validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    pool: Mutex<ScratchPool>,
    queue: Mutex<BlasQueue>,
    lru: Mutex<BlasLru>,
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    blas_budget: Mutex<(u64, u64)>,
    /// Per-`NovaList` (`list.as_raw() as usize`) leases & feedback objects, moved to `after_gpu` on submit.
    list_holds: Mutex<HashMap<usize, Vec<Box<dyn Any + Send>>>>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

/// 0 blas_builds, 1 blas_refits, 2 tlas_builds, 3 rehydrates, 4 copies,
/// 5 evictions, 6 tlas_hits, 7 tlas_misses, 8 decoded_quant24_vbs,
/// 9 decoded_meshlet_ibs, 10 blas_update_fallbacks, 11 blas_waves,
/// 12 blas_prep_us, 13 tlas_prep_us, 14 host AS bytes alive, 15 decoded bytes.
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// 0 clamped IBs, 1 sanitized VBs, 2 inactive geometries, 3 OOB IB hints, 4 lease allocs, 5 lease bytes.
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Compute programs with traversal loops: 0 all lifted, 1 partly, 2 none.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Dispatches since the last report: 0 all lifted, 1 partly, 2 none.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn lift_class(q: &RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found { 0 } else if lifted > 0 { 1 } else { 2 })
}

/// Records a translated compute program's ray-query lift status.
#[allow(dead_code)]
pub(crate) fn note_program(container: &[u8], q: &RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        target: "nova",
        program = format_args!("{:08x}", nvrt_shader::emit::program_key(container)),
        "nova hwrt: ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// Records a dispatch of a compute program with ray queries.
#[allow(dead_code)]
pub(crate) fn note_dispatch(q: &RayQueries) {
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// Periodic status line for `lib.rs`'s 5-second status thread; `None` when HWRT is not requested.
pub fn report_line() -> Option<String> {
    if !requested() {
        return None;
    }
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [dw, dp, dn] = DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let Some(mgr) = manager() else {
        return Some(format!(
            "ray queries: shaders {whole}/{partly}/{none} (dispatches {dw}/{dp}/{dn}); no DXR 1.1 manager"
        ));
    };
    let (blas, tlas, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = HashSet::new();
        map.values().fold((0u32, 0u32, 0u64), |(b, t, bytes), e| {
            if e.kind == AsKind::Blas {
                let add = if seen.insert(Arc::as_ptr(e) as usize) { e.size } else { 0 };
                (b + 1, t, bytes + add)
            } else {
                (b, t + 1, bytes)
            }
        })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    let waiting = mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len();
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    Some(format!(
        "shaders {whole}/{partly}/{none} (disp {dw}/{dp}/{dn}); BLAS {blas} (built {}, refit {}, fb {}, rehyd {}, wait {waiting}), \
         TLAS {tlas} (builds {}, hit {}/miss {}), copies {}, evict {}; BLAS mem {} MB / budget {} MB (pinned {} MB, freed {} MB, lru_evict {}, fb_read {})",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        live_bytes >> 20,
        l(4) >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        l(0),
        l(5),
    ))
}

fn create_committed_buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    let _va = crate::mem::driver_allocates();
    // SAFETY: plain committed buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    create_committed_buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, flags, state)
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = compile_hlsl(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        let (remap_root, remap_pso) = {
            let _va = crate::mem::driver_allocates();
            // SAFETY: compiled shader carries its own root signature.
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
                let pso: ID3D12PipelineState =
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })?;
                (root, pso)
            }
        };
        let clamp_code = compile_hlsl(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = compile_hlsl(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        let (sanitize_root, clamp_ib_pso, copy_vb_pso) = {
            let _va = crate::mem::driver_allocates();
            // SAFETY: compiled shaders carrying the same root signature.
            unsafe {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
                let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                };
                let clamp = pso(&clamp_code)?;
                let copy = pso(&copy_code)?;
                (root, clamp, copy)
            }
        };
        let inactive = {
            let buffer = create_committed_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                256,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            // SAFETY: one-shot fill of our 256-byte upload buffer with quiet NaN bits.
            unsafe {
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(NAN_BITS);
                buffer.Unmap(0, None);
            }
            buffer
        };

        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = create_committed_buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()
        .and_then(|rb| {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: persistently mapped 256-byte readback buffer.
            if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                Some((rb, ptr.cast::<u32>() as *const u32))
            } else {
                None
            }
        });

        let init_budget = gpu()
            .and_then(|g| g.vram_info())
            .map_or(blas_budget(0), |(_, local_budget, _, _)| blas_budget(local_budget));
        LRU[4].store(init_budget, Ordering::Relaxed);

        tracing::warn!(
            target: "nova",
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            blas_budget_mb = init_budget >> 20,
            "nova hwrt: hardware DXR 1.1 RT manager initialized"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            inactive,
            leases: Mutex::new(LeasePool::new()),
            upload_leases: Mutex::new(LeasePool::new()),
            empty_tlas,
            as_map: RwLock::new(HashMap::new()),
            as_map_version: AtomicU64::new(1),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(HashMap::new()),
            validated_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool { postbuild, stats, stats_rb }),
            queue: Mutex::new(BlasQueue { budget: Budget::new(CAPS), waiting: Backlog::new() }),
            lru: Mutex::new(BlasLru::new(BLAS_KEEP_FRAMES)),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((init_budget, u64::MAX)),
            list_holds: Mutex::new(HashMap::new()),
        })
    }

    fn build_empty_tlas(device: &ID3D12Device, device5: &ID3D12Device5) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let gpu_va = {
            let _va = crate::mem::driver_allocates();
            // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
            unsafe {
                let gpu_va = buffer.GetGPUVirtualAddress();
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })?;
                let alloc: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList4 =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
                list.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                    },
                    None,
                );
                list.Close()?;
                let cl: ID3D12CommandList = list.cast()?;
                queue.ExecuteCommandLists(&[Some(cl)]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                queue.Signal(&fence, 1)?;
                while fence.GetCompletedValue() < 1 {
                    std::thread::yield_now();
                }
                gpu_va
            }
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
            refs: Mutex::new(None),
            memory: None,
        }))
    }

    fn hold_on_list(&self, l: &NovaList, item: Box<dyn Any + Send>) {
        let key = l.list.as_raw() as usize;
        self.list_holds.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_default().push(item);
    }

    /// Leases a `DEFAULT` UAV buffer of at least `bytes` for `l` until its submission completes.
    fn lease(&self, l: &mut NovaList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let spare = self.leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket);
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let made = create_default_buffer(
                    &self.device,
                    bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(bucket, Ordering::Relaxed);
                made
            }
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        l.held.push(buffer.clone());
        self.hold_on_list(l, Box::new(Lease { buffer: Some(buffer.clone()), bucket, kind: LeaseKind::DefaultUav }));
        Some((buffer, gpu_va))
    }

    /// Leases an `UPLOAD` buffer of at least `bytes`, invokes `fill(ptr)`, and holds it on `l`.
    fn lease_upload(&self, l: &mut NovaList, bytes: u64, fill: impl FnOnce(*mut u8)) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let spare = self.upload_leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket);
        let buffer = match spare {
            Some(buffer) => buffer,
            None => create_committed_buffer(
                &self.device,
                D3D12_HEAP_TYPE_UPLOAD,
                bucket,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
            .ok()?,
        };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: valid UPLOAD buffer of `bucket >= bytes`.
        unsafe { buffer.Map(0, None, Some(&mut ptr)) }.ok()?;
        if ptr.is_null() {
            // SAFETY: mapped above.
            unsafe { buffer.Unmap(0, None) };
            return None;
        }
        fill(ptr.cast::<u8>());
        // SAFETY: mapped above.
        unsafe { buffer.Unmap(0, None) };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        l.held.push(buffer.clone());
        self.hold_on_list(l, Box::new(Lease { buffer: Some(buffer.clone()), bucket, kind: LeaseKind::Upload }));
        Some((buffer, gpu_va))
    }

    /// Leases a `READBACK` buffer of at least `bytes` for one `Feedback`.
    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if let Some(buffer) = self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((buffer, bucket));
        }
        let res = create_committed_buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            bucket,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        Some((res, bucket))
    }

    fn blas_budget_now(&self, frame: u64) -> u64 {
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= BUDGET_LOOK_FRAMES {
            if let Some((_, local_budget, _, _)) = gpu().and_then(|g| g.vram_info()) {
                b.0 = blas_budget(local_budget);
            }
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    fn evict_over_budget(&self, frame: u64, waiting: &HashSet<u64>) {
        let budget = self.blas_budget_now(frame);
        let live: Vec<LiveBlas> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, LiveBlas> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| LiveBlas { keys: Vec::new(), bytes: entry.size })
                    .keys
                    .push(key);
            }
            by_buffer.into_values().collect()
        };
        let total: u64 = live.iter().map(|b| b.bytes).sum();
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
        let victims = lru.victims(frame, &live, excess, BLAS_EVICT_PER_FRAME, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        for i in victims {
            let b = &live[i];
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.size;
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        drop(map);
        drop(lru);
        self.as_map_version.fetch_add(1, Ordering::Release);
        drop(gone);
    }

    fn work(&self, l: &mut NovaList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used + bytes <= *cap
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va) = self.lease(l, size)?;
        work.piece = Some((buffer.clone(), va, LeasePool::<ID3D12Resource>::bucket(size)));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }

    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        pso: &ID3D12PipelineState,
        src: u64,
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
    ) {
        let params: [u32; 4] = [count, limit, (src & 15) as u32, mode];
        // SAFETY: open list, live source and destination buffers; compute binding invalidated after batch.
        unsafe {
            list4.SetComputeRootSignature(&self.sanitize_root);
            list4.SetPipelineState(pso);
            list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at, StrideInBytes: 12 },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at + 64, StrideInBytes: 24 },
                    },
                },
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        force_new: bool,
    ) -> Option<Arc<HostAs>> {
        let need = size.max(256).next_multiple_of(256);
        if !force_new {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update
                        && existing.base_flags == base_flags
                        && existing.update_scratch == update_scratch
                        && existing.num_descs == num_descs
                        && existing.geom_keys == geom_keys))
                && Arc::strong_count(existing) == 1
            {
                return Some(existing.clone());
            }
        }
        let alloc_size = if kind == AsKind::Tlas { need.next_power_of_two().max(4096) } else { need };
        let buffer = create_default_buffer(
            &self.device,
            alloc_size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        STATS[14].fetch_add(alloc_size, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            refs: Mutex::new(None),
            memory: (kind == AsKind::Blas).then(|| Arc::new(BlasMemory::new(alloc_size, &LEDGER))),
        });
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            map.insert(console_va, entry.clone());
        }
        if kind == AsKind::Blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        } else if let Some(&cb) = ON_TLAS_ALLOC.get() {
            cb(console_va, entry.gpu_va, &entry.buffer);
        }
        Some(entry)
    }

    fn fill_blas_table(&self, cap: u32, dst_ptr: *mut [u64; 2]) -> Arc<BlasRefs> {
        let ver = self.as_map_version.load(Ordering::Acquire);
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        if cached.version != ver
            || cached.cap != cap
            || cached.entries.len() != cap as usize
            || cached.refs.is_none()
        {
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut waiting: HashSet<u64> = queue.waiting.keys().collect();
            waiting.extend(self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
            drop(queue);
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::new();
            let mut entries_of = Vec::new();
            for (&c_va, entry) in map.iter() {
                if entry.kind == AsKind::Blas && c_va != 0 {
                    live.push((c_va, entry.gpu_va));
                    entries_of.push(entry);
                }
            }
            let (entries, named) = table_entries(cap, &live, &waiting);
            let mut held = Vec::with_capacity(named.len());
            let mut memory = Vec::with_capacity(named.len());
            for i in named {
                held.push(entries_of[i].buffer.clone());
                if let Some(m) = &entries_of[i].memory {
                    memory.push(m.clone());
                }
            }
            drop(entries_of);
            drop(map);
            let slots = entries.iter().map(|e| e[0]).collect();
            cached.entries = entries;
            cached.version = ver;
            cached.cap = cap;
            if let Some(old) = cached.refs.replace(Arc::new(BlasRefs { held, memory, slots })) {
                retire(old);
            }
        }
        // SAFETY: `dst_ptr` points to `cap` writable `[u64; 2]` slots in our upload buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(cached.entries.as_ptr(), dst_ptr, cap as usize);
        }
        cached.refs.clone().unwrap_or_default()
    }

    fn cached_meshlet_ib(
        &self,
        l: &mut NovaList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key) {
                l.held.push(entry.buffer.clone());
                return Some((entry.gpu_va, entry.icount));
            }
        }
        let mut bytes = Vec::new();
        let (_, decoded_icount) = decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let buffer = create_committed_buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            bytes.len() as u64,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        // SAFETY: one-shot copy into our newly created UPLOAD buffer.
        let entry = unsafe {
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            Arc::new(DecodedIb { buffer, gpu_va, icount: decoded_icount })
        };
        l.held.push(entry.buffer.clone());
        let ret = (entry.gpu_va, entry.icount);
        self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner()).insert(key, entry);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some(ret)
    }

    fn emit_blas_wave(
        &self,
        l: &mut NovaList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        let Some((_, scratch_base)) = self.lease(l, wave_scratch) else {
            wave.clear();
            return;
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        for r in wave.iter() {
            l.held.push(r.dest_as.buffer.clone());
            if let Some(ref src) = r.src_as {
                l.held.push(src.buffer.clone());
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };
            // SAFETY: open list, live resources held on `l`, disjoint scratch slices.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };
        STATS[11].fetch_add(1, Ordering::Relaxed);

        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                self.emit_postbuild(l, list4, r.dest_as.gpu_va, r.dest_as.size, r.postbuild);
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        l: &mut NovaList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        let touched = std::mem::take(&mut work.touched);
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE))
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, buffers held on `l`.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        self.flush_blas_waves(l, list4, stage, prepared);
        let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
            .collect();
        if !to_uav.is_empty() {
            // SAFETY: open list, buffers held on `l`.
            unsafe { list4.ResourceBarrier(&to_uav) };
        }
    }

    fn flush_blas_waves(
        &self,
        l: &mut NovaList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            let len = bytes.len() as u64;
            let Some((_, gpu_va)) = self.lease_upload(l, len, |dst| {
                // SAFETY: `lease_upload` allocated at least `len` writable bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
            }) else {
                prepared.clear();
                return;
            };
            gpu_va
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };

        const ALLOW_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                enum RefitPlan {
                    Ready(Arc<HostAs>, Arc<HostAs>, i32, u64),
                    AllocDest(Arc<HostAs>),
                    None,
                }
                let plan = {
                    let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(src_entry) = map.get(&pb.source_va)
                        && src_entry.kind == AsKind::Blas
                        && src_entry.allow_update
                        && src_entry.update_scratch > 0
                        && (cur_base_flags & !ALLOW_COMPACT) == (src_entry.base_flags & !ALLOW_COMPACT)
                        && src_entry.geom_keys == geom_keys
                    {
                        let uf = src_entry.base_flags | PERFORM_UPDATE;
                        let us = src_entry.update_scratch;
                        if pb.dest_va == pb.source_va && Arc::strong_count(src_entry) == 1 {
                            let a = src_entry.clone();
                            RefitPlan::Ready(a.clone(), a, uf, us)
                        } else if let Some(dst_entry) = map.get(&pb.dest_va)
                            && dst_entry.kind == AsKind::Blas
                            && dst_entry.gpu_va != src_entry.gpu_va
                            && dst_entry.size >= src_entry.size
                            && dst_entry.allow_update == src_entry.allow_update
                            && dst_entry.base_flags == src_entry.base_flags
                            && dst_entry.update_scratch == src_entry.update_scratch
                            && dst_entry.geom_keys == src_entry.geom_keys
                            && Arc::strong_count(dst_entry) == 1
                        {
                            RefitPlan::Ready(src_entry.clone(), dst_entry.clone(), uf, us)
                        } else {
                            RefitPlan::AllocDest(src_entry.clone())
                        }
                    } else {
                        RefitPlan::None
                    }
                };
                match plan {
                    RefitPlan::Ready(src_as, dest_as, uf, us) => Some((src_as, dest_as, uf, us)),
                    RefitPlan::AllocDest(src_as) => self
                        .alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            src_as.geom_keys.clone(),
                            src_as.num_descs,
                            true,
                        )
                        .map(|dest_as| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        }),
                    RefitPlan::None => None,
                }
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
                    }
                    let update_scratch = if allow_update { info.UpdateScratchDataSizeInBytes } else { 0 };
                    let Some(dest_as) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                        false,
                    ) else {
                        continue;
                    };
                    (build_flags, dest_as, None, 0, info.ScratchDataSizeInBytes, false)
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(l, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(l, list4, &mut wave, wave_scratch);
    }

    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update) {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    fn blas_work(&self, l: &mut NovaList, bound: &mut bool, new: Vec<OwnedBuild>) {
        let mut go: Vec<(OwnedBuild, BlasJob, u64)> = Vec::new();
        let frame = nova_d3d12x::frame::frames();
        let moved = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut moved = false;
            if let Some((given, deferred)) = budget.roll(frame) {
                BUDGET[6].fetch_max(u64::from(given), Ordering::Relaxed);
                BUDGET[7].fetch_max(u64::from(deferred), Ordering::Relaxed);
                if !waiting.is_empty() {
                    BUDGET[3].fetch_add(1, Ordering::Relaxed);
                }
                let wanted = self.lru.lock().unwrap_or_else(|e| e.into_inner()).take_wanted();
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    moved |= waiting.push(key, recipe, job, bytes);
                }
                let held: HashSet<u64> = waiting.keys().collect();
                self.evict_over_budget(frame, &held);
            }
            let mut taken: HashMap<u64, usize> = HashMap::new();
            for (key, b, job) in waiting.take(budget) {
                moved = true;
                taken.insert(key, go.len());
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
            }
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    lru.asked(b, frame);
                }
            }
            for b in new {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let (job, bytes) = (self.job_of(&b), input_bytes(&b));
                let key = b.dest_va;
                if let Some(&at) = taken.get(&key) {
                    go[at] = (b, job, bytes);
                    continue;
                }
                if waiting.contains(key) {
                    if b.postbuild.is_empty() {
                        waiting.push(key, b, job, bytes);
                        continue;
                    }
                    waiting.remove(key);
                    moved = true;
                }
                if !b.postbuild.is_empty() {
                    budget.force(job, bytes);
                    BUDGET[5].fetch_add(1, Ordering::Relaxed);
                    go.push((b, job, bytes));
                } else if budget.admit(job, bytes) {
                    go.push((b, job, bytes));
                } else {
                    let i = match job {
                        BlasJob::Build => 0,
                        BlasJob::Rehydrate => 1,
                        BlasJob::Refit => 2,
                    };
                    BUDGET[i].fetch_add(1, Ordering::Relaxed);
                    budget.deferred += 1;
                    moved |= waiting.push(key, b, job, bytes);
                }
            }
            BUDGET[8].fetch_max(waiting.len() as u64, Ordering::Relaxed);
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            moved
        };
        if moved {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if go.is_empty() {
            return;
        }
        let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
        let parts = chunks(&bytes, CHUNK_BUILDS, CHUNK_BYTES);
        let mut go = go.into_iter();
        for r in parts {
            let chunk: Vec<OwnedBuild> = go.by_ref().take(r.len()).map(|c| c.0).collect();
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            self.execute_blas_batch(l, bound, &chunk);
        }
    }

    fn copy_waiting(&self, l: &mut NovaList, bound: &mut bool, dest: u64, src: u64) {
        let (from, dropped) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
            }
            (from, q.waiting.remove(dest).is_some())
        };
        if from.is_some() || dropped {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if let Some((b, _, _)) = from {
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            self.execute_blas_batch(l, bound, std::slice::from_ref(&b));
        }
    }

    fn execute_blas_batch(&self, l: &mut NovaList, bound: &mut bool, builds: &[OwnedBuild]) {
        let Ok(list4) = l.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut stage: Vec<u8> = Vec::new();
        let mut work = Work::default();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> = Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles { flags: gflags, index_buffer, .. } => {
                        match self.prepare_triangles(l, &list4, bound, b, g, &mut stage, &mut work, was_update_req) {
                            Some((desc, staged)) => {
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                // SAFETY: `TRIANGLES` descriptor of ours.
                                let indexed = unsafe { desc.Anonymous.Triangles.IndexCount } != 0;
                                host_geoms.push(desc);
                                topology.push(if indexed { index_buffer } else { 0 });
                            }
                            None => {
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs { flags: gflags, count, start_address, stride } => {
                        let desc = self
                            .prepare_aabbs(l, gflags, count, start_address, stride)
                            .unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                });
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(l, &list4, &mut stage, &mut prepared, &mut work);
                }
            }
        }
        self.flush_blas_batch(l, &list4, &mut stage, &mut prepared, &mut work);
        l.work = true;
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    fn prepare_aabbs(
        &self,
        l: &mut NovaList,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        if start_address == 0 || count == 0 || stride < 24 {
            return None;
        }
        let bytes = count.saturating_mul(stride);
        let (res, _, host_aabb) = find_gpu_buffer_read(start_address, bytes, 8)?;
        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
            return None;
        }
        l.held.push(res);
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        l: &mut NovaList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        was_update_req: bool,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;

        let (mut vfmt, mut host_vb, mut vstride, vb_staged) = if vertex_format == TITLE_QUANT24_VFMT {
            let Some((vb_off, bias, scale, swizzle, first_pos)) =
                decode_title_quant24_vb(vertex_buffer, vertex_count, actual_stride, stage)
            else {
                static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        target: "nova",
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        vb = format_args!("{vertex_buffer:#x}"),
                        vertex_count,
                        actual_stride,
                        "nova hwrt: failed to decode quant24 VB; geometry given inactive"
                    );
                }
                return None;
            };
            STATS[15].fetch_add(u64::from(vertex_count) * 12, Ordering::Relaxed);
            let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
            if qn < 6 {
                tracing::debug!(
                    target: "nova",
                    idx = qn,
                    rehydrate = b.is_rehydrate,
                    dest = format_args!("{:#x}", b.dest_va),
                    vcount = vertex_count,
                    swizzle,
                    bias = ?bias,
                    scale = ?scale,
                    v0 = ?first_pos,
                    "nova hwrt: decoded quant24 3D vertex buffer"
                );
            }
            staged |= 1;
            (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
        } else {
            let vfmt = pc_vertex_format(vertex_format);
            let Some(valign) = dxr_vertex_align(vfmt) else {
                static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        target: "nova",
                        console_fmt = vertex_format,
                        pc_fmt = vfmt.0,
                        rehydrate = b.is_rehydrate,
                        "nova hwrt: unsupported BLAS vertex format; geometry given inactive"
                    );
                }
                return None;
            };
            let fmt_sz = format_bytes(vfmt);
            let vstride = if actual_stride != 0 { actual_stride } else { fmt_sz };
            let vbytes = u64::from(vertex_count.saturating_sub(1))
                .saturating_mul(vstride)
                .saturating_add(fmt_sz.max(vstride))
                .max(16);
            let (res, _, host_vb) = find_gpu_buffer_read(vertex_buffer, vbytes, valign.max(16))?;
            if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign) {
                return None;
            }
            l.held.push(res);
            (vfmt, host_vb, vstride, false)
        };

        let (host_ib, icount, ifmt_eff, vcount_eff) = if index_format == TITLE_MESHLET_IFMT {
            if index_buffer == 0 || index_count < 3 {
                return None;
            }
            let decoded = if !b.is_rehydrate {
                self.cached_meshlet_ib(l, index_buffer, index_count, vertex_count, flip_winding)
            } else {
                decode_title_meshlet_ib(index_buffer, index_count, vertex_count, flip_winding, stage).map(|(off, n)| {
                    STATS[9].fetch_add(1, Ordering::Relaxed);
                    STATS[15].fetch_add(u64::from(n) * 2, Ordering::Relaxed);
                    staged |= 2;
                    (off, n)
                })
            };
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        target: "nova",
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "nova hwrt: failed to decode meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            (ib, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                let (res, _, host_ib) = find_gpu_buffer_read(index_buffer, ibytes, 16)?;
                if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                    return None;
                }
                l.held.push(res);
                let mut eff_vc = vertex_count;
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_max = if was_update_req {
                    self.validated_ibs.read().unwrap_or_else(|e| e.into_inner()).get(&ib_key).copied()
                } else {
                    None
                };
                let scanned_max = if let Some(m) = cached_max {
                    Some(m)
                } else if title_readable(index_buffer, ibytes) {
                    let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                        // SAFETY: `title_readable` verified `ibytes`.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u16, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .map_or(0, u32::from)
                    } else {
                        // SAFETY: `title_readable` verified `ibytes`.
                        unsafe { std::slice::from_raw_parts(index_buffer as *const u32, icount as usize) }
                            .iter()
                            .copied()
                            .max()
                            .unwrap_or(0)
                    };
                    if !b.is_rehydrate {
                        self.validated_ibs.write().unwrap_or_else(|e| e.into_inner()).insert(ib_key, m);
                    }
                    Some(m)
                } else {
                    None
                };
                if let Some(max_idx) = scanned_max
                    && max_idx >= vertex_count
                {
                    let exp_vc = max_idx.saturating_add(1);
                    let exp_bytes = u64::from(max_idx)
                        .saturating_mul(vstride)
                        .saturating_add(format_bytes(vfmt).max(vstride));
                    if !vb_staged
                        && let Some((res_exp, _, exp_va)) = find_gpu_buffer_read(vertex_buffer, exp_bytes, 16)
                        && exp_va == host_vb
                    {
                        l.held.push(res_exp);
                        eff_vc = exp_vc;
                    } else {
                        SANITY[3].fetch_add(1, Ordering::Relaxed);
                        static OOB_IB: AtomicU64 = AtomicU64::new(0);
                        if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                target: "nova",
                                rehydrate = b.is_rehydrate,
                                dest = format_args!("{:#x}", b.dest_va),
                                console_ifmt = index_format,
                                vertex_count,
                                icount,
                                max_idx,
                                "nova hwrt: BLAS index past vertex count; those triangles degenerate"
                            );
                        }
                    }
                }
                let tris = icount / 3;
                if tris > SANITIZE_MOST {
                    return None;
                }
                let dst = self.work(l, work, u64::from(tris) * 12)?;
                self.sanitize(list4, &self.clamp_ib_pso, host_ib, dst, tris, eff_vc, u32::from(isize == 4));
                *bound = true;
                SANITY[0].fetch_add(1, Ordering::Relaxed);
                (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        if !vb_staged && matches!(vfmt, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT) {
            if vcount_eff > SANITIZE_MOST {
                return None;
            }
            let dst = self.work(l, work, u64::from(vcount_eff) * 12)?;
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT { 3 } else { 2 };
            self.sanitize(list4, &self.copy_vb_pso, host_vb, dst, vcount_eff, vstride as u32, components);
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            (vfmt, host_vb, vstride) = (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12);
        }

        let host_tx = if transform3x4 != 0 {
            if let Some((res, _, tx)) = find_gpu_buffer_read(transform3x4, 48, 16) {
                if tx.is_multiple_of(16) {
                    l.held.push(res);
                    tx
                } else if title_readable(transform3x4, 48) {
                    let tx_off = align_stage(stage);
                    // SAFETY: `title_readable(transform3x4, 48)` verified.
                    let slice = unsafe { std::slice::from_raw_parts(transform3x4 as *const u8, 48) };
                    stage.extend_from_slice(slice);
                    staged |= 4;
                    tx_off
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
        ))
    }

    fn execute_tlas_build(&self, l: &mut NovaList, bound: &mut bool, b: &OwnedBuild) {
        let Ok(list4) = l.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        let allow_update = (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        let n = b.num_descs;
        let mut host_inst_va = 0u64;
        let mut dst_inst_used: Option<ID3D12Resource> = None;
        let mut table_refs: Option<Arc<BlasRefs>> = None;

        if n > 0 && b.instance_descs_va != 0 {
            let ibytes = u64::from(n) * 64;
            let Some((src_res, _, src_gpu)) = find_gpu_buffer_read(b.instance_descs_va, ibytes, 16) else {
                tracing::warn!(
                    target: "nova",
                    va = format_args!("{:#x}", b.instance_descs_va),
                    n,
                    "nova hwrt: TLAS InstanceDescs buffer not found"
                );
                return;
            };
            l.held.push(src_res);
            let src_bias = (src_gpu & 15) as u32;
            let src_aligned = src_gpu & !15;

            let Some((dst_inst_buf, dst_inst_va)) = self.lease(l, ibytes) else {
                return;
            };
            let approx_blas = self.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len()
                + self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.len()
                + self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
            let cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
            let table_bytes = u64::from(cap) * 16;

            let Some((used_buf, used_va)) = self.lease(l, u64::from(cap) * 4) else {
                return;
            };
            let Some((readback, rb_bucket)) = self.readback(u64::from(cap) * 4) else {
                return;
            };

            let mut filled_refs: Option<Arc<BlasRefs>> = None;
            let Some((_, table_va)) = self.lease_upload(l, table_bytes, |dst_ptr| {
                filled_refs = Some(self.fill_blas_table(cap, dst_ptr.cast::<[u64; 2]>()));
            }) else {
                return;
            };
            table_refs = filled_refs;

            let stamp = self.lru.lock().unwrap_or_else(|e| e.into_inner()).submit(nova_d3d12x::frame::frames());
            l.held.push(readback.clone());
            self.hold_on_list(
                l,
                Box::new(Feedback {
                    stamp,
                    cap,
                    readback: Some(readback.clone()),
                    bucket: rb_bucket,
                    table: table_refs.clone(),
                }),
            );

            let stats_buf = {
                let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                l.held.push(pool.stats.clone());
                pool.stats.clone()
            };

            let params: [u32; 4] = [n, cap - 1, src_bias, stamp];
            // SAFETY: open list, live buffers held on `l`; compute binding invalidated after build.
            unsafe {
                list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                list4.SetComputeRootSignature(&self.remap_root);
                list4.SetPipelineState(&self.remap_pso);
                list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                list4.SetComputeRootShaderResourceView(1, src_aligned);
                list4.SetComputeRootShaderResourceView(2, table_va);
                list4.SetComputeRootUnorderedAccessView(3, dst_inst_va);
                list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                list4.SetComputeRootUnorderedAccessView(5, used_va);
                list4.Dispatch(n.div_ceil(64), 1, 1);
                list4.ResourceBarrier(&[
                    transition(
                        &dst_inst_buf,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ),
                    transition(&used_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                ]);
                list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                list4.ResourceBarrier(&[transition(
                    &used_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            host_inst_va = dst_inst_va;
            *bound = true;
            dst_inst_used = Some(dst_inst_buf);
        }

        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: flags,
            NumDescs: if host_inst_va != 0 { n } else { 0 },
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: host_inst_va },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let Some((_, scratch_va)) = self.lease(l, info.ScratchDataSizeInBytes) else {
            return;
        };
        let Some(dest_as) = self.alloc_or_reuse_as(
            b.dest_va,
            AsKind::Tlas,
            info.ResultDataMaxSizeInBytes,
            allow_update,
            flags.0,
            0,
            Vec::new(),
            inputs.NumDescs,
            false,
        ) else {
            return;
        };
        if let Some(refs) = table_refs {
            let old = dest_as.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs);
            if let Some(old) = old {
                retire(old);
            }
        }
        l.held.push(dest_as.buffer.clone());

        // SAFETY: open list, live resources held on `l`.
        unsafe {
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: dest_as.gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_va,
                },
                None,
            );
            if let Some(ref dst_inst_buf) = dst_inst_used {
                list4.ResourceBarrier(&[
                    uav_barrier,
                    transition(
                        dst_inst_buf,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                ]);
            } else {
                list4.ResourceBarrier(&[uav_barrier]);
            }
        }
        self.emit_postbuild(l, &list4, dest_as.gpu_va, info.ResultDataMaxSizeInBytes, &b.postbuild);
        l.work = true;
        STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;

        let (remap_matched, remap_missed, first_missed_blas) = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((ref rb, ptr)) = pool.stats_rb {
                // SAFETY: persistently mapped 256-byte readback buffer.
                let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                let matched = words[0];
                let missed = words[1];
                let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                l.held.push(pool.stats.clone());
                l.held.push(rb.clone());
                // SAFETY: open list, buffers held on `l`.
                unsafe {
                    list4.ResourceBarrier(&[transition(
                        &pool.stats,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 32);
                    list4.ResourceBarrier(&[transition(
                        &pool.stats,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                (matched, missed, miss_va)
            } else {
                (0, 0, 0)
            }
        };
        if tlas_n <= 5 || tlas_n.is_multiple_of(600) {
            let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
            tracing::warn!(
                target: "nova",
                tlas_builds = tlas_n,
                blas_builds = STATS[0].load(Ordering::Relaxed),
                blas_refits = STATS[1].load(Ordering::Relaxed),
                rehydrates = STATS[3].load(Ordering::Relaxed),
                remap_matched,
                remap_missed,
                first_missed_blas = format_args!("{first_missed_blas:#x}"),
                live_as = live,
                instances = inputs.NumDescs,
                dest_va = format_args!("{:#x}", b.dest_va),
                "nova hwrt: built native DXR TLAS"
            );
        }
    }

    fn emit_postbuild(
        &self,
        l: &mut NovaList,
        list4: &ID3D12GraphicsCommandList4,
        as_gpu_va: u64,
        told: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            l.held.push(pool.postbuild.clone());
            pool.postbuild.clone()
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 {
                continue;
            }
            let (pc_type, bytes) = match postbuild_answer(info_type, told) {
                PostbuildAnswer::Skip => continue,
                PostbuildAnswer::Size(size) => {
                    let Some((dst_res, _, at)) = find_gpu_buffer_write(dest_va, 8) else {
                        continue;
                    };
                    l.held.push(dst_res);
                    let words = [(0u64, size as u32), (4, (size >> 32) as u32)].map(|(k, v)| {
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + k, Value: v }
                    });
                    // SAFETY: open list; destination buffer held on `l`.
                    unsafe { list4.WriteBufferImmediate(2, words.as_ptr(), None) };
                    continue;
                }
                PostbuildAnswer::Host(t, bytes) => (t, bytes),
            };
            let Some((dst_res, dst_off, _)) = find_gpu_buffer_write(dest_va, bytes) else {
                continue;
            };
            l.held.push(dst_res.clone());
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                // SAFETY: live resource.
                DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                InfoType: pc_type,
            };
            // SAFETY: open list, live buffers held on `l`.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                list4.ResourceBarrier(&[transition(
                    &pb_buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list4.CopyBufferRegion(&dst_res, dst_off, &pb_buf, 0, bytes);
                list4.ResourceBarrier(&[transition(
                    &pb_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
        }
    }

    fn execute_copy(&self, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut is_blas = false;
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&src).cloned() {
                is_blas = existing.kind == AsKind::Blas;
                map.insert(dest, existing);
                STATS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        if is_blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
            self.lru.lock().unwrap_or_else(|e| e.into_inner()).copied(dest, src, nova_d3d12x::frame::frames());
        }
    }
}

fn manager() -> Option<&'static HwRtManager> {
    static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();
    MGR.get_or_init(|| {
        let g = gpu()?;
        if !supported(&g.device) {
            tracing::warn!(
                target: "nova",
                tier = raytracing_tier(&g.device).0,
                "nova hwrt: NOVA_HW_RT/NVRT_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&g.device)
            .inspect_err(|e| tracing::warn!(target: "nova", error = %e, "nova hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostbuildAnswer {
    Size(u64),
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16),
        _ => PostbuildAnswer::Skip,
    }
}

/// Runs `f` with the locked `NovaList` backing a console command list `This`.
fn with_nova_list(list: This, f: impl FnOnce(&mut NovaList)) {
    if list.is_null() {
        return;
    }
    let mut guard = nova_d3d12x::list::host_of(list);
    let Some(host_list) = guard.as_mut() else {
        return;
    };
    let Some(n) = host_list.as_any().downcast_mut::<NovaList>() else {
        return;
    };
    if !n.open {
        return;
    }
    f(n);
}

// ---------------------------------------------------------------------------
// Public API for `nvrt-hle` (`XboxBvhBuilder.dll`) and `nova-host`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(inputs: *const XboxBuildInputs, _stream_desc: *const u8, out: *mut XboxPrebuildInfo) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } => {
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs { flags, count, stride, .. } => {
                    if count == 0 || stride < 24 {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    out.result_data_max_size = told_size(info.ResultDataMaxSizeInBytes);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let Some(mgr) = manager() else { return };
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    with_nova_list(list, |l| {
        let mut bound = false;
        let mut run: Vec<OwnedBuild> = Vec::new();
        for b in builds {
            if !b.is_tlas {
                run.push(b);
                continue;
            }
            mgr.blas_work(l, &mut bound, std::mem::take(&mut run));
            mgr.execute_tlas_build(l, &mut bound, &b);
        }
        if !run.is_empty() {
            mgr.blas_work(l, &mut bound, run);
        }
        if bound {
            crate::draw::after_cut(l);
        }
    });
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let Some(mgr) = manager() else { return S_OK };
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers.
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    with_nova_list(list, |l| {
        let mut bound = false;
        mgr.blas_work(l, &mut bound, builds);
        if bound {
            crate::draw::after_cut(l);
        }
    });
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    let Some(mgr) = manager() else { return };
    with_nova_list(list, |l| {
        let mut bound = false;
        mgr.copy_waiting(l, &mut bound, dest_va, src_va);
        mgr.execute_copy(dest_va, src_va, mode);
        if bound {
            crate::draw::after_cut(l);
        }
    });
}

/// Called by `present.rs` when `list_raw` (`p.list.as_raw() as usize`) has been submitted
/// to the GPU queue: schedules its leased scratch/upload buffers and `Feedback` readbacks
/// to drop/recycle via `present::after_gpu` once the GPU finishes that submission.
#[allow(dead_code)]
pub(crate) fn list_submitted(list_raw: usize) {
    let Some(mgr) = manager() else { return };
    if let Some(items) = mgr.list_holds.lock().unwrap_or_else(|e| e.into_inner()).remove(&list_raw)
        && !items.is_empty()
    {
        after_gpu(Box::new(move || drop(items)));
    }
}

/// Called by `present.rs` when a `NovaList` is reset: drops any unsubmitted held leases/feedback.
#[allow(dead_code)]
pub(crate) fn list_reset(list_raw: usize) {
    if !requested() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let _ = mgr.list_holds.lock().unwrap_or_else(|e| e.into_inner()).remove(&list_raw);
}

/// Returns the host DXR TLAS GPU VA for `console_va` (keeping its buffer alive on `l`),
/// or the valid empty dummy TLAS if not built yet.
#[allow(dead_code)]
pub(crate) fn tlas_gpu_va(l: &mut NovaList, console_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    if console_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            l.held.push(entry.buffer.clone());
            return entry.gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    l.held.push(mgr.empty_tlas.buffer.clone());
    mgr.empty_tlas.gpu_va
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV
/// (`(0, None)` if DXR 1.1 is inactive).
pub fn tlas_for_descriptor(console_va: u64) -> (u64, Option<ID3D12Resource>) {
    let Some(mgr) = manager() else {
        return (0, None);
    };
    if console_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return (entry.gpu_va, Some(entry.buffer.clone()));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    (mgr.empty_tlas.gpu_va, Some(mgr.empty_tlas.buffer.clone()))
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
pub fn title_memory_freed(at: u64, len: u64) {
    if len == 0 || !requested() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let lo = at;
    let hi = lo.saturating_add(len);
    let mut map = mgr.as_map.write().unwrap_or_else(|e| e.into_inner());
    let before = map.len();
    map.retain(|&va, _| !(lo <= va && va < hi));
    let mut removed = before - map.len();
    drop(map);
    removed += mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.retain(|va| !(lo <= va && va < hi));
    mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).forget(|va| lo <= va && va < hi);
    {
        let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        ibs.retain(|&(ib_va, ..), _| !(lo <= ib_va && ib_va < hi));
    }
    {
        let mut vibs = mgr.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
        vibs.retain(|&(ib_va, ..), _| !(lo <= ib_va && ib_va < hi));
    }
    if removed > 0 {
        mgr.as_map_version.fetch_add(1, Ordering::Release);
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blas_budget_scales_for_8gb_16gb_and_env_override() {
        // Unknown (0) -> floor of 256 MiB.
        assert_eq!(blas_budget_for(0, None), 256 << 20);
        // 8 GB card -> 10% (~819 MiB), within [256 MiB, 1536 MiB].
        let gb8 = 8u64 << 30;
        assert_eq!(blas_budget_for(gb8, None), gb8 / 100 * 10);
        assert!(blas_budget_for(gb8, None) > (800 << 20) && blas_budget_for(gb8, None) < (850 << 20));
        // 16 GB card -> 10% (~1638 MiB) clamped to 1536 MiB ceiling.
        let gb16 = 16u64 << 30;
        assert_eq!(blas_budget_for(gb16, None), 1536 << 20);
        // 24 GB card -> clamped to 1536 MiB ceiling.
        assert_eq!(blas_budget_for(24u64 << 30, None), 1536 << 20);
        // Explicit NOVA_HW_RT_BLAS_MB override takes precedence.
        assert_eq!(blas_budget_for(gb8, Some(512)), 512 << 20);
        assert_eq!(blas_budget_for(gb16, Some(2048)), 2048 << 20);
        // Zero override falls back to automatic DXGI budget.
        assert_eq!(blas_budget_for(gb8, Some(0)), gb8 / 100 * 10);
        assert_eq!(blas_budget_for(gb16, Some(0)), 1536 << 20);
    }

    #[test]
    fn lease_pool_reuses_and_caps_spare_bytes() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None);
        let half = LEASE_SPARE / 2;
        assert_eq!(pool.give(half, 2), None);
        assert_eq!(pool.give(half, 3), None);
        assert_eq!(pool.give(b, 4), Some(4));
        assert_eq!(pool.free_bytes, LEASE_SPARE);
    }

    #[test]
    fn sanitize_rules_and_shaders_compile() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits());
        assert_eq!(sane_position([1.0, -2.0, 3.0]), [1.0, -2.0, 3.0]);
        assert!(sane_position([f32::INFINITY, 0.0, 0.0]).iter().all(|c| c.to_bits() == NAN_BITS));
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0]);
        assert!(compile_hlsl(REMAP_HLSL, s!("remap"), s!("cs_5_1")).is_ok_and(|c| !c.is_empty()));
        assert!(compile_hlsl(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1")).is_ok_and(|c| !c.is_empty()));
        assert!(compile_hlsl(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1")).is_ok_and(|c| !c.is_empty()));
    }

    #[test]
    fn blas_lru_respects_in_flight_horizon_and_evicts_oldest() {
        let mut lru = BlasLru::new(10);
        let mk = |dest| OwnedBuild {
            dest_va: dest,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags: 0,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: Vec::new(),
        };
        lru.asked(&mk(0xA), 20);
        lru.asked(&mk(0xB), 10);
        let live = vec![
            LiveBlas { keys: vec![0xA], bytes: 100 },
            LiveBlas { keys: vec![0xB], bytes: 100 },
        ];
        let stamp = lru.submit(15);
        assert!(lru.victims(100, &live, 150, 8, |_| false).is_empty());
        lru.complete(stamp, []);
        let v = lru.victims(100, &live, 150, 8, |_| false);
        assert_eq!(v, vec![1, 0]);
    }
}
