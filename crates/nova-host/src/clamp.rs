//! Indirect execution's arguments, bounded before the GPU reads them (nvrt-gpu indirect.rs, simplified). The
//! title's compute passes write most of them; a pass the nova drops or translates wrongly leaves whatever the memory
//! held, and a dispatch past the host's limits (65,535 groups a dimension) or of billions of groups runs until the
//! host resets the display driver (run skip: compute 18567a5f0145bde9 through ExecuteIndirect).
//! So the records are copied on the GPU into a scratch ring of ours and clamped there by a compute shader (HLSL,
//! D3DCompile, its root signature inside), the count buffer applied (records past the count run empty), and the host's
//! ExecuteIndirect reads the copy. The title's buffers stay untouched.
//! Each list has a work budget (2^27 vertex instances or threads, saturating without 32-bit wraparound) so thousands
//! of garbage records cannot run for seconds and trigger TDR.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::s;

use crate::present::gpu;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) {
    uint kind_flags;
    uint stride;
    uint records;
    uint dst_off;
    uint budget_off;
};
ByteAddressBuffer src : register(t0);
ByteAddressBuffer cnt : register(t1);
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer stats : register(u1);
static const uint MOST_DRAW = 1u << 23;
static const uint GROUPS = 1u << 20;
static const uint BUDGET = 1u << 27;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (records == 0) {
        if (id.x == 0) dst.Store(budget_off, 0u);
        return;
    }
    if (id.x >= records) return;
    uint kind = kind_flags & 0xffu;
    uint has_count = (kind_flags >> 8) & 1u;
    uint reset_budget = (kind_flags >> 9) & 1u;
    uint n = records;
    if (has_count != 0) n = min(n, cnt.Load(0));
    uint at = id.x * stride;
    uint out_at = dst_off + at;
    for (uint o = 0; o < stride; o += 4) dst.Store(out_at + o, src.Load(at + o));
    bool live = id.x < n;
    uint cost = 0;
    uint2 w = uint2(0, 0);
    uint3 g = uint3(0, 0, 0);
    bool mesh_was_nonzero = false;
    if (kind <= 1) {
        w = src.Load2(at);
        if (!live || w.x >= MOST_DRAW) w = uint2(0, 0);
        w.y = min(w.y, (1u << 26) / max(w.x, 1u));
        cost = w.x * w.y;
    } else if (kind == 2) {
        g = src.Load3(at);
        g = min(g, uint3(1048576u, 65535u, 65535u));
        if (!live || (g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) g = uint3(0, 0, 0);
        cost = g.x * g.y * g.z * 64u;
    } else if (kind == 3) {
        g = uint3(0, 0, 0);
    } else {
        // Mesh: the console's are one-dimensional; past the most a dispatch runs is a slot the title left (all ones).
        g = src.Load3(at);
        uint raw_gx = g.x;
        if (!live) {
            stats.InterlockedAdd(20, 1);
            g = uint3(0, 0, 0);
        } else {
            stats.InterlockedAdd(0, 1);
            if (raw_gx > 65535u) {
                stats.InterlockedAdd(16, 1);
                g = uint3(0, 0, 0);
            } else if (raw_gx > 0u) {
                stats.InterlockedAdd(4, 1);
                stats.InterlockedMax(8, raw_gx);
                mesh_was_nonzero = true;
            }
        }
        uint one = g.x > 0 ? 1u : 0u;
        g = uint3(g.x, one, one);
        cost = g.x * 128u;
    }
    if (reset_budget != 0u) {
        if (cost <= BUDGET) {
            dst.Store(budget_off, cost);
        } else {
            dst.Store(budget_off, BUDGET);
            if (mesh_was_nonzero) stats.InterlockedAdd(12, 1);
            w = uint2(0, 0);
            g = uint3(0, 0, 0);
        }
    } else if (cost > 0) {
        uint before = 0;
        dst.InterlockedOr(budget_off, 0, before);
        bool fit = false;
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = (BUDGET - before < cost) ? BUDGET : (before + cost);
            uint prev = 0;
            dst.InterlockedCompareExchange(budget_off, before, next, prev);
            if (prev == before) {
                fit = (BUDGET - before >= cost);
                break;
            }
            before = prev;
        }
        if (!fit) {
            if (mesh_was_nonzero) stats.InterlockedAdd(12, 1);
            w = uint2(0, 0);
            g = uint3(0, 0, 0);
        }
    }
    if (kind <= 1) {
        dst.Store2(out_at, w);
    } else {
        dst.Store3(out_at, g);
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    scratch: ID3D12Resource,
    scratch_va: u64,
    _stats: ID3D12Resource,
    stats_va: u64,
    stats_map: *mut u32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

/// The scratch ring: clamped records, a slice per execution.
const RING: u64 = 64 << 20;
/// The most bytes of records one execution takes.
const MOST: u64 = 4 << 20;
/// Ring of per-list budget words appended after `RING + MOST` in `scratch` (16-byte stride).
const BUDGETS: u64 = 4096;
const BUDGET_STRIDE: u64 = 16;
const BUDGET_BASE: u64 = RING + MOST;
/// Per-thread scratch ring chunk (eliminates cross-thread `NEXT` atomic contention).
const TLS_CHUNK: u64 = 256 << 10;

#[repr(align(64))]
struct AlignedAtomic(AtomicU64);

static NEXT: AlignedAtomic = AlignedAtomic(AtomicU64::new(0));
static BUDGET_NEXT: AlignedAtomic = AlignedAtomic(AtomicU64::new(0));
/// Executions clamped, and left out (arguments outside memory the GPU reads, too many records, no pass).
pub static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    static TLS_RING: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    static TLS_CLAMPED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn alloc_scratch(bytes: u64) -> u64 {
    if bytes <= TLS_CHUNK {
        let (pos, end) = TLS_RING.get();
        if pos + bytes <= end {
            TLS_RING.set((pos + bytes, end));
            return pos;
        }
        // `scratch` has `RING + MOST` bytes before `BUDGET_BASE`, and `TLS_CHUNK <= MOST`, so
        // `base + TLS_CHUNK < BUDGET_BASE` without wrapping inside a chunk.
        let base = NEXT.0.fetch_add(TLS_CHUNK, Relaxed) & (RING - 1);
        TLS_RING.set((base + bytes, base + TLS_CHUNK));
        base
    } else {
        NEXT.0.fetch_add(bytes, Relaxed) & (RING - 1)
    }
}

#[inline]
fn bump_clamped() {
    let n = TLS_CLAMPED.get() + 1;
    if n >= 16 {
        TLS_CLAMPED.set(0);
        COUNTS[0].fetch_add(n, Relaxed);
    } else {
        TLS_CLAMPED.set(n);
    }
}

fn pass() -> Option<&'static Pass> {
    static P: OnceLock<Option<Pass>> = OnceLock::new();
    P.get_or_init(|| {
        let g = gpu()?;
        // SAFETY (all): plain creation from data of ours.
        unsafe {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            if let Err(e) = D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                s!("nova clamp"),
                None,
                None::<&windows::Win32::Graphics::Direct3D::ID3DInclude>,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            ) {
                let text = errors.map(|b| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned()
                });
                tracing::error!(target: "nova", error = %e, ?text, "nova draws: the indirect clamp does not compile");
                return None;
            }
            let code = code?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            // The root signature inside the shader.
            let root: ID3D12RootSignature = g.device.CreateRootSignature(0, bytes).ok()?;
            let pso: ID3D12PipelineState = g
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.GetBufferPointer(), BytecodeLength: code.GetBufferSize() },
                    ..Default::default()
                })
                .ok()?;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: BUDGET_BASE + BUDGETS * BUDGET_STRIDE,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut scratch: Option<ID3D12Resource> = None;
            let _va = crate::mem::driver_allocates();
            g.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut scratch,
                )
                .ok()?;
            let scratch = scratch?;
            let scratch_va = scratch.GetGPUVirtualAddress();
            let mut sdesc = desc;
            sdesc.Width = 64;
            let cached = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let mut stats: Option<ID3D12Resource> = None;
            g.device
                .CreateCommittedResource(&cached, D3D12_HEAP_FLAG_NONE, &sdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut stats)
                .ok()?;
            let stats = stats?;
            let mut smap: *mut std::ffi::c_void = std::ptr::null_mut();
            stats.Map(0, None, Some(&mut smap)).ok()?;
            if smap.is_null() {
                return None;
            }
            std::ptr::write_bytes(smap.cast::<u8>(), 0, 64);
            let stats_va = stats.GetGPUVirtualAddress();
            tracing::warn!(target: "nova", "nova draws: indirect clamp ready");
            Some(Pass { root, pso, scratch, scratch_va, _stats: stats, stats_va, stats_map: smap.cast() })
        }
    })
    .as_ref()
}

/// GPU telemetry for indirect mesh dispatches: `[live, nonzero_gx, max_gx, dropped_budget, over_65535, cnt_zero]`.
pub fn mesh_stats() -> [u32; 6] {
    let Some(p) = pass() else {
        return [0; 6];
    };
    let mut out = [0u32; 6];
    // SAFETY: persistently mapped 64-byte write-back buffer.
    unsafe {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = p.stats_map.add(i).read_volatile();
        }
    }
    out
}

fn uav_barrier(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed pointer for the call (not released: ManuallyDrop).
                pResource: unsafe { std::mem::transmute_copy(r) },
            }),
        },
        ..Default::default()
    }
}

/// Clamped records of an execution: where they are (the scratch buffer, offset) and how many.
pub struct Clamped {
    pub buffer: &'static ID3D12Resource,
    pub offset: u64,
    pub records: u32,
}

/// Copies and clamps the records at title address `arguments` (and applies the count at `count`) on `list`, charging
/// the list's `budget_slot` and tracking `scratch` state through `states`; the caller binds its own pipeline again
/// afterwards (ours was bound) and runs [`execute`].
pub fn clamp(
    list: &ID3D12GraphicsCommandList,
    states: &mut crate::states::ListStates,
    budget_slot: &mut Option<u32>,
    kind: u32,
    stride: u32,
    max: u32,
    arguments: u64,
    count: Option<u64>,
) -> Option<Clamped> {
    let refuse = || {
        COUNTS[1].fetch_add(1, Relaxed);
        None
    };
    if stride == 0 || stride % 4 != 0 || max == 0 {
        return refuse();
    }
    let Some(p) = pass() else {
        return refuse();
    };
    let Some((args_va, room)) = crate::mem::gpu_address(arguments) else {
        return refuse();
    };
    let records = u64::from(max).min(room / u64::from(stride)).min(MOST / u64::from(stride));
    if records == 0 {
        return refuse();
    }
    let count_va = match count {
        Some(at) => match crate::mem::gpu_address(at) {
            Some((va, room)) if room >= 4 => Some(va),
            _ => return refuse(),
        },
        None => None,
    };
    let bytes = (records * u64::from(stride)).next_multiple_of(256);
    let at = alloc_scratch(bytes);
    let first_on_list = budget_slot.is_none();
    let slot = *budget_slot.get_or_insert_with(|| (BUDGET_NEXT.0.fetch_add(1, Relaxed) % BUDGETS) as u32);
    let budget_off = (BUDGET_BASE + u64::from(slot) * BUDGET_STRIDE) as u32;
    let inline_reset = first_on_list && records == 1;
    let kind_flags = (kind & 0xff) | (u32::from(count_va.is_some()) << 8) | (u32::from(inline_reset) << 9);
    let constants = [kind_flags, stride, records as u32, at as u32, budget_off];
    states.want(list, &p.scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let scratch_uav = uav_barrier(&p.scratch);
    // SAFETY: an open list; buffers of ours and the title's memory, which outlive it.
    unsafe {
        // Targeted UAV barrier on `scratch` only (avoids a full-GPU NULL UAV stall).
        list.ResourceBarrier(std::slice::from_ref(&scratch_uav));
        list.SetComputeRootSignature(&p.root);
        list.SetPipelineState(&p.pso);
        list.SetComputeRootShaderResourceView(1, args_va);
        list.SetComputeRootShaderResourceView(2, count_va.unwrap_or(args_va));
        list.SetComputeRootUnorderedAccessView(3, p.scratch_va);
        list.SetComputeRootUnorderedAccessView(4, p.stats_va);
        if first_on_list && !inline_reset {
            let zero = [0u32, 0, 0, 0, budget_off];
            list.SetComputeRoot32BitConstants(0, 5, zero.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
            let reset_uav = uav_barrier(&p.scratch);
            list.ResourceBarrier(&[reset_uav]);
        }
        list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
        list.Dispatch((records as u32).div_ceil(64), 1, 1);
    }
    states.want(list, &p.scratch, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    bump_clamped();
    Some(Clamped { buffer: &p.scratch, offset: at, records: records as u32 })
}

/// Runs the clamped records with `signature` (`scratch` stays in `INDIRECT_ARGUMENT` via `states`).
pub fn execute(list: &ID3D12GraphicsCommandList, signature: &ID3D12CommandSignature, c: &Clamped) {
    // SAFETY: an open list with its state set; the scratch buffer is ours.
    unsafe { list.ExecuteIndirect(signature, c.records, c.buffer, c.offset, None::<&ID3D12Resource>, 0) };
}
