//! The title's pipelines on the host: shaders translated by nvrt-shader (on worker threads, as soon as the title
//! makes a pipeline), the host root signature from what the translation reads (as Nova's nvrt-gpu
//! pipeline/host.rs: user data as root constants in USER_DATA_SPACE, root CBV/SRV/UAV in ROOT_CBV_SPACE, static
//! samplers in SAMPLER_SPACE, the heaps indexed directly), and the host pipeline state, made on first use (on the
//! workers too: a draw whose pipeline is not ready yet is skipped, never waited for).
//!
//! Kept on disk: translations (shader_cache.rs) and host pipelines (library.rs, named by `pipeline_name`); a
//! pipeline the title used in an earlier run is made as soon as the title makes it (its recipe), before it is bound.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use nova_d3d12x::object::This;
use nova_d3d12x::pipeline::{Kind, Pipeline, Shader, pipeline};
use nvrt_shader::emit::{HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::PCSTR;

use crate::present::gpu;

/// Counters for the log: shaders translated, shaders that do not translate, pipelines made, pipelines refused,
/// mesh pipelines left out, ns spent translating, ns spent making pipelines.
pub static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Dead ray-tracing compute pipelines skipped before translation/compilation (`NOVA_RT_SKIP_DEAD`).
pub static RT_DEAD_PSOS_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Marker stored in `Pipeline::host` when a compute pipeline is intentionally skipped by `NOVA_RT_SKIP_DEAD`
/// (never translated or compiled into a host D3D12 PSO).
struct DeadRtSkipped;

/// Compute shader classes that only feed, walk, or resolve ray-tracing structures and
/// produce unused work when the structure builder is off and every ray misses.
///
/// `CS_ScreenProbes_ActivateRays` is intentionally NEVER matched: skipping it leaves
/// screen probes stale and causes a magenta/violet cast on surfaces lit by them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadRtKind {
    /// `CSComputeSkinning*`: poses animated meshes solely for BVH input.
    /// Non-RT skinning (`CS_PedStandardSkinning*`, `CS_PosOnlyLodSkinning*`,
    /// `computeclothSkinning`) uses different names and never matches.
    Skin,
    /// `CSGenerateHairVB`: generates hair geometry for BVH input.
    Hair,
    /// `CS_ScreenProbes_TraceRays*_BVH*`: traces screen probes against BVH
    /// (voxel and fallback forms do not walk BVH and must keep running).
    ProbeTraceBvh,
    /// `CS_RaytraceVBuffer*` (non-Voxels, non-Fallback): traces reflections
    /// against BVH.
    RaytraceVBuffer,
    /// `CS_RaytracingResolve*`: shades RT hits (~1,000 shaders clogging the cold
    /// compiler queue that shade no hits when BVH is off).
    RaytracingResolve,
}

fn dead_rt_kind(container: &[u8]) -> Option<DeadRtKind> {
    let has = |needle: &[u8]| container.windows(needle.len()).any(|w| w == needle);
    // CRITICAL: CS_ScreenProbes_ActivateRays must never be skipped (magenta/violet probe artifacts).
    if has(b"CS_ScreenProbes_ActivateRays") {
        return None;
    }
    if has(b"CSComputeSkinning") {
        Some(DeadRtKind::Skin)
    } else if has(b"CSGenerateHairVB") {
        Some(DeadRtKind::Hair)
    } else if has(b"CS_ScreenProbes_TraceRays") && has(b"_BVH") && !has(b"Voxels") && !has(b"Fallback") {
        Some(DeadRtKind::ProbeTraceBvh)
    } else if has(b"CS_RaytraceVBuffer") && !has(b"Voxels") && !has(b"Fallback") {
        Some(DeadRtKind::RaytraceVBuffer)
    } else if has(b"CS_RaytracingResolve") {
        Some(DeadRtKind::RaytracingResolve)
    } else {
        None
    }
}

fn dead_rt_skip_enabled_from_env(
    builder_env: Option<&std::ffi::OsStr>,
    nova_hw_rt_env: Option<&std::ffi::OsStr>,
    nvrt_hw_rt_env: Option<&std::ffi::OsStr>,
    skip_dead_env: Option<&std::ffi::OsStr>,
) -> bool {
    let rt_on = builder_env.is_some_and(|v| v == "1")
        || nova_hw_rt_env.is_some_and(|v| v == "1")
        || nvrt_hw_rt_env.is_some_and(|v| v == "1");
    !rt_on && skip_dead_env.is_none_or(|v| v != "0")
}

/// Whether dead ray-tracing compute passes are skipped while the BVH builder is off.
/// Default ON unless `NOVA_BVH_BUILDER=1`, `NOVA_HW_RT=1`, `NVRT_HW_RT=1`, or `NOVA_RT_SKIP_DEAD=0`.
fn rt_skip_dead_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let hwrt = crate::hwrt::requested();
        let on = !hwrt
            && dead_rt_skip_enabled_from_env(
                std::env::var_os("NOVA_BVH_BUILDER").as_deref(),
                std::env::var_os("NOVA_HW_RT").as_deref(),
                std::env::var_os("NVRT_HW_RT").as_deref(),
                std::env::var_os("NOVA_RT_SKIP_DEAD").as_deref(),
            );
        tracing::warn!(target: "nova", on, hwrt, "nova pipelines: NOVA_RT_SKIP_DEAD");
        on
    })
}

fn dead_rt_pipeline(p: &Pipeline) -> Option<DeadRtKind> {
    if p.kind != Kind::Compute {
        return None;
    }
    p.shaders.iter().filter(|s| s.stage == "compute").find_map(|s| dead_rt_kind(&s.bytes))
}

fn is_dead_rt_pipeline(p: &Pipeline) -> Option<DeadRtKind> {
    if !rt_skip_dead_enabled() {
        return None;
    }
    dead_rt_pipeline(p)
}

fn mark_dead_rt_skipped(pp: &Pipeline) {
    if pp.host.set(Some(Box::new(DeadRtSkipped) as Box<dyn std::any::Any + Send + Sync>)).is_ok() {
        RT_DEAD_PSOS_SKIPPED.fetch_add(1, Relaxed);
    }
}

/// True when `p` was intentionally skipped as a dead RT compute pass (`NOVA_RT_SKIP_DEAD`).
pub fn is_dead_rt_skipped(p: This) -> bool {
    pipeline(p).and_then(|pp| pp.host.get()).and_then(|opt| opt.as_ref()).is_some_and(|b| b.is::<DeadRtSkipped>())
}

/// A translated shader.
pub struct Translated {
    pub host: HostShader,
    /// The descriptors the console program reads (root parameter, offset in its table), for diagnostics.
    pub used: Vec<nvrt_shader::native::UsedResource>,
    /// Immutable table requirements, in root-slot order. Recording still resolves the live descriptors.
    pub(crate) tables: Box<[TableUse]>,
    /// A compute program of the ray-tracing structure builder (a spilled user-data table, as nvrt-gpu pipeline.rs
    /// `of_builder`): off unless NOVA_BVH_BUILDER=1 (draw.rs `builder_off`).
    pub builder: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct TableUse {
    pub(crate) slot: u8,
    view_span: u8,
    sampler_span: u8,
    has_texture: bool,
}

impl TableUse {
    pub(crate) fn for_heap(self, kind: u32) -> (u32, bool) {
        let span = if kind == 1 { self.sampler_span } else { self.view_span };
        (u32::from(span), kind == 0 && self.has_texture)
    }
}

fn table_uses(used: &[nvrt_shader::native::UsedResource]) -> Box<[TableUse]> {
    use nvrt_shader::{ResourceType, RootType};
    let mut tables = [TableUse::default(); crate::draw::SLOTS];
    for u in used.iter().filter(|u| matches!(u.root, RootType::Table)) {
        let Some(table) = tables.get_mut(usize::from(u.slot)) else {
            continue;
        };
        let n = if u.stride > 0 { 8 } else { 1 };
        // A guest root can bind either heap kind. Resolve the appropriate descriptor width when recording.
        let span = |dwords: u32| (u.table_offset_dwords / dwords).saturating_add(n).min(128) as u8;
        table.slot = u.slot;
        table.view_span = table.view_span.max(span(8));
        table.sampler_span = table.sampler_span.max(span(4));
        table.has_texture |= matches!(u.kind, ResourceType::Srv | ResourceType::Uav);
    }
    tables.into_iter().filter(|table| table.view_span != 0).collect()
}

#[cfg(test)]
mod table_tests {
    use super::*;
    use nvrt_shader::native::UsedResource;
    use nvrt_shader::{ResourceType, RootType};

    #[test]
    fn table_uses_compact_ranges_in_slot_order_for_both_heap_widths() {
        let uses = |slot, kind, table_offset_dwords, stride| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let mut constant = uses(3, ResourceType::Cbv, 0, 0);
        constant.root = RootType::Constants;
        let tables = table_uses(&[
            uses(4, ResourceType::Uav, u32::MAX, 8),
            uses(2, ResourceType::Srv, 0, 8),
            uses(2, ResourceType::Cbv, 32, 0),
            uses(0, ResourceType::Sampler, 4, 0),
            uses(64, ResourceType::Srv, 0, 0),
            constant,
        ]);
        assert_eq!(tables.iter().map(|t| t.slot).collect::<Vec<_>>(), [0, 2, 4]);
        assert_eq!(tables[0].for_heap(0), (1, false));
        assert_eq!(tables[0].for_heap(1), (2, false));
        assert_eq!(tables[1].for_heap(0), (8, true));
        assert_eq!(tables[1].for_heap(1), (9, false));
        assert_eq!(tables[2].for_heap(0), (128, true));
        assert_eq!(tables[2].for_heap(1), (128, false));
    }
}

/// Whether the container is a compute program of the structure builder (nvrt-gpu pipeline.rs `of_builder`).
fn builder_of(container: &[u8]) -> bool {
    use nvrt_shader::{Container, FourCC, HwStage};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| nvrt_shader::native_programs(part.data).ok())
        .is_some_and(|ps| ps.iter().any(|p| matches!(p.stage, HwStage::Cs)) && ps.iter().any(nvrt_shader::spill::is_spilled))
}

/// What the console program of a shader container reads (nvrt-shader native_programs, as Nova's
/// pipeline.rs `translate`): the vertex, pixel, mesh or compute program's.
fn used_of(container: &[u8]) -> Vec<nvrt_shader::native::UsedResource> {
    use nvrt_shader::{Container, FourCC, HwStage};
    let Ok(c) = Container::parse(container) else {
        return Vec::new();
    };
    let Some(part) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return Vec::new();
    };
    nvrt_shader::native_programs(part.data)
        .ok()
        .and_then(|ps| ps.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs)))
        .map(|p| p.used)
        .unwrap_or_default()
}

/// Where a stage's bindings went in the host root signature.
pub struct Stage {
    /// Root parameter of the user data constants, and how many dwords.
    pub user_data: Option<(u32, u32)>,
    /// (console root slot, host root parameter) of root CBVs, SRVs and UAVs.
    pub root_cbvs: Vec<(u8, u32)>,
    pub root_srvs: Vec<(u8, u32)>,
    pub root_uavs: Vec<(u8, u32)>,
    pub shader: Arc<Shader>,
}

/// A host pipeline and its root signature.
pub struct HostPipeline {
    pub pso: ID3D12PipelineState,
    pub root: ID3D12RootSignature,
    pub compute: bool,
    pub stages: Vec<Stage>,
    /// Precomputed once at PSO creation (avoids per-draw `format!` / shader map lookups on the hot path).
    pub builder: bool,
    pub skipped: bool,
    pub(crate) ray_queries: Option<nvrt_shader::emit::RayQueries>,
    pub(crate) interface_composite: bool,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for HostPipeline {}
// SAFETY: as above.
unsafe impl Sync for HostPipeline {}

/// The translation of `s`, made on the calling thread if no one made it yet.
pub fn translated(s: &Shader) -> Option<&Translated> {
    s.host
        .get_or_init(|| {
            let started = std::time::Instant::now();
            // (A translator panic is a shader that does not translate, not a dead title.)
            let bytes: &[u8] = &s.bytes;
            let done = std::panic::catch_unwind(|| crate::shader_cache::host_shader(bytes));
            COUNTS[5].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            match done {
                Ok(Ok(host)) => {
                    COUNTS[0].fetch_add(1, Relaxed);
                    if s.stage == "compute" && crate::hwrt::requested() {
                        crate::hwrt::note_program(bytes, &host.ray_queries);
                    }
                    let used = used_of(bytes);
                    let tables = table_uses(&used);
                    Some(Box::new(Translated { host, used, tables, builder: builder_of(bytes) }) as Box<dyn std::any::Any + Send + Sync>)
                }
                Ok(Err(e)) => {
                    note_refused(&format!("{s:?} does not translate: {e}"));
                    COUNTS[1].fetch_add(1, Relaxed);
                    None
                }
                Err(_) => {
                    note_refused(&format!("{s:?}: the translator panicked"));
                    COUNTS[1].fetch_add(1, Relaxed);
                    None
                }
            }
        })
        .as_ref()
        .and_then(|b| b.downcast_ref::<Translated>())
}

fn note_refused(what: &str) {
    static TOLD: AtomicU64 = AtomicU64::new(0);
    let n = TOLD.fetch_add(1, Relaxed);
    if n < 24 || n.is_power_of_two() {
        tracing::warn!(target: "nova", n, "nova pipelines: {what}");
    }
}

/// First 8 bytes of the BLAKE3 digest of a shader container, as a big-endian `u64`
/// (matching the 16-hex-char prefix used by `nvrt-gpu`).
fn blake3_prefix_u64(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())
}

/// Confirmed one-shot cutscene lighting/tiling/bake/head-blendshape compute shaders.
/// Prioritized at creation and waited for before dispatch so one-shot dispatches are never silently dropped.
pub fn is_scene_input_compute(hash: u64) -> bool {
    matches!(
        hash,
        0x970c4fbb3b017c0e
            | 0x068c90badc86f1fd
            | 0xe4a7e088c7780ce8
            | 0xebe4e53f031f5249
            | 0x2cc4c197ee29e291
            | 0x369cbe906ea72764
            | 0x61e54e90adccaf6a
    )
}

/// Confirmed decoration-bake pixel shaders prioritized alongside `is_scene_input_compute`.
pub fn is_bake_pixel_shader(hash: u64) -> bool {
    matches!(
        hash,
        0xc0a7fe77b1862e10
            | 0x0d1575a396dfe513
            | 0xb7cfd8dda91ebb6b
            | 0x280967ad158cee0b
            | 0xfa455c8a3c32577b
            | 0xd126bcae5d5d8d26
            | 0xfcee612943c008e0
    )
}

/// Water tiled-lighting compute shaders that emit dark tile blocks on 32-lane GPUs (matches `nvrt-gpu`).
fn is_water_light_skipped(shaders: &[Arc<Shader>]) -> bool {
    static SKIP_WATER: OnceLock<bool> = OnceLock::new();
    let skip = *SKIP_WATER.get_or_init(|| {
        !std::env::var_os("NOVA_WATER_LIGHT").is_some_and(|v| v == "1")
            && nvrt_shader::emit::host_settings()[0] == 32
    });
    skip && shaders.iter().filter(|s| s.stage == "compute").any(|s| {
        matches!(blake3_prefix_u64(&s.bytes), 0x5dc3b25986622949 | 0x6f225b641c5b0708)
    })
}

fn is_scene_input_compute_pipeline(pp: &Pipeline) -> bool {
    if pp.kind == Kind::Compute {
        return pp.shaders.iter().filter(|s| s.stage == "compute").any(|s| is_scene_input_compute(blake3_prefix_u64(&s.bytes)));
    }
    pp.shaders.iter().filter(|s| s.stage == "pixel").any(|s| is_bake_pixel_shader(blake3_prefix_u64(&s.bytes)))
}

static HAS_SCENE_INPUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SCENE_INPUT: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

fn is_scene_input_tracked(p: This) -> bool {
    if !HAS_SCENE_INPUT.load(Relaxed) {
        return false;
    }
    SCENE_INPUT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(&(p as usize)))
}

fn wait_for_scene_input<'a>(p: This, pp: &'a Pipeline) -> Option<&'a HostPipeline> {
    static GAVE_UP: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
    if GAVE_UP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|g| g.contains(&(p as usize)))
    {
        return None;
    }
    wanted(p);
    let started = std::time::Instant::now();
    let limit = std::time::Duration::from_millis(2000);
    loop {
        std::thread::sleep(std::time::Duration::from_millis(1));
        if let Some(opt) = pp.host.get() {
            return opt.as_ref()?.downcast_ref::<HostPipeline>();
        }
        if started.elapsed() >= limit {
            break;
        }
    }
    GAVE_UP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(p as usize);
    None
}

/// The host pipeline of one of our pipelines, if made.
/// Never waits for ordinary pipelines, except confirmed one-shot `scene_input` compute pipelines
/// (`is_scene_input_compute`), which do a bounded wait (2000 ms) so one-shot dispatches are not dropped.
pub fn ready<'a>(p: This) -> Option<&'a HostPipeline> {
    let pp = pipeline(p)?;
    if let Some(opt) = pp.host.get() {
        return opt.as_ref()?.downcast_ref::<HostPipeline>();
    }
    if pp.kind == Kind::Compute && is_scene_input_tracked(p) && !should_not_wait(p, true) {
        return wait_for_scene_input(p, pp);
    }
    None
}

/// Startup/background prewarm mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrewarmMode {
    /// Normal mode: prioritize `pipelines.used` and `URGENT` bound pipelines.
    UsedOnly,
    /// Startup "Shaders Only": translate shaders to DXIL cache and defer host PSO compilation.
    ShadersOnly,
    /// Startup "Full Pre-Compile": translate all shaders and compile every registered pipeline
    /// (skipping only `NOVA_SKIP`, `DeadRtSkipped`, and disabled BVH builders).
    All,
}

impl PrewarmMode {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ShadersOnly,
            2 => Self::All,
            _ => Self::UsedOnly,
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            Self::UsedOnly => 0,
            Self::ShadersOnly => 1,
            Self::All => 2,
        }
    }
}

/// Wait policy when a draw or dispatch hits a pipeline whose host PSO is still compiling (`NOVA_PSO_WAIT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoWaitPolicy {
    /// `NOVA_PSO_WAIT=0`: never wait; skip draws/dispatches whose PSO is not ready.
    Off,
    /// Default (`NOVA_PSO_WAIT=graphics` or unset): bounded wait (up to 2000 ms) for graphics pipelines only,
    /// preventing missing/black geometry while keeping compute dispatches non-blocking.
    GraphicsBounded,
    /// `NOVA_PSO_WAIT=1`: bounded wait (up to 2000 ms) for both graphics and compute pipelines.
    AllBounded,
    /// `NOVA_PSO_WAIT=complete`: unbounded wait until the pipeline finishes compiling (or fails).
    Complete,
}

impl PsoWaitPolicy {
    /// Whether this policy waits for a pipeline of kind `compute`.
    pub fn waits_for(self, compute: bool) -> bool {
        match self {
            Self::Off => false,
            Self::GraphicsBounded => !compute,
            Self::AllBounded | Self::Complete => true,
        }
    }

    /// Maximum wait duration, or `None` for unbounded (`Complete`).
    pub fn timeout(self) -> Option<std::time::Duration> {
        match self {
            Self::Off => Some(std::time::Duration::ZERO),
            Self::GraphicsBounded | Self::AllBounded => Some(std::time::Duration::from_millis(2000)),
            Self::Complete => None,
        }
    }
}

pub fn pso_wait_policy_from_env(val: Option<&str>) -> PsoWaitPolicy {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "none" | "false") => PsoWaitPolicy::Off,
        Some("1" | "all" | "both" | "true") => PsoWaitPolicy::AllBounded,
        Some("complete" | "unbounded" | "forever") => PsoWaitPolicy::Complete,
        // Default (unset, empty, or "graphics"): bounded wait for graphics pipelines only.
        _ => PsoWaitPolicy::GraphicsBounded,
    }
}

/// Active `NOVA_PSO_WAIT` policy (read once, defaults to `GraphicsBounded`).
pub fn wait_policy() -> PsoWaitPolicy {
    static POLICY: OnceLock<PsoWaitPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let policy = pso_wait_policy_from_env(std::env::var("NOVA_PSO_WAIT").ok().as_deref());
        tracing::warn!(target: "nova", ?policy, "nova pipelines: NOVA_PSO_WAIT");
        policy
    })
}

/// True when `p` is no longer pending compilation (ready, failed/refused, `DeadRtSkipped`, or invalid).
pub fn is_finished(p: This) -> bool {
    pipeline(p).is_none_or(|pp| pp.host.get().is_some())
}

fn is_builder_pipeline(pp: &Pipeline) -> bool {
    if pp.kind != Kind::Compute {
        return false;
    }
    pp.shaders.iter().filter(|s| s.stage == "compute").any(|s| {
        if let Some(opt) = s.host.get() {
            opt.as_ref().and_then(|b| b.downcast_ref::<Translated>()).is_some_and(|t| t.builder)
        } else {
            builder_of(&s.bytes)
        }
    })
}

/// True when `draw::ready_or_wait` must NOT block for `p`: invalid handle, already finished (failed or
/// `DeadRtSkipped`), workers disabled (`NOVA_PSO=0`), mismatched pipeline kind, `NOVA_SKIP`, `DeadRtSkipped`,
/// or a disabled BVH builder.
pub fn should_not_wait(p: This, compute: bool) -> bool {
    let Some(pp) = pipeline(p) else {
        return true;
    };
    if pp.host.get().is_some() {
        return true;
    }
    if workers().is_none() {
        return true;
    }
    if (pp.kind == Kind::Compute) != compute {
        return true;
    }
    if compute && is_dead_rt_pipeline(pp).is_some() {
        mark_dead_rt_skipped(pp);
        return true;
    }
    if compute && !crate::draw::builder_enabled() && is_builder_pipeline(pp) {
        return true;
    }
    if crate::draw::is_skipped_shaders(&pp.shaders) {
        return true;
    }
    false
}

enum Job {
    /// Translate a pipeline's shaders (the title just made it).
    Translate(usize),
    /// Make its host pipeline (the title bound it).
    Make(usize),
    /// Full startup pre-compile: translate shaders and compile host PSO unless skipped/disabled builder.
    FullPrecompile(usize),
}

/// The view heap the host will keep (slots, and where raw twins start, 0: none): what the translator clamps view
/// indices to, so it is chosen before the first translation (as nvrt-gpu descriptor/host.rs: 2^21 views with raw
/// twins past them if the host takes 2^22, else 2^21, else 1,000,000, NVIDIA's cap).
pub static VIEW_HEAP: OnceLock<(u32, u32)> = OnceLock::new();

/// Tells the translator about the host GPU, once, before any shader is translated: the widest wave (NVIDIA's 32 gets
/// the console's wave64 compute programs whose cross-lane code stays in 32-lane halves translated for waves of 32;
/// without it they ask for waves of 64 and the pipeline is refused), whether it is RDNA, and the view heap's size.
fn configure() {
    let Some(g) = gpu() else {
        return;
    };
    let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: plain queries into structures of ours; heaps made and released at once.
    unsafe {
        if g.device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32).is_ok() {
            nvrt_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            let amd = g.name.contains("AMD") || g.name.contains("Radeon");
            nvrt_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        let fits = |count: u32| {
            g.device
                .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: count,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .is_ok()
        };
        const TWINS: u32 = 1 << 21;
        // `descriptor.rs` does not populate a second raw-twin half yet, so keep `twins = 0` (never tell
        // `nvrt-shader` to read from `2^21 + i` past the end of the visible heap on AMD).
        let (views, twins) = if fits(TWINS) {
            (TWINS, 0)
        } else {
            (1_000_000, 0)
        };
        if twins != 0 {
            nvrt_shader::emit::set_raw_views(twins);
        }
        nvrt_shader::emit::set_view_heap_limit(views - 1);
        let _ = VIEW_HEAP.set((views, twins));
        tracing::warn!(
            target: "nova",
            wave_min = o1.WaveLaneCountMin,
            wave_max = o1.WaveLaneCountMax,
            views,
            raw_twins_at = twins,
            "nova pipelines: translator set for the host GPU"
        );
    }
}

/// Pipelines the title bound, made before any translation waiting (a bound pipeline's draws wait for it).
static URGENT: Mutex<std::collections::VecDeque<usize>> = Mutex::new(std::collections::VecDeque::new());
/// Pipelines recorded in `pipelines.used` from previous runs: shaders translated and PSOs compiled ahead of the
/// remaining ~80k unused pipelines so the active chapter is ready right after loading, even after translator updates.
static PREWARM: Mutex<Prewarm> = Mutex::new(Prewarm::new());

/// All non-dead-RT pipelines registered by the title so far, for `PrewarmMode::All` full pre-compile.
static REGISTERED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

struct Prewarm {
    untranslated: std::collections::VecDeque<usize>,
    translated: std::collections::VecDeque<usize>,
    full: std::collections::VecDeque<usize>,
    full_seen: Option<std::collections::HashSet<usize>>,
}

impl Prewarm {
    const fn new() -> Self {
        Self {
            untranslated: std::collections::VecDeque::new(),
            translated: std::collections::VecDeque::new(),
            full: std::collections::VecDeque::new(),
            full_seen: None,
        }
    }

    fn push_full(&mut self, p: usize) -> bool {
        let seen = self.full_seen.get_or_insert_with(std::collections::HashSet::new);
        if seen.insert(p) {
            self.full.push_back(p);
            true
        } else {
            false
        }
    }

    fn mark_full_seen(&mut self, p: usize) {
        self.full_seen.get_or_insert_with(std::collections::HashSet::new).insert(p);
    }

    fn clear_full(&mut self) {
        self.full.clear();
        if let Some(seen) = self.full_seen.as_mut() {
            seen.clear();
        }
    }

    fn take(&mut self, mode: PrewarmMode) -> Option<Job> {
        if mode != PrewarmMode::ShadersOnly && let Some(p) = self.translated.pop_front() {
            return Some(Job::Make(p));
        }
        if let Some(p) = self.untranslated.pop_front() {
            return Some(Job::Translate(p));
        }
        if mode == PrewarmMode::All && let Some(p) = self.full.pop_front() {
            return Some(Job::FullPrecompile(p));
        }
        None
    }
}

fn urgent() -> Option<usize> {
    URGENT.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
}

/// Number of queued host pipelines waiting to be compiled (`URGENT` + `PREWARM`), for the title HUD.
pub fn pending_count() -> usize {
    let urgent = URGENT.lock().unwrap_or_else(|e| e.into_inner()).len();
    let prewarm = PREWARM.lock().unwrap_or_else(|e| e.into_inner());
    let full = if prewarm_mode() == PrewarmMode::All { prewarm.full.len() } else { 0 };
    urgent + prewarm.untranslated.len() + prewarm.translated.len() + full
}

/// Counts for the startup pre-build progress screen:
/// `[0]` translate jobs queued, `[1]` translate jobs completed, `[2]` pipelines currently compiling on workers.
static PROGRESS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Active prewarm mode (`PrewarmMode::as_u8`).
static PREWARM_MODE: AtomicU8 = AtomicU8::new(0);

pub fn prewarm_mode() -> PrewarmMode {
    PrewarmMode::from_u8(PREWARM_MODE.load(Relaxed))
}

pub fn set_prewarm_mode(mode: PrewarmMode) {
    PREWARM_MODE.store(mode.as_u8(), Relaxed);
    if mode != PrewarmMode::All {
        PREWARM.lock().unwrap_or_else(|e| e.into_inner()).clear_full();
    }
}

pub fn set_shaders_only(on: bool) {
    set_prewarm_mode(if on { PrewarmMode::ShadersOnly } else { PrewarmMode::UsedOnly });
}

/// Activates `PrewarmMode::All` and queues every registered uncompiled pipeline so all shaders are translated
/// and all eligible pipelines are compiled before entering the game.
pub fn begin_full_precompile() {
    set_prewarm_mode(PrewarmMode::All);
    if workers().is_none() {
        return;
    }
    let registered = REGISTERED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut prewarm = PREWARM.lock().unwrap_or_else(|e| e.into_inner());
    let existing: Vec<usize> = prewarm.untranslated.iter().chain(prewarm.translated.iter()).copied().collect();
    for p in existing {
        prewarm.mark_full_seen(p);
    }
    let mut added = 0u64;
    for p in registered {
        if pipeline(p as This).is_some_and(|pp| pp.host.get().is_none()) && prewarm.push_full(p) {
            added += 1;
        }
    }
    tracing::warn!(target: "nova", added, total_full = prewarm.full.len(), "nova pipelines: full pre-compile queued");
}

fn precompile_one(p: This) {
    let Some(pp) = pipeline(p) else {
        return;
    };
    if pp.host.get().is_some() {
        return;
    }
    if is_dead_rt_pipeline(pp).is_some() {
        mark_dead_rt_skipped(pp);
        return;
    }
    if crate::draw::is_skipped_shaders(&pp.shaders) {
        return;
    }
    if !crate::draw::builder_enabled() && is_builder_pipeline(pp) {
        return;
    }
    for s in &pp.shaders {
        translated(s);
    }
    if !crate::draw::builder_enabled() && is_builder_pipeline(pp) {
        return;
    }
    make(p);
}

/// Live snapshot of shader translation and pipeline compilation progress for the startup splash screen.
#[derive(Clone, Copy, Debug, Default)]
pub struct Progress {
    pub pending_pipelines: u64,
    pub pending_priority_translations: u64,
    pub pending_full: u64,
    pub translate_queued: u64,
    pub translate_done: u64,
    pub in_flight: u64,
    pub shaders_translated: u64,
    pub pipelines_made: u64,
    pub registered_pipelines: u64,
}

impl Progress {
    /// Total pending items for fast pre-warm (pipelines waiting in URGENT/PREWARM + pending translate jobs + in-flight).
    pub fn remaining(&self) -> u64 {
        self.pending_pipelines
            + self.translate_queued.saturating_sub(self.translate_done)
            + self.in_flight
    }

    /// Total pending items for full pre-compile (`PrewarmMode::All`: priority pipelines + full queue + in-flight).
    pub fn remaining_all(&self) -> u64 {
        self.pending_pipelines + self.pending_full + self.in_flight
    }

    /// Pending shader-translation jobs (for "Pre-translate Shaders Only" mode).
    pub fn remaining_shaders(&self) -> u64 {
        self.pending_priority_translations + self.translate_queued.saturating_sub(self.translate_done) + self.in_flight
    }
}

/// Current snapshot of Nova's shader/pipeline queues and worker activity.
pub fn progress() -> Progress {
    let urgent = URGENT.lock().unwrap_or_else(|e| e.into_inner()).len();
    let registered = REGISTERED.lock().unwrap_or_else(|e| e.into_inner()).len();
    let prewarm = PREWARM.lock().unwrap_or_else(|e| e.into_inner());
    Progress {
        pending_pipelines: (urgent + prewarm.untranslated.len() + prewarm.translated.len()) as u64,
        pending_priority_translations: prewarm.untranslated.len() as u64,
        pending_full: prewarm.full.len() as u64,
        translate_queued: PROGRESS[0].load(Relaxed),
        translate_done: PROGRESS[1].load(Relaxed),
        in_flight: PROGRESS[2].load(Relaxed),
        shaders_translated: COUNTS[0].load(Relaxed),
        pipelines_made: COUNTS[2].load(Relaxed),
        registered_pipelines: registered as u64,
    }
}

/// Pauses background shader/PSO workers while the startup prompt is waiting for user choice so the menu stays responsive.
static WORKERS_PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_workers_paused(paused: bool) {
    WORKERS_PAUSED.store(paused, Relaxed);
}

fn workers() -> Option<&'static Mutex<Sender<Job>>> {
    static WORK: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    WORK.get_or_init(|| {
        if std::env::var("NOVA_PSO").is_ok_and(|v| v == "0") {
            return None;
        }
        configure();
        let (send, take) = channel::<Job>();
        let take = Arc::new(Mutex::new(take));
        // Leave the title its own threads: half the cores, at least two.
        let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 2).max(2);
        for i in 0..n {
            let take = take.clone();
            let _ = std::thread::Builder::new().name(format!("nova pipelines {i}")).spawn(move || {
                loop {
                    if WORKERS_PAUSED.load(Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        continue;
                    }
                    let mode = prewarm_mode();
                    let shaders_only = mode == PrewarmMode::ShadersOnly;
                    if !shaders_only && let Some(p) = urgent() {
                        PROGRESS[2].fetch_add(1, Relaxed);
                        make(p as This);
                        PROGRESS[2].fetch_sub(1, Relaxed);
                        continue;
                    }
                    let priority = {
                        let mut queue = PREWARM.lock().unwrap_or_else(|e| e.into_inner());
                        let job = queue.take(mode);
                        if job.is_some() {
                            PROGRESS[2].fetch_add(1, Relaxed);
                        }
                        job
                    };
                    if let Some(job) = priority {
                        match job {
                            Job::Translate(p) => {
                                if let Some(pp) = pipeline(p as This) {
                                    for s in &pp.shaders {
                                        translated(s);
                                    }
                                    if prewarm_mode() == PrewarmMode::ShadersOnly {
                                        PREWARM.lock().unwrap_or_else(|e| e.into_inner()).translated.push_back(p);
                                    } else {
                                        make(p as This);
                                    }
                                }
                            }
                            Job::Make(p) => make(p as This),
                            Job::FullPrecompile(p) => precompile_one(p as This),
                        }
                        PROGRESS[2].fetch_sub(1, Relaxed);
                        continue;
                    }
                    let job = take
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .recv_timeout(std::time::Duration::from_millis(5));
                    let job = match job {
                        Ok(j) => Ok(j),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(()),
                    };
                    match job {
                        Ok(Job::Translate(p)) => {
                            PROGRESS[2].fetch_add(1, Relaxed);
                            if let Some(pp) = pipeline(p as This) {
                                for s in &pp.shaders {
                                    translated(s);
                                }
                                let mode_now = prewarm_mode();
                                if mode_now == PrewarmMode::All {
                                    precompile_one(p as This);
                                } else if crate::library::known(&pipeline_name(pp)) {
                                    // Used in an earlier run (its recipe is on disk): made now, loaded from the library.
                                    if mode_now == PrewarmMode::ShadersOnly {
                                        PREWARM.lock().unwrap_or_else(|e| e.into_inner()).translated.push_back(p);
                                    } else {
                                        make(p as This);
                                    }
                                }
                            }
                            PROGRESS[1].fetch_add(1, Relaxed);
                            PROGRESS[2].fetch_sub(1, Relaxed);
                        }
                        Ok(Job::Make(p)) => {
                            PROGRESS[2].fetch_add(1, Relaxed);
                            make(p as This);
                            PROGRESS[2].fetch_sub(1, Relaxed);
                        }
                        Ok(Job::FullPrecompile(p)) => {
                            PROGRESS[2].fetch_add(1, Relaxed);
                            precompile_one(p as This);
                            PROGRESS[2].fetch_sub(1, Relaxed);
                        }
                        Err(_) => return,
                    }
                }
            });
        }
        tracing::warn!(target: "nova", threads = n, "nova pipelines: workers started");
        Some(Mutex::new(send))
    })
    .as_ref()
}

fn send(job: Job) {
    if let Some(w) = workers() {
        if matches!(job, Job::Translate(_)) {
            PROGRESS[0].fetch_add(1, Relaxed);
        }
        let _ = w.lock().unwrap_or_else(|e| e.into_inner()).send(job);
    }
}

#[cfg(test)]
mod startup_tests {
    use super::{Job, Prewarm, PrewarmMode, Progress, PsoWaitPolicy, pso_wait_policy_from_env};
    use std::time::Duration;

    #[test]
    fn shaders_only_keeps_priority_translations_and_defers_their_psos() {
        let mut queue = Prewarm::new();
        queue.untranslated.push_back(1);
        queue.translated.push_back(2);
        assert!(matches!(queue.take(PrewarmMode::ShadersOnly), Some(Job::Translate(1))));
        queue.translated.push_back(1);
        assert!(queue.take(PrewarmMode::ShadersOnly).is_none());
        assert!(matches!(queue.take(PrewarmMode::UsedOnly), Some(Job::Make(2))));
        assert!(matches!(queue.take(PrewarmMode::UsedOnly), Some(Job::Make(1))));
        assert!(queue.take(PrewarmMode::UsedOnly).is_none());
    }

    #[test]
    fn full_precompile_mode_drains_priority_then_full_queue_deduplicated() {
        let mut queue = Prewarm::new();
        queue.untranslated.push_back(10);
        queue.translated.push_back(20);
        queue.mark_full_seen(10);
        queue.mark_full_seen(20);
        assert!(!queue.push_full(10));
        assert!(queue.push_full(30));
        assert!(!queue.push_full(30));
        assert!(queue.push_full(40));

        // UsedOnly never pulls from the full precompile queue.
        assert!(matches!(queue.take(PrewarmMode::UsedOnly), Some(Job::Make(20))));
        assert!(matches!(queue.take(PrewarmMode::UsedOnly), Some(Job::Translate(10))));
        assert!(queue.take(PrewarmMode::UsedOnly).is_none());
        assert!(queue.take(PrewarmMode::ShadersOnly).is_none());

        // PrewarmMode::All drains the full queue, and clear_full resets it on cancel.
        assert!(matches!(queue.take(PrewarmMode::All), Some(Job::FullPrecompile(30))));
        queue.clear_full();
        assert!(queue.take(PrewarmMode::All).is_none());
        assert!(queue.push_full(40));
    }

    #[test]
    fn shaders_only_progress_counts_priority_translations_before_they_start() {
        let progress = Progress {
            pending_pipelines: 7,
            pending_priority_translations: 2,
            pending_full: 50,
            in_flight: 3,
            ..Progress::default()
        };
        assert_eq!(progress.remaining_shaders(), 5);
        assert_eq!(progress.remaining(), 10);
        assert_eq!(progress.remaining_all(), 60);
    }

    #[test]
    fn pso_wait_policy_defaults_to_bounded_graphics_and_parses_all_modes() {
        assert_eq!(pso_wait_policy_from_env(None), PsoWaitPolicy::GraphicsBounded);
        assert_eq!(pso_wait_policy_from_env(Some("")), PsoWaitPolicy::GraphicsBounded);
        assert_eq!(pso_wait_policy_from_env(Some("graphics")), PsoWaitPolicy::GraphicsBounded);
        assert_eq!(pso_wait_policy_from_env(Some("0")), PsoWaitPolicy::Off);
        assert_eq!(pso_wait_policy_from_env(Some("off")), PsoWaitPolicy::Off);
        assert_eq!(pso_wait_policy_from_env(Some("1")), PsoWaitPolicy::AllBounded);
        assert_eq!(pso_wait_policy_from_env(Some("all")), PsoWaitPolicy::AllBounded);
        assert_eq!(pso_wait_policy_from_env(Some("complete")), PsoWaitPolicy::Complete);
        assert_eq!(pso_wait_policy_from_env(Some("COMPLETE")), PsoWaitPolicy::Complete);

        assert!(!PsoWaitPolicy::Off.waits_for(false));
        assert!(!PsoWaitPolicy::Off.waits_for(true));

        assert!(PsoWaitPolicy::GraphicsBounded.waits_for(false));
        assert!(!PsoWaitPolicy::GraphicsBounded.waits_for(true));
        assert_eq!(PsoWaitPolicy::GraphicsBounded.timeout(), Some(Duration::from_millis(2000)));

        assert!(PsoWaitPolicy::AllBounded.waits_for(false));
        assert!(PsoWaitPolicy::AllBounded.waits_for(true));
        assert_eq!(PsoWaitPolicy::AllBounded.timeout(), Some(Duration::from_millis(2000)));

        assert!(PsoWaitPolicy::Complete.waits_for(false));
        assert!(PsoWaitPolicy::Complete.waits_for(true));
        assert_eq!(PsoWaitPolicy::Complete.timeout(), None);
    }
}

/// The title made a pipeline: if it was used in an earlier run (`pipelines.used`), prioritize translating its shaders
/// and compiling its host PSO ahead of the remaining unused pipelines.
pub fn made(p: This) {
    let scene_input = if let Some(pp) = pipeline(p) {
        if is_dead_rt_pipeline(pp).is_some() {
            mark_dead_rt_skipped(pp);
            return;
        }
        is_scene_input_compute_pipeline(pp)
    } else {
        false
    };
    REGISTERED.lock().unwrap_or_else(|e| e.into_inner()).push(p as usize);
    let mode = prewarm_mode();
    if scene_input {
        SCENE_INPUT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(p as usize);
        HAS_SCENE_INPUT.store(true, Relaxed);
        if workers().is_some() {
            let mut prewarm = PREWARM.lock().unwrap_or_else(|e| e.into_inner());
            prewarm.untranslated.push_front(p as usize);
            if mode == PrewarmMode::All {
                prewarm.mark_full_seen(p as usize);
            }
            return;
        }
    }
    if pipeline(p).is_some_and(|pp| crate::library::used(console_key(pp))) && workers().is_some() {
        let mut prewarm = PREWARM.lock().unwrap_or_else(|e| e.into_inner());
        prewarm.untranslated.push_back(p as usize);
        if mode == PrewarmMode::All {
            prewarm.mark_full_seen(p as usize);
        }
        return;
    }
    if mode == PrewarmMode::All && workers().is_some() {
        PREWARM.lock().unwrap_or_else(|e| e.into_inner()).push_full(p as usize);
        return;
    }
    send(Job::Translate(p as usize));
}

/// The title bound a pipeline: its host pipeline is asked for once (made in the background).
pub fn wanted(p: This) {
    let Some(pp) = pipeline(p) else {
        return;
    };
    if pp.host.get().is_some() {
        return;
    }
    if is_dead_rt_pipeline(pp).is_some() {
        mark_dead_rt_skipped(pp);
        return;
    }
    // Asked once: a flag in the pipeline would need the core's help; a set of asked ones does.
    static ASKED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
    let fresh = ASKED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(p as usize);
    if fresh {
        crate::library::note_used(console_key(pp));
        if workers().is_some() {
            URGENT.lock().unwrap_or_else(|e| e.into_inner()).push_back(p as usize);
        }
    }
}

fn make(p: This) {
    let Some(pp) = pipeline(p) else {
        return;
    };
    if is_dead_rt_pipeline(pp).is_some() {
        mark_dead_rt_skipped(pp);
        return;
    }
    pp.host.get_or_init(|| {
        let started = std::time::Instant::now();
        let made = {
            let _va = gpu().map(|_| crate::mem::driver_allocates());
            build(pp)
        };
        COUNTS[6].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        match made {
            Ok(h) => {
                COUNTS[2].fetch_add(1, Relaxed);
                Some(Box::new(h) as Box<dyn std::any::Any + Send + Sync>)
            }
            Err(why) => {
                COUNTS[3].fetch_add(1, Relaxed);
                note_refused(&format!("{:?}: {why}", pp.shaders));
                None
            }
        }
    });
}

/// Translator-independent identity of a console pipeline (its console shader hashes + fixed-function state), used for
/// `pipelines.used` so prewarming survives shader-translator and driver updates.
fn console_key(p: &Pipeline) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&[u8::from(p.kind == Kind::Compute)]);
    for s in &p.shaders {
        h.update(s.stage.as_bytes());
        h.update(&s.hash.to_le_bytes());
    }
    if let Some(g) = &p.graphics {
        h.update(format!("{g:?}").as_bytes());
    }
    let out = h.finalize();
    u64::from_le_bytes(out.as_bytes()[..8].try_into().unwrap())
}

/// What names a pipeline in the library: the translator and its settings, our code that makes host pipelines
/// (build.rs), the console shaders and the title's fixed-function state.
fn pipeline_name(p: &Pipeline) -> String {
    let mut h = blake3::Hasher::new();
    h.update(&crate::shader_cache::translator_id());
    h.update(env!("NOVA_PSO_CODE").as_bytes());
    h.update(&[u8::from(p.kind == Kind::Compute)]);
    for s in &p.shaders {
        h.update(s.stage.as_bytes());
        h.update(&(s.bytes.len() as u64).to_le_bytes());
        h.update(&s.bytes);
    }
    if let Some(g) = &p.graphics {
        h.update(format!("{g:?}").as_bytes());
    }
    h.finalize().to_hex().to_string()
}

fn code(t: &Translated) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: t.host.dxil.as_ptr().cast(), BytecodeLength: t.host.dxil.len() }
}

fn build(p: &Pipeline) -> Result<HostPipeline, String> {
    let g = gpu().ok_or("no host device")?;
    let find = |stage: &str| p.shaders.iter().find(|s| s.stage == stage);
    let stages: Vec<(&Arc<Shader>, D3D12_SHADER_VISIBILITY)> = match p.kind {
        Kind::Compute => vec![(find("compute").ok_or("no compute shader")?, D3D12_SHADER_VISIBILITY_ALL)],
        Kind::Graphics => {
            if find("amplification").is_some() {
                COUNTS[4].fetch_add(1, Relaxed);
                return Err("an amplification pipeline (not yet)".into());
            }
            let first = match find("mesh") {
                Some(ms) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                None => (find("vertex").ok_or("no vertex or mesh shader")?, D3D12_SHADER_VISIBILITY_VERTEX),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|s| (s, D3D12_SHADER_VISIBILITY_PIXEL)));
            v
        }
    };
    for (s, _) in &stages {
        translated(s).ok_or_else(|| format!("{s:?} does not translate"))?;
    }
    // The root signature the translated shaders' bindings define.
    let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
    let mut samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = Vec::new();
    let mut bound = Vec::new();
    for &(shader, visibility) in &stages {
        let t = &translated(shader).ok_or("translation gone")?.host;
        let mut stage =
            Stage { user_data: None, root_cbvs: Vec::new(), root_srvs: Vec::new(), root_uavs: Vec::new(), shader: shader.clone() };
        let dwords = t.user_data_dwords();
        if dwords > 0 {
            stage.user_data = Some((params.len() as u32, dwords));
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: USER_DATA_SPACE, Num32BitValues: dwords },
                },
                ShaderVisibility: visibility,
            });
        }
        for (slots, kind, out) in [
            (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &mut stage.root_cbvs),
            (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &mut stage.root_srvs),
            (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &mut stage.root_uavs),
        ] {
            for &slot in slots {
                out.push((slot, params.len() as u32));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: kind,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
        }
        let aniso_point_mip = aniso_point_mip_supported(&g.device);
        for (n, s) in t.static_samplers.iter().enumerate() {
            samplers.push(D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip) as i32),
                AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                MipLODBias: s.mip_lod_bias_for_host(),
                MaxAnisotropy: s.max_anisotropy,
                ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                MinLOD: s.min_lod,
                MaxLOD: s.max_lod,
                ShaderRegister: n as u32,
                RegisterSpace: SAMPLER_SPACE,
                ShaderVisibility: visibility,
            });
        }
        bound.push(stage);
    }
    let compute = p.kind == Kind::Compute;
    let root = root_signature(&g.device, &params, &samplers, compute).map_err(|e| format!("root signature: {e}"))?;
    let pso: ID3D12PipelineState = if compute {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: code(translated(stages[0].0).ok_or("gone")?),
            ..Default::default()
        };
        crate::library::pipeline(
            &pipeline_name(p),
            // SAFETY (both): a description of live parts.
            |l, n| unsafe { l.LoadComputePipeline(n, &desc) },
            || unsafe { g.device.CreateComputePipelineState(&desc) },
        )
        .map_err(|e| format!("compute pipeline: {e}"))?
    } else {
        graphics(g, p, &root, &stages)?
    };
    let builder = bound.iter().any(|s| translated(&s.shader).is_some_and(|t| t.builder));
    let skipped = crate::draw::is_skipped_shaders(&p.shaders) || is_water_light_skipped(&p.shaders);
    let ray_queries = if compute {
        bound.first().and_then(|s| translated(&s.shader)).map(|t| t.host.ray_queries.clone())
    } else {
        None
    };
    let interface_composite = !compute
        && bound.iter().any(|s| {
            let h = blake3::hash(&s.shader.bytes).to_hex();
            matches!(&h[..16], "0602c2384acbb3b2" | "a78d088fa55aa495")
        });
    Ok(HostPipeline { pso, root, compute, stages: bound, builder, skipped, ray_queries, interface_composite })
}

fn graphics(
    g: &crate::present::Gpu,
    p: &Pipeline,
    root: &ID3D12RootSignature,
    stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY)],
) -> Result<ID3D12PipelineState, String> {
    let s = p.graphics.as_deref().ok_or("no graphics state")?;
    let elements: Vec<D3D12_INPUT_ELEMENT_DESC> = s
        .input
        .iter()
        .map(|e| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(e.semantic.as_ptr().cast()),
            SemanticIndex: e.index,
            Format: DXGI_FORMAT(nova_d3d12x::format::pc_format(e.format) as i32),
            InputSlot: e.slot,
            AlignedByteOffset: e.offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.class as i32),
            InstanceDataStepRate: e.step,
        })
        .collect();
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: code(translated(stages[0].0).ok_or("gone")?),
        PS: stages.get(1).and_then(|(s, _)| translated(s)).map_or(D3D12_SHADER_BYTECODE::default(), code),
        SampleMask: s.sample_mask,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: if elements.is_empty() { std::ptr::null() } else { elements.as_ptr() },
            NumElements: elements.len() as u32,
        },
        IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(s.strip_cut as i32),
        // The console's own topology types, rectangles (19) and quads (32), draw as triangles on the host (Nova's
        // pipeline/host.rs; passed on raw, D3D12 refused the pipeline with E_INVALIDARG).
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE(match s.topology_type {
            19 | 32 => 3,
            t => t as i32,
        }),
        NumRenderTargets: s.targets.min(8),
        // (A depth format, as the depth views: a pipeline names no typeless one.)
        DSVFormat: DXGI_FORMAT(nova_d3d12x::format::depth_of(nova_d3d12x::format::pc_format(s.depth_format)) as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: s.samples[0].max(1), Quality: s.samples[1] },
        ..Default::default()
    };
    let targets = s.targets.min(8) as usize;
    for k in 0..8 {
        // (Formats past the count must be UNKNOWN for D3D12.)
        let f = if k < targets { nova_d3d12x::format::target_format(s.target_formats[k]) } else { 0 };
        desc.RTVFormats[k] = DXGI_FORMAT(f as i32);
    }
    // SAFETY: the kept bytes are the PC's structures (sizes checked by the core's constants).
    unsafe {
        std::ptr::copy_nonoverlapping(s.blend.as_ptr(), (&raw mut desc.BlendState).cast::<u8>(), size_of::<D3D12_BLEND_DESC>());
        std::ptr::copy_nonoverlapping(
            s.rasterizer.as_ptr(),
            (&raw mut desc.RasterizerState).cast::<u8>(),
            size_of::<D3D12_RASTERIZER_DESC>(),
        );
        std::ptr::copy_nonoverlapping(
            s.depth_stencil.as_ptr(),
            (&raw mut desc.DepthStencilState).cast::<u8>(),
            size_of::<D3D12_DEPTH_STENCIL_DESC>(),
        );
    }
    // Blending off on integer targets (the console ignores it there; D3D12 refuses the pipeline): each target its
    // own copy then, so the others keep theirs.
    let blends = |b: &D3D12_BLEND_DESC, i: usize| b.RenderTarget[if b.IndependentBlendEnable.as_bool() { i } else { 0 }].BlendEnable.as_bool();
    if (0..targets).any(|i| nova_d3d12x::format::integer(desc.RTVFormats[i].0 as u32) && blends(&desc.BlendState, i)) {
        if !desc.BlendState.IndependentBlendEnable.as_bool() {
            desc.BlendState.IndependentBlendEnable = true.into();
            desc.BlendState.RenderTarget = [desc.BlendState.RenderTarget[0]; 8];
        }
        for i in 0..targets {
            if nova_d3d12x::format::integer(desc.RTVFormats[i].0 as u32) {
                desc.BlendState.RenderTarget[i].BlendEnable = false.into();
            }
        }
    }
    // The console's rectangles (topology type 19: three corners of a rectangle each): a geometry stage completes
    // each from the three vertices (nvrt-shader rect_list_gs, as Nova's pipeline/host.rs); drawn as one triangle
    // they covered half the target.
    let rect_gs = if s.topology_type == 19 && stages[0].0.stage != "mesh" {
        let vs = &translated(stages[0].0).ok_or("gone")?.host.dxil;
        let ps = stages.get(1).and_then(|(sh, _)| translated(sh)).map(|t| &t.host.dxil[..]);
        match nvrt_shader::emit::rect_list_gs(vs, ps) {
            Ok(gs) => Some(gs),
            Err(e) => {
                note_refused(&format!("no rectangle geometry stage: {e}"));
                None
            }
        }
    } else {
        None
    };
    if let Some(gs) = &rect_gs {
        desc.GS = D3D12_SHADER_BYTECODE { pShaderBytecode: gs.as_ptr().cast(), BytecodeLength: gs.len() };
    }
    let name = pipeline_name(p);
    if stages[0].0.stage == "mesh" {
        let mut linked_buffers: Option<(HostShader, Option<HostShader>)> = None;
        let ms_host = &translated(stages[0].0).ok_or("gone")?.host;
        if nvrt_shader::emit::mesh_requires_link(&ms_host.dxil).unwrap_or(false) {
            use crate::shader_cache::{MeshLink, linked_shader};
            let linked_ps = stages
                .get(1)
                .map(|(pixel, _)| linked_shader(&pixel.bytes, MeshLink::Pixel))
                .transpose()
                .map_err(|e| format!("pixel signature link: {e}"))?;
            let pixel_dxil = linked_ps.as_ref().map(|pixel| pixel.dxil.as_slice());
            let linked_ms = linked_shader(&stages[0].0.bytes, MeshLink::Mesh(pixel_dxil))
                .map_err(|e| format!("mesh signature link: {e}"))?;
            let (ms_ref, ps_ref) = linked_buffers.insert((linked_ms, linked_ps));
            desc.VS = D3D12_SHADER_BYTECODE {
                pShaderBytecode: ms_ref.dxil.as_ptr().cast(),
                BytecodeLength: ms_ref.dxil.len(),
            };
            if let Some(shader) = ps_ref {
                desc.PS = D3D12_SHADER_BYTECODE {
                    pShaderBytecode: shader.dxil.as_ptr().cast(),
                    BytecodeLength: shader.dxil.len(),
                };
            }
        }
        return mesh(g, root, &desc, s.depth_bounds, &name).map_err(|e| format!("mesh pipeline: {e}"));
    }
    if s.depth_bounds {
        return graphics_depth_bounds(g, root, &desc, &name).map_err(|e| format!("graphics depth-bounds pipeline: {e}"));
    }
    crate::library::pipeline(
        &name,
        // SAFETY (both): a description of live parts (`elements` and the semantic names outlive the calls).
        |l, n| unsafe { l.LoadGraphicsPipeline(n, &desc) },
        || unsafe { g.device.CreateGraphicsPipelineState(&desc) },
    )
    .map_err(|e| {
        format!(
            "graphics pipeline: {e} (topology type {} as {}, targets {} {:?}, depth {} as {}, samples {:?}, inputs {}, strip cut {})",
            s.topology_type,
            desc.PrimitiveTopologyType.0,
            desc.NumRenderTargets,
            desc.RTVFormats.iter().map(|f| f.0).collect::<Vec<_>>(),
            s.depth_format,
            desc.DSVFormat.0,
            s.samples,
            elements.len(),
            s.strip_cut
        )
    })
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn aniso_point_mip_supported(device: &ID3D12Device) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: `opts` is a valid out-buffer matching `D3D12_FEATURE_D3D12_OPTIONS19`.
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS19,
                    (&raw mut opts).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS19>() as u32,
                )
                .is_ok()
                && opts.AnisoFilterWithPointMipSupported.as_bool()
        }
    })
}

/// Non-mesh graphics pipeline with `DepthBoundsTestEnable = true`, built via `CreatePipelineState` (`DEPTH_STENCIL1`).
fn graphics_depth_bounds(
    g: &crate::present::Gpu,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        gs: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    let ds = d.DepthStencilState;
    let depth = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: ds.DepthEnable,
        DepthWriteMask: ds.DepthWriteMask,
        DepthFunc: ds.DepthFunc,
        StencilEnable: ds.StencilEnable,
        StencilReadMask: ds.StencilReadMask,
        StencilWriteMask: ds.StencilWriteMask,
        FrontFace: ds.FrontFace,
        BackFace: ds.BackFace,
        DepthBoundsTestEnable: true.into(),
    };
    let mut stream = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY { RTFormats: d.RTVFormats, NumRenderTargets: d.NumRenderTargets },
        ),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<Stream>(),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    let device = g.device.cast::<ID3D12Device2>()?;
    crate::library::pipeline(
        name,
        // SAFETY (both): the stream holds whole subobjects pointing at live data.
        |l, n| unsafe { l.LoadPipeline(n, &desc) },
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A mesh pipeline: the pipeline-state stream form (no input layout), from the graphics description built for it
/// (its VS is the mesh shader). Triangle topology named (the translation makes triangle mesh shaders only; Nova's
/// pipeline/host.rs `mesh_pipeline`); DEPTH_STENCIL1 carries the depth bounds test.
fn mesh(
    g: &crate::present::Gpu,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let ds = d.DepthStencilState;
    let depth = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: ds.DepthEnable,
        DepthWriteMask: ds.DepthWriteMask,
        DepthFunc: ds.DepthFunc,
        StencilEnable: ds.StencilEnable,
        StencilReadMask: ds.StencilReadMask,
        StencilWriteMask: ds.StencilWriteMask,
        FrontFace: ds.FrontFace,
        BackFace: ds.BackFace,
        DepthBoundsTestEnable: depth_bounds.into(),
    };
    let mut stream = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY { RTFormats: d.RTVFormats, NumRenderTargets: d.NumRenderTargets },
        ),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<Stream>(),
        pPipelineStateSubobjectStream: (&raw mut stream).cast(),
    };
    let device = g.device.cast::<ID3D12Device2>()?;
    crate::library::pipeline(
        name,
        // SAFETY (both): the stream holds whole subobjects pointing at live data.
        |l, n| unsafe { l.LoadPipeline(n, &desc) },
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

const _: () = assert!(size_of::<D3D12_BLEND_DESC>() == nova_d3d12x::pipeline::BLEND_BYTES);
const _: () = assert!(size_of::<D3D12_RASTERIZER_DESC>() == nova_d3d12x::pipeline::RASTERIZER_BYTES);
const _: () = assert!(size_of::<D3D12_DEPTH_STENCIL_DESC>() == nova_d3d12x::pipeline::DEPTH_STENCIL_BYTES);

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<ID3D12RootSignature> {
    let input = if compute { D3D12_ROOT_SIGNATURE_FLAG_NONE } else { D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read before it goes.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(error.GetBufferPointer().cast::<u8>(), error.GetBufferSize());
                note_refused(&format!("root signature: {}", String::from_utf8_lossy(text)));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(test)]
mod dead_rt_tests {
    use super::{DeadRtKind, dead_rt_kind, dead_rt_skip_enabled_from_env, is_scene_input_compute};
    use std::ffi::OsStr;

    #[test]
    fn dead_rt_kind_matches_rt_compute_passes_and_protects_activate_rays() {
        assert_eq!(dead_rt_kind(b"..\0CSComputeSkinningRigidVelocity_1\0.."), Some(DeadRtKind::Skin));
        assert_eq!(dead_rt_kind(b"..\0CSGenerateHairVB_c88a8f19_Wrapped\0.."), Some(DeadRtKind::Hair));
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed\0.."),
            Some(DeadRtKind::ProbeTraceBvh)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_ShaderBinning_WithFar\0.."),
            Some(DeadRtKind::RaytraceVBuffer)
        );
        assert_eq!(dead_rt_kind(b"..\0CS_RaytracingResolve_00112233_Wrapped\0.."), Some(DeadRtKind::RaytracingResolve));

        // CRITICAL: CS_ScreenProbes_ActivateRays must NEVER be skipped.
        assert_eq!(dead_rt_kind(b"..\0CS_ScreenProbes_ActivateRays\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_ScreenProbes_ActivateRays_BVH\0.."), None);

        // Non-RT skinning and non-BVH voxel/fallback/temporal passes must NEVER match.
        assert_eq!(dead_rt_kind(b"..\0CS_PedStandardSkinning_3_00aa11bb_Wrapped\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_PosOnlyLodSkinning_01234567_Wrapped\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0computeclothSkinning\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0PS_PedSkin_0001\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_Voxels\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_Fallback\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_RaytraceVBuffer_Voxels_RayBinning\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0CS_RaytraceVBuffer_Fallback\0.."), None);
    }

    #[test]
    fn dead_rt_policy_defaults_on_and_disables_for_zero_or_rt_enabled() {
        let s = OsStr::new;
        assert!(dead_rt_skip_enabled_from_env(None, None, None, None));
        assert!(dead_rt_skip_enabled_from_env(Some(s("0")), None, None, None));
        assert!(dead_rt_skip_enabled_from_env(None, None, None, Some(s("1"))));
        assert!(!dead_rt_skip_enabled_from_env(None, None, None, Some(s("0"))));
        assert!(!dead_rt_skip_enabled_from_env(Some(s("1")), None, None, None));
        assert!(!dead_rt_skip_enabled_from_env(Some(s("1")), None, None, Some(s("1"))));
        // Both NOVA_HW_RT=1 and NVRT_HW_RT=1 must disable dead-RT skipping.
        assert!(!dead_rt_skip_enabled_from_env(None, Some(s("1")), None, None));
        assert!(!dead_rt_skip_enabled_from_env(None, Some(s("1")), None, Some(s("1"))));
        assert!(!dead_rt_skip_enabled_from_env(None, None, Some(s("1")), None));
        assert!(!dead_rt_skip_enabled_from_env(None, None, Some(s("1")), Some(s("1"))));
    }

    #[test]
    fn scene_input_compute_matches_all_seven_confirmed_hashes() {
        for h in [
            0x970c4fbb3b017c0e,
            0x068c90badc86f1fd,
            0xe4a7e088c7780ce8,
            0xebe4e53f031f5249,
            0x2cc4c197ee29e291,
            0x369cbe906ea72764,
            0x61e54e90adccaf6a,
        ] {
            assert!(is_scene_input_compute(h), "expected {h:#018x} to match");
        }
        assert!(!is_scene_input_compute(0));
        assert!(!is_scene_input_compute(0xdeadbeefcafebabe));
        assert!(!is_scene_input_compute(0x61e54e90adccaf6b));
    }
}
