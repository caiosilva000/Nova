//! Textures the title places in its own memory (CreatePlacedShaderResourceViewX: a resource description, a view
//! description and the GPU address of the memory): a host texture per address, filled by detiling the title's memory
//! ON THE GPU (never the CPU reading card memory):
//! - the layout is the console's (nvrt-formats, addrlib's algorithm): the description's layout field is
//!   0x100 | swizzle mode, 1 linear, 0 the layout library's pick (Nova's nvrt-gpu resource.rs `texture_layout`);
//! - an element's address is separable (base + row(y, z) + column(x)): per subresource the CPU builds the tables of
//!   row and column offsets with `Layout::offset`, and a compute shader (HLSL compiled at run time, D3DCompile: no
//!   DXC needed) reads the title's memory by its GPU address and writes linear rows into a staging buffer, which
//!   CopyTextureRegion puts into the host texture (block-compressed formats too: they cannot be unordered access
//!   views, but they can be copy destinations);
//! - when: at the first view of a texture, and at the next view after DirectStorage wrote pages it sits on
//!   (mem.rs `write_physical`, the one place streamed data enters title memory under the nova), from the view's most
//!   detailed level on (the smaller levels are the ones a streamed texture has first);
//! - the detiles of a submission run on the GPU in a list of their own, submitted before the title's lists
//!   (present.rs `execute`), with the textures back in COMMON after it (the title's reads promote them).
//!
//! shortcut: only textures the host does not render to (no render target, depth or unordered access flag), single
//! sampled, one plane, in a mode addressable without the GPU's pipe and bank XOR (render targets and depth use those;
//! the host renders them itself); other placed views stay null. Placed unordered access views stay null. Writes by
//! the CPU outside DirectStorage and by the GPU (copies into texture memory) do not detile again yet.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Instant;

use nova_d3d12x::resource::ResourceDesc;
use nvrt_formats::texture::{Dimension, Layout, Swizzle, Texture, TextureDesc};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::present::gpu;

/// Host textures made, placed views made, placed views left null (not a texture this handles), detiles queued,
/// detiles run on the GPU, bytes detiled, detiles left out (memory the GPU cannot read, or past it), textures
/// replaced by another at their address.
pub static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

// ---------- writes into title memory ----------

/// Every DirectStorage / CPU-mirror write numbered, and the last one into each physical page.
static WRITES: AtomicU64 = AtomicU64::new(0);
static PAGE_WRITE: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// Reverse index: physical page â†’ addresses of live `Placed` textures backed by that page.
static PAGE_TO_TEX: Mutex<Option<HashMap<u64, Vec<u64>>>> = Mutex::new(None);
/// Live placed texture count and total layout bytes currently held in `TEXTURES`.
static LIVE_COUNT: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
pub static EVICT_OVERLAP: AtomicU64 = AtomicU64::new(0);
pub static EVICT_UNMAP: AtomicU64 = AtomicU64::new(0);
pub static EVICT_VRAM: AtomicU64 = AtomicU64::new(0);
pub static LOW_MIP_TRIMMED: AtomicU64 = AtomicU64::new(0);
static PRESSURE_MIP_BIAS: AtomicU32 = AtomicU32::new(0);
static LAST_PRESSURE_CHECK_MS: AtomicU64 = AtomicU64::new(0);

/// Returns the current VRAM-pressure mip bias (`0`, `1`, or `2`).
pub fn pressure_mip_bias() -> u32 {
    PRESSURE_MIP_BIAS.load(Relaxed)
}

fn low_mip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("NOVA_LOW_MIP").is_ok_and(|v| v == "0"))
}

/// Computes the next VRAM-pressure mip bias with hysteresis:
/// - `>= 93%`: bias 2 (`base_mip + 2`)
/// - `>= 85%`: at least bias 1 (`base_mip + 1`; stays at 2 if already 2)
/// - `< 70%`: returns to 0 (full resolution)
/// - `70..85%`: holds 1 if at 1, steps down 2 -> 1, stays 0 if at 0.
fn next_mip_bias(current_bias: u32, budget: u64, used: u64) -> u32 {
    if budget == 0 {
        return 0;
    }
    let pct = ((u128::from(used) * 100) / u128::from(budget)) as u64;
    if pct >= 93 {
        2
    } else if pct >= 85 {
        current_bias.max(1)
    } else if pct < 70 {
        0
    } else {
        current_bias.min(1)
    }
}

fn update_mip_bias(budget: u64, used: u64) -> u32 {
    if !low_mip_on() {
        PRESSURE_MIP_BIAS.store(0, Relaxed);
        return 0;
    }
    let prev = PRESSURE_MIP_BIAS.load(Relaxed);
    let next = next_mip_bias(prev, budget, used);
    if next != prev {
        PRESSURE_MIP_BIAS.store(next, Relaxed);
        tracing::warn!(
            target: "nova",
            prev_bias = prev,
            new_bias = next,
            local_used_mb = used >> 20,
            local_budget_mb = budget >> 20,
            "nova textures: VRAM pressure mip bias changed"
        );
    }
    next
}

fn current_mip_bias() -> u32 {
    if !low_mip_on() {
        return 0;
    }
    let now = now_ms();
    let last = LAST_PRESSURE_CHECK_MS.load(Relaxed);
    if now.saturating_sub(last) >= 250
        && LAST_PRESSURE_CHECK_MS.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
        && let Some((local_used, local_budget, _, _)) = gpu().and_then(|g| g.vram_info())
    {
        return update_mip_bias(local_budget, local_used);
    }
    PRESSURE_MIP_BIAS.load(Relaxed)
}

fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Tiered idle timeout (ms) and byte target to free given live DXGI VRAM budget and current usage:
/// - <= 8.5 GiB budget (8 GB cards): start evicting at 78% (3 s idle, target 75%), escalate at 88% (1.5 s, target 70%).
/// - 8.5-12 GiB budget (10 GB cards): 85% (5 s, target 80%), escalate at 93% (3 s, target 84%).
/// - >= 12 GiB budget (12/16/24 GB cards): 88% (30 s idle, target 82%), escalate at 94% (5 s, target 85%);
///   pressure-based low-mip (`next_mip_bias`) handles 85-93% pressure softly before evicting recent textures.
fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const TIER_8G_MAX: u64 = (8 << 30) + (512 << 20);
    const TIER_12G_MIN: u64 = 12 << 30;
    if budget == 0 {
        return (5_000, u64::MAX);
    }
    let share = |percent: u64| budget / 100 * percent;
    let (warn_pct, crit_pct, warn_target, crit_target, idle_ms, short_ms) = if budget <= TIER_8G_MAX {
        (78, 88, 75, 70, 3_000, 1_500)
    } else if budget < TIER_12G_MIN {
        (85, 93, 80, 84, 5_000, 3_000)
    } else {
        (88, 94, 82, 85, 30_000, 5_000)
    };
    if used < share(warn_pct) {
        (KEPT_MS, u64::MAX)
    } else if used < share(crit_pct) {
        (idle_ms, used.saturating_sub(share(warn_target)))
    } else {
        (short_ms, used.saturating_sub(share(crit_target)))
    }
}

/// Evicts least-recently-used idle placed textures when DXGI reports local VRAM pressure.
/// Updates pressure-based low-mip bias first so high-VRAM pressure trims top mips of new large multi-mip textures
/// before resorting to nullifying SRVs. Nullifies any descriptor heap SRVs referencing evicted addresses before
/// deferring `ID3D12Resource` drops via `after_gpu`, so the GPU can never page-fault on a freed texture.
pub fn evict_vram_budget() {
    let Some(g) = gpu() else {
        return;
    };
    let Some((local_used, local_budget, _shared_used, _shared_budget)) = g.vram_info() else {
        return;
    };
    let now = now_ms();
    LAST_PRESSURE_CHECK_MS.store(now, Relaxed);
    let _ = update_mip_bias(local_budget, local_used);
    if !evict_on() || !vram_evict_on() {
        return;
    }
    let (mut idle_ms, target_bytes) = vram_keep(local_budget, local_used);
    // On >= 12 GiB cards when placed textures are a minor share of VRAM (< 1/3 of budget) and pressure is not yet
    // critical (< 94%), only evict truly stale textures (60 s+) instead of evicting recently-used world textures.
    const TIER_12G_MIN: u64 = 12 << 30;
    if local_budget >= TIER_12G_MIN
        && local_used < local_budget / 100 * 94
        && LIVE_BYTES.load(Relaxed) < local_budget / 3
    {
        idle_ms = idle_ms.max(60_000);
    }
    let watched: std::collections::HashSet<u64> =
        CPU_WATCHED.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect();
    // Protect textures currently bound in any shader-visible descriptor heap (bindless world textures never
    // re-call `view()` and would turn permanently black if nullified while still referenced by shaders).
    let live_bound = crate::descriptor::live_visible_addrs();
    let mut dropped: Vec<ID3D12Resource> = Vec::new();
    let mut evicted_addrs: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut freed_bytes: u64 = 0;
    {
        let mut guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(all) = guard.as_mut() else {
            return;
        };
        let mut candidates: Vec<(u64, u64, u64)> = all
            .iter()
            .filter_map(|(&addr, p)| {
                // Keep small textures, watched CPU textures, live shader-visible bindless textures, and single-mip
                // 2D textures (UI, fonts, loading screens, video planes) from VRAM-budget eviction.
                if p.vram_bytes < (256 << 10)
                    || watched.contains(&addr)
                    || live_bound.contains(&addr)
                    || (p.mips <= 1 && p.slices <= 1 && idle_ms < 600_000)
                {
                    return None;
                }
                (now.saturating_sub(p.last_used_ms) >= idle_ms).then_some((p.last_used_ms, addr, p.vram_bytes))
            })
            .collect();
        // Never stall the GPU (`g.wait_for`) to free a trivial amount (< 16 MiB) of unreferenced textures.
        let avail_bytes: u64 = candidates.iter().map(|c| c.2).sum();
        if candidates.is_empty() || avail_bytes < (16 << 20) {
            return;
        }
        // Truly stale and largest textures first (10 s idle buckets, largest VRAM bytes first within each bucket)
        // so we free the target budget by evicting far fewer textures.
        candidates.sort_unstable_by(|a, b| {
            let bucket_a = now.saturating_sub(a.0) / 10_000;
            let bucket_b = now.saturating_sub(b.0) / 10_000;
            bucket_b.cmp(&bucket_a).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0))
        });
        let cap_bytes = if target_bytes == u64::MAX { 256 << 20 } else { target_bytes.min(512 << 20) };
        for (_, addr, _) in candidates {
            if freed_bytes >= cap_bytes || dropped.len() >= 512 {
                break;
            }
            if let Some(old) = all.remove(&addr) {
                LIVE_COUNT.fetch_sub(1, Relaxed);
                LIVE_BYTES.fetch_sub(old.vram_bytes, Relaxed);
                EVICT_VRAM.fetch_add(1, Relaxed);
                freed_bytes += old.vram_bytes;
                unregister_pages(addr, &old.pages);
                evicted_addrs.insert(addr);
                dropped.push(old.texture);
            }
        }
    }
    if !evicted_addrs.is_empty() {
        tracing::warn!(
            target: "nova",
            evicted = evicted_addrs.len(),
            freed_mb = freed_bytes >> 20,
            local_used_mb = local_used >> 20,
            local_budget_mb = local_budget >> 20,
            idle_ms,
            "nova textures: VRAM budget eviction fired"
        );
        // Wait for in-flight GPU work before overwriting live shader-visible descriptor heap slots with null SRVs.
        g.wait_for(g.submitted());
        crate::descriptor::nullify_placed_addrs(&evicted_addrs);
    }
    if !dropped.is_empty() {
        let keep = Keep(dropped);
        crate::present::after_gpu(Box::new(move || drop(keep)));
    }
}
/// Detile pool reuse hits, pool buffer allocations, already-detiled mips skipped, and live pool bytes/slots.
pub static DETILE_POOL_HITS: AtomicU64 = AtomicU64::new(0);
pub static DETILE_POOL_ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static DETILE_MIPS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static DETILE_POOL_BYTES: AtomicU64 = AtomicU64::new(0);
static DETILE_POOL_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Returns `(detile_slot_count, detile_pool_mb)` currently resident in `LISTS` staging + table buffers.
pub fn detile_pool_stats() -> (u64, u64) {
    (DETILE_POOL_SLOTS.load(Relaxed), DETILE_POOL_BYTES.load(Relaxed) >> 20)
}

fn evict_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("NOVA_EVICT").is_ok_and(|v| v == "0"))
}

fn vram_evict_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Default OFF: opt-in (`NOVA_VRAM_EVICT=1`) for 8 GiB cards so 16 GiB cards never stall the GPU
    // with `g.wait_for` or permanently black-out cutscene textures by nullifying staging descriptors.
    *ON.get_or_init(|| std::env::var("NOVA_VRAM_EVICT").is_ok_and(|v| v == "1"))
}

pub fn live_stats() -> (u64, u64) {
    (LIVE_COUNT.load(Relaxed), LIVE_BYTES.load(Relaxed) >> 20)
}

/// Returns the host texture managed by `placed` at `address`, if one exists (so `present::texture_of` reuses it
/// instead of creating an empty duplicate host texture).
pub fn texture_at(address: u64) -> Option<ID3D12Resource> {
    if address == 0 {
        return None;
    }
    TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|all| all.get(&address).map(|p| p.texture.clone()))
}

/// Evicts any live placed textures whose starting address falls inside an unmapped GPU-only (`V`) range
/// (`XMemMapPhysicalPages(..., None)` or `CopyPageMappingsBatchX(NULL_PAGES)`). Resources are dropped after the GPU
/// finishes all already-submitted lists (`after_gpu`).
pub fn unmap_range(start: u64, len: u64) {
    if !evict_on() || len == 0 {
        return;
    }
    let end = start.saturating_add(len);
    let mut dropped: Vec<ID3D12Resource> = Vec::new();
    {
        let mut all = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(all) = all.as_mut() else {
            return;
        };
        let keys: Vec<u64> = all.range(start..end).map(|(&k, _)| k).collect();
        if keys.is_empty() {
            return;
        }
        for k in keys {
            if let Some(old) = all.remove(&k) {
                LIVE_COUNT.fetch_sub(1, Relaxed);
                LIVE_BYTES.fetch_sub(old.vram_bytes, Relaxed);
                EVICT_UNMAP.fetch_add(1, Relaxed);
                unregister_pages(k, &old.pages);
                dropped.push(old.texture);
            }
        }
    }
    if !dropped.is_empty() {
        let keep = Keep(dropped);
        crate::present::after_gpu(Box::new(move || drop(keep)));
    }
}

fn register_pages(addr: u64, pages: &[u64]) {
    if pages.is_empty() {
        return;
    }
    let mut m = PAGE_TO_TEX.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(HashMap::new);
    for &p in pages {
        let v = m.entry(p).or_default();
        if !v.contains(&addr) {
            v.push(addr);
        }
    }
}

fn unregister_pages(addr: u64, pages: &[u64]) {
    if pages.is_empty() {
        return;
    }
    let mut m = PAGE_TO_TEX.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = m.as_mut() {
        for &p in pages {
            if let Some(v) = m.get_mut(&p) {
                v.retain(|&a| a != addr);
                if v.is_empty() {
                    m.remove(&p);
                }
            }
        }
    }
}

/// DirectStorage or CPU mirror refresh wrote `pages` (mem.rs). Marks pages dirty and immediately re-queues detiles
/// for any already-viewed placed textures backed by those pages (so Bink video planes and streamed textures in `V`
/// update even when the title reuses the same SRV without recreating it).
pub fn pages_written(pages: &[u64]) {
    let n = WRITES.fetch_add(1, Relaxed) + 1;
    {
        let mut m = PAGE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        let m = m.get_or_insert_with(HashMap::new);
        for &p in pages {
            m.insert(p, n);
        }
    }
    // Collect any live placed textures backed by these pages (drop PAGE_TO_TEX before locking TEXTURES).
    let mut affected: Vec<u64> = Vec::new();
    {
        let m = PAGE_TO_TEX.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = m.as_ref() {
            for &p in pages {
                if let Some(addrs) = m.get(&p) {
                    affected.extend_from_slice(addrs);
                }
            }
        }
    }
    if affected.is_empty() {
        return;
    }
    affected.sort_unstable();
    affected.dedup();
    let mut all = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(all) = all.as_mut() else {
        return;
    };
    for addr in affected {
        if let Some(p) = all.get_mut(&addr)
            && p.mips == 1
            && p.slices == 1
            && p.layout.size <= (16 << 20)
            && p.detiled_from < u32::MAX
            && p.detiled_after < n
            && queue(p, 0)
        {
            p.detiled_after = n;
        }
    }
}

/// The last write into any of `pages`.
fn last_write(pages: &[u64]) -> u64 {
    let m = PAGE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    m.as_ref().map_or(0, |m| pages.iter().filter_map(|p| m.get(p)).copied().max().unwrap_or(0))
}

// ---------- the textures ----------

/// Result of trying to create a placed texture SRV via [`view`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewResult {
    /// Not a texture handled by `placed`.
    Unhandled,
    /// Host SRV created. `track_address` is `Some(address)` when this texture is eligible for per-submission
    /// source-currency checks (single-mip, single-slice, <= 16 MiB).
    Made { track_address: Option<u64> },
}

/// Per-texture source-currency and conversion-ordering state shared by live `Placed` textures and unit tests.
#[derive(Clone, Debug, Default)]
struct SourceTrack {
    /// Ordered 64 KiB physical page slots covering `address..address + size` (preserving unmapped holes).
    mapped_pages: Vec<Option<u64>>,
    /// `mem::mapping_epoch()` when `mapped_pages` and `cpu_backed` were last resolved.
    mapping_epoch: u64,
    /// True when the texture currently has CPU-updatable backing (CPU-RAM mirrors or CPU-only RAM).
    cpu_backed: bool,
    /// Full-page 128-bit digests of the mirrored pages last *successfully submitted* for detile.
    page_hashes: Vec<Option<u128>>,
    /// Full 128-bit digest of CPU-only RAM last *successfully submitted* for detile.
    cpu_content_hash: Option<u128>,
    /// Fence value of the last successfully submitted detile reading/writing this texture.
    last_detile_fence: u64,
    /// Consecutive urgent-submit checks that found no byte change.
    stable_checks: u32,
    /// `present::PRESENT_FRAME` value when this texture was last full-checked (`u64::MAX` = never).
    last_checked_frame: u64,
    /// Frame number until which this texture stays hot (checked on every submission).
    hot_until_frame: u64,
}

impl SourceTrack {
    fn new(mapped_pages: Vec<Option<u64>>, mapping_epoch: u64, cpu_backed: bool) -> Self {
        let cur_frame = crate::present::PRESENT_FRAME.load(Relaxed);
        Self {
            mapped_pages,
            mapping_epoch,
            cpu_backed,
            page_hashes: Vec::new(),
            cpu_content_hash: None,
            last_detile_fence: 0,
            stable_checks: 0,
            last_checked_frame: u64::MAX,
            hot_until_frame: cur_frame.saturating_add(120),
        }
    }

    /// Re-resolves the ordered physical page list when `cur_epoch` advanced. Returns `true` if the ordered mapping
    /// changed (including middle-page replacements or holes), invalidating cached conversion digests.
    fn refresh_mapping(&mut self, cur_epoch: u64, resolve: impl FnOnce() -> (Vec<Option<u64>>, bool)) -> bool {
        if self.mapping_epoch == cur_epoch {
            return false;
        }
        let (new_mapped, cpu_backed) = resolve();
        self.mapping_epoch = cur_epoch;
        self.cpu_backed = cpu_backed;
        if new_mapped != self.mapped_pages {
            self.mapped_pages = new_mapped;
            self.page_hashes.clear();
            self.cpu_content_hash = None;
            self.stable_checks = 0;
            self.last_checked_frame = u64::MAX;
            self.hot_until_frame = crate::present::PRESENT_FRAME.load(Relaxed).saturating_add(120);
            true
        } else {
            false
        }
    }

    /// Returns `true` when this texture has proven static (cold) and does not need a full-page hash on this
    /// submission. Newly created, remapped, or recently modified textures (video frames, active UI/font sheets)
    /// stay hot and are checked on every submission; cold static textures are re-verified once every `cold_interval`
    /// frames (staggered by `addr`, at most once per frame).
    fn should_skip_cold_check(&self, addr: u64, cur_frame: u64, detiled_from: u32, cold_interval: u64) -> bool {
        if cold_interval == 0
            || detiled_from == u32::MAX
            || self.page_hashes.len() != self.mapped_pages.len()
            || self.stable_checks < 32
            || cur_frame < self.hot_until_frame
        {
            return false;
        }
        if self.last_checked_frame == cur_frame {
            return true;
        }
        if self.last_checked_frame != u64::MAX && cur_frame.saturating_sub(self.last_checked_frame) < cold_interval {
            return true;
        }
        // Stagger the first cold check across frames so cold textures don't bunch up on one frame.
        if self.last_checked_frame == u64::MAX {
            let phase = (addr >> 12) % cold_interval;
            if cur_frame % cold_interval != phase {
                return true;
            }
        }
        false
    }

    fn note_unchanged(&mut self, cur_frame: u64) {
        self.stable_checks = self.stable_checks.saturating_add(1);
        self.last_checked_frame = cur_frame;
    }

    fn needs_mirror_detile(&self, sync_changed: bool, mapping_changed: bool, detiled_from: u32) -> bool {
        sync_changed || mapping_changed || detiled_from == u32::MAX || self.page_hashes.len() != self.mapped_pages.len()
    }

    fn needs_cpu_detile(&self, now_hash: u128, mapping_changed: bool, detiled_from: u32) -> bool {
        self.cpu_content_hash != Some(now_hash) || mapping_changed || detiled_from == u32::MAX
    }

    /// Commits a generation only after its detile command list was actually submitted and signaled at `fence`.
    fn commit_submit(&mut self, fence: u64, page_hashes: Option<Vec<Option<u128>>>, cpu_content_hash: Option<u128>) {
        self.last_detile_fence = self.last_detile_fence.max(fence);
        if let Some(h) = page_hashes {
            self.page_hashes = h;
        }
        if let Some(h) = cpu_content_hash {
            self.cpu_content_hash = Some(h);
        }
        self.stable_checks = 0;
        self.last_checked_frame = u64::MAX;
        self.hot_until_frame = crate::present::PRESENT_FRAME.load(Relaxed).saturating_add(120);
    }
}

/// Maximum background detile jobs admitted per submission so thousands of tiny queued textures
/// cannot spike `prepare_ms` or `background sync_ms` in a single ExecuteCommandLists call.
const MAX_BG_JOBS_PER_SUBMIT: usize = 64;
/// Default per-submission wall-clock budget for background detile sync (ms), overridable via `NOVA_DETILE_BG_MS`.
const DEFAULT_DETILE_BG_MS: f64 = 2.5;

fn parse_bg_budget_ns(raw: Option<&str>) -> u64 {
    let ms = raw
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|&v| v.is_finite() && v >= 0.0)
        .unwrap_or(DEFAULT_DETILE_BG_MS)
        .min(1000.0);
    (ms * 1_000_000.0) as u64
}

fn detile_bg_budget_ns() -> u64 {
    static BUDGET_NS: OnceLock<u64> = OnceLock::new();
    *BUDGET_NS.get_or_init(|| parse_bg_budget_ns(std::env::var("NOVA_DETILE_BG_MS").ok().as_deref()))
}

/// Returns `true` when another background detile job should be deferred to a later submission
/// because the per-submission background wall-clock budget has been exhausted.
/// Always allows at least one background job when no urgent jobs ran so large textures never starve.
fn should_defer_bg_job(elapsed_ns: u64, budget_ns: u64, bg_admitted: usize, has_urgent: bool) -> bool {
    if budget_ns == 0 {
        return has_urgent || bg_admitted > 0;
    }
    elapsed_ns >= budget_ns && (has_urgent || bg_admitted > 0)
}

/// Schedules urgent submission-required detile jobs ahead of the background `pending` queue so consuming draws never
/// starve behind the staging budget, while deduplicating any stale pending job targeting the same host texture
/// and capping background jobs per submission to `max_bg_jobs`.
fn select_batch<T>(
    pending: &mut Vec<T>,
    urgent: Vec<T>,
    budget: u64,
    max_bg_jobs: usize,
    staging_of: impl Fn(&T) -> u64,
    key_of: impl Fn(&T) -> usize,
) -> Vec<T> {
    let mut batch: Vec<T> = Vec::with_capacity(urgent.len() + max_bg_jobs.min(pending.len()));
    let mut urgent_pos: HashMap<usize, usize> = HashMap::with_capacity(urgent.len());
    for job in urgent {
        let key = key_of(&job);
        if let Some(&pos) = urgent_pos.get(&key) {
            batch[pos] = job;
        } else {
            urgent_pos.insert(key, batch.len());
            batch.push(job);
        }
    }
    if !urgent_pos.is_empty() {
        pending.retain(|j| !urgent_pos.contains_key(&key_of(j)));
    }
    if pending.is_empty() || max_bg_jobs == 0 {
        return batch;
    }
    let urgent_bytes: u64 = batch.iter().map(&staging_of).sum();
    let remaining_budget = budget.saturating_sub(urgent_bytes);
    let mut bytes = 0u64;
    let take_normal = if batch.is_empty() {
        pending
            .iter()
            .take(max_bg_jobs)
            .take_while(|j| {
                bytes += staging_of(j);
                bytes <= budget
            })
            .count()
            .max(1)
            .min(pending.len())
    } else {
        pending
            .iter()
            .take(max_bg_jobs)
            .take_while(|j| {
                bytes += staging_of(j);
                bytes <= remaining_budget
            })
            .count()
    };
    batch.extend(pending.drain(..take_normal));
    batch
}

struct Placed {
    desc: [u8; 56],
    texture: ID3D12Resource,
    /// The host texture's format (a typeless family's, when it has one).
    format: u32,
    /// First console mip present in the host texture (`0` = full mip chain; `> 0` = top unstreamed mips trimmed).
    base_mip: u32,
    /// Actual VRAM bytes allocated by the host texture (for `LIVE_BYTES`).
    vram_bytes: u64,
    mips: u32,
    /// Array slices (1 for 3D).
    slices: u32,
    three_d: bool,
    layout: Layout,
    /// The title's memory, its physical pages (those mapped when the texture was made or last remapped).
    address: u64,
    pages: Vec<u64>,
    /// The write it was last detiled after, and from which level (u32::MAX: never).
    detiled_after: u64,
    detiled_from: u32,
    /// Sampled content hash of CPU-writable placed textures (video Y/UV, UI/fonts) so CPU updates re-detile.
    cpu_hash: u64,
    /// Per-submission source-currency tracking (ordered mapping, full-page hashes, last detile fence).
    track: SourceTrack,
    /// Last timestamp (`now_ms()`) this texture was viewed or updated, for LRU VRAM budget eviction.
    last_used_ms: u64,
}

impl Placed {
    fn is_dynamic_candidate(&self) -> bool {
        self.mips == 1 && self.slices == 1 && self.layout.size <= (16 << 20)
    }
}

/// Full 128-bit content hash over `address..address + len` for CPU-only RAM placed textures (`gpu_address == None`).
fn full_cpu_hash(address: u64, len: u64) -> Option<u128> {
    if len == 0 || len > (16 << 20) || !nova_d3d12x::device::backend().cpu_reaches(address, len) {
        return None;
    }
    // SAFETY: `cpu_reaches(address, len)` checked above.
    let slice = unsafe { std::slice::from_raw_parts(address as *const u8, len as usize) };
    let mut h = crate::mem::FullHasher::new();
    h.update(slice);
    Some(h.finish())
}

/// Fast sampled hash (~64 qwords spread across `len` bytes) of CPU-readable title memory to detect CPU texture writes
/// (decoded video frames, UI/menu atlases) without scanning megabytes every view.
fn sample_hash(address: u64, len: u64) -> Option<u64> {
    if len == 0 || len > (16 << 20) || !nova_d3d12x::device::backend().cpu_reaches(address, len) {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    // Only sample densely when the texture lives in CPU-cached RAM (not WC/ReBAR VRAM, where CPU reads are ~100x slower).
    let step = if crate::mem::gpu_address(address).is_none() && len <= (4 << 20) {
        512
    } else {
        (len / 64).max(8)
    };
    let mut off = 0u64;
    // SAFETY: `cpu_reaches(address, len)` checked above.
    unsafe {
        while off + 8 <= len {
            let w = (address.wrapping_add(off) as *const u64).read_unaligned();
            h = (h ^ w).wrapping_mul(0x0000_0100_0000_01b3);
            off += step;
        }
        if len >= 8 {
            let last = (address.wrapping_add(len - 8) as *const u64).read_unaligned();
            h = (h ^ last).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    Some(h)
}

// SAFETY: D3D12 objects are free-threaded; used under the map's lock.
unsafe impl Send for Placed {}

static TEXTURES: Mutex<Option<BTreeMap<u64, Placed>>> = Mutex::new(None);
/// Addresses of single-mip, CPU-reachable placed textures (e.g. Bink video planes) watched once per frame for CPU
/// rewrites even when the title never re-creates their SRV.
static CPU_WATCHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Minimum interval between periodic CPU/font texture watch sweeps (4 Hz) so multi-megabyte font sheets
/// and large `CPU_WATCHED` lists do not stall every frame.
const TEX_WATCH_INTERVAL_MS: u64 = 250;
/// Maximum wall-clock budget per periodic CPU/font texture watch sweep.
const TEX_WATCH_BUDGET_NS: u64 = 1_500_000;

/// Returns `true` and advances `last_ms` when at least `interval_ms` have elapsed since the previous sweep.
fn should_run_throttled(last_ms: &AtomicU64, now_ms: u64, interval_ms: u64) -> bool {
    let prev = last_ms.load(Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < interval_ms {
        return false;
    }
    last_ms.compare_exchange(prev, now_ms.max(1), Relaxed, Relaxed).is_ok()
}

/// Checks watched CPU-reachable single-mip placed textures at most every `TEX_WATCH_INTERVAL_MS` (4 Hz) with a
/// per-sweep wall-clock budget and round-robin cursor, re-queuing detiles when their sampled content hash changes.
/// Active textures drawn in a command list are already synced immediately by `prepare_urgent_jobs`.
pub fn refresh_cpu_textures() {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    if !should_run_throttled(&LAST_MS, now_ms(), TEX_WATCH_INTERVAL_MS) {
        return;
    }
    let addrs: Vec<u64> = CPU_WATCHED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if addrs.is_empty() {
        return;
    }
    static CURSOR: AtomicU64 = AtomicU64::new(0);
    let len = addrs.len();
    let start = (CURSOR.load(Relaxed) as usize) % len;
    let mut dead: Vec<u64> = Vec::new();
    let mut to_hash: Vec<(u64, u64, u64)> = Vec::with_capacity(len.min(256));
    {
        let guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(all) = guard.as_ref() else {
            return;
        };
        let batch_limit = len.min(256);
        for offset in 0..batch_limit {
            let addr = addrs[(start + offset) % len];
            match all.get(&addr) {
                Some(p) => to_hash.push((addr, p.layout.size, p.cpu_hash)),
                None => dead.push(addr),
            }
        }
    }
    // Hash outside `TEXTURES` lock under a strict wall-clock budget so worker threads never stall.
    let started = Instant::now();
    let mut checked = 0usize;
    let mut changed: Vec<(u64, u64)> = Vec::new();
    for (addr, size, prev_hash) in to_hash {
        if checked > 0 && elapsed_ns(started) >= TEX_WATCH_BUDGET_NS {
            break;
        }
        checked += 1;
        if let Some(h) = sample_hash(addr, size)
            && h != prev_hash
        {
            changed.push((addr, h));
        }
    }
    let advanced = (checked + dead.len()).max(1);
    CURSOR.store(((start + advanced) % len) as u64, Relaxed);
    if !changed.is_empty() {
        let mut guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(all) = guard.as_mut() {
            let writes = WRITES.load(Relaxed);
            for (addr, h) in changed {
                if let Some(p) = all.get_mut(&addr)
                    && h != p.cpu_hash
                    && queue(p, 0)
                {
                    p.detiled_from = 0;
                    p.detiled_after = writes;
                    p.cpu_hash = h;
                }
            }
        }
    }
    if !dead.is_empty() {
        let mut w = CPU_WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        w.retain(|a| !dead.contains(a));
    }
}

// ---------- font sheets (diagnosis) ----------

/// Placed textures that look like font sheets (one 8-bit channel or BC4, 256 texels or more on a side): hashed in
/// full every 30 submissions; one that changed since its detile is said (once) and detiled again. Finds glyphs the
/// CPU writes into a sheet after Nova detiled it (the short lowercase letters missing from the menus).
static FONTS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// [sheets watched, found changed, CPU microseconds hashing].
pub static FONT_WATCH: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn layout_size_of(p: Option<&Placed>) -> u64 {
    p.map_or(0, |p| p.layout.size)
}

fn full_hash(address: u64, len: u64) -> Option<u64> {
    if len < 8 || len > (64 << 20) || !nova_d3d12x::device::backend().cpu_reaches(address, len) {
        return None;
    }
    let step = if crate::mem::gpu_address(address).is_some() && len > 65536 { 256 } else { 8 };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    // SAFETY: `cpu_reaches(address, len)` checked above.
    unsafe {
        let mut off = 0u64;
        while off + 8 <= len {
            h = (h ^ (address.wrapping_add(off) as *const u64).read_unaligned()).wrapping_mul(0x0000_0100_0000_01b3);
            off += step;
        }
    }
    Some(h)
}

fn font_candidate(address: u64, d: &ResourceDesc, size: u64) {
    let f = nova_d3d12x::format::pc_format(d.format);
    // Any single-level sheet of 512 x 512 or more and at most 8 MiB (atlases have one level; the format of this
    // title's font pages is not known: the first filter, one-channel formats only, found none), 32 at most.
    // Narrowed to A8 (65) after the wide watch found the font pages there (run-20261201-110711).
    if f != 65 || d.mip_levels > 1 || d.width < 512 || d.height < 512 || size > (8 << 20) || d.dimension != 3 {
        return;
    }
    if FONTS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.len() >= 32 || m.contains_key(&address)) {
        return;
    }
    let Some(h) = full_hash(address, size) else {
        return;
    };
    let n = FONT_WATCH[0].fetch_add(1, Relaxed);
    if n < 60 {
        tracing::warn!(
            target: "nova",
            address = format_args!("{address:#x}"),
            width = d.width,
            height = d.height,
            array = d.depth_or_array_size,
            mips = d.mip_levels,
            format = f,
            layout = format_args!("{:#x}", d.layout),
            bytes = size,
            sixteenths = ?bands(address, size),
            "nova textures: font-like sheet watched"
        );
    }
    FONTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(address, h);
}

/// NOVA_SLOT_TRACE=index,index: views the title writes at these slots of its view heap are logged (what they are and,
/// for placed textures, how much of each sixteenth of their title memory is not zero), and their memory is looked at
/// again every 30 submissions, logged when that changes. For the menu font page (title slot 851,323 in a capture).
pub fn slot_traced(index: u32) -> bool {
    static SLOTS: OnceLock<Vec<u32>> = OnceLock::new();
    SLOTS
        .get_or_init(|| {
            std::env::var("NOVA_SLOT_TRACE")
                .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
                .unwrap_or_default()
        })
        .contains(&index)
}

/// Traced textures: (slot, address, bytes, the last sixteenths seen).
static TRACED: Mutex<Vec<(u32, u64, u64, Vec<u16>)>> = Mutex::new(Vec::new());

/// Per mille of not-zero 8-byte words in each sixteenth of `address..address + len` (None: the CPU cannot see it).
fn bands(address: u64, len: u64) -> Option<Vec<u16>> {
    if len < 128 || len > (256 << 20) || !nova_d3d12x::device::backend().cpu_reaches(address, len) {
        return None;
    }
    let words = len / 8;
    let per = words / 16;
    let mut out = Vec::with_capacity(16);
    for b in 0..16u64 {
        let mut nz = 0u64;
        for w in 0..per {
            // SAFETY: `cpu_reaches(address, len)` checked above; inside the range.
            let v = unsafe { (address.wrapping_add((b * per + w) * 8) as *const u64).read_unaligned() };
            nz += u64::from(v != 0);
        }
        out.push((nz * 1000 / per.max(1)) as u16);
    }
    Some(out)
}

/// A view written at a traced slot (descriptor.rs `written`).
pub fn trace_slot(index: u32, v: &nova_d3d12x::view::View) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) >= 40 {
        return;
    }
    let nova_d3d12x::view::View::PlacedResource { resource, desc } = v else {
        tracing::warn!(target: "nova", index, view = ?v, "nova slot trace: not a placed texture");
        return;
    };
    // SAFETY: 56 bytes in the description's layout.
    let d: ResourceDesc = unsafe { resource.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let address = u64::from_le_bytes(desc[40..48].try_into().unwrap());
    let view_format = u32::from_le_bytes(desc[48..52].try_into().unwrap());
    let size = layout_of(&d).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0);
    let known = TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|a| a.get(&address).map(|p| (p.detiled_from, p.pages.len())));
    let b = bands(address, size);
    tracing::warn!(
        target: "nova",
        index,
        address = format_args!("{address:#x}"),
        width = d.width,
        height = d.height,
        array = d.depth_or_array_size,
        mips = d.mip_levels,
        format = nova_d3d12x::format::pc_format(d.format),
        view_format,
        layout = format_args!("{:#x}", d.layout),
        flags = format_args!("{:#x}", d.flags),
        bytes = size,
        ?known,
        sixteenths = ?b,
        "nova slot trace: placed texture"
    );
    if let Some(b) = b {
        let mut t = TRACED.lock().unwrap_or_else(|e| e.into_inner());
        t.retain(|e| e.0 != index);
        t.push((index, address, size, b));
    }
}

/// A view copied into a traced slot (descriptor.rs `copied`): the texture Nova knows at its title address.
pub fn trace_address(index: u32, address: u64) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) >= 40 {
        return;
    }
    let found = TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|a| {
        a.get(&address).map(|p| {
            // SAFETY: 56 bytes in the description's layout.
            let d: ResourceDesc = unsafe { p.desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            (d, p.layout.size, p.detiled_from, p.pages.len())
        })
    });
    let Some((d, size, detiled_from, pages)) = found else {
        tracing::warn!(target: "nova", index, address = format_args!("{address:#x}"), "nova slot trace: copied view, no placed texture at its address");
        return;
    };
    let b = bands(address, size);
    tracing::warn!(
        target: "nova",
        index,
        address = format_args!("{address:#x}"),
        width = d.width,
        height = d.height,
        array = d.depth_or_array_size,
        mips = d.mip_levels,
        format = nova_d3d12x::format::pc_format(d.format),
        layout = format_args!("{:#x}", d.layout),
        flags = format_args!("{:#x}", d.flags),
        bytes = size,
        detiled_from,
        pages,
        sixteenths = ?b,
        "nova slot trace: copied placed texture"
    );
    if let Some(b) = b {
        let mut t = TRACED.lock().unwrap_or_else(|e| e.into_inner());
        t.retain(|e| e.0 != index);
        t.push((index, address, size, b));
    }
}

/// Every 30 submissions: traced textures whose memory changed, logged.
fn trace_check() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Relaxed) % 300 != 0 {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    let mut t = TRACED.lock().unwrap_or_else(|e| e.into_inner());
    for (index, address, size, last) in t.iter_mut() {
        let Some(now) = bands(*address, *size) else {
            continue;
        };
        if now != *last {
            if SAID.fetch_add(1, Relaxed) < 40 {
                tracing::warn!(target: "nova", index = *index, address = format_args!("{address:#x}"), was = ?last, now = ?now, "nova slot trace: memory changed");
            }
            *last = now;
        }
    }
}

/// At most every `TEX_WATCH_INTERVAL_MS` (4 Hz): checks watched font sheets outside `TEXTURES`/`FONTS` locks
/// under a per-sweep budget and re-queues any whose memory changed since their detile.
fn fonts_check() {
    trace_check();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    if !should_run_throttled(&LAST_MS, now_ms(), TEX_WATCH_INTERVAL_MS) {
        return;
    }
    let started = std::time::Instant::now();
    // Snapshot under TEXTURES -> FONTS lock order (as view() takes them), then hash outside both locks.
    let mut snapshot: Vec<(u64, u64, u64)> = Vec::new();
    {
        let all = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(all) = all.as_ref() else {
            return;
        };
        let mut fonts = FONTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fonts) = fonts.as_mut() else {
            return;
        };
        fonts.retain(|a, _| all.contains_key(a));
        snapshot.reserve(fonts.len());
        for (&a, &was) in fonts.iter() {
            if let Some(p) = all.get(&a) {
                snapshot.push((a, p.layout.size, was));
            }
        }
    }
    if snapshot.is_empty() {
        return;
    }
    static CURSOR: AtomicU64 = AtomicU64::new(0);
    let len = snapshot.len();
    let start = (CURSOR.load(Relaxed) as usize) % len;
    let mut checked = 0usize;
    let mut changed: Vec<(u64, u64, u64)> = Vec::new();
    for offset in 0..len {
        if checked > 0 && elapsed_ns(started) >= TEX_WATCH_BUDGET_NS {
            break;
        }
        checked += 1;
        let (a, size, was) = snapshot[(start + offset) % len];
        let Some(now) = full_hash(a, size) else {
            continue;
        };
        if now != was {
            changed.push((a, size, now));
        }
    }
    CURSOR.store(((start + checked.max(1)) % len) as u64, Relaxed);
    if !changed.is_empty() {
        let mut all = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(all) = all.as_mut() else {
            return;
        };
        let mut fonts = FONTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fonts) = fonts.as_mut() else {
            return;
        };
        for (a, size, now) in changed {
            let Some(p) = all.get_mut(&a) else {
                continue;
            };
            static SAID: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
            if SAID.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(a) {
                tracing::warn!(target: "nova", address = format_args!("{a:#x}"), bytes = size, "nova textures: font-like sheet changed after its detile (detiled again)");
            }
            FONT_WATCH[1].fetch_add(1, Relaxed);
            if p.detiled_from != u32::MAX && queue(p, p.detiled_from)
                && let Some(was) = fonts.get_mut(&a)
            {
                *was = now;
            }
        }
    }
    FONT_WATCH[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

/// What the GPU must not lose before it is done with it (dropped after the GPU passed the submission).
struct Keep(#[allow(dead_code)] Vec<ID3D12Resource>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Keep {}

/// The console's layout of a texture description (Nova's `texture_layout`).
fn layout_of(d: &ResourceDesc) -> Option<Texture> {
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match d.dimension {
        2 => Dimension::Tex1d,
        3 => Dimension::Tex2d,
        4 => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match d.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if d.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if d.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        2 | 3 if dimension != Dimension::Tex1d && d.flags & DEPTH == 0 => Swizzle::SW_64KB_S,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(d.width).ok()?,
        height: d.height,
        depth_or_array: u32::from(d.depth_or_array_size).max(1),
        mips: u32::from(d.mip_levels),
        format: nova_d3d12x::format::pc_format(d.format),
        samples: d.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// The typeless format of a format's family (the host texture's, so views may name any of the family), and the
/// family's plain typed format (a view that names none of the family).
fn family(f: u32) -> u32 {
    match f {
        1..=4 => 1,
        5..=8 => 5,
        9..=14 => 9,
        15..=18 => 15,
        19..=22 => 19,
        23..=26 => 23,
        27..=32 => 27,
        33..=38 => 33,
        39..=43 => 39,
        44..=47 => 44,
        48..=52 => 48,
        53..=59 => 53,
        60..=64 => 60,
        70..=72 => 70,
        73..=75 => 73,
        76..=78 => 76,
        79..=81 => 79,
        82..=84 => 82,
        87 | 90 | 91 => 90,
        88 | 92 | 93 => 92,
        94..=96 => 94,
        97..=99 => 97,
        other => other,
    }
}

fn typed(family: u32) -> u32 {
    match family {
        1 => 2,
        5 => 6,
        9 => 10,
        15 => 16,
        23 => 24,
        27 => 28,
        33 => 34,
        39 => 41,
        48 => 49,
        53 => 54,
        60 => 61,
        70 => 71,
        73 => 74,
        76 => 77,
        79 => 80,
        82 => 83,
        90 => 87,
        92 => 88,
        94 => 95,
        97 => 98,
        other => other,
    }
}

/// Chooses the largest safe `base_mip <= first` for a 2D/Array/Cube host texture so unstreamed top mips are not
/// allocated in VRAM, while keeping mip 0 dimensions >= 4 and a multiple of 4 (required by D3D12 for BC formats).
fn trim_base_mip(d: &ResourceDesc, first: u32, mips: u32) -> u32 {
    if d.dimension != 3 || first == 0 || first >= mips {
        return 0;
    }
    let mut b = first.min(mips.saturating_sub(1));
    let h0 = u64::from(d.height.max(1));
    while b > 0 {
        let w = d.width >> b;
        let h = h0 >> b;
        if w >= 4 && h >= 4 && w % 4 == 0 && h % 4 == 0 {
            break;
        }
        b -= 1;
    }
    b
}

/// Computes the host texture's `base_mip`, applying VRAM-pressure low-mip bias (`bias > 0`) only to large
/// multi-mip 2D textures (>= 256 KiB, protecting single-mip UI/fonts/video and render-target/depth/UAV textures).
fn pressure_base_mip(d: &ResourceDesc, first: u32, mips: u32, layout_size: u64, bias: u32) -> u32 {
    let streamed = trim_base_mip(d, first, mips);
    if bias == 0 || d.dimension != 3 || d.flags & 0x7 != 0 || mips <= 1 || layout_size < (256 << 10) {
        return streamed;
    }
    let target = first.saturating_add(bias).min(mips.saturating_sub(1));
    trim_base_mip(d, target, mips).max(streamed)
}

fn make_texture(d: &ResourceDesc, base_mip: u32, mips: u32) -> Option<(ID3D12Resource, u32, u64)> {
    let g = gpu()?;
    let format = family(nova_d3d12x::format::pc_format(d.format));
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
        Alignment: 0,
        Width: (d.width >> base_mip).max(1),
        Height: (d.height.max(1) >> base_mip).max(1),
        DepthOrArraySize: d.depth_or_array_size.max(1),
        MipLevels: mips.saturating_sub(base_mip).max(1) as u16,
        Format: DXGI_FORMAT(format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut t: Option<ID3D12Resource> = None;
    let _va = crate::mem::driver_allocates();
    // SAFETY: plain creation.
    unsafe {
        let info = g.device.GetResourceAllocationInfo(0, &[desc]);
        g.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut t,
            )
            .ok()?;
        Some((t?, format, info.SizeInBytes))
    }
}

/// The view's most detailed level (word 4 of a texture view's description, after format, dimension, mapping and a
/// pad), by its dimension: 1D, 1D array, 2D, 2D array, 3D, cube, cube array.
fn first_level(desc: &[u8; 64]) -> u32 {
    let word = |i: usize| u32::from_le_bytes(desc[4 * i..4 * i + 4].try_into().unwrap());
    match word(1) {
        2 | 3 | 4 | 5 | 8 | 9 | 10 => word(4),
        _ => 0,
    }
}

/// The title made a placed shader resource view at host slot `at`: a view of the texture's host copy (queued to be
/// detiled when it must be); `ViewResult::Unhandled`: not a texture handled here (the caller makes a null view).
pub fn view(device: &ID3D12Device, resource: &[u8; 56], desc: &[u8; 64], at: D3D12_CPU_DESCRIPTOR_HANDLE) -> ViewResult {
    // SAFETY: 56 bytes in the description's layout.
    let d: ResourceDesc = unsafe { resource.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let address = u64::from_le_bytes(desc[40..48].try_into().unwrap());
    if address == 0 || !(2..=4).contains(&d.dimension) || d.sample_count > 1 || d.flags & 0x7 != 0 {
        return ViewResult::Unhandled;
    }
    let first = first_level(desc);
    let bias = current_mip_bias();
    let mut all = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(BTreeMap::new);
    if all.get(&address).is_some_and(|p| {
        p.desc != *resource
            || (first < p.base_mip && pressure_base_mip(&d, first, p.mips, p.layout.size, bias) < p.base_mip)
    }) {
        // Another texture at this memory now (or higher-detail mips streamed in): the old host copy goes once the GPU
        // is done with it.
        if let Some(old) = all.remove(&address) {
            COUNTS[7].fetch_add(1, Relaxed);
            LIVE_COUNT.fetch_sub(1, Relaxed);
            LIVE_BYTES.fetch_sub(old.vram_bytes, Relaxed);
            unregister_pages(address, &old.pages);
            let keep = Keep(vec![old.texture]);
            crate::present::after_gpu(Box::new(move || drop(keep)));
        }
    }
    if !all.contains_key(&address) {
        let Some(t) = layout_of(&d).filter(|t| t.planes.len() == 1 && t.planes[0].layout.addressable()) else {
            return ViewResult::Unhandled;
        };
        let layout = t.planes[0].layout.clone();
        let mips = layout.desc.mips;
        let streamed_base = trim_base_mip(&d, first, mips);
        let base_mip = pressure_base_mip(&d, first, mips, layout.size, bias);
        if base_mip > streamed_base {
            LOW_MIP_TRIMMED.fetch_add(1, Relaxed);
        }
        let Some((texture, format, vram_bytes)) = make_texture(&d, base_mip, mips) else {
            return ViewResult::Unhandled;
        };
        COUNTS[0].fetch_add(1, Relaxed);
        LIVE_COUNT.fetch_add(1, Relaxed);
        LIVE_BYTES.fetch_add(vram_bytes, Relaxed);
        let three_d = d.dimension == 4;
        let mapping_epoch = crate::mem::mapping_epoch();
        let mapped_pages = crate::mem::pages_of(address, layout.size);
        let pages: Vec<u64> = mapped_pages.iter().flatten().copied().collect();
        let cpu_backed = crate::mem::has_mirrored_page(&pages)
            || (crate::mem::gpu_address(address).is_none()
                && nova_d3d12x::device::backend().cpu_reaches(address, layout.size));
        register_pages(address, &pages);
        all.insert(
            address,
            Placed {
                desc: *resource,
                texture,
                format,
                base_mip,
                vram_bytes,
                mips,
                slices: if three_d { 1 } else { u32::from(d.depth_or_array_size).max(1) },
                three_d,
                layout,
                address,
                pages,
                detiled_after: 0,
                detiled_from: u32::MAX,
                cpu_hash: 0,
                track: SourceTrack::new(mapped_pages, mapping_epoch, cpu_backed),
                last_used_ms: now_ms(),
            },
        );
        font_candidate(address, &d, layout_size_of(all.get(&address)));
    }
    let p = all.get_mut(&address).expect("made above");
    p.last_used_ms = now_ms();
    if first >= p.mips {
        return ViewResult::Unhandled;
    }
    // Detiled again if the view wants levels not detiled yet, DirectStorage wrote its pages since, or (for CPU-updated
    // textures like Bink video planes / UI) the sampled content hash changed.
    let writes = WRITES.load(Relaxed);
    let ds_written = writes > p.detiled_after && last_write(&p.pages) > p.detiled_after;
    let watchable = p.pages.is_empty() || (p.mips == 1 && p.slices == 1 && p.layout.size <= (16 << 20));
    let cpu_now = if watchable { sample_hash(address, p.layout.size) } else { None };
    if cpu_now.is_some()
        && p.mips == 1
        && p.slices == 1
        && p.layout.size <= (16 << 20)
        && (crate::mem::gpu_address(address).is_none() || crate::mem::has_mirrored_page(&p.pages))
    {
        let mut w = CPU_WATCHED.lock().unwrap_or_else(|e| e.into_inner());
        if w.len() < 4096 && !w.contains(&address) {
            w.push(address);
        }
    }
    let cpu_written = cpu_now.is_some_and(|h| h != p.cpu_hash);
    let effective_first = first.max(p.base_mip);
    if effective_first < p.detiled_from || ds_written || cpu_written {
        let from = effective_first.min(if p.detiled_from == u32::MAX { effective_first } else { p.detiled_from });
        let to = if !ds_written && !cpu_written && p.detiled_from < p.mips {
            DETILE_MIPS_SKIPPED.fetch_add(u64::from(p.mips - p.detiled_from), Relaxed);
            p.detiled_from
        } else {
            p.mips
        };
        if queue_range(p, from, to) {
            p.detiled_from = from;
            p.detiled_after = writes;
            if let Some(h) = cpu_now {
                p.cpu_hash = h;
            }
        }
    }
    // The view: the title's description in the host's terms.
    let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
    // SAFETY: the first 40 bytes are the PC's description.
    unsafe { std::ptr::copy_nonoverlapping(desc.as_ptr(), (&raw mut v).cast::<u8>(), 40) };
    let named = nova_d3d12x::format::pc_format(v.Format.0 as u32);
    v.Format = DXGI_FORMAT(if named != 0 && family(named) == p.format { named } else { typed(p.format) } as i32);
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    let base = p.base_mip;
    let host_mips = p.mips.saturating_sub(base).max(1);
    let adjust_mips = |most: &mut u32, count: &mut u32, min_lod: &mut f32| {
        if base > 0 {
            *most = most.saturating_sub(base).min(host_mips - 1);
            if *count != u32::MAX {
                *count = (*count).min(host_mips - *most).max(1);
            }
            if *min_lod > 0.0 {
                *min_lod = (*min_lod - base as f32).max(0.0);
            }
        }
    };
    let fits = match v.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE1D | D3D12_SRV_DIMENSION_TEXTURE1DARRAY => d.dimension == 2,
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the 2D member.
            unsafe {
                let t2 = &mut v.Anonymous.Texture2D;
                adjust_mips(&mut t2.MostDetailedMip, &mut t2.MipLevels, &mut t2.ResourceMinLODClamp);
                t2.PlaneSlice = 0;
            }
            d.dimension == 3
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the 2D array member.
            unsafe {
                let a = &mut v.Anonymous.Texture2DArray;
                adjust_mips(&mut a.MostDetailedMip, &mut a.MipLevels, &mut a.ResourceMinLODClamp);
                a.PlaneSlice = 0;
                a.FirstArraySlice = a.FirstArraySlice.min(p.slices - 1);
                a.ArraySize = a.ArraySize.min(p.slices - a.FirstArraySlice).max(1);
            }
            d.dimension == 3
        }
        D3D12_SRV_DIMENSION_TEXTURE3D => d.dimension == 4,
        D3D12_SRV_DIMENSION_TEXTURECUBE => {
            // SAFETY: the cube member.
            unsafe {
                let c = &mut v.Anonymous.TextureCube;
                adjust_mips(&mut c.MostDetailedMip, &mut c.MipLevels, &mut c.ResourceMinLODClamp);
            }
            d.dimension == 3 && p.slices % 6 == 0
        }
        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
            // SAFETY: the cube array member.
            unsafe {
                let ca = &mut v.Anonymous.TextureCubeArray;
                adjust_mips(&mut ca.MostDetailedMip, &mut ca.MipLevels, &mut ca.ResourceMinLODClamp);
            }
            d.dimension == 3 && p.slices % 6 == 0
        }
        _ => false,
    };
    if !fits {
        return ViewResult::Unhandled;
    }
    // SAFETY: a live texture, a slot of ours, a description of its own family and dimension.
    unsafe { device.CreateShaderResourceView(&p.texture, Some(&raw const v), at) };
    COUNTS[1].fetch_add(1, Relaxed);
    ViewResult::Made { track_address: p.is_dynamic_candidate().then_some(address) }
}

// ---------- placed views of textures the host renders ----------

/// The title's texture resources by the address of their memory (resource objects; render targets, depth, unordered
/// access textures are host textures of those, present.rs): a placed view of such memory is a view of that host
/// texture (the frame's passes read and write their render targets through placed views: the scene plane stayed as
/// cleared, run cleartest).
static BY_ADDRESS: Mutex<Option<std::collections::BTreeMap<u64, Vec<usize>>>> = Mutex::new(None);
static BY_RESOURCE: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
/// Placed views made of host-rendered textures (shader, unordered), and left null for want of one.
pub static ALIASED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub fn resource_made(r: nova_d3d12x::object::This) {
    // SAFETY: one of our resources.
    let res = unsafe { &*r.cast::<nova_d3d12x::resource::Resource>() };
    if res.desc.dimension < 2 {
        return;
    }
    let at = res.address();
    if at == 0 {
        return;
    }
    BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(at).or_default().push(r as usize);
    BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(r as usize, at);
}

pub fn resource_gone(r: usize) {
    let at = BY_RESOURCE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(&r));
    if let Some(at) = at
        && let Some(m) = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && let Some(v) = m.get_mut(&at)
    {
        v.retain(|&x| x != r);
        if v.is_empty() {
            m.remove(&at);
        }
    }
}

/// The host texture of the title's resource at `address` whose description matches `d` (its size and dimension).
/// When `create_if_missing` is false (probed before `placed::view`), only returns already-created host textures so
/// unrendered placed textures never materialize phantom VRAM allocations.
fn rendered_at(address: u64, d: &ResourceDesc, create_if_missing: bool) -> Option<ID3D12Resource> {
    let want_fam = family(nova_d3d12x::format::pc_format(d.format));
    let candidates = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&address)?.clone();
    for r in candidates {
        // SAFETY: a live resource of ours (removed from the map when it goes).
        let rd = unsafe { (*(r as nova_d3d12x::object::This).cast::<nova_d3d12x::resource::Resource>()).desc };
        // (No flags test: the title's own resource descriptions do not carry D3D12's render target / depth / UAV
        // bits where Nova reads them, and with the test no placed view found its host texture, run-20261201-025905.)
        let rd_fam = family(nova_d3d12x::format::pc_format(rd.format));
        let same_fam = rd_fam == want_fam;
        let cast_32 = (want_fam == 67 && rd_fam == 39) || (want_fam == 39 && rd_fam == 67);
        if rd.dimension == d.dimension
            && rd.width == d.width
            && rd.height == d.height
            && (same_fam || cast_32)
        {
            let got = if create_if_missing || (rd.flags & 0x7 != 0) {
                crate::present::texture_of(r as nova_d3d12x::object::This)
            } else {
                crate::present::existing_texture_of(r as nova_d3d12x::object::This)
            };
            if let Some(tex) = got
                && (same_fam || crate::present::is_castable_32(&tex))
            {
                return Some(tex);
            }
        }
    }
    None
}

/// The format a view of host texture `host` (its format) takes for the title's `named`: a typeless texture takes the
/// title's if of its family, else the family's typed one; a typed texture only its own.
fn view_of(named: u32, host: u32, castable_32: bool) -> u32 {
    let pc = nova_d3d12x::format::pc_format(named);
    if castable_32 && matches!(pc, 41 | 42 | 43 | 67) {
        return pc;
    }
    let named = nova_d3d12x::format::target_format(pc);
    if typed(host) != host || family(host) == host && typed(host) != host {
        // typeless
        if named != 0 && family(named) == host { named } else { typed(host) }
    } else {
        host
    }
}

/// A placed shader view (`unordered`: unordered access view) of a texture the host renders, at `at`; returns the host
/// texture if one matched. When `quiet_miss` is true (probed before `placed::view`), misses do not log or count.
pub fn alias_view(
    device: &ID3D12Device,
    resource: &[u8; 56],
    desc: &[u8; 64],
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    unordered: bool,
    quiet_miss: bool,
) -> Option<ID3D12Resource> {
    // SAFETY: 56 bytes in the description's layout.
    let d: ResourceDesc = unsafe { resource.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let address = u64::from_le_bytes(desc[40..48].try_into().unwrap());
    // (No memory named: the title's null view of a texture. A null view is right.)
    if address == 0 {
        return None;
    }
    if !(2..=4).contains(&d.dimension) {
        if !quiet_miss {
            ALIASED[2].fetch_add(1, Relaxed);
        }
        return None;
    }
    let Some(t) = rendered_at(address, &d, !quiet_miss) else {
        if !quiet_miss {
            // The first misses, with the nearest resource below the address (what the views name, against what exists).
            static TOLD: AtomicU64 = AtomicU64::new(0);
            if TOLD.fetch_add(1, Relaxed) < 12 {
                let near = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| {
                    m.range(..=address).next_back().map(|(&a, v)| {
                        let r = v.first().copied().unwrap_or(0);
                        // SAFETY: a live resource of ours.
                        let rd = unsafe { (*(r as nova_d3d12x::object::This).cast::<nova_d3d12x::resource::Resource>()).desc };
                        (format!("{a:#x}"), address - a, rd.width, rd.height, rd.format, rd.flags, v.len())
                    })
                });
                tracing::warn!(
                    target: "nova",
                    unordered,
                    address = format_args!("{address:#x}"),
                    width = d.width,
                    height = d.height,
                    format = d.format,
                    flags = format_args!("{:#x}", d.flags),
                    layout = format_args!("{:#x}", d.layout),
                    ?near,
                    resources = BY_ADDRESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.len()),
                    "nova textures: a placed view of no texture the host renders"
                );
            }
            ALIASED[2].fetch_add(1, Relaxed);
        }
        return None;
    };
    // SAFETY: a live texture.
    let td = unsafe { t.GetDesc() };
    let host = td.Format.0 as u32;
    let named = u32::from_le_bytes(desc[0..4].try_into().unwrap());
    let dimension = u32::from_le_bytes(desc[4..8].try_into().unwrap());
    let fits = |dim_1d: bool, dim_2d: bool, dim_3d: bool| match td.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => dim_1d,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => dim_2d,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => dim_3d,
        _ => false,
    };
    let mut out = t;
    // SAFETY (both): the first 40 bytes are the PC's description; a live texture and a slot of ours.
    unsafe {
        if unordered {
            let (uav_tex, uav_fmt) = if td.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
                (out.clone(), nova_d3d12x::format::linear(view_of(named, host, crate::present::is_castable_32(&out) && named != 67)))
            } else if td.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
                && let Some((f, plane)) = nova_d3d12x::format::depth_srv_of(host, named)
                && let Some(c) = crate::twin::colour_for(device, &out, plane == 1)
            {
                // `f` is the SRV format of the depth texture (`depth_srv_of`), but `c` is the
                // twin, not that texture: a stencil twin is R8_TYPELESS and a depth-plane twin
                // is R32_TYPELESS, so a UAV in `f` (47/46 for R24G8, 22/21 for R32G8X24) names
                // a depth-stencil family the twin is not in, and the view is refused (or the
                // device removed). The UAV format follows the twin's own format, as
                // descriptor.rs:1906-1913 already does for the descriptor path.
                // `c` is live: `colour_for` just made it or looked it up.
                let uav_fmt = match c.GetDesc().Format {
                    DXGI_FORMAT_R8_TYPELESS => 62,  // R8_UINT, the stencil twin's UAV form
                    DXGI_FORMAT_R32_TYPELESS => 41, // R32_FLOAT, the depth-plane / R32 twin's
                    DXGI_FORMAT_R16_TYPELESS => if named == 57 { 57 } else { 56 }, // R16_UINT or R16_UNORM
                    _ => f,
                };
                (c, uav_fmt)
            } else {
                ALIASED[2].fetch_add(1, Relaxed);
                return None;
            };
            let mut v = D3D12_UNORDERED_ACCESS_VIEW_DESC::default();
            std::ptr::copy_nonoverlapping(desc.as_ptr(), (&raw mut v).cast::<u8>(), 40);
            v.Format = DXGI_FORMAT(uav_fmt as i32);
            let mips = u32::from(td.MipLevels.max(1));
            let ok = match dimension {
                2 => {
                    v.Anonymous.Texture1D.MipSlice = v.Anonymous.Texture1D.MipSlice.min(mips - 1);
                    fits(true, false, false)
                }
                3 => {
                    v.Anonymous.Texture1DArray.MipSlice = v.Anonymous.Texture1DArray.MipSlice.min(mips - 1);
                    fits(true, false, false)
                }
                4 => {
                    v.Anonymous.Texture2D.MipSlice = v.Anonymous.Texture2D.MipSlice.min(mips - 1);
                    v.Anonymous.Texture2D.PlaneSlice = 0;
                    fits(false, true, false)
                }
                5 => {
                    v.Anonymous.Texture2DArray.MipSlice = v.Anonymous.Texture2DArray.MipSlice.min(mips - 1);
                    v.Anonymous.Texture2DArray.PlaneSlice = 0;
                    fits(false, true, false)
                }
                8 => {
                    v.Anonymous.Texture3D.MipSlice = v.Anonymous.Texture3D.MipSlice.min(mips - 1);
                    fits(false, false, true)
                }
                _ => false,
            };
            if !ok {
                ALIASED[2].fetch_add(1, Relaxed);
                return None;
            }
            device.CreateUnorderedAccessView(&uav_tex, None::<&ID3D12Resource>, Some(&raw const v), at);
            out = uav_tex;
            ALIASED[1].fetch_add(1, Relaxed);
        } else {
            let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC::default();
            std::ptr::copy_nonoverlapping(desc.as_ptr(), (&raw mut v).cast::<u8>(), 40);
            let is_depth = td.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
            let (fmt, plane) = if is_depth {
                let Some(dp) = nova_d3d12x::format::depth_srv_of(host, named) else {
                    ALIASED[2].fetch_add(1, Relaxed);
                    return None;
                };
                dp
            } else {
                (view_of(named, host, crate::present::is_castable_32(&out)), 0)
            };
            v.Format = DXGI_FORMAT(fmt as i32);
            v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            let mips = u32::from(td.MipLevels.max(1));
            let clamp_mips = |most: &mut u32, count: &mut u32| {
                *most = (*most).min(mips - 1);
                if *count != u32::MAX {
                    *count = (*count).min(mips - *most).max(1);
                }
            };
            let ok = match dimension {
                2 => {
                    clamp_mips(&mut v.Anonymous.Texture1D.MostDetailedMip, &mut v.Anonymous.Texture1D.MipLevels);
                    fits(true, false, false)
                }
                3 => {
                    clamp_mips(&mut v.Anonymous.Texture1DArray.MostDetailedMip, &mut v.Anonymous.Texture1DArray.MipLevels);
                    fits(true, false, false)
                }
                4 => {
                    clamp_mips(&mut v.Anonymous.Texture2D.MostDetailedMip, &mut v.Anonymous.Texture2D.MipLevels);
                    v.Anonymous.Texture2D.PlaneSlice = plane;
                    fits(false, true, false) && td.SampleDesc.Count <= 1
                }
                5 => {
                    clamp_mips(&mut v.Anonymous.Texture2DArray.MostDetailedMip, &mut v.Anonymous.Texture2DArray.MipLevels);
                    v.Anonymous.Texture2DArray.PlaneSlice = plane;
                    fits(false, true, false) && td.SampleDesc.Count <= 1
                }
                6 | 7 => fits(false, true, false) && td.SampleDesc.Count > 1,
                8 => {
                    clamp_mips(&mut v.Anonymous.Texture3D.MostDetailedMip, &mut v.Anonymous.Texture3D.MipLevels);
                    fits(false, false, true)
                }
                9 => {
                    clamp_mips(&mut v.Anonymous.TextureCube.MostDetailedMip, &mut v.Anonymous.TextureCube.MipLevels);
                    fits(false, true, false) && td.DepthOrArraySize % 6 == 0 && plane == 0
                }
                10 => {
                    clamp_mips(&mut v.Anonymous.TextureCubeArray.MostDetailedMip, &mut v.Anonymous.TextureCubeArray.MipLevels);
                    fits(false, true, false) && td.DepthOrArraySize % 6 == 0 && plane == 0
                }
                _ => false,
            };
            if !ok {
                ALIASED[2].fetch_add(1, Relaxed);
                return None;
            }
            device.CreateShaderResourceView(&out, Some(&raw const v), at);
            ALIASED[0].fetch_add(1, Relaxed);
        }
    }
    Some(out)
}

// ---------- detiling ----------

/// One subresource's detile: where in the staging buffer, its size in elements, and its tables.
/// Detile copies left out by [`bad_copy`].
pub static COPIES_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Why a detile copy into `desc` from the staging buffer (`staging` bytes) is not one D3D12 allows, if it is not:
/// with the debug layer the list then fails to close, and NVIDIA's driver read past a table on one
/// (nvwgf2umx.dll, from `record`'s CopyTextureRegion, run-20261201-005146).
fn bad_copy(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, sub: &Sub, staging: u64) -> Option<&'static str> {
    let arrays = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    let planes = if matches!(desc.Format.0, 19 | 20 | 44 | 45 | 103 | 104) { 2 } else { 1 };
    if sub.index >= u32::from(desc.MipLevels.max(1)) * arrays * planes {
        return Some("subresource past the texture's");
    }
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    // SAFETY: out pointers of ours, one subresource.
    unsafe { device.GetCopyableFootprints(desc, sub.index, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), None) };
    let (f, want) = (&sub.footprint.Footprint, &fp.Footprint);
    if want.Width == 0 {
        return Some("no footprint for the texture");
    }
    if f.Width > want.Width.next_multiple_of(4) || f.Height > want.Height.next_multiple_of(4) || f.Depth > want.Depth {
        return Some("larger than the subresource");
    }
    if f.Format != want.Format {
        return Some("format not the texture's (as its copyable footprint)");
    }
    let depth = matches!(desc.Format.0, 19 | 20 | 39 | 40 | 44 | 45 | 55 | 22 | 21);
    if depth && (f.Width != want.Width || f.Height != want.Height || f.Depth != want.Depth) {
        return Some("part of a depth subresource");
    }
    if f.RowPitch % 256 != 0 || sub.footprint.Offset % 512 != 0 {
        return Some("pitch or offset not aligned");
    }
    if f.Width == want.Width && f.RowPitch < want.RowPitch {
        return Some("row pitch shorter than a row");
    }
    // (rows of this footprint: the subresource's, scaled when the footprint is shorter)
    let rows = (u64::from(rows) * u64::from(f.Height)).div_ceil(u64::from(want.Height.max(1))).max(1);
    // (the last row needs only its own bytes, not a whole pitch)
    let last = (row_bytes * u64::from(f.Width)).div_ceil(u64::from(want.Width.max(1)));
    let need = sub.footprint.Offset + u64::from(f.RowPitch) * (rows * u64::from(f.Depth.max(1)) - 1) + last;
    if need > staging {
        return Some("past the staging buffer");
    }
    None
}

struct Sub {
    index: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// Constants of the shader: width, height, depth (elements), element bytes, column table, row table (bytes into
    /// the tables), row pitch, slice pitch, staging offset.
    k: [u32; 9],
}

struct Job {
    address: u64,
    texture: ID3D12Resource,
    /// The GPU address of the texture's memory.
    source: u64,
    tables: Vec<u32>,
    subs: Vec<Sub>,
    staging: u64,
    /// Ordered 64 KiB physical page slots covering `address..address + layout.size` (preserving holes).
    mapped_pages: Vec<Option<u64>>,
    /// First mip covered by this detile job (committed on successful submit).
    detiled_from: u32,
    /// Exact mirrored page digests synchronized for this job (committed on successful submit).
    page_hashes: Option<Vec<Option<u128>>>,
    /// Exact CPU-only content digest copied into `CPU_RING` for this job (committed on successful submit).
    cpu_content_hash: Option<u128>,
    /// True when this job was prepared for an immediate consumer and needs no background mirror sync.
    urgent: bool,
}

#[derive(Clone, Debug)]
struct SourceCommit {
    address: u64,
    texture_raw: usize,
    detiled_from: u32,
    page_hashes: Option<Vec<Option<u128>>>,
    cpu_content_hash: Option<u128>,
}

/// Per-submission placed-texture sync counters: `[checked, mirror_detiled, cpu_detiled]`.
pub static SUBMIT_SYNC: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Job {}

static PENDING: Mutex<Vec<Job>> = Mutex::new(Vec::new());

// ---------- constant buffers the host would refuse ----------

/// A ring of ours (256 MB) for 256-aligned copies of the title's constant buffers that are not (the console takes
/// 16-byte aligned ones; D3D12 wants 256: 77,778 of them were left zero in run temporal), and the
/// copies queued for the next submission (source buffer, offset in it, offset in the ring, bytes).
const RING: u64 = 256 << 20;
static RING_NEXT: AtomicU64 = AtomicU64::new(0);
struct CbCopy(ID3D12Resource, u64, u64, u64);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for CbCopy {}
static CB_COPIES: Mutex<Vec<CbCopy>> = Mutex::new(Vec::new());
/// Constant buffers copied.
pub static CB_COUNT: AtomicU64 = AtomicU64::new(0);

fn ring() -> Option<&'static (ID3D12Resource, u64)> {
    static R: OnceLock<Option<(ID3D12Resource, u64)>> = OnceLock::new();
    R.get_or_init(|| {
        let b = buffer(D3D12_HEAP_TYPE_DEFAULT, RING, false)?;
        // SAFETY: a live buffer.
        let va = unsafe { b.GetGPUVirtualAddress() };
        Some((b, va))
    })
    .as_ref()
}

/// The ring's first part keeps one slice per constant buffer of a view (title address, size) for as long as the ring
/// holds out, so the view made once keeps pointing at it; the rest takes root constant buffers, a slice per draw.
const PERSISTENT: u64 = 192 << 20;
/// Times the transient constant copies wrapped (copied in submission order on the queue, so a wrap within one
/// submission is what can give two draws the same bytes).
pub static CB_RING_WRAPS: AtomicU64 = AtomicU64::new(0);
static TRANSIENT_NEXT: AtomicU64 = AtomicU64::new(PERSISTENT);
static SLICES: RwLock<Option<crate::states::FastMap<(u64, u64), u64>>> = RwLock::new(None);
/// Ring offsets whose copy is already queued for the next submission (one copy each a submission).
static QUEUED: RwLock<Option<crate::states::FastSet<u64>>> = RwLock::new(None);
/// Times the views' part of the ring filled and started over (views made before then may read others' data).
pub static CB_RESTARTS: AtomicU64 = AtomicU64::new(0);

/// The GPU address of a 256-aligned copy of the title's constant buffer at `address` (`size` bytes, a multiple of
/// 256) for a view: the same slice for the same buffer, copied again at every submission it is asked for in
/// (descriptor.rs `refresh_constants`, for the slots a draw reads). Before, the copy was made once, when the view was:
/// what the title wrote there afterwards (cameras, per-frame constants) never reached the GPU. Nova copies the
/// constant data of a table at each submission too (nvrt-gpu draw.rs `tables`). None: memory the GPU cannot read.
/// shortcut: a constant buffer the GPU itself writes earlier in the same submission is copied before it does.
pub fn constant_copy(address: u64, size: u32) -> Option<u64> {
    constant_slice(address, size, true, 256)
}

/// As [`constant_copy`] for a root constant buffer whose host address is not 256-aligned (D3D12 reads root CBVs from
/// the address rounded down: every constant shifted): a slice for this draw.
pub fn root_constant_copy(address: u64, size: u32) -> Option<u64> {
    constant_slice(address, size, false, 256)
}

/// A 128 MiB persistently mapped UPLOAD ring for title buffers/textures that live in CPU-only (onion / 0x9...)
/// memory where `mem::gpu_address()` returns None (UI vertex/index buffers, placed buffers, and CPU-resident placed
/// textures). First 64 MiB holds persistent slices for `PlacedResource` buffer views (refreshed on draw); upper 64 MiB
/// holds transient copies (VB/IB/root views/detile sources).
const CPU_RING: u64 = 128 << 20;
const CPU_PERSISTENT: u64 = 64 << 20;
static CPU_PERSIST_NEXT: AtomicU64 = AtomicU64::new(0);
/// The transient part: the next offset, the quarter last written in, and per quarter the fence value the GPU must
/// pass before it is written again (descriptor.rs `dyn_ring`'s scheme). Without the marks the ring wrapped with no
/// check, and the CPU wrote vertex, index and root view copies over ones lists still waiting on the GPU read.
static CPU_TRANSIENT: Mutex<(u64, u64, [u64; 4])> = Mutex::new((CPU_PERSISTENT, 0, [0; 4]));
/// Transient `CPU_RING` bytes taken, times it wrapped, and copies that waited for the GPU to pass a quarter first.
pub static CPU_RING_BYTES: AtomicU64 = AtomicU64::new(0);
pub static CPU_RING_WRAPS: AtomicU64 = AtomicU64::new(0);
pub static CPU_RING_WAITS: AtomicU64 = AtomicU64::new(0);
static CPU_SLICES: Mutex<Option<crate::states::FastMap<(u64, u32), u64>>> = Mutex::new(None);
/// Persistent `CPU_RING` offsets already refreshed in the current submission (dedupes per-draw `memcpy`).
static CPU_QUEUED: RwLock<Option<crate::states::FastSet<u64>>> = RwLock::new(None);

fn cpu_ring() -> Option<&'static (ID3D12Resource, u64, usize)> {
    static R: OnceLock<Option<(ID3D12Resource, u64, usize)>> = OnceLock::new();
    R.get_or_init(|| {
        let b = buffer(D3D12_HEAP_TYPE_UPLOAD, CPU_RING, false)?;
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: persistently mapped upload buffer.
        unsafe {
            b.Map(0, None, Some(&mut ptr)).ok()?;
            if ptr.is_null() {
                return None;
            }
            let va = b.GetGPUVirtualAddress();
            Some((b, va, ptr as usize))
        }
    })
    .as_ref()
}

/// Copies `size` bytes from CPU-reachable title memory `address` into our transient UPLOAD ring with `align` alignment.
/// Returns `(ring_resource, offset_in_ring, gpu_va)`.
pub fn cpu_buffer_copy(address: u64, size: u32, align: u64) -> Option<(ID3D12Resource, u64, u64)> {
    let (res, off, va, _) = cpu_buffer_copy_impl(address, size, align, false)?;
    Some((res, off, va))
}

/// As [`cpu_buffer_copy`], computing the full 128-bit digest of the exact bytes written into `CPU_RING` in one pass.
fn cpu_buffer_copy_hashed(address: u64, size: u32, align: u64) -> Option<(ID3D12Resource, u64, u64, u128)> {
    cpu_buffer_copy_impl(address, size, align, true)
}

fn cpu_buffer_copy_impl(address: u64, size: u32, align: u64, hash: bool) -> Option<(ID3D12Resource, u64, u64, u128)> {
    if address == 0 || size == 0 || u64::from(size) > (16 << 20) {
        return None;
    }
    if !nova_d3d12x::device::backend().cpu_reaches(address, u64::from(size)) {
        return None;
    }
    let (res, base, ptr) = cpu_ring()?;
    let g = gpu()?;
    let align = align.max(16);
    let step = u64::from(size).next_multiple_of(align);
    let quarter = (CPU_RING - CPU_PERSISTENT) / 4;
    let (off, need) = {
        let mut r = CPU_TRANSIENT.lock().unwrap_or_else(|e| e.into_inner());
        let aligned = r.0.next_multiple_of(align);
        let start = if aligned + step > CPU_RING {
            CPU_RING_WRAPS.fetch_add(1, Relaxed);
            CPU_PERSISTENT.next_multiple_of(align)
        } else {
            aligned
        };
        r.0 = start + step;
        // Each quarter this copy enters: mark the one two behind with what is submitted now, and take its own mark.
        let mut need = 0;
        for q in (start - CPU_PERSISTENT) / quarter..=((start + step - 1 - CPU_PERSISTENT) / quarter).min(3) {
            if q != r.1 {
                r.2[((q + 2) % 4) as usize] = g.submitted();
                need = need.max(std::mem::take(&mut r.2[q as usize]));
                r.1 = q;
            }
        }
        (start, need)
    };
    CPU_RING_BYTES.fetch_add(step, Relaxed);
    if need > g.done() {
        CPU_RING_WAITS.fetch_add(1, Relaxed);
        g.wait_for(need);
    }
    let digest = if hash {
        const CHUNK: usize = 4096;
        let mut buf = [0u8; CHUNK];
        let mut hasher = crate::mem::FullHasher::new();
        let src = address as *const u8;
        // SAFETY: `[off..off + size]` is inside our persistently mapped upload ring.
        let dst = unsafe { (*ptr as *mut u8).add(off as usize) };
        let total = size as usize;
        let mut copied = 0usize;
        while copied < total {
            let take = CHUNK.min(total - copied);
            // SAFETY: `cpu_reaches(address, size)` verified above; `dst` lies in `CPU_RING`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(copied), buf.as_mut_ptr(), take);
            }
            hasher.update(&buf[..take]);
            // SAFETY: as above.
            unsafe {
                std::ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(copied), take);
            }
            copied += take;
        }
        hasher.finish()
    } else {
        // SAFETY: `cpu_reaches(address, size)` checked above; `[off..off + size]` is inside our persistently mapped upload ring.
        unsafe {
            std::ptr::copy_nonoverlapping(address as *const u8, (*ptr as *mut u8).add(off as usize), size as usize);
        }
        0
    };
    Some((res.clone(), off, base + off, digest))
}

/// Persistent slice in the first 64 MiB of `CPU_RING` for a `PlacedResource` buffer in `0x9...` memory, so the view
/// stays valid and `refresh_cpu_copy` can update its bytes in place before each draw.
pub fn cpu_buffer_copy_persistent(address: u64, size: u32, align: u64) -> Option<(ID3D12Resource, u64, u64)> {
    if address == 0 || size == 0 || u64::from(size) > (16 << 20) {
        return None;
    }
    if !nova_d3d12x::device::backend().cpu_reaches(address, u64::from(size)) {
        return None;
    }
    let (res, base, ptr) = cpu_ring()?;
    let align = align.max(256);
    let step = u64::from(size).next_multiple_of(align);
    let off = {
        let mut s = CPU_SLICES.lock().unwrap_or_else(|e| e.into_inner());
        let map = s.get_or_insert_with(crate::states::FastMap::default);
        if let Some(&at) = map.get(&(address, size))
            && at % align == 0
        {
            at
        } else {
            let mut next = CPU_PERSIST_NEXT.load(Relaxed).next_multiple_of(align);
            if next + step > CPU_PERSISTENT {
                map.clear();
                next = 0;
            }
            CPU_PERSIST_NEXT.store(next + step, Relaxed);
            map.insert((address, size), next);
            next
        }
    };
    // SAFETY: `cpu_reaches(address, size)` checked above; `[off..off + size]` is inside `CPU_RING`.
    unsafe {
        std::ptr::copy_nonoverlapping(address as *const u8, (*ptr as *mut u8).add(off as usize), size as usize);
    }
    Some((res.clone(), off, base + off))
}

/// Refreshes a persistent `CPU_RING` slice in place from CPU-reachable title memory (at most once per submission).
pub fn refresh_cpu_copy(address: u64, size: u32, ring_off: u64) {
    if address == 0 || size == 0 || ring_off + u64::from(size) > CPU_PERSISTENT {
        return;
    }
    if CPU_QUEUED.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains(&ring_off)) {
        return;
    }
    {
        let mut q = CPU_QUEUED.write().unwrap_or_else(|e| e.into_inner());
        if !q.get_or_insert_with(Default::default).insert(ring_off) {
            return;
        }
    }
    if !nova_d3d12x::device::backend().cpu_reaches(address, u64::from(size)) {
        return;
    }
    let Some((_, _, ptr)) = cpu_ring() else {
        return;
    };
    // SAFETY: bounds checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(address as *const u8, (*ptr as *mut u8).add(ring_off as usize), size as usize);
    }
}

/// An aligned copy in our ring for an unaligned structured or typed buffer SRV (e.g. R32G32B32_FLOAT 12-byte elements
/// needing `align = 768 = lcm(256, 12)`): returns (ring resource, byte offset in ring).
pub fn aligned_buffer_copy(address: u64, size: u32, align: u64) -> Option<(ID3D12Resource, u64)> {
    let align = align.max(256);
    let aligned = u32::try_from(u64::from(size).next_multiple_of(align)).ok()?;
    if aligned == 0 || u64::from(aligned) > (16 << 20) {
        return None;
    }
    let gpu = constant_slice(address, aligned, true, align)?;
    let (res, base) = ring()?;
    Some((res.clone(), gpu - base))
}

fn constant_slice(address: u64, size: u32, persistent: bool, align: u64) -> Option<u64> {
    let (_, base) = ring()?;
    let size = u64::from(size);
    if size == 0 {
        return None;
    }
    // Fast path: shared `RwLock::read()` across all worker threads â€” if this persistent slice is already allocated AND
    // already queued for this submission (99%+ of calls), skip write locks and `MEM` (`buffer_at`).
    if persistent {
        let existing = SLICES
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&(address, size)).copied())
            .filter(|&at| at % align == 0);
        if let Some(at) = existing
            && QUEUED.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains(&at))
        {
            return Some(base + at);
        }
    }
    let (res, offset, room) = crate::mem::buffer_at(address)?;
    let len = size.min(room);
    if len == 0 {
        return None;
    }
    let at = if persistent {
        let fast = SLICES
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&(address, size)).copied())
            .filter(|&at| at % align == 0);
        if let Some(at) = fast {
            at
        } else {
            let mut s = SLICES.write().unwrap_or_else(|e| e.into_inner());
            let map = s.get_or_insert_with(crate::states::FastMap::default);
            if let Some(&at) = map.get(&(address, size))
                && at % align == 0
            {
                at
            } else {
                let mut next = RING_NEXT.load(Relaxed).next_multiple_of(align);
                if next + size > PERSISTENT {
                    map.clear();
                    next = 0;
                    CB_RESTARTS.fetch_add(1, Relaxed);
                }
                RING_NEXT.store(next + size, Relaxed);
                map.insert((address, size), next);
                next
            }
        }
    } else {
        loop {
            let cur = TRANSIENT_NEXT.load(Relaxed);
            let aligned = cur.next_multiple_of(align);
            let start = if aligned + size > RING { PERSISTENT.next_multiple_of(align) } else { aligned };
            if TRANSIENT_NEXT.compare_exchange(cur, start + size, Relaxed, Relaxed).is_ok() {
                if start != aligned {
                    CB_RING_WRAPS.fetch_add(1, Relaxed);
                }
                break start;
            }
        }
    };
    if !QUEUED.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains(&at)) {
        let mut q = QUEUED.write().unwrap_or_else(|e| e.into_inner());
        if q.get_or_insert_with(Default::default).insert(at) {
            CB_COPIES.lock().unwrap_or_else(|e| e.into_inner()).push(CbCopy(res, offset, at, len));
            CB_COUNT.fetch_add(1, Relaxed);
        }
    }
    Some(base + at)
}

/// Queues the detile of `p` from level `from` on; false: the GPU cannot read its memory (or the layout runs past
/// it).
fn queue(p: &Placed, from: u32) -> bool {
    queue_range(p, from, p.mips)
}

/// Builds a detile `Job` for `p` covering mip levels `from..to`. Returns `Ok(None)` if `from >= to` (nothing to do).
fn build_job(
    p: &Placed,
    from: u32,
    to: u32,
    page_hashes: Option<Vec<Option<u128>>>,
    urgent: bool,
) -> Option<Option<Job>> {
    let from = from.max(p.base_mip);
    let to = to.min(p.mips);
    if from >= to {
        return Some(None);
    }
    let g = gpu()?;
    let (source, room, cpu_content_hash) = match crate::mem::gpu_address(p.address) {
        Some((va, room)) => (va, room, None),
        None => match u32::try_from(p.layout.size).ok().and_then(|sz| cpu_buffer_copy_hashed(p.address, sz, 256)) {
            Some((_, _, va, hash)) => (va, p.layout.size, Some(hash)),
            None => {
                COUNTS[6].fetch_add(1, Relaxed);
                return None;
            }
        },
    };
    // SAFETY: a live texture.
    let desc = unsafe { p.texture.GetDesc() };
    let l = &p.layout;
    let block = l.desc.block.max(1);
    let eb = l.desc.element_bytes;
    let mut tables: Vec<u32> = Vec::new();
    let mut subs = Vec::new();
    let mut staging = 0u64;
    let mut reach = 0u64;
    let host_mips = p.mips.saturating_sub(p.base_mip).max(1);
    for slice in 0..p.slices {
        for mip in from..to {
            let index = (mip - p.base_mip) + slice * host_mips;
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut rows = 0u32;
            let mut total = 0u64;
            let base = staging.next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
            // SAFETY: out pointers of ours for one subresource.
            unsafe {
                g.device.GetCopyableFootprints(&desc, index, 1, base, Some(&mut fp), Some(&mut rows), None, Some(&mut total))
            };
            let m = l.mips.get(mip as usize)?;
            let w = fp.Footprint.Width.div_ceil(block).min(m.width);
            let h = rows.min(m.height);
            let d = if p.three_d { fp.Footprint.Depth.min(m.depth) } else { 1 };
            let col = tables.len() as u32 * 4;
            let z0 = if p.three_d { 0 } else { slice };
            let origin = l.offset(mip, 0, 0, z0).ok()?;
            let mut widest = 0u64;
            for x in 0..w {
                let o = l.offset(mip, x, 0, z0).ok()?;
                widest = widest.max(o - origin);
                tables.push((o - origin) as u32);
            }
            let row = tables.len() as u32 * 4;
            for z in 0..d {
                for y in 0..h {
                    let o = l.offset(mip, 0, y, if p.three_d { z } else { slice }).ok()?;
                    reach = reach.max(o + widest + u64::from(eb));
                    tables.push(o as u32);
                }
            }
            let pitch = fp.Footprint.RowPitch;
            subs.push(Sub { index, footprint: fp, k: [w, h, d, eb, col, row, pitch, pitch * rows, fp.Offset as u32] });
            staging = base + total;
        }
    }
    if reach > room || staging > u64::from(u32::MAX) {
        COUNTS[6].fetch_add(1, Relaxed);
        return None;
    }
    Some(Some(Job {
        address: p.address,
        texture: p.texture.clone(),
        source,
        tables,
        subs,
        staging,
        mapped_pages: p.track.mapped_pages.clone(),
        detiled_from: from,
        page_hashes,
        cpu_content_hash,
        urgent,
    }))
}

/// Queues the detile of `p` for mip levels `from..to`.
fn queue_range(p: &Placed, from: u32, to: u32) -> bool {
    let Some(opt) = build_job(p, from, to, None, false) else {
        return false;
    };
    let Some(job) = opt else {
        return true;
    };
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    // Dedupe: if this host texture is already queued for this submission, replace it instead of detiling twice.
    if let Some(existing) = pending.iter_mut().find(|j| j.texture.as_raw() == job.texture.as_raw()) {
        *existing = job;
    } else {
        pending.push(job);
        COUNTS[3].fetch_add(1, Relaxed);
    }
    true
}

const SHADER: &str = r#"
ByteAddressBuffer src : register(t0);
ByteAddressBuffer tab : register(t1);
RWByteAddressBuffer dst : register(u0);
cbuffer K : register(b0) { uint W; uint H; uint D; uint EB; uint COL; uint ROW; uint PITCH; uint SLICE; uint DST; };
uint byte_at(uint a) { return src.Load(a & ~3u) >> ((a & 3u) * 8u); }
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint y = id.y, z = id.z;
    if (y >= H || z >= D) return;
    uint row = tab.Load(ROW + (z * H + y) * 4);
    uint outrow = DST + z * SLICE + y * PITCH;
    if (EB >= 4) {
        uint x = id.x;
        if (x >= W) return;
        uint at = row + tab.Load(COL + x * 4);
        for (uint k = 0; k < EB; k += 4) dst.Store(outrow + x * EB + k, src.Load(at + k));
    } else {
        uint per = 4 / EB;
        uint x0 = id.x * per;
        if (x0 >= W) return;
        uint mask = EB == 1 ? 0xffu : 0xffffu;
        uint v = 0;
        for (uint k = 0; k < per; k++) {
            uint x = x0 + k;
            if (x < W) v |= (byte_at(row + tab.Load(COL + x * 4)) & mask) << (k * EB * 8);
        }
        dst.Store(outrow + x0 * EB, v);
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass() -> Option<&'static Pass> {
    static P: OnceLock<Option<Pass>> = OnceLock::new();
    P.get_or_init(|| {
        let g = gpu()?;
        // SAFETY (all): plain creation from data of ours.
        unsafe {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            if let Err(e) = D3DCompile(
                SHADER.as_ptr().cast(),
                SHADER.len(),
                s!("nova detile"),
                None,
                None::<&windows::Win32::Graphics::Direct3D::ID3DInclude>,
                s!("main"),
                s!("cs_5_0"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            ) {
                let text = errors.map(|b| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()))
                        .into_owned()
                });
                tracing::error!(target: "nova", error = %e, ?text, "nova textures: the detile shader does not compile");
                return None;
            }
            let code = code?;
            let constants = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 9 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let view = |kind, register| D3D12_ROOT_PARAMETER {
                ParameterType: kind,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: register, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let params = [
                constants,
                view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ];
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                ..Default::default()
            };
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).ok()?;
            let blob = blob?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = g.device.CreateRootSignature(0, bytes).ok()?;
            let pso: ID3D12PipelineState = g
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.GetBufferPointer(), BytecodeLength: code.GetBufferSize() },
                    ..Default::default()
                })
                .ok()?;
            tracing::warn!(target: "nova", "nova textures: detile pass ready");
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

fn buffer(heap: D3D12_HEAP_TYPE, bytes: u64, unordered: bool) -> Option<ID3D12Resource> {
    let g = gpu()?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if unordered { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let state = if heap == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
    let mut r: Option<ID3D12Resource> = None;
    let _va = crate::mem::driver_allocates();
    // SAFETY: plain creation.
    unsafe {
        g.device
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r)
            .ok()?;
    }
    r
}

const DETILE_STAGING_STEADY_CAP: u64 = 32 << 20;
const DETILE_TABLES_STEADY_CAP: u64 = 8 << 20;
const DETILE_POOL_SHRINK_IDLE_MS: u64 = 15_000;
const DETILE_POOL_KEEP_SLOTS: usize = 2;

fn should_shrink_pool_buf(cap: u64, steady_cap: u64, last_large_ms: u64, now: u64) -> bool {
    cap > steady_cap && now.saturating_sub(last_large_ms) >= DETILE_POOL_SHRINK_IDLE_MS
}

struct DetileSlot {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: u64,
    /// Persistently mapped UPLOAD buffer reused for all jobs' offset tables in a submission: (res, ptr, gpu_va, cap).
    tables: Option<(ID3D12Resource, *mut u8, u64, u64)>,
    /// DEFAULT UAV buffer reused sequentially for every job's detile staging in a submission: (res, gpu_va, cap).
    staging: Option<(ID3D12Resource, u64, u64)>,
    last_used_ms: u64,
    last_large_staging_ms: u64,
    last_large_tables_ms: u64,
}

/// Releases oversized detile staging/table pool buffers (and buffers on extra idle burst slots) once their
/// GPU fence has completed and they have not been needed above steady-state thresholds for `DETILE_POOL_SHRINK_IDLE_MS`.
pub fn shrink_detile_pools() {
    let Some(g) = gpu() else {
        return;
    };
    let done = g.done();
    let now = now_ms();
    let mut dropped: Vec<ID3D12Resource> = Vec::new();
    let mut freed_bytes: u64 = 0;
    {
        let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
        for (idx, l) in lists.iter_mut().enumerate() {
            if l.fence > done {
                continue;
            }
            let extra_idle = idx >= DETILE_POOL_KEEP_SLOTS
                && now.saturating_sub(l.last_used_ms) >= DETILE_POOL_SHRINK_IDLE_MS;
            if l.staging
                .as_ref()
                .is_some_and(|s| extra_idle || should_shrink_pool_buf(s.2, DETILE_STAGING_STEADY_CAP, l.last_large_staging_ms, now))
                && let Some((old, _, old_cap)) = l.staging.take()
            {
                DETILE_POOL_BYTES.fetch_sub(old_cap, Relaxed);
                freed_bytes += old_cap;
                dropped.push(old);
            }
            if l.tables
                .as_ref()
                .is_some_and(|t| extra_idle || should_shrink_pool_buf(t.3, DETILE_TABLES_STEADY_CAP, l.last_large_tables_ms, now))
                && let Some((old, _, _, old_cap)) = l.tables.take()
            {
                DETILE_POOL_BYTES.fetch_sub(old_cap, Relaxed);
                freed_bytes += old_cap;
                dropped.push(old);
            }
        }
    }
    drop(dropped);
    if freed_bytes > 0 {
        tracing::info!(
            target: "nova",
            freed_mb = freed_bytes >> 20,
            pool_mb = DETILE_POOL_BYTES.load(Relaxed) >> 20,
            "nova textures: shrank idle detile staging pool"
        );
    }
}

// SAFETY: D3D12 objects are free-threaded; `tables` pointer stays valid for the lifetime of its `ID3D12Resource`
// and is only written while the slot's fence has completed (`fence <= done`).
unsafe impl Send for DetileSlot {}

/// Lists of ours for detiles and the fence value of their last submission.
static LISTS: Mutex<Vec<DetileSlot>> = Mutex::new(Vec::new());

/// A recorded detile list: which of ours (to note its submission), its held textures, and generation commits to
/// publish only when GPU queue submission succeeds.
pub struct Detiles {
    pub list: ID3D12CommandList,
    slot: usize,
    keep: Keep,
    commits: Vec<SourceCommit>,
}

/// Cumulative CPU time and planned work for one detile job class.
#[derive(Clone, Copy, Default)]
pub(crate) struct DetileSourceProfile {
    /// Time in mirror synchronization, excluding the fence wait below.
    pub(crate) sync_ns: u64,
    pub(crate) wait_ns: u64,
    /// Calls to wait on an incomplete detile fence.
    pub(crate) wait_count: u64,
    /// Ordered page slots examined by mirror sync, including holes and slots without mirrors.
    pub(crate) mirror_slots: u64,
    pub(crate) selected_jobs: u64,
    /// Sum of selected detile footprints. The staging buffer is reused across jobs.
    pub(crate) selected_staging_bytes: u64,
}

impl DetileSourceProfile {
    fn add(&mut self, sample: Self) {
        self.sync_ns += sample.sync_ns;
        self.wait_ns += sample.wait_ns;
        self.wait_count += sample.wait_count;
        self.mirror_slots += sample.mirror_slots;
        self.selected_jobs += sample.selected_jobs;
        self.selected_staging_bytes += sample.selected_staging_bytes;
    }
}

/// Exclusive CPU phases within `record_for_submit`, collected only with `NOVA_PROFILE=1`.
#[derive(Clone, Copy, Default)]
pub(crate) struct DetileProfile {
    /// Queue selection, texture lookup and job preparation, including CPU-only source hashes and copies.
    pub(crate) prepare_ns: u64,
    /// Detile list slot and staging/table buffer preparation.
    pub(crate) pool_ns: u64,
    /// Native list reset, recording and close, including debug-message handling.
    pub(crate) record_ns: u64,
    pub(crate) urgent: DetileSourceProfile,
    pub(crate) background: DetileSourceProfile,
}

static DETILE_PROFILE: OnceLock<Mutex<DetileProfile>> = OnceLock::new();

pub(crate) fn detile_profile() -> DetileProfile {
    DETILE_PROFILE.get().map_or_else(DetileProfile::default, |p| *p.lock().unwrap_or_else(|e| e.into_inner()))
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

struct PoolTimer<'a> {
    start: Instant,
    ns: &'a mut u64,
}

impl Drop for PoolTimer<'_> {
    fn drop(&mut self) {
        *self.ns = elapsed_ns(self.start);
    }
}

fn wait_for_detile_fence(fence: u64, profile: bool) -> Option<u64> {
    if fence > 0
        && let Some(g) = gpu()
        && g.done() < fence
    {
        let started = profile.then(Instant::now);
        g.wait_for(fence);
        started.map(elapsed_ns)
    } else {
        None
    }
}

fn sync_detile_mirrors(
    pages: &[Option<u64>],
    hashes: &[Option<u128>],
    fence: u64,
    profile: Option<&mut DetileSourceProfile>,
) -> crate::mem::MirrorSyncResult {
    let started = profile.is_some().then(Instant::now);
    let mut wait_ns = None;
    let sync = crate::mem::sync_mirror_pages(pages, hashes, || {
        wait_ns = wait_for_detile_fence(fence, started.is_some());
    });
    if let (Some(p), Some(started)) = (profile, started) {
        let wait = wait_ns.unwrap_or(0);
        p.wait_ns += wait;
        p.wait_count += u64::from(wait_ns.is_some());
        p.sync_ns += elapsed_ns(started).saturating_sub(wait);
        p.mirror_slots += pages.len() as u64;
    }
    sync
}

/// Checks CPU-backed placed textures actually consumed by the submitting command list(s) and builds urgent detile
/// jobs for any whose physical mapping or source bytes changed since their last successfully submitted detile.
fn prepare_urgent_jobs(used_addrs: &[u64], mut profile: Option<&mut DetileSourceProfile>) -> Vec<Job> {
    if used_addrs.is_empty() {
        return Vec::new();
    }
    static COLD_INTERVAL: OnceLock<u64> = OnceLock::new();
    let cold_interval = *COLD_INTERVAL.get_or_init(|| {
        std::env::var("NOVA_URGENT_COLD_INTERVAL")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(16)
    });
    let cur_epoch = crate::mem::mapping_epoch();
    let cur_frame = crate::present::PRESENT_FRAME.load(Relaxed);
    let now = now_ms();

    // Batch-snapshot only active CPU-backed candidates under a single `TEXTURES` lock acquisition, skipping
    // proven-cold static textures between periodic re-verification frames so we don't full-hash unchanged RAM
    // on every sub-frame ExecuteCommandLists submission.
    let mut to_check: Vec<(u64, usize, u64, u32, SourceTrack, bool)> = Vec::new();
    let mut seen: Option<HashSet<u64>> = (used_addrs.len() > 1).then(|| HashSet::with_capacity(used_addrs.len()));
    {
        let mut guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(all) = guard.as_mut() {
            for &addr in used_addrs {
                if let Some(s) = seen.as_mut()
                    && !s.insert(addr)
                {
                    continue;
                }
                let Some(p) = all.get_mut(&addr) else {
                    continue;
                };
                if !p.is_dynamic_candidate() {
                    continue;
                }
                p.last_used_ms = now;
                let old_pages = if p.track.mapping_epoch != cur_epoch { Some(p.pages.clone()) } else { None };
                let layout_size = p.layout.size;
                let mapping_changed = p.track.refresh_mapping(cur_epoch, || {
                    let mapped = crate::mem::pages_of(addr, layout_size);
                    let flat: Vec<u64> = mapped.iter().flatten().copied().collect();
                    let cpu_backed = crate::mem::has_mirrored_page(&flat)
                        || (crate::mem::gpu_address(addr).is_none()
                            && nova_d3d12x::device::backend().cpu_reaches(addr, layout_size));
                    (mapped, cpu_backed)
                });
                if let Some(old_pages) = old_pages
                    && mapping_changed
                {
                    let new_flat: Vec<u64> = p.track.mapped_pages.iter().flatten().copied().collect();
                    unregister_pages(addr, &old_pages);
                    register_pages(addr, &new_flat);
                    p.pages = new_flat;
                }
                if !p.track.cpu_backed && !mapping_changed {
                    continue;
                }
                if !mapping_changed
                    && p.track.should_skip_cold_check(addr, cur_frame, p.detiled_from, cold_interval)
                {
                    continue;
                }
                // A CPU producer can write again between two submissions within one present interval.
                // Hot/newly-created/remapped textures always check their last committed digests immediately.
                to_check.push((
                    addr,
                    p.texture.as_raw() as usize,
                    p.layout.size,
                    p.detiled_from,
                    p.track.clone(),
                    mapping_changed,
                ));
            }
        }
    }
    if to_check.is_empty() {
        return Vec::new();
    }

    // Perform full-page hashing and mirror copies outside `TEXTURES` lock so worker recording threads never stall.
    let mut unchanged: Vec<(u64, usize)> = Vec::new();
    let mut to_build: Vec<(u64, usize, Option<Vec<Option<u128>>>, bool)> = Vec::new();
    for (addr, tex_raw, layout_size, detiled_from, track, mapping_changed) in to_check {
        SUBMIT_SYNC[0].fetch_add(1, Relaxed);
        if !track.mapped_pages.is_empty() {
            let sync = sync_detile_mirrors(
                &track.mapped_pages,
                &track.page_hashes,
                track.last_detile_fence,
                profile.as_deref_mut(),
            );
            if sync.any_mirrored {
                if !track.needs_mirror_detile(sync.changed, mapping_changed, detiled_from) {
                    unchanged.push((addr, tex_raw));
                } else {
                    to_build.push((addr, tex_raw, Some(sync.hashes), true));
                }
                continue;
            }
        }
        // CPU-only RAM placed texture (`gpu_address == None`).
        if crate::mem::gpu_address(addr).is_none()
            && let Some(now_hash) = full_cpu_hash(addr, layout_size)
        {
            if track.needs_cpu_detile(now_hash, mapping_changed, detiled_from) {
                to_build.push((addr, tex_raw, None, false));
            } else {
                unchanged.push((addr, tex_raw));
            }
        }
    }

    let mut urgent = Vec::with_capacity(to_build.len());
    if !unchanged.is_empty() || !to_build.is_empty() {
        let mut guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(all) = guard.as_mut() {
            for (addr, tex_raw) in unchanged {
                if let Some(p) = all.get_mut(&addr)
                    && p.texture.as_raw() as usize == tex_raw
                {
                    p.track.note_unchanged(cur_frame);
                }
            }
            for (addr, tex_raw, hashes, is_mirror) in to_build {
                if let Some(p) = all.get(&addr)
                    && p.texture.as_raw() as usize == tex_raw
                    && let Some(Some(job)) = build_job(p, 0, p.mips, hashes, true)
                {
                    SUBMIT_SYNC[if is_mirror { 1 } else { 2 }].fetch_add(1, Relaxed);
                    urgent.push(job);
                }
            }
        }
    }
    urgent
}

/// Synchronizes any CPU-backed placed textures referenced by the submitting command list(s) (`used_addrs`), then
/// records urgent and queued detiles into a list of ours submitted immediately before those command lists.
/// Urgent jobs for `used_addrs` are always scheduled ahead of the background staging budget.
pub fn record_for_submit(used_addrs: &[u64]) -> Option<Detiles> {
    if !crate::draw::profiling() {
        return prepare_detile_batch(used_addrs, None);
    }
    let started = Instant::now();
    let mut sample = DetileProfile::default();
    let detiles = prepare_detile_batch(used_addrs, Some(&mut sample));
    sample.prepare_ns = elapsed_ns(started).saturating_sub(
        sample.pool_ns + sample.record_ns + sample.urgent.sync_ns + sample.urgent.wait_ns
            + sample.background.sync_ns + sample.background.wait_ns,
    );
    let mut totals = DETILE_PROFILE.get_or_init(|| Mutex::new(DetileProfile::default()))
        .lock().unwrap_or_else(|e| e.into_inner());
    totals.prepare_ns += sample.prepare_ns;
    totals.pool_ns += sample.pool_ns;
    totals.record_ns += sample.record_ns;
    totals.urgent.add(sample.urgent);
    totals.background.add(sample.background);
    detiles
}

fn prepare_detile_batch(used_addrs: &[u64], mut profile: Option<&mut DetileProfile>) -> Option<Detiles> {
    if let Some(q) = CPU_QUEUED.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        q.clear();
    }
    fonts_check();
    let urgent = prepare_urgent_jobs(used_addrs, profile.as_deref_mut().map(|p| &mut p.urgent));
    let copies = {
        let mut q = QUEUED.write().unwrap_or_else(|e| e.into_inner());
        let c = std::mem::take(&mut *CB_COPIES.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(q) = q.as_mut() {
            q.clear();
        }
        c
    };
    let selected = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if p.is_empty() && urgent.is_empty() && copies.is_empty() {
            return None;
        }
        // Cap per-submission background detile budget (default 16 MiB; override via NOVA_DETILE_BUDGET_MB)
        // and job count (`MAX_BG_JOBS_PER_SUBMIT`) so heavy world-load bursts spread smoothly across frames
        // instead of stalling 45-60 ms on one frame or tripping Windows' 2s TDR (`0x887A0007`) on AMD/16 GB RAM systems.
        static BUDGET_BYTES: OnceLock<u64> = OnceLock::new();
        let budget = *BUDGET_BYTES.get_or_init(|| {
            std::env::var("NOVA_DETILE_BUDGET_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&mb| (4..=512).contains(&mb))
                .unwrap_or(16)
                << 20
        });
        select_batch(&mut p, urgent, budget, MAX_BG_JOBS_PER_SUBMIT, |j| j.staging, |j| j.texture.as_raw() as usize)
    };
    // Batch-snapshot `(page_hashes, last_detile_fence)` for selected background jobs under a single `TEXTURES` lock
    // instead of re-locking per job.
    let has_bg_mirrored = selected.iter().any(|j| !j.urgent && !j.mapped_pages.is_empty());
    let bg_snapshots: Vec<(Vec<Option<u128>>, u64)> = if has_bg_mirrored {
        let guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        selected
            .iter()
            .map(|j| {
                if j.urgent || j.mapped_pages.is_empty() {
                    (Vec::new(), 0)
                } else {
                    guard
                        .as_ref()
                        .and_then(|all| all.get(&j.address))
                        .filter(|p| p.texture.as_raw() == j.texture.as_raw())
                        .map_or_else(|| (Vec::new(), 0), |p| (p.track.page_hashes.clone(), p.track.last_detile_fence))
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    // Sync CPU-RAM mirrored pages for any non-urgent queued jobs not already synced in `prepare_urgent_jobs`,
    // waiting on any still-in-flight detile fence before overwriting mirror tiles in place.
    // Enforce a strict wall-clock budget (`NOVA_DETILE_BG_MS`, default 2.5 ms) on background detiles so remaining
    // background jobs defer cleanly to the next submission while urgent jobs stay unthrottled.
    let bg_budget_ns = detile_bg_budget_ns();
    let has_urgent = selected.iter().any(|j| j.urgent);
    let bg_started = Instant::now();
    let mut bg_admitted = 0usize;
    let mut bg_exhausted = false;
    let mut jobs = Vec::with_capacity(selected.len());
    let mut deferred = Vec::new();
    for (idx, mut j) in selected.into_iter().enumerate() {
        if j.urgent {
            if let Some(p) = profile.as_deref_mut() {
                p.urgent.selected_jobs += 1;
                p.urgent.selected_staging_bytes += j.staging;
            }
            jobs.push(j);
            continue;
        }
        if bg_exhausted || should_defer_bg_job(elapsed_ns(bg_started), bg_budget_ns, bg_admitted, has_urgent) {
            bg_exhausted = true;
            deferred.push(j);
            continue;
        }
        if !j.mapped_pages.is_empty() {
            let (prev_hashes, last_fence) = bg_snapshots
                .get(idx)
                .map_or((&[][..], 0), |(h, f)| (h.as_slice(), *f));
            let sync = sync_detile_mirrors(
                &j.mapped_pages,
                prev_hashes,
                last_fence,
                profile.as_deref_mut().map(|p| &mut p.background),
            );
            if sync.any_mirrored {
                j.page_hashes = Some(sync.hashes);
            }
        }
        if let Some(p) = profile.as_deref_mut() {
            p.background.selected_jobs += 1;
            p.background.selected_staging_bytes += j.staging;
        }
        bg_admitted += 1;
        jobs.push(j);
    }
    if !deferred.is_empty() {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if p.is_empty() {
            *p = deferred;
        } else {
            let newer: HashSet<usize> = p.iter().map(|j| j.texture.as_raw() as usize).collect();
            deferred.retain(|j| !newer.contains(&(j.texture.as_raw() as usize)));
            deferred.append(&mut *p);
            *p = deferred;
        }
    }
    if jobs.is_empty() && copies.is_empty() {
        return None;
    }
    let started = profile.is_some().then(Instant::now);
    let detiles = record_detile_batch(jobs, copies, profile.as_deref_mut().map(|p| &mut p.pool_ns));
    if let (Some(p), Some(started)) = (profile, started) {
        p.record_ns = elapsed_ns(started).saturating_sub(p.pool_ns);
    }
    detiles
}

fn record_detile_batch(mut jobs: Vec<Job>, copies: Vec<CbCopy>, pool_ns: Option<&mut u64>) -> Option<Detiles> {
    let pool_timer = pool_ns.map(|ns| PoolTimer { start: Instant::now(), ns });
    let g = gpu()?;
    let pass = pass()?;
    let done = g.done();
    let total_tables: u64 = jobs.iter().map(|j| (j.tables.len() as u64 * 4).next_multiple_of(256)).sum();
    let max_staging: u64 = jobs.iter().map(|j| j.staging).max().unwrap_or(0);
    let now = now_ms();
    let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    let slot = match lists.iter().position(|l| l.fence <= done) {
        Some(i) => i,
        None => {
            let _va = crate::mem::driver_allocates();
            // SAFETY: plain creation.
            unsafe {
                let alloc: ID3D12CommandAllocator = g.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = g.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).ok()?;
                list.Close().ok()?;
                lists.push(DetileSlot {
                    alloc,
                    list,
                    fence: 0,
                    tables: None,
                    staging: None,
                    last_used_ms: now,
                    last_large_staging_ms: 0,
                    last_large_tables_ms: 0,
                });
                DETILE_POOL_SLOTS.store(lists.len() as u64, Relaxed);
            }
            lists.len() - 1
        }
    };
    // (Not reused before the submission notes its fence value.)
    lists[slot].fence = u64::MAX;
    lists[slot].last_used_ms = now;
    if max_staging > DETILE_STAGING_STEADY_CAP {
        lists[slot].last_large_staging_ms = now;
    }
    if total_tables > DETILE_TABLES_STEADY_CAP {
        lists[slot].last_large_tables_ms = now;
    }
    // Grow this slot's reusable tables/staging buffers only if needed (0 CreateCommittedResource on steady state!).
    let mut keep = Vec::new();
    let mut commits = Vec::with_capacity(jobs.len());
    let pooled_tables = if total_tables > 0 {
        let need_new = lists[slot].tables.as_ref().is_none_or(|t| t.3 < total_tables);
        if need_new {
            let cap = total_tables.next_power_of_two().max(4 << 20);
            if let Some(res) = buffer(D3D12_HEAP_TYPE_UPLOAD, cap, false) {
                let mut at: *mut std::ffi::c_void = std::ptr::null_mut();
                // SAFETY: freshly created UPLOAD buffer, stays mapped for the lifetime of `res`.
                if unsafe { res.Map(0, None, Some(&mut at)) }.is_ok() && !at.is_null() {
                    let va = unsafe { res.GetGPUVirtualAddress() };
                    DETILE_POOL_ALLOCS.fetch_add(1, Relaxed);
                    DETILE_POOL_BYTES.fetch_add(cap, Relaxed);
                    if let Some((old, _, _, old_cap)) = lists[slot].tables.replace((res, at.cast::<u8>(), va, cap)) {
                        DETILE_POOL_BYTES.fetch_sub(old_cap, Relaxed);
                        keep.push(old);
                    }
                    if cap > DETILE_TABLES_STEADY_CAP {
                        lists[slot].last_large_tables_ms = now;
                    }
                }
            }
        }
        lists[slot].tables.as_ref().filter(|t| t.3 >= total_tables).map(|(r, p, va, _)| (r.clone(), *p, *va))
    } else {
        None
    };
    let pooled_staging = if max_staging > 0 {
        let need_new = lists[slot].staging.as_ref().is_none_or(|s| s.2 < max_staging);
        if need_new {
            let cap = max_staging.next_power_of_two().max(16 << 20);
            if let Some(res) = buffer(D3D12_HEAP_TYPE_DEFAULT, cap, true) {
                // SAFETY: freshly created DEFAULT UAV buffer.
                let va = unsafe { res.GetGPUVirtualAddress() };
                DETILE_POOL_ALLOCS.fetch_add(1, Relaxed);
                DETILE_POOL_BYTES.fetch_add(cap, Relaxed);
                if let Some((old, _, old_cap)) = lists[slot].staging.replace((res, va, cap)) {
                    DETILE_POOL_BYTES.fetch_sub(old_cap, Relaxed);
                    keep.push(old);
                }
                if cap > DETILE_STAGING_STEADY_CAP {
                    lists[slot].last_large_staging_ms = now;
                }
            }
        }
        lists[slot].staging.as_ref().filter(|s| s.2 >= max_staging).map(|(r, va, _)| (r.clone(), *va))
    } else {
        None
    };
    let (a, l) = (lists[slot].alloc.clone(), lists[slot].list.clone());
    drop(lists);
    drop(pool_timer);
    let unused = |slot: usize| {
        if let Some(e) = LISTS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(slot) {
            e.fence = 0;
        }
    };
    if !jobs.is_empty() && (pooled_tables.is_none() || pooled_staging.is_none()) {
        static TOLD: AtomicU64 = AtomicU64::new(0);
        if TOLD.fetch_add(1, Relaxed) < 8 {
            tracing::warn!(target: "nova", total_tables, max_staging, "nova: detile pool cannot fit this batch");
        }
        // A failed growth can leave an undersized buffer in the slot. The capacity checks
        // above keep the detile loop out of that buffer. Constant-buffer copies can still run.
        if copies.is_empty() {
            unused(slot);
            return None;
        }
    }
    // SAFETY (all): a list of ours the GPU is done with; resources kept until the GPU passes this submission.
    unsafe {
        let _ = a.Reset();
        if l.Reset(&a, None).is_err() {
            unused(slot);
            return None;
        }
        // The constant buffers first (buffers: promoted to copy states here, back to COMMON after this submission).
        if let Some((r, _)) = ring() {
            for c in &copies {
                l.CopyBufferRegion(r, c.2, &c.0, c.1, c.3);
            }
        }
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        let job_count = jobs.len();
        let mut table_off: u64 = 0;
        if let (Some((_t_res, t_ptr, t_va)), Some((s_res, s_va))) = (pooled_tables, pooled_staging) {
            for (idx, job) in jobs.drain(..).enumerate() {
                let bytes = (job.tables.len() as u64 * 4).next_multiple_of(256);
                std::ptr::copy_nonoverlapping(job.tables.as_ptr(), t_ptr.add(table_off as usize).cast::<u32>(), job.tables.len());
                l.SetComputeRootShaderResourceView(1, job.source);
                l.SetComputeRootShaderResourceView(2, t_va + table_off);
                l.SetComputeRootUnorderedAccessView(3, s_va);
                table_off += bytes;
                for sub in &job.subs {
                    let [w, h, d, eb, ..] = sub.k;
                    l.SetComputeRoot32BitConstants(0, 9, sub.k.as_ptr().cast(), 0);
                    let across = if eb >= 4 { w } else { w.div_ceil(4 / eb) };
                    l.Dispatch(across.div_ceil(8), h.div_ceil(8), d.max(1));
                }
                l.ResourceBarrier(&[
                    crate::present::transition(&s_res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    crate::present::transition(&job.texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                let mut copied_any = false;
                for sub in &job.subs {
                    // Fast alignment/bounds check without calling `GetCopyableFootprints` COM per subresource.
                    if sub.footprint.Footprint.RowPitch % 256 != 0
                        || sub.footprint.Offset % 512 != 0
                        || sub.footprint.Offset >= job.staging
                    {
                        let n = COPIES_REFUSED.fetch_add(1, Relaxed);
                        if n < 12 {
                            tracing::error!(target: "nova", index = sub.index, footprint = ?sub.footprint, staging = job.staging, "nova: a detile copy left out (alignment/bounds)");
                        }
                        continue;
                    }
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&job.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub.index },
                    };
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&s_res),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: sub.footprint },
                    };
                    l.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                    COUNTS[5].fetch_add(u64::from(sub.k[7]) * u64::from(sub.k[2].max(1)), Relaxed);
                    copied_any = true;
                }
                if idx + 1 < job_count {
                    l.ResourceBarrier(&[
                        crate::present::transition(&s_res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                        crate::present::transition(&job.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
                    ]);
                } else {
                    l.ResourceBarrier(&[crate::present::transition(&job.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
                }
                COUNTS[4].fetch_add(1, Relaxed);
                DETILE_POOL_HITS.fetch_add(1, Relaxed);
                if copied_any {
                    commits.push(SourceCommit {
                        address: job.address,
                        texture_raw: job.texture.as_raw() as usize,
                        detiled_from: job.detiled_from,
                        page_hashes: job.page_hashes,
                        cpu_content_hash: job.cpu_content_hash,
                    });
                }
                keep.push(job.texture);
            }
        }
        let closed = l.Close();
        // (Under the debug layer: what it said about this list's calls, read now, next to them.)
        crate::present::debug_messages();
        if let Err(e) = closed {
            static TOLD: AtomicU64 = AtomicU64::new(0);
            if TOLD.fetch_add(1, Relaxed) < 8 {
                tracing::error!(target: "nova", error = %e, "nova: the detile list was refused at Close; not run");
            }
            crate::present::debug_messages();
            unused(slot);
            return None;
        }
        Some(Detiles { list: l.cast().ok()?, slot, keep: Keep(keep), commits })
    }
}

/// The detile list was submitted at fence value `v` (None: it was not): commits published source generations on
/// success and defers resource drops until the GPU passes the submission.
pub fn submitted(d: Detiles, v: Option<u64>) {
    let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = lists.get_mut(d.slot) {
        l.fence = v.unwrap_or(0);
    }
    drop(lists);
    if let Some(fence) = v
        && !d.commits.is_empty()
    {
        let mut guard = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(all) = guard.as_mut() {
            for c in d.commits {
                if let Some(p) = all.get_mut(&c.address)
                    && p.texture.as_raw() as usize == c.texture_raw
                {
                    p.detiled_from = p.detiled_from.min(c.detiled_from);
                    p.track.commit_submit(fence, c.page_hashes, c.cpu_content_hash);
                }
            }
        }
    }
    let keep = d.keep;
    crate::present::after_gpu(Box::new(move || drop(keep)));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asset-free model of a 64 KiB physical RAM page, its GPU mirror tile, and a detiled host texture,
    /// exercising `SourceTrack` and `select_batch` directly without D3D12 or game files.
    struct SimPlane {
        pages: Vec<Vec<u8>>,
        mirror_tiles: Vec<Vec<u8>>,
        detiled_bytes: Vec<u8>,
        detiled_from: u32,
        track: SourceTrack,
        detile_count: u32,
        copy_count: u32,
        waited_fences: Vec<u64>,
    }

    impl SimPlane {
        fn new(pfn_base: u64, page_count: usize) -> Self {
            let pages = (0..page_count).map(|_| vec![0u8; 65536]).collect();
            let mirror_tiles = (0..page_count).map(|_| vec![0u8; 65536]).collect();
            let mapped: Vec<Option<u64>> = (0..page_count).map(|i| Some(pfn_base + (i as u64) * 16)).collect();
            Self {
                pages,
                mirror_tiles,
                detiled_bytes: vec![0u8; page_count * 65536],
                detiled_from: u32::MAX,
                track: SourceTrack::new(mapped, 0, true),
                detile_count: 0,
                copy_count: 0,
                waited_fences: Vec::new(),
            }
        }

        fn hash_page(bytes: &[u8]) -> u128 {
            let mut h = crate::mem::FullHasher::new();
            h.update(bytes);
            h.finish()
        }

        fn sync_and_submit(&mut self, cur_epoch: u64, mapped: Vec<Option<u64>>, gpu_done: u64, submit_fence: Option<u64>) -> bool {
            let mapping_changed = self.track.refresh_mapping(cur_epoch, || (mapped, true));
            let mut new_hashes = Vec::with_capacity(self.pages.len());
            let mut due = Vec::new();
            for (i, page) in self.pages.iter().enumerate() {
                let h = Self::hash_page(page);
                if self.track.page_hashes.get(i).copied().flatten() != Some(h) {
                    due.push(i);
                }
                new_hashes.push(Some(h));
            }
            let sync_changed = !due.is_empty() || self.track.page_hashes.len() != self.track.mapped_pages.len();
            if !self.track.needs_mirror_detile(sync_changed, mapping_changed, self.detiled_from) {
                return false;
            }
            if !due.is_empty() && self.track.last_detile_fence > gpu_done {
                self.waited_fences.push(self.track.last_detile_fence);
            }
            for &i in &due {
                self.mirror_tiles[i].copy_from_slice(&self.pages[i]);
                new_hashes[i] = Some(Self::hash_page(&self.mirror_tiles[i]));
                self.copy_count += 1;
            }
            // Detile reads from mirror_tiles into detiled_bytes.
            if let Some(fence) = submit_fence {
                for (i, tile) in self.mirror_tiles.iter().enumerate() {
                    self.detiled_bytes[i * 65536..(i + 1) * 65536].copy_from_slice(tile);
                }
                self.detiled_from = 0;
                self.track.commit_submit(fence, Some(new_hashes), None);
                self.detile_count += 1;
                true
            } else {
                // Failed submission: mirror copies may have run, but generation must NOT be committed.
                false
            }
        }
    }

    #[test]
    fn rotating_three_slot_buffers_never_step_backward_without_global_sweep() {
        // 3 rotating buffers (A, B, C), 2 pages each, zero periodic global sweeps.
        let mut ring = [SimPlane::new(0x10_0000, 2), SimPlane::new(0x20_0000, 2), SimPlane::new(0x30_0000, 2)];
        let mut observed = Vec::new();
        let mut fence = 1u64;
        for frame in 0u32..24 {
            let slot = (frame % 3) as usize;
            // Producer writes frame number into an arbitrary unsampled offset (0x31) in page 1.
            ring[slot].pages[1][0x31] = frame as u8;
            let mapped = ring[slot].track.mapped_pages.clone();
            let detiled = ring[slot].sync_and_submit(0, mapped, fence.saturating_sub(1), Some(fence));
            assert!(detiled, "frame {frame} must detile slot {slot} before its consuming draw");
            fence += 1;
            // Consuming draw reads the converted host texture.
            observed.push(ring[slot].detiled_bytes[65536 + 0x31] as u32);
        }
        assert_eq!(observed, (0u32..24).collect::<Vec<_>>());
        for (i, plane) in ring.iter().enumerate() {
            assert_eq!(plane.detile_count, 8, "slot {i} should detile exactly once per 3 frames");
        }
    }

    #[test]
    fn late_producer_and_list_replay_see_current_bytes_without_redundant_copies() {
        let mut plane = SimPlane::new(0x10_0000, 2);
        let mapped = plane.track.mapped_pages.clone();
        // Record happens while RAM holds generation 1; late producer writes generation 2 before submit.
        plane.pages[0][0x31] = 1;
        plane.pages[0][0x31] = 2;
        assert!(plane.sync_and_submit(0, mapped.clone(), 0, Some(10)));
        assert_eq!(plane.detiled_bytes[0x31], 2);
        assert_eq!(plane.copy_count, 2);

        // Replay the same closed command list with unchanged RAM: zero copies, zero detiles.
        assert!(!plane.sync_and_submit(0, mapped.clone(), 10, Some(11)));
        assert_eq!(plane.detile_count, 1);
        assert_eq!(plane.copy_count, 2);

        // Producer updates a single byte on page 1 only, while fence 10 is still in flight (`gpu_done = 9`).
        plane.pages[1][0x31] = 3;
        assert!(plane.sync_and_submit(0, mapped, 9, Some(12)));
        assert_eq!(plane.waited_fences, vec![10], "must wait for in-flight detile before overwriting mirror tile");
        assert_eq!(plane.copy_count, 3, "only the 1 modified page should be recopied");
        assert_eq!(plane.detiled_bytes[65536 + 0x31], 3);
    }

    #[test]
    fn failed_submit_does_not_publish_generation() {
        let mut plane = SimPlane::new(0x10_0000, 1);
        let mapped = plane.track.mapped_pages.clone();
        plane.pages[0][0x31] = 7;
        assert!(plane.sync_and_submit(0, mapped.clone(), 0, Some(1)));
        assert_eq!(plane.detiled_bytes[0x31], 7);

        // Generation 8 fails to submit (`submit_fence = None`).
        plane.pages[0][0x31] = 8;
        assert!(!plane.sync_and_submit(0, mapped.clone(), 1, None));
        assert_eq!(plane.detiled_bytes[0x31], 7, "failed submit must not publish generation 8");

        // Retrying submission still detects generation 8 as stale and publishes it.
        assert!(plane.sync_and_submit(0, mapped, 1, Some(2)));
        assert_eq!(plane.detiled_bytes[0x31], 8);
    }

    #[test]
    fn middle_page_remap_invalidates_cached_hashes_and_redetiles() {
        let mut plane = SimPlane::new(0x10_0000, 3);
        let mapped0 = plane.track.mapped_pages.clone();
        assert!(plane.sync_and_submit(0, mapped0, 0, Some(1)));
        assert_eq!(plane.detile_count, 1);

        // Replace middle PFN without changing base address or page bytes; mapping_epoch advances.
        let remapped = vec![Some(0x10_0000), Some(0x99_0000), Some(0x10_0020)];
        assert!(plane.sync_and_submit(1, remapped.clone(), 1, Some(2)));
        assert_eq!(plane.detile_count, 2, "middle-page remap must invalidate cached hashes and redetile");
        assert_eq!(plane.track.mapped_pages, remapped);
    }

    #[test]
    fn urgent_submission_jobs_are_not_deferred_behind_staging_budget() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct FakeJob {
            key: usize,
            staging: u64,
            generation: u32,
        }
        const BUDGET: u64 = 256 << 20;
        let mut pending = vec![
            FakeJob { key: 1, staging: 150 << 20, generation: 1 },
            FakeJob { key: 2, staging: 150 << 20, generation: 1 },
            FakeJob { key: 99, staging: 12 << 20, generation: 1 }, // stale pending job for urgent texture 99
        ];
        let urgent = vec![FakeJob { key: 99, staging: 12 << 20, generation: 2 }];
        let batch = select_batch(&mut pending, urgent, BUDGET, MAX_BG_JOBS_PER_SUBMIT, |j| j.staging, |j| j.key);
        // Urgent job 99 (gen 2) runs first, replaces stale pending gen 1, and job 1 fits within remaining budget.
        assert_eq!(
            batch,
            vec![
                FakeJob { key: 99, staging: 12 << 20, generation: 2 },
                FakeJob { key: 1, staging: 150 << 20, generation: 1 },
            ]
        );
        // Job 2 stays in pending for the next submission; stale job 99 gen 1 was removed.
        assert_eq!(pending, vec![FakeJob { key: 2, staging: 150 << 20, generation: 1 }]);
    }

    #[test]
    fn tiered_vram_keep_evicts_earlier_on_8gb_budget() {
        let b8 = (7 << 30) + (512 << 20); // 7.5 GiB DXGI budget (8 GB card)
        let b16 = 15 << 30; // 15 GiB DXGI budget (16 GB card)
        // 80% of 7.5 GiB triggers eviction on 8 GB tier (78% threshold, 3 s idle, target 75%).
        let (idle8, target8) = vram_keep(b8, b8 / 100 * 80);
        assert_eq!(idle8, 3_000);
        assert!(target8 > 0 && target8 < u64::MAX);
        // Same 80% on 16 GB tier stays in comfortable keep window (10 min, no target).
        assert_eq!(vram_keep(b16, b16 / 100 * 80), (600_000, u64::MAX));
        // 90% on 16 GB tier evicts only stale textures (30 s idle) down to 82%.
        let (idle16, target16) = vram_keep(b16, b16 / 100 * 90);
        assert_eq!(idle16, 30_000);
        assert_eq!(target16, b16 / 100 * 90 - b16 / 100 * 82);
        // Critical 95% on 16 GB tier drops idle floor to 5 s down to 85%.
        let (idle16_crit, target16_crit) = vram_keep(b16, b16 / 100 * 95);
        assert_eq!(idle16_crit, 5_000);
        assert_eq!(target16_crit, b16 / 100 * 95 - b16 / 100 * 85);
    }

    #[test]
    fn low_mip_pressure_tier_and_hysteresis() {
        let b = 10_000u64 << 20; // exact multiple of 100
        let pct = |p: u64| b / 100 * p;
        // Zero budget never biases.
        assert_eq!(next_mip_bias(0, 0, 100), 0);
        assert_eq!(next_mip_bias(2, 0, 100), 0);
        // Rising pressure: <85% -> 0, 85..93% -> 1, >=93% -> 2.
        assert_eq!(next_mip_bias(0, b, pct(84)), 0);
        assert_eq!(next_mip_bias(0, b, pct(85)), 1);
        assert_eq!(next_mip_bias(0, b, pct(92)), 1);
        assert_eq!(next_mip_bias(0, b, pct(93)), 2);
        assert_eq!(next_mip_bias(1, b, pct(93)), 2);
        // Hysteresis from bias 2: holds 2 at >=85%, steps down to 1 in 70..85%, clears to 0 below 70%.
        assert_eq!(next_mip_bias(2, b, pct(86)), 2);
        assert_eq!(next_mip_bias(2, b, pct(84)), 1);
        assert_eq!(next_mip_bias(2, b, pct(70)), 1);
        assert_eq!(next_mip_bias(2, b, pct(69)), 0);
        // Hysteresis from bias 1: holds 1 in 70..93%, clears to 0 below 70%.
        assert_eq!(next_mip_bias(1, b, pct(84)), 1);
        assert_eq!(next_mip_bias(1, b, pct(70)), 1);
        assert_eq!(next_mip_bias(1, b, pct(69)), 0);
    }

    #[test]
    fn pressure_base_mip_trims_large_multimip_and_protects_ui_rt_small() {
        let mut d = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 2048,
            height: 2048,
            depth_or_array_size: 1,
            mip_levels: 12,
            format: 98, // BC7
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let big = 4 << 20; // 4 MiB
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 0), 0);
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 1), 1);
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 2), 2);
        // Adds on top of streamed first level when safe.
        assert_eq!(pressure_base_mip(&d, 1, 12, big, 1), 2);
        // Protects small textures (< 256 KiB).
        assert_eq!(pressure_base_mip(&d, 0, 12, 128 << 10, 2), 0);
        // Protects single-mip 2D textures (UI, fonts, video planes).
        assert_eq!(pressure_base_mip(&d, 0, 1, big, 2), 0);
        // Protects render targets, depth, and UAV textures.
        d.flags = 1;
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 2), 0);
        d.flags = 2;
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 2), 0);
        d.flags = 4;
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 2), 0);
        // Protects 3D textures.
        d.flags = 0;
        d.dimension = 4;
        assert_eq!(pressure_base_mip(&d, 0, 12, big, 2), 0);
        // Preserves BC 4x4 alignment via trim_base_mip when trimming near the bottom of the chain.
        d.dimension = 3;
        d.width = 8;
        d.height = 8;
        d.mip_levels = 4;
        assert_eq!(pressure_base_mip(&d, 0, 4, big, 2), 1);
    }

    #[test]
    fn detile_pool_shrink_only_triggers_when_oversized_and_idle() {
        assert!(!should_shrink_pool_buf(16 << 20, DETILE_STAGING_STEADY_CAP, 0, 100_000));
        assert!(!should_shrink_pool_buf(128 << 20, DETILE_STAGING_STEADY_CAP, 95_000, 100_000));
        assert!(should_shrink_pool_buf(128 << 20, DETILE_STAGING_STEADY_CAP, 80_000, 100_000));
    }

    #[test]
    fn background_detile_caps_job_count_and_wall_clock_budget() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct SmallJob {
            key: usize,
            staging: u64,
        }
        // 200 tiny (4 KiB) pending background jobs fit inside 16 MiB, but must cap at MAX_BG_JOBS_PER_SUBMIT.
        let mut pending: Vec<SmallJob> = (0..200).map(|i| SmallJob { key: i, staging: 4096 }).collect();
        let urgent = vec![
            SmallJob { key: 1000, staging: 4096 },
            SmallJob { key: 1001, staging: 4096 },
        ];
        let batch = select_batch(&mut pending, urgent, 16 << 20, MAX_BG_JOBS_PER_SUBMIT, |j| j.staging, |j| j.key);
        assert_eq!(batch.len(), 2 + MAX_BG_JOBS_PER_SUBMIT);
        assert_eq!(pending.len(), 200 - MAX_BG_JOBS_PER_SUBMIT);

        // Wall-clock budget parser and deferral policy.
        assert_eq!(parse_bg_budget_ns(None), 2_500_000);
        assert_eq!(parse_bg_budget_ns(Some("4.5")), 4_500_000);
        assert_eq!(parse_bg_budget_ns(Some("-1")), 2_500_000);
        assert_eq!(parse_bg_budget_ns(Some("bad")), 2_500_000);
        assert!(!should_defer_bg_job(1_000_000, 2_500_000, 10, false));
        assert!(!should_defer_bg_job(3_000_000, 2_500_000, 0, false));
        assert!(should_defer_bg_job(3_000_000, 2_500_000, 1, false));
        assert!(should_defer_bg_job(3_000_000, 2_500_000, 0, true));
    }

    #[test]
    fn tex_and_font_watch_throttle_limits_sweeps_to_4hz() {
        let last = AtomicU64::new(0);
        assert!(should_run_throttled(&last, 0, TEX_WATCH_INTERVAL_MS));
        assert!(!should_run_throttled(&last, 0, TEX_WATCH_INTERVAL_MS));
        assert!(!should_run_throttled(&last, 16, TEX_WATCH_INTERVAL_MS));
        assert!(!should_run_throttled(&last, 250, TEX_WATCH_INTERVAL_MS));
        assert!(should_run_throttled(&last, 251, TEX_WATCH_INTERVAL_MS));
        assert!(!should_run_throttled(&last, 500, TEX_WATCH_INTERVAL_MS));
        assert!(should_run_throttled(&last, 501, TEX_WATCH_INTERVAL_MS));
    }

    #[test]
    fn view_of_preserves_r9g9b9e5_and_r32_when_castable_32() {
        assert_eq!(view_of(67, 39, true), 67);
        assert_eq!(view_of(67, 42, true), 67);
        assert_eq!(view_of(67, 39, false), 41);
        assert_eq!(view_of(42, 67, true), 42);
    }
}
