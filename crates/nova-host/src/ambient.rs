//! Scene-radiance indirect-light stand-in ported from Nova / scarlett (`ambient.rs`) for when the
//! ray-tracing BVH builder is off (`NOVA_AMBIENT`, default `0.8`; `0` = off; `constant:<v>` for constant mode).
//!
//! Tracks the scene's actual HDR brightness via `CS_CacheScreenSpaceRadiance` (`Role::Radiance`) averaged into a
//! 64x36 cell grid + slow temporal mean, gathers 1st-order directional SH at 160x90 depth-aware points, and lifts
//! shadowed/indoor pixels in `CS_ScreenProbes_TemporalResolve` (`Role::Resolve`) to match the real HDR exposure
//! (preserving outdoor sky/sun light via `max()` and scrubbing NaN/Inf/magenta probe garbage, plus configurable
//! `NOVA_AMBIENT_SHADE`, `NOVA_AMBIENT_HOLD`, and `NOVA_AMBIENT_CHROMA_SCRUB`). Also caps volumetric air inscattering
//! (`CS_AccumulateLocalLightInscatteringVolume`, `NOVA_AMBIENT_AIR`, default `1.0`) against the real room radiance and
//! replaces sky-cubemap ray-miss reflections (`CS_RayMiss_<8hex>`, `NOVA_AMBIENT_SPECULAR`, default `0.8,0.1`) with
//! directional scene radiance along the reflected ray while keeping the `NOVA_AMBIENT_REFLECT` NaN/Inf + luminance guard.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::present::gpu;

/// Root parameter and descriptor-slot offset of the diffuse indirect light UAV (`R9G9B9E5` as `R32_UINT`) and scene
/// depth SRV bound to `CS_ScreenProbes_TemporalResolve`.
pub const LIGHT_SLOT: (usize, u32) = (1, 176 / 8);
pub const DEPTH_SLOT: (usize, u32) = (0, 464 / 8);
/// Root parameter and descriptor-slot offset of the visible-surface radiance UAV (`CS_CacheScreenSpaceRadiance`).
pub const RADIANCE_SLOT: (usize, u32) = (1, 16 / 8);
/// Root parameter and descriptor-slot offset of the 3D air inscattering volume UAV
/// (`CS_AccumulateLocalLightInscatteringVolume`).
pub const AIR_SLOT: (usize, u32) = (1, 32 / 8);
/// Root parameter and descriptor-slot offset of the 2D ray-miss reflection UAV (`CS_RayMiss_<8hex>`).
pub const MISS_SLOT: (usize, u32) = (1, 104 / 8);

/// Which indirect-light / volumetric pass a compute pipeline belongs to (when ray tracing is off).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Resolve,
    Radiance,
    Air,
    Miss,
}

/// Identifies whether a compute shader container belongs to one of the RT-off stand-in / clamp roles.
pub fn role_of(bytes: &[u8]) -> Option<Role> {
    let has = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if is_miss(bytes) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// `CS_RayMiss_` followed by 8 hex digits (excludes `CS_RayMiss_Volumetrics` and `CS_ScreenProbe_RayMiss`).
fn is_miss(bytes: &[u8]) -> bool {
    const TAG: &[u8] = b"CS_RayMiss_";
    bytes.windows(TAG.len() + 8).any(|w| {
        w.starts_with(TAG) && w[TAG.len()..].iter().all(|b| b.is_ascii_hexdigit())
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn default_mode(hwrt: bool) -> Mode {
    if hwrt { Mode::Off } else { Mode::Estimate(0.8) }
}

fn default_air_mult(hwrt: bool) -> f32 {
    if hwrt { 1.2 } else { 1.0 }
}

fn default_reflect_mult(hwrt: bool) -> f32 {
    if hwrt { 1.5 } else { 3.0 }
}

fn default_specular(hwrt: bool) -> Option<Specular> {
    if hwrt {
        None
    } else {
        Some(Specular { share: 0.8, sky: 0.1 })
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if std::env::var_os("NOVA_BVH_BUILDER").is_some_and(|v| v == "1") {
            return Mode::Off;
        }
        let hwrt = crate::hwrt::requested();
        let def = default_mode(hwrt);
        let m = match std::env::var("NOVA_AMBIENT") {
            Ok(s) => {
                let s = s.trim().to_lowercase();
                if s == "0" || s == "off" || s == "false" {
                    Mode::Off
                } else if let Some(rest) = s.strip_prefix("constant:") {
                    rest.parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map_or(def, Mode::Constant)
                } else {
                    s.parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map_or(def, Mode::Estimate)
                }
            }
            Err(_) => def,
        };
        tracing::warn!(target: "nova", mode = ?m, hwrt, "nova ambient: NOVA_AMBIENT");
        m
    })
}

/// Non-zero when the ambient stand-in is enabled.
pub fn level() -> f32 {
    match mode() {
        Mode::Off => 0.0,
        Mode::Estimate(v) | Mode::Constant(v) => v,
    }
}

/// Air volume luminance cap multiplier (`NOVA_AMBIENT_AIR`, default `1.0` or `1.5` with HWRT, `0` = off).
pub fn air_mult() -> f32 {
    static MULT: OnceLock<f32> = OnceLock::new();
    *MULT.get_or_init(|| {
        if level() <= 0.0 {
            return 0.0;
        }
        let def = default_air_mult(crate::hwrt::requested());
        let v = match std::env::var("NOVA_AMBIENT_AIR") {
            Ok(s) => {
                let s = s.trim().to_lowercase();
                if s == "0" || s == "off" || s == "false" {
                    0.0
                } else {
                    s.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(def)
                }
            }
            Err(_) => def,
        };
        tracing::warn!(target: "nova", air_mult = v, "nova ambient: NOVA_AMBIENT_AIR");
        v
    })
}

/// Reflection ray-miss luminance cap multiplier (`NOVA_AMBIENT_REFLECT`, default `3.0` or `0.7` with HWRT, `0` = off).
pub fn reflect_mult() -> f32 {
    static MULT: OnceLock<f32> = OnceLock::new();
    *MULT.get_or_init(|| {
        if level() <= 0.0 {
            return 0.0;
        }
        let def = default_reflect_mult(crate::hwrt::requested());
        let v = match std::env::var("NOVA_AMBIENT_REFLECT") {
            Ok(s) => {
                let s = s.trim().to_lowercase();
                if s == "0" || s == "off" || s == "false" {
                    0.0
                } else {
                    s.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(def)
                }
            }
            Err(_) => def,
        };
        tracing::warn!(target: "nova", reflect_mult = v, "nova ambient: NOVA_AMBIENT_REFLECT");
        v
    })
}

fn once_mode() -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(|| std::env::var_os("NOVA_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(raw: &str) -> Option<Specular> {
    let trimmed = raw.trim().to_lowercase();
    if trimmed == "0" || trimmed == "off" || trimmed == "false" {
        return None;
    }
    let mut parts = raw.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

/// Directional specular reflection stand-in (`NOVA_AMBIENT_SPECULAR=<share>[,<sky>]`, default `0.8,0.1` or off with HWRT, `0` = off).
fn specular() -> Option<Specular> {
    static SPEC: OnceLock<Option<Specular>> = OnceLock::new();
    *SPEC.get_or_init(|| {
        if level() <= 0.0 {
            return None;
        }
        let s = match std::env::var("NOVA_AMBIENT_SPECULAR") {
            Ok(raw) => parse_specular(&raw),
            Err(_) => default_specular(crate::hwrt::requested()),
        };
        tracing::warn!(target: "nova", specular = ?s, "nova ambient: NOVA_AMBIENT_SPECULAR");
        s
    })
}

/// Crease shading strength and radius in metres (`NOVA_AMBIENT_SHADE=<strength>,<radius>`, default `0.7,0.6`).
fn shade() -> [f32; 2] {
    static SHADE: OnceLock<[f32; 2]> = OnceLock::new();
    *SHADE.get_or_init(|| {
        let mut s = [0.7f32, 0.6f32];
        if let Ok(raw) = std::env::var("NOVA_AMBIENT_SHADE") {
            let trimmed = raw.trim().to_lowercase();
            if trimmed == "0" || trimmed == "off" || trimmed == "false" {
                s[0] = 0.0;
            } else {
                for (to, v) in s.iter_mut().zip(raw.split(',')) {
                    if let Ok(v) = v.trim().parse::<f32>()
                        && v.is_finite()
                        && v >= 0.0
                    {
                        *to = v;
                    }
                }
            }
            tracing::warn!(target: "nova", strength = s[0], radius = s[1], "nova ambient: NOVA_AMBIENT_SHADE");
        }
        s
    })
}

/// Temporal hold blend weight (`NOVA_AMBIENT_HOLD`, default `0.2`, `0` = off; clamped to `0.0..=1.0`).
/// Pairs with the 4x slower downward decay in `mean()` so a lamp leaving view does not abruptly darken the room.
fn hold() -> f32 {
    static HOLD: OnceLock<f32> = OnceLock::new();
    *HOLD.get_or_init(|| {
        let v = match std::env::var("NOVA_AMBIENT_HOLD") {
            Ok(s) => {
                let s = s.trim().to_lowercase();
                if s == "0" || s == "off" || s == "false" {
                    0.0
                } else {
                    s.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.2).clamp(0.0, 1.0)
                }
            }
            Err(_) => 0.2,
        };
        if std::env::var_os("NOVA_AMBIENT_HOLD").is_some() {
            tracing::warn!(target: "nova", hold = v, "nova ambient: NOVA_AMBIENT_HOLD");
        }
        v
    })
}

/// Opt-in chromatic probe-garbage scrub (`NOVA_AMBIENT_CHROMA_SCRUB=1`; off by default):
/// drops acid-green (`> 2.5x max(r, b)`) and electric-cyan (`r < 0.35 * min(g, b)`)
/// spikes left by stale screen probes on thin foliage edges.
fn chroma_scrub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var_os("NOVA_AMBIENT_CHROMA_SCRUB");
        let v = chroma_scrub_for(raw.as_deref());
        if raw.is_some() {
            tracing::warn!(target: "nova", chroma_scrub = v, "nova ambient: NOVA_AMBIENT_CHROMA_SCRUB");
        }
        v
    })
}

fn chroma_scrub_for(env: Option<&std::ffi::OsStr>) -> bool {
    env.is_some_and(|v| v == "1")
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=15, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near_plane; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    uint chroma_scrub;
    float least;
    float hold;
};
Texture2D<float> depth : register(t0);
#define SHARES (2 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near_plane / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    if (w == 0 || h == 0) return;
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = min(uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY)), uint2(w - 1, h - 1));
        float3 c = radiance[p];
        c = any((asuint(c) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(c, 0.0);
        c /= max(1.0, dot(c, LUMA) / 20.0);
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    float rate = dot(now, LUMA) < dot(was.rgb, LUMA) ? follow * 0.25 : follow;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, rate) : now, 1.0);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float3 c = scattered[at];
    if (any((asuint(c) & 0x7f800000u) == 0x7f800000u)) {
        scattered[at] = 0.0;
        return;
    }
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float cap = air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far);
    float has = dot(c, LUMA);
    if (has > cap && has > 1e-6) scattered[at] = c * (cap / has);
}
#endif

#ifdef REFLECT
RWTexture2D<float4> reflected : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 orig = reflected[at.xy];
    bool bad_rgb = any((asuint(orig.rgb) & 0x7f800000u) == 0x7f800000u);
    bool bad_a = (asuint(orig.a) & 0x7f800000u) == 0x7f800000u;
    float safe_a = bad_a ? 0.0 : orig.a;
    float3 was = bad_rgb ? 0.0 : max(orig.rgb, 0.0);
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky; still sanitize NaN/Inf and enforce the luminance guard.
    if (c.z >= 999.0) {
        if (most > 0.0) {
            float luma = dot(was, LUMA);
            if (luma > most && luma > 1e-6) was *= (most / luma);
        }
        reflected[at.xy] = float4(was, safe_a);
        return;
    }
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, hold) * level;
    found = any((asuint(found) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(found, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    float3 out_rgb = lerp(found, was, constant);
    if (most > 0.0) {
        float luma = dot(out_rgb, LUMA);
        if (luma > most && luma > 1e-6) out_rgb *= (most / luma);
    }
    reflected[at.xy] = float4(out_rgb, safe_a);
}
#endif

#ifdef BOUND
RWTexture2D<float4> reflected : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void bound_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 orig = reflected[at.xy];
    bool bad_rgb = any((asuint(orig.rgb) & 0x7f800000u) == 0x7f800000u);
    bool bad_a = (asuint(orig.a) & 0x7f800000u) == 0x7f800000u;
    float safe_a = bad_a ? 0.0 : orig.a;
    float3 was = bad_rgb ? 0.0 : max(orig.rgb, 0.0);
    float3 found = cells[CELLS].rgb;
    if (strength > 0.0) {
        uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
        uint at0 = (q.y * PX + q.x) * 3;
        float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        found = lerp(seen_there, found, hold);
    }
    found *= level;
    found = any((asuint(found) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(found, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    float3 out_rgb = lerp(found, was, constant);
    if (most > 0.0) {
        float luma = dot(out_rgb, LUMA);
        if (luma > most && luma > 1e-6) out_rgb *= (most / luma);
    }
    reflected[at.xy] = float4(out_rgb, safe_a);
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, hold) * level * open;
    found = any((asuint(found) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(found, 0.0);
    float3 was = unpack(light[p]);
    was = any((asuint(was) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(was, 0.0);
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    if (chroma_scrub != 0) {
        if (was.g > 2.5 * max(was.r, was.b) && was.g > 0.02) was = 0.0;
        if (was.r < 0.35 * min(was.g, was.b) && max(was.g, was.b) > 0.02) was = 0.0;
    }
    float top = max(dot(found, LUMA) * most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 now = max(was, found * least);
    light[p] = pack(now);
    if (once > 0.0) {
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

const HLSL_REFLECT_CLAMP: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(UAV(u0))"
cbuffer Params : register(b0) { float cap; uint w; uint h; uint pad; };
RWTexture2D<float4> img : register(u0);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    if (at.x >= w || at.y >= h) return;
    float4 c = img[at.xy];
    if (any((asuint(c.rgb) & 0x7f800000u) == 0x7f800000u)) {
        img[at.xy] = float4(0.0, 0.0, 0.0, (asuint(c.a) & 0x7f800000u) == 0x7f800000u ? 0.0 : c.a);
        return;
    }
    float has = dot(c.rgb, LUMA);
    if (has > cap && has > 1e-6) {
        img[at.xy] = float4(c.rgb * (cap / has), c.a);
    }
}
"#;

const WORDS: usize = 15;
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;
const RING_PAIRS: u32 = 128;

static KEPT: AtomicBool = AtomicBool::new(false);
static GATHERED: AtomicBool = AtomicBool::new(false);
static GATHER_DIRTY: AtomicBool = AtomicBool::new(true);

#[derive(Clone)]
struct CachedDepth {
    res: ID3D12Resource,
    fmt: DXGI_FORMAT,
    w: u32,
    h: u32,
}

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect_light: ID3D12PipelineState,
    bound_light: ID3D12PipelineState,
    reflect_root: ID3D12RootSignature,
    reflect_pso: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    gpu_start: u64,
    step: u32,
    next: Mutex<u32>,
    last_depth: Mutex<Option<CachedDepth>>,
}

// SAFETY: D3D12 objects are free-threaded; ring cursor is guarded by `next`.
unsafe impl Send for Pass {}
unsafe impl Sync for Pass {}

fn compile_hlsl(src: &str, entry: PCSTR) -> Option<ID3DBlob> {
    let mut blob: Option<ID3DBlob> = None;
    let mut err: Option<ID3DBlob> = None;
    // SAFETY: valid HLSL source and NUL-terminated entry name.
    unsafe {
        if let Err(e) = D3DCompile(
            src.as_ptr().cast(),
            src.len(),
            s!("ambient.hlsl"),
            None,
            None,
            entry,
            s!("cs_5_1"),
            0,
            0,
            &mut blob,
            Some(&mut err),
        ) {
            let msg = err.map_or_else(String::new, |b| {
                let ptr = b.GetBufferPointer().cast::<u8>();
                let len = b.GetBufferSize();
                String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned()
            });
            tracing::error!(target: "nova", error = %e, msg, "nova ambient: HLSL compile failed");
            return None;
        }
    }
    blob
}

fn make_cs(device: &ID3D12Device, root: &ID3D12RootSignature, blob: &ID3DBlob) -> Option<ID3D12PipelineState> {
    // SAFETY: valid root signature and compiled DXBC blob.
    unsafe {
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: blob.GetBufferPointer(),
                BytecodeLength: blob.GetBufferSize(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState(&pso_desc).ok()
    }
}

fn make_uav_buf(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    let _va = crate::mem::driver_allocates();
    // SAFETY: plain committed UAV buffer.
    unsafe {
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out)
            .ok()?;
    }
    out
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let g = gpu()?;
        let part = |def: &str, entry: PCSTR| compile_hlsl(&format!("#define {def}\n{SOURCE}"), entry);
        let b_keep = part("KEEP", s!("keep"))?;
        let b_mean = part("KEEP", s!("mean"))?;
        let b_place = part("PLACE", s!("place"))?;
        let b_gather = part("GATHER", s!("gather"))?;
        let b_raise = part("RAISE", s!("raise"))?;
        let b_air = part("AIR", s!("clear_air"))?;
        let b_reflect = part("REFLECT", s!("reflect_light"))?;
        let b_bound = part("BOUND", s!("bound_light"))?;
        let b_ref = compile_hlsl(HLSL_REFLECT_CLAMP, s!("main"))?;

        // SAFETY: valid device and compiled blobs.
        let (root, reflect_root) = unsafe {
            let r_bytes = std::slice::from_raw_parts(b_keep.GetBufferPointer().cast::<u8>(), b_keep.GetBufferSize());
            let root: ID3D12RootSignature = g.device.CreateRootSignature(0, r_bytes).ok()?;
            let rf_bytes = std::slice::from_raw_parts(b_ref.GetBufferPointer().cast::<u8>(), b_ref.GetBufferSize());
            let reflect_root: ID3D12RootSignature = g.device.CreateRootSignature(0, rf_bytes).ok()?;
            (root, reflect_root)
        };
        let keep = make_cs(&g.device, &root, &b_keep)?;
        let mean = make_cs(&g.device, &root, &b_mean)?;
        let place = make_cs(&g.device, &root, &b_place)?;
        let gather = make_cs(&g.device, &root, &b_gather)?;
        let raise = make_cs(&g.device, &root, &b_raise)?;
        let air = make_cs(&g.device, &root, &b_air)?;
        let reflect_light = make_cs(&g.device, &root, &b_reflect)?;
        let bound_light = make_cs(&g.device, &root, &b_bound)?;
        let reflect_pso = make_cs(&g.device, &reflect_root, &b_ref)?;
        let cells = make_uav_buf(&g.device, CELL_BYTES)?;
        let points = make_uav_buf(&g.device, POINT_BYTES)?;

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: RING_PAIRS * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: plain heap creation.
        let (heap, cpu_start, gpu_start, step) = unsafe {
            let h: ID3D12DescriptorHeap = g.device.CreateDescriptorHeap(&heap_desc).ok()?;
            let cs = h.GetCPUDescriptorHandleForHeapStart().ptr;
            let gs = h.GetGPUDescriptorHandleForHeapStart().ptr;
            let step = g.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            (h, cs, gs, step)
        };
        tracing::warn!(target: "nova", "nova ambient: radiance stand-in ready (keep/mean/place/gather/raise/air/reflect/bound)");
        Some(Pass {
            root,
            keep,
            mean,
            place,
            gather,
            raise,
            air,
            reflect_light,
            bound_light,
            reflect_root,
            reflect_pso,
            cells,
            points,
            heap,
            cpu_start,
            gpu_start,
            step,
            next: Mutex::new(0),
            last_depth: Mutex::new(None),
        })
    })
    .as_ref()
}

fn alloc_pair(p: &Pass) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
    let pair = {
        let mut n = p.next.lock().unwrap_or_else(|e| e.into_inner());
        let cur = *n;
        *n = (cur + 1) % RING_PAIRS;
        cur
    };
    let srv_idx = pair * 2;
    let uav_idx = srv_idx + 1;
    (
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: p.cpu_start + (srv_idx * p.step) as usize },
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: p.cpu_start + (uav_idx * p.step) as usize },
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: p.gpu_start + u64::from(srv_idx * p.step) },
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: p.gpu_start + u64::from(uav_idx * p.step) },
    )
}

unsafe fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()) },
        ..Default::default()
    };
    unsafe { list.ResourceBarrier(&[b]) };
}

fn build_words(level: f32, constant: f32, w: u32, h: u32) -> [u32; WORDS] {
    let [strength, radius] = shade();
    let mut words = [0u32; WORDS];
    words[0] = level.to_bits();
    words[1] = constant.to_bits();
    words[2] = strength.to_bits(); // crease strength
    words[3] = radius.to_bits();   // crease radius (m)
    words[4] = 0.1f32.to_bits();   // near plane
    words[5] = 0.45f32.to_bits();  // tan_y
    words[6] = w;
    words[7] = h;
    words[8] = 0.04f32.to_bits();  // temporal follow
    words[9] = 4.0f32.to_bits();   // most (upper bound multiplier)
    words[10] = air_mult().to_bits();
    words[11] = if once_mode() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = u32::from(chroma_scrub());
    words[13] = 1.0f32.to_bits();  // least (floor multiplier)
    words[14] = hold().to_bits();  // temporal hold blend weight
    words
}

/// Samples `CS_CacheScreenSpaceRadiance` output into the 64x36 radiance grid + slow temporal mean.
pub fn run_radiance(
    list: &ID3D12GraphicsCommandList,
    states: &mut crate::states::ListStates,
    radiance: &ID3D12Resource,
) -> bool {
    let (lvl, constant) = match mode() {
        Mode::Off => return false,
        Mode::Estimate(v) => (v, 0.0),
        Mode::Constant(v) => (0.0, v),
    };
    let (Some(g), Some(p)) = (gpu(), pass()) else {
        return false;
    };
    // SAFETY: live D3D12 resource.
    let rd = unsafe { radiance.GetDesc() };
    if rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || rd.Width == 0
        || rd.Height == 0
    {
        return false;
    }
    let uav_fmt = match rd.Format {
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        _ => return false,
    };
    let (srv_cpu, uav_cpu, srv_gpu, uav_gpu) = alloc_pair(p);
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: uav_fmt,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    states.want(list, radiance, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let words = build_words(lvl, constant, rd.Width as u32, rd.Height);
    // SAFETY: live device, list, heap, PSOs, root signature, and resources.
    unsafe {
        g.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const null_srv), srv_cpu);
        g.device.CreateUnorderedAccessView(radiance, None::<&ID3D12Resource>, Some(&raw const uav_desc), uav_cpu);
        uav_barrier(list);
        list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
        list.SetComputeRootSignature(&p.root);
        list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, srv_gpu);
        list.SetComputeRootDescriptorTable(2, uav_gpu);
        list.SetComputeRootUnorderedAccessView(3, p.cells.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(4, p.points.GetGPUVirtualAddress());
        list.SetPipelineState(&p.keep);
        list.Dispatch(8, 9, 1);
        uav_barrier(list);
        list.SetPipelineState(&p.mean);
        list.Dispatch(1, 1, 1);
        uav_barrier(list);
    }
    KEPT.store(true, Relaxed);
    GATHER_DIRTY.store(true, Relaxed);
    true
}

/// Runs `place` + `gather` + `raise` on `light` (`CS_ScreenProbes_TemporalResolve` output) using `depth`.
pub fn run(
    list: &ID3D12GraphicsCommandList,
    states: &mut crate::states::ListStates,
    light: &ID3D12Resource,
    depth: Option<&ID3D12Resource>,
) -> bool {
    let (lvl, constant) = match mode() {
        Mode::Off => return false,
        Mode::Estimate(v) => (v, 0.0),
        Mode::Constant(v) => (0.0, v),
    };
    let (Some(g), Some(p)) = (gpu(), pass()) else {
        return false;
    };
    // SAFETY: live D3D12 resource.
    let ld = unsafe { light.GetDesc() };
    if ld.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || ld.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || ld.Width == 0
        || ld.Height == 0
    {
        return false;
    }
    if !matches!(ld.Format, DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
        return false;
    }
    let depth_srv = depth.and_then(|d| {
        // SAFETY: live D3D12 resource.
        let dd = unsafe { d.GetDesc() };
        if dd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || dd.SampleDesc.Count > 1 {
            return None;
        }
        let fmt = match dd.Format.0 {
            19 | 20 => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            39 | 40 | 41 => DXGI_FORMAT_R32_FLOAT,
            44 | 45 => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
            54 | 55 | 56 => DXGI_FORMAT_R16_UNORM,
            _ => return None,
        };
        Some((d, fmt, dd.Width as u32, dd.Height))
    });
    // Fall back to constant mode only before the first `CS_CacheScreenSpaceRadiance` frame lands or if depth is missing.
    let use_estimate = constant == 0.0 && KEPT.load(Relaxed) && depth_srv.is_some();
    let eff_const = if use_estimate { 0.0 } else if constant > 0.0 { constant } else { lvl };
    let (srv_cpu, uav_cpu, srv_gpu, uav_gpu) = alloc_pair(p);
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: depth_srv.map_or(DXGI_FORMAT_R32_FLOAT, |(_, f, _, _)| f),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
    };
    states.want(list, light, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if let Some((d, fmt, dw, dh)) = depth_srv {
        states.want(list, d, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let mut slot = p.last_depth.lock().unwrap_or_else(|e| e.into_inner());
        let same = slot.as_ref().is_some_and(|c| c.res.as_raw() == d.as_raw() && c.w == dw && c.h == dh && c.fmt == fmt);
        if !same {
            *slot = Some(CachedDepth { res: d.clone(), fmt, w: dw, h: dh });
        }
    }
    let w = ld.Width as u32;
    let h = ld.Height;
    let (dw, dh) = depth_srv.map_or((w, h), |(_, _, dw, dh)| (dw, dh));
    let words = build_words(lvl, eff_const, dw, dh);
    // SAFETY: live device, list, heap, PSOs, root signature, and resources.
    unsafe {
        g.device.CreateShaderResourceView(depth_srv.map(|(d, _, _, _)| d), Some(&raw const srv_desc), srv_cpu);
        g.device.CreateUnorderedAccessView(light, None::<&ID3D12Resource>, Some(&raw const uav_desc), uav_cpu);
        uav_barrier(list);
        list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
        list.SetComputeRootSignature(&p.root);
        list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, srv_gpu);
        list.SetComputeRootDescriptorTable(2, uav_gpu);
        list.SetComputeRootUnorderedAccessView(3, p.cells.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(4, p.points.GetGPUVirtualAddress());
        if use_estimate {
            list.SetPipelineState(&p.place);
            list.Dispatch(8, 9, 1);
            uav_barrier(list);
            list.SetPipelineState(&p.gather);
            list.Dispatch(20, 45, 1);
            uav_barrier(list);
            GATHERED.store(true, Relaxed);
            GATHER_DIRTY.store(false, Relaxed);
        }
        list.SetPipelineState(&p.raise);
        list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        uav_barrier(list);
    }
    true
}

/// Zeroes NaN/Inf and caps the 3D air inscattering volume (`CS_AccumulateLocalLightInscatteringVolume`) against
/// the real room radiance (`cells[CELLS]` + `points`).
pub fn run_air(list: &ID3D12GraphicsCommandList, states: &mut crate::states::ListStates, vol: &ID3D12Resource) -> bool {
    let mult = air_mult();
    if mult <= 0.0 || !KEPT.load(Relaxed) {
        return false;
    }
    let (Some(g), Some(p)) = (gpu(), pass()) else {
        return false;
    };
    // SAFETY: live D3D12 resource.
    let vd = unsafe { vol.GetDesc() };
    if vd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D
        || vd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || vd.Width == 0
        || vd.Height == 0
        || vd.DepthOrArraySize == 0
    {
        return false;
    }
    let uav_fmt = match vd.Format {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        _ => return false,
    };
    let (srv_cpu, uav_cpu, srv_gpu, uav_gpu) = alloc_pair(p);
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: uav_fmt,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: u32::from(vd.DepthOrArraySize) },
        },
    };
    let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    states.want(list, vol, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let w = vd.Width as u32;
    let h = vd.Height;
    let d = u32::from(vd.DepthOrArraySize);
    let words = build_words(level(), 0.0, w, h);
    // SAFETY: live device, list, heap, PSO, root signature, and resources.
    unsafe {
        g.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const null_srv), srv_cpu);
        g.device.CreateUnorderedAccessView(vol, None::<&ID3D12Resource>, Some(&raw const uav_desc), uav_cpu);
        uav_barrier(list);
        list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
        list.SetComputeRootSignature(&p.root);
        list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, srv_gpu);
        list.SetComputeRootDescriptorTable(2, uav_gpu);
        list.SetComputeRootUnorderedAccessView(3, p.cells.GetGPUVirtualAddress());
        list.SetComputeRootUnorderedAccessView(4, p.points.GetGPUVirtualAddress());
        list.SetPipelineState(&p.air);
        list.Dispatch(w.div_ceil(8), h.div_ceil(8), d.div_ceil(2));
        uav_barrier(list);
    }
    true
}

/// Replaces sky-cubemap ray-miss reflections (`CS_RayMiss_<8hex>`) with directional scene radiance
/// (`NOVA_AMBIENT_SPECULAR`) while keeping the NaN/Inf + luminance cap guard (`NOVA_AMBIENT_REFLECT`).
pub fn run_reflect(list: &ID3D12GraphicsCommandList, states: &mut crate::states::ListStates, img: &ID3D12Resource) -> bool {
    let spec = specular();
    let mult = reflect_mult();
    if spec.is_none() && mult <= 0.0 {
        return false;
    }
    let (Some(g), Some(p)) = (gpu(), pass()) else {
        return false;
    };
    // SAFETY: live D3D12 resource.
    let id = unsafe { img.GetDesc() };
    if id.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || id.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || id.Width == 0
        || id.Height == 0
    {
        return false;
    }
    let uav_fmt = match id.Format {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        _ => return false,
    };
    let w = id.Width as u32;
    let h = id.Height;
    let cap = if mult > 0.0 { (mult * 6.0).max(0.5) } else { 0.0 };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: uav_fmt,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };

    if let Some(Specular { share, sky }) = spec
        && KEPT.load(Relaxed)
    {
        let cached_depth = p.last_depth.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let (srv_cpu, uav_cpu, srv_gpu, uav_gpu) = alloc_pair(p);
        states.want(list, img, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if let Some(cd) = cached_depth.filter(|cd| cd.w >= w && cd.h >= h) {
            states.want(list, &cd.res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: cd.fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                },
            };
            let mut words = build_words(share, sky, cd.w, cd.h);
            words[9] = cap.to_bits();
            let regather = GATHER_DIRTY.swap(false, Relaxed) || !GATHERED.load(Relaxed);
            // SAFETY: live device, list, heap, PSOs, root signature, and resources.
            unsafe {
                g.device.CreateShaderResourceView(&cd.res, Some(&raw const srv_desc), srv_cpu);
                g.device.CreateUnorderedAccessView(img, None::<&ID3D12Resource>, Some(&raw const uav_desc), uav_cpu);
                uav_barrier(list);
                list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
                list.SetComputeRootSignature(&p.root);
                list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, srv_gpu);
                list.SetComputeRootDescriptorTable(2, uav_gpu);
                list.SetComputeRootUnorderedAccessView(3, p.cells.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, p.points.GetGPUVirtualAddress());
                if regather {
                    list.SetPipelineState(&p.place);
                    list.Dispatch(8, 9, 1);
                    uav_barrier(list);
                    list.SetPipelineState(&p.gather);
                    list.Dispatch(20, 45, 1);
                    uav_barrier(list);
                    GATHERED.store(true, Relaxed);
                }
                list.SetPipelineState(&p.reflect_light);
                list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                uav_barrier(list);
            }
            return true;
        }
        let null_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        let mut words = build_words(share, sky, w, h);
        words[2] = (if GATHERED.load(Relaxed) { 1.0f32 } else { 0.0 }).to_bits();
        words[9] = cap.to_bits();
        // SAFETY: live device, list, heap, PSO, root signature, and resources.
        unsafe {
            g.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw const null_srv), srv_cpu);
            g.device.CreateUnorderedAccessView(img, None::<&ID3D12Resource>, Some(&raw const uav_desc), uav_cpu);
            uav_barrier(list);
            list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
            list.SetComputeRootSignature(&p.root);
            list.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, srv_gpu);
            list.SetComputeRootDescriptorTable(2, uav_gpu);
            list.SetComputeRootUnorderedAccessView(3, p.cells.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, p.points.GetGPUVirtualAddress());
            list.SetPipelineState(&p.bound_light);
            list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
            uav_barrier(list);
        }
        return true;
    }

    if mult <= 0.0 {
        return false;
    }
    let (_, uav_cpu, _, uav_gpu) = alloc_pair(p);
    states.want(list, img, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let constants: [u32; 4] = [cap.to_bits(), w, h, 0];
    // SAFETY: live device, list, heap, PSO, root signature, and resources.
    unsafe {
        g.device.CreateUnorderedAccessView(img, None::<&ID3D12Resource>, Some(&raw const uav_desc), uav_cpu);
        uav_barrier(list);
        list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
        list.SetComputeRootSignature(&p.reflect_root);
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, uav_gpu);
        list.SetPipelineState(&p.reflect_pso);
        list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        uav_barrier(list);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_without_hwrt_match_stand_in_profile() {
        assert_eq!(default_mode(false), Mode::Estimate(0.8));
        assert_eq!(default_air_mult(false), 1.0);
        assert_eq!(default_reflect_mult(false), 3.0);
        assert_eq!(default_specular(false), Some(Specular { share: 0.8, sky: 0.1 }));
    }

    #[test]
    fn defaults_with_hwrt_match_native_rt_profile() {
        assert_eq!(default_mode(true), Mode::Off);
        assert_eq!(default_air_mult(true), 1.2);
        assert_eq!(default_reflect_mult(true), 1.5);
        assert_eq!(default_specular(true), None);
    }

    #[test]
    fn chroma_scrub_defaults_off_and_enables_only_for_one() {
        let s = std::ffi::OsStr::new;
        assert!(!chroma_scrub_for(None));
        assert!(!chroma_scrub_for(Some(s("0"))));
        assert!(!chroma_scrub_for(Some(s("false"))));
        assert!(!chroma_scrub_for(Some(s("true"))));
        assert!(chroma_scrub_for(Some(s("1"))));
    }
}
