//! Translated shaders kept on disk (as Nova's nvrt-gpu shader_cache.rs, decision 0003): a file per shader under
//! NOVA_SHADER_CACHE (default %LOCALAPPDATA%\nova\shaders), named by the BLAKE3 of the translator's fingerprint, its
//! settings and the console container, so a changed translator or host never serves an old translation. The entry is
//! Nova's encoding of [`HostShader`] (its `encode`/`decode`); one that does not read back is translated again.
//! A second run of the same build gets its shaders in seconds instead of the ~500 s of CPU of the first.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use nvrt_shader::emit::{HostShader, RayQueries, StaticSampler, UserData};
use nvrt_shader::resource::RootIndexedView;
use nvrt_shader::{HwStage, RootType};

/// Shaders found on disk, translated and written.
pub static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn folder() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if std::env::var("NOVA_SHADER_CACHE").is_ok_and(|v| v == "0") {
            tracing::warn!(target: "nova", "nova shaders: NOVA_SHADER_CACHE=0, no cache on disk");
            return None;
        }
        let dir = std::env::var_os("NOVA_SHADER_CACHE")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("nova").join("shaders")))?;
        match std::fs::create_dir_all(&dir) {
            Ok(()) => {
                tracing::warn!(target: "nova", dir = %dir.display(), "nova shaders: cache on disk");
                Some(dir)
            }
            Err(e) => {
                tracing::warn!(target: "nova", dir = %dir.display(), error = %e, "nova shaders: no cache on disk");
                None
            }
        }
    })
    .as_ref()
}

/// What tells one set of translations from another: the translator's sources (build.rs), the switches it reads
/// and what it was told of the host (pso.rs `configure` runs before the first translation).
fn fingerprint() -> &'static [u8] {
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    FIXED.get_or_init(|| {
        let mut bytes = env!("NOVA_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&nvrt_shader::emit::loop_limit().to_le_bytes());
        bytes.push(nvrt_shader::emit::group_sync());
        for name in [
            "NVRT_WAVE_WIDE",
            "NVRT_WAVE_DEEP_SKIPS",
            "NVRT_WAVE_OWN_BITS",
            "NVRT_WAVE_LOCAL",
            "NVRT_F16_NEAREST",
            "NVRT_FILTER_3D",
            "NVRT_HELPER_OWN",
            "NVRT_FIRSTLANE_OWN",
            "NVRT_FIRST_HALF",
            "NVRT_STRICT_JOINS",
            "NVRT_MESH_OUTPUT_STRICT",
            "NVRT_BVH_FENCES",
            "NVRT_BVH_BOUNDS",
            "NVRT_BVH_MISS",
            "NVRT_THREAD_TICKET",
            "NVRT_LDS_LOOP_ATOMICS",
            "NVRT_LDS_BOUNDS",
            "NVRT_NAN_GUARD",
            "NVRT_NAN_GUARD_STORES",
            "NVRT_NAN_SCRUB",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // Only mix HW RT switches when set so existing VSH1 shader caches stay valid with RT off.
        for name in ["NVRT_HW_RT", "NVRT_HW_RT_LIFT"] {
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(name.as_bytes());
                bytes.push(b'=');
                bytes.extend_from_slice(value.as_encoded_bytes());
                bytes.push(0);
            }
        }
        if nvrt_shader::emit::early_depth() {
            bytes.extend_from_slice(b"NVRT_EARLY_DEPTH=1\0");
        }
        bytes.extend_from_slice(b"with_program=1\0");
        bytes.extend_from_slice(&nvrt_shader::emit::shader_opt().to_le_bytes());
        bytes
    })
}

/// The translator and its settings, as one value (pipelines kept on disk are named with it too, library.rs).
pub fn translator_id() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(fingerprint());
    for v in nvrt_shader::emit::host_settings() {
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Variant of a linked mesh/pixel translation, cached apart from the plain shader.
pub enum MeshLink<'a> {
    Pixel,
    Mesh(Option<&'a [u8]>),
}

fn variant_key(container: &[u8], link: Option<&MeshLink<'_>>) -> String {
    let mut h = blake3::Hasher::new();
    h.update(fingerprint());
    for v in nvrt_shader::emit::host_settings() {
        h.update(&v.to_le_bytes());
    }
    if let Some(link) = link {
        match link {
            MeshLink::Pixel => {
                h.update(b"linked pixel");
            }
            MeshLink::Mesh(pixel) => {
                h.update(b"linked mesh");
                if let Some(pixel) = pixel {
                    h.update(&(pixel.len() as u64).to_le_bytes());
                    h.update(pixel);
                }
            }
        }
    }
    h.update(container);
    h.finalize().to_hex().to_string()
}

/// The translation of a console shader container, from the disk when it is there.
pub fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    shader_variant(container, None)
}

/// The linked translation of a mesh or paired pixel shader container, cached apart from its plain one.
pub fn linked_shader(container: &[u8], link: MeshLink<'_>) -> Result<HostShader, String> {
    shader_variant(container, Some(link))
}

fn shader_variant(container: &[u8], link: Option<MeshLink<'_>>) -> Result<HostShader, String> {
    let translate = || {
        let prog_hex = blake3::hash(container).to_hex();
        nvrt_shader::emit::with_program(&prog_hex.as_str()[..16], || {
            match &link {
                None => nvrt_shader::emit::translate(container),
                Some(MeshLink::Pixel) => nvrt_shader::emit::link_pixel(container),
                Some(MeshLink::Mesh(pixel)) => nvrt_shader::emit::link_mesh(container, *pixel),
            }
            .map_err(|e| e.to_string())
        })
    };
    let Some(dir) = folder() else {
        return translate();
    };
    let k = variant_key(container, link.as_ref());
    let path = dir.join(&k[..2]).join(format!("{k}.vsh"));
    if let Some(s) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
        COUNTS[0].fetch_add(1, Relaxed);
        return Ok(s);
    }
    let s = translate()?;
    COUNTS[1].fetch_add(1, Relaxed);
    // Written whole under another name, then renamed: a reader never sees half an entry.
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_ok()
    {
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::write(&tmp, encode(&s)).is_ok() && std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(s)
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] =
    [HwStage::Ls, HwStage::Hs, HwStage::Es, HwStage::Gs, HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists (Nova's encoding).
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        for x in [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ] {
            word(&mut out, x);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    let q = &s.ray_queries;
    word(&mut out, q.tlas_srvs.len() as u32);
    for &(tlas, table, dword) in &q.tlas_srvs {
        word(&mut out, u32::from(tlas));
        word(&mut out, u32::from(table));
        word(&mut out, dword);
    }
    word(&mut out, u32::from(q.found[0]) | (u32::from(q.found[1]) << 16));
    word(&mut out, u32::from(q.lifted[0]) | (u32::from(q.lifted[1]) << 16));
    let why = q.why.as_deref().unwrap_or("");
    word(&mut out, why.len() as u32);
    out.extend(why.as_bytes());
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    let magic = r.take(4)?;
    let is_v1 = magic == b"VSH1";
    if magic != MAGIC && (!is_v1 || crate::hwrt::requested()) {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let ray_queries = if is_v1 {
        RayQueries::default()
    } else {
        let n = r.word()? as usize;
        let mut tlas_srvs = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        let found_w = r.word()?;
        let lifted_w = r.word()?;
        let why_bytes = r.list()?;
        let why = if why_bytes.is_empty() {
            None
        } else {
            Some(String::from_utf8(why_bytes).ok()?)
        };
        RayQueries {
            tlas_srvs,
            found: [found_w as u16, (found_w >> 16) as u16],
            lifted: [lifted_w as u16, (lifted_w >> 16) as u16],
            why,
        }
    };
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        ray_queries,
    })
}

#[cfg(test)]
mod tests {
    use super::{MeshLink, variant_key};

    #[test]
    fn linked_variant_keys_stay_distinct_from_plain_and_each_other() {
        let container = b"dummy-container";
        let plain = variant_key(container, None);
        let pixel = variant_key(container, Some(&MeshLink::Pixel));
        let mesh_depth = variant_key(container, Some(&MeshLink::Mesh(None)));
        let mesh_ps_a = variant_key(container, Some(&MeshLink::Mesh(Some(b"dxil-a"))));
        let mesh_ps_b = variant_key(container, Some(&MeshLink::Mesh(Some(b"dxil-b"))));

        let all = [&plain, &pixel, &mesh_depth, &mesh_ps_a, &mesh_ps_b];
        for (i, a) in all.iter().enumerate() {
            for (j, b) in all.iter().enumerate() {
                if i != j {
                    assert_ne!(a, b);
                }
            }
        }
    }
}
