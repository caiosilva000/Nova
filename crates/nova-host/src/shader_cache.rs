//! Translated shaders kept on disk (as VIctory's victory-gpu shader_cache.rs, decision 0003): a file per shader under
//! NOVA_SHADER_CACHE (default %LOCALAPPDATA%\nova\shaders), named by the BLAKE3 of the translator's fingerprint, its
//! settings and the console container, so a changed translator or host never serves an old translation. The entry is
//! VIctory's encoding of [`HostShader`] (its `encode`/`decode`); one that does not read back is translated again.
//! A second run of the same build gets its shaders in seconds instead of the ~500 s of CPU of the first.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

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
        bytes.extend_from_slice(&victory_shader::emit::loop_limit().to_le_bytes());
        bytes.push(victory_shader::emit::group_sync());
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_F16_NEAREST",
            "VICTORY_FILTER_3D",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            "VICTORY_THREAD_TICKET",
            "VICTORY_LDS_LOOP_ATOMICS",
            "VICTORY_LDS_BOUNDS",
            "VICTORY_NAN_GUARD",
            "VICTORY_NAN_GUARD_STORES",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        if victory_shader::emit::early_depth() {
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1\0");
        }
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes
    })
}

/// The translator and its settings, as one value (pipelines kept on disk are named with it too, library.rs).
pub fn translator_id() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(fingerprint());
    for v in victory_shader::emit::host_settings() {
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn key(container: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(fingerprint());
    for v in victory_shader::emit::host_settings() {
        h.update(&v.to_le_bytes());
    }
    h.update(container);
    h.finalize().to_hex().to_string()
}

/// The translation of a console shader container, from the disk when it is there.
pub fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = || victory_shader::emit::translate(container).map_err(|e| e.to_string());
    let Some(dir) = folder() else {
        return translate();
    };
    let k = key(container);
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

const MAGIC: &[u8; 4] = b"VSH1";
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

/// Little-endian words and length-prefixed lists (VIctory's encoding).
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
    if r.take(4)? != MAGIC {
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
        // VIctory-NVIDIA 5fabb46e's translator reports its hardware ray queries here (empty without `hw_rt`, which
        // Nova does not turn on); not cached.
        ray_queries: Default::default(),
    })
}
