//! Pipeline states: what the title described, copied when it creates them (its description may be gone later), for
//! the host to translate on first use. Shaders are shared by content (the title makes ~84k pipelines from far fewer
//! shaders). The fixed-function state is kept in the PC's layouts (the console's are the PC's for these), which the
//! host hands to D3D12 as they are.
//!
//! Layouts from Nova's nvrt-gpu pipeline.rs (graphics/compute heads, stream subobject sizes: the console numbers
//! amplification and mesh shaders 23 and 24, the PC 24 and 25) and the PC's D3D12_GRAPHICS_PIPELINE_STATE_DESC.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{child_table, hand_out, Iid, Object, Table, This, E_INVALIDARG, HRESULT, PIPELINE};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bytecode {
    pub code: *const u8,
    pub size: usize,
}

/// A shader container the title passed, shared by every pipeline with the same bytes.
pub struct Shader {
    pub stage: &'static str,
    /// FNV-1a 64 of the bytes (names it in the log; equal hashes are compared byte by byte).
    pub hash: u64,
    pub bytes: Vec<u8>,
    /// The host's translation, made on first use (the host's own type).
    pub host: OnceLock<Option<Box<dyn std::any::Any + Send + Sync>>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {:016x}", self.stage, self.hash)
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

static SHADERS: Mutex<Option<HashMap<u64, Vec<Arc<Shader>>>>> = Mutex::new(None);

/// Shaders kept and their bytes, for the log.
pub static KEPT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The shared shader for `bytes`.
pub fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let hash = fnv(bytes);
    let mut all = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let same = all.get_or_insert_with(HashMap::new).entry(hash).or_default();
    if let Some(s) = same.iter().find(|s| s.stage == stage && s.bytes == bytes) {
        return s.clone();
    }
    KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Shader { stage, hash, bytes: bytes.to_vec(), host: OnceLock::new() });
    same.push(s.clone());
    s
}

fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe { std::slice::from_raw_parts(code.code, code.size) }))
}

/// D3D12_INPUT_ELEMENT_DESC, its semantic name copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputElement {
    pub semantic: std::ffi::CString,
    pub index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub class: u32,
    pub step: u32,
}

#[repr(C)]
struct RawInputElement {
    semantic: *const std::ffi::c_char,
    index: u32,
    format: u32,
    slot: u32,
    offset: u32,
    class: u32,
    step: u32,
}

/// SAFETY: `at` points at `count` input elements of the title's (or null).
unsafe fn input_layout(at: *const RawInputElement, count: u32) -> Vec<InputElement> {
    if at.is_null() {
        return Vec::new();
    }
    // SAFETY: as the caller says.
    let raw = unsafe { std::slice::from_raw_parts(at, count as usize) };
    raw.iter()
        .map(|e| InputElement {
            semantic: if e.semantic.is_null() {
                std::ffi::CString::default()
            } else {
                // SAFETY: a NUL-terminated name of the title's.
                unsafe { std::ffi::CStr::from_ptr(e.semantic) }.to_owned()
            },
            index: e.index,
            format: e.format,
            slot: e.slot,
            offset: e.offset,
            class: e.class,
            step: e.step,
        })
        .collect()
}

/// The fixed-function state of a graphics pipeline, in the PC's layouts (D3D12 defaults where the title said nothing).
#[derive(Clone, Debug, PartialEq)]
pub struct GraphicsState {
    /// D3D12_BLEND_DESC (328 bytes).
    pub blend: Vec<u8>,
    pub sample_mask: u32,
    /// D3D12_RASTERIZER_DESC (44 bytes).
    pub rasterizer: Vec<u8>,
    /// D3D12_DEPTH_STENCIL_DESC (52 bytes; a DEPTH_STENCIL1's depth bounds flag dropped, kept in `depth_bounds`).
    pub depth_stencil: Vec<u8>,
    pub depth_bounds: bool,
    pub input: Vec<InputElement>,
    pub strip_cut: u32,
    /// D3D12_PRIMITIVE_TOPOLOGY_TYPE.
    pub topology_type: u32,
    pub targets: u32,
    pub target_formats: [u32; 8],
    pub depth_format: u32,
    pub samples: [u32; 2],
}

pub const BLEND_BYTES: usize = 328;
pub const RASTERIZER_BYTES: usize = 44;
pub const DEPTH_STENCIL_BYTES: usize = 52;

impl Default for GraphicsState {
    fn default() -> Self {
        // D3D12's defaults (CD3DX12_*_DESC(D3D12_DEFAULT)).
        let mut blend = vec![0u8; BLEND_BYTES];
        for rt in 0..8 {
            let at = 8 + rt * 40;
            let words: [u32; 10] = [0, 0, 2, 1, 1, 2, 1, 1, 4, 0x0f]; // off, no logic, ONE, ZERO, ADD, ONE, ZERO, ADD, NOOP, all
            for (k, w) in words.iter().enumerate() {
                blend[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
            blend[at + 36] = 0x0f; // RenderTargetWriteMask is a byte
            blend[at + 37..at + 40].fill(0);
        }
        let mut rasterizer = vec![0u8; RASTERIZER_BYTES];
        for (k, w) in [3u32, 3, 0, 0, 0, 0, 1, 0, 0, 0, 0].iter().enumerate() {
            // solid, cull back, front clockwise, bias 0, clamp 0, slope 0, depth clip on, MSAA off, AA lines off, forced 0, conservative off
            rasterizer[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut depth_stencil = vec![0u8; DEPTH_STENCIL_BYTES];
        let words: [u32; 3] = [1, 1, 2]; // depth on, write all, LESS
        for (k, w) in words.iter().enumerate() {
            depth_stencil[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        depth_stencil[12] = 0; // stencil off
        depth_stencil[16] = 0xff; // read mask
        depth_stencil[17] = 0xff; // write mask
        for face in [20usize, 36] {
            for (k, w) in [1u32, 1, 1, 8].iter().enumerate() {
                // keep, keep, keep, ALWAYS
                depth_stencil[face + 4 * k..face + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        GraphicsState {
            blend,
            sample_mask: u32::MAX,
            rasterizer,
            depth_stencil,
            depth_bounds: false,
            input: Vec::new(),
            strip_cut: 0,
            topology_type: 3,
            targets: 0,
            target_formats: [0; 8],
            depth_format: 0,
            samples: [1, 0],
        }
    }
}

/// SAFETY: `len` bytes at `at`.
unsafe fn bytes_at(at: *const u8, len: usize) -> Vec<u8> {
    // SAFETY: as the caller says.
    unsafe { std::slice::from_raw_parts(at, len) }.to_vec()
}

/// SAFETY: a u32 at `at`.
unsafe fn word(at: *const u8) -> u32 {
    // SAFETY: as the caller says.
    unsafe { at.cast::<u32>().read_unaligned() }
}

impl GraphicsState {
    /// From a stream subobject of `kind` at `at` (its type word first, its data from +8 for pointer-sized ones, else
    /// from +4).
    ///
    /// SAFETY: a whole subobject of `kind` lies at `at`.
    unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY (all): inside the subobject.
        unsafe {
            match kind {
                8 => self.blend = bytes_at(at.add(4), BLEND_BYTES),
                9 => self.sample_mask = word(at.add(4)),
                10 => self.rasterizer = bytes_at(at.add(4), RASTERIZER_BYTES),
                11 => self.depth_stencil = bytes_at(at.add(4), DEPTH_STENCIL_BYTES),
                21 => {
                    self.depth_stencil = bytes_at(at.add(4), DEPTH_STENCIL_BYTES);
                    self.depth_bounds = word(at.add(4 + DEPTH_STENCIL_BYTES)) != 0;
                }
                12 => {
                    let p = at.add(8).cast::<*const RawInputElement>().read_unaligned();
                    self.input = input_layout(p, word(at.add(16)));
                }
                13 => self.strip_cut = word(at.add(4)),
                14 => self.topology_type = word(at.add(4)),
                15 => {
                    for k in 0..8 {
                        self.target_formats[k] = word(at.add(4 + 4 * k));
                    }
                    self.targets = word(at.add(36));
                }
                16 => self.depth_format = word(at.add(4)),
                17 => self.samples = [word(at.add(4)), word(at.add(8))],
                _ => {}
            }
        }
    }

    /// From a PC D3D12_GRAPHICS_PIPELINE_STATE_DESC (x64: root 0, five shaders 8..88, stream output 88..120, blend
    /// 120, sample mask 448, rasterizer 452, depth stencil 496, input layout 552, strip cut 568, topology type 572,
    /// target count 576, formats 580, depth format 612, sample description 616; 656 bytes).
    ///
    /// SAFETY: a whole description at `d`.
    unsafe fn from_desc(d: *const u8) -> Self {
        // SAFETY (all): offsets inside the description (x64 layout).
        unsafe {
            let mut s = GraphicsState {
                blend: bytes_at(d.add(120), BLEND_BYTES),
                sample_mask: word(d.add(448)),
                rasterizer: bytes_at(d.add(452), RASTERIZER_BYTES),
                depth_stencil: bytes_at(d.add(496), DEPTH_STENCIL_BYTES),
                ..GraphicsState::default()
            };
            let p = d.add(552).cast::<*const RawInputElement>().read_unaligned();
            s.input = input_layout(p, word(d.add(560)));
            s.strip_cut = word(d.add(568));
            s.topology_type = word(d.add(572));
            s.targets = word(d.add(576));
            for k in 0..8 {
                s.target_formats[k] = word(d.add(580 + 4 * k));
            }
            s.depth_format = word(d.add(612));
            s.samples = [word(d.add(616)), word(d.add(620))];
            s
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Graphics,
    Compute,
}

#[repr(C)]
pub struct Pipeline {
    pub object: Object,
    pub kind: Kind,
    /// The root signature the description named (one of ours, or null).
    pub root: This,
    pub shaders: Vec<Arc<Shader>>,
    /// Graphics pipelines: their state.
    pub graphics: Option<Box<GraphicsState>>,
    /// The host's pipeline, made on first use (the host's own type).
    pub host: OnceLock<Option<Box<dyn std::any::Any + Send + Sync>>>,
}

// SAFETY: `root` names one of our objects (free-threaded); the rest is owned.
unsafe impl Send for Pipeline {}
// SAFETY: as above.
unsafe impl Sync for Pipeline {}

pub fn pipeline<'a>(this: This) -> Option<&'a Pipeline> {
    // SAFETY: a pipeline object of ours (or null).
    unsafe { this.cast::<Pipeline>().as_ref() }
}

static FUNCTIONS: Table<16> = Table(child_table::<Pipeline, PIPELINE, 16>());

/// Pipelines made since the start, for the log.
pub static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn make(kind: Kind, root: This, shaders: Vec<Arc<Shader>>, graphics: Option<GraphicsState>, out: *mut This) -> HRESULT {
    MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::things::PIPELINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = Pipeline { object: Object::new(&FUNCTIONS), kind, root, shaders, graphics: graphics.map(Box::new), host: OnceLock::new() };
    let hr = hand_out(Box::new(p), out);
    if hr == crate::object::S_OK && !out.is_null() {
        // SAFETY: hand_out wrote our object there.
        crate::device::backend().pipeline_made(unsafe { *out });
    }
    hr
}

const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

#[repr(C)]
struct GraphicsHead {
    root: This,
    stages: [Bytecode; 5],
}

#[repr(C)]
struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// Device method CreateGraphicsPipelineState(desc, iid, out).
pub extern "system" fn create_graphics(_: This, desc: *const u8, _iid: *const Iid, out: *mut This) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a whole description.
    let head = unsafe { &*desc.cast::<GraphicsHead>() };
    let shaders = GRAPHICS_STAGES.iter().zip(&head.stages).filter_map(|(s, c)| copy(s, c)).collect();
    // SAFETY: as above.
    let state = unsafe { GraphicsState::from_desc(desc) };
    make(Kind::Graphics, head.root, shaders, Some(state), out)
}

/// Device method CreateComputePipelineState(desc, iid, out).
pub extern "system" fn create_compute(_: This, desc: *const u8, _iid: *const Iid, out: *mut This) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a description.
    let head = unsafe { &*desc.cast::<ComputeHead>() };
    make(Kind::Compute, head.root, copy("compute", &head.stage).into_iter().collect(), None, out)
}

/// Device method CreateComputePipelineStateX(desc, extensions, extended, iid, out): the console's shader settings in
/// the extensions are not needed by the host.
pub extern "system" fn create_compute_x(
    this: This,
    desc: *const u8,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

#[repr(C)]
struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type word included) and its stage if it is a shader.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Subobject types of unknown size met (the rest of their stream is not read), for the log.
pub static UNKNOWN_SUBOBJECTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Device method CreatePipelineState(stream desc, iid, out).
pub extern "system" fn create_stream(_: This, desc: *const u8, _iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null tolerated).
    let Some(desc) = (unsafe { desc.cast::<StreamDesc>().as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let (mut shaders, mut root, mut state) = (Vec::new(), std::ptr::null(), GraphicsState::default());
    let mut has_depth_stencil = false;
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { word(desc.stream.add(at)) };
        let Some((size, stage)) = subobject(kind) else {
            UNKNOWN_SUBOBJECTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            break;
        };
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            if let Some(stage) = stage {
                shaders.extend(copy(stage, &*desc.stream.add(at + 8).cast::<Bytecode>()));
            } else if kind == 0 {
                root = desc.stream.add(at + 8).cast::<This>().read_unaligned();
            } else {
                if kind == 11 || kind == 21 {
                    has_depth_stencil = true;
                }
                state.read(kind, desc.stream.add(at));
            }
        }
        at += size;
    }
    if !has_depth_stencil && state.depth_format == 0 {
        // Match D3D12 stream defaults: DepthEnable is false when neither depth-stencil nor DSVFormat is supplied.
        state.depth_stencil[0..4].copy_from_slice(&0u32.to_le_bytes());
    }
    let compute = shaders.iter().all(|s| s.stage == "compute") && !shaders.is_empty();
    if compute {
        make(Kind::Compute, root, shaders, None, out)
    } else {
        make(Kind::Graphics, root, shaders, Some(state), out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_pipeline_keeps_its_shaders_and_state_and_shares_shaders() {
        let vs = [0x44u8, 0x58, 0x42, 0x43, 1, 2, 3];
        let ms = [0x44u8, 0x58, 0x42, 0x43, 9, 9];
        let name = std::ffi::CString::new("POSITION").unwrap();
        let input = [RawInputElement { semantic: name.as_ptr(), index: 0, format: 6, slot: 0, offset: 0, class: 0, step: 0 }];
        let mut stream: Vec<u8> = Vec::new();
        let push_u32 = |s: &mut Vec<u8>, v: u32| s.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |s: &mut Vec<u8>, v: u64| s.extend_from_slice(&v.to_le_bytes());
        // root signature (0): type, pad, pointer
        push_u32(&mut stream, 0);
        push_u32(&mut stream, 0);
        push_u64(&mut stream, 0x1234);
        // vertex shader (1)
        push_u32(&mut stream, 1);
        push_u32(&mut stream, 0);
        push_u64(&mut stream, vs.as_ptr() as u64);
        push_u64(&mut stream, vs.len() as u64);
        // input layout (12)
        push_u32(&mut stream, 12);
        push_u32(&mut stream, 0);
        push_u64(&mut stream, input.as_ptr() as u64);
        push_u32(&mut stream, 1);
        push_u32(&mut stream, 0);
        // render target formats (15): 8 formats, count
        push_u32(&mut stream, 15);
        for f in [28u32, 0, 0, 0, 0, 0, 0, 0] {
            push_u32(&mut stream, f);
        }
        push_u32(&mut stream, 1);
        // depth format (16)
        push_u32(&mut stream, 16);
        push_u32(&mut stream, 40);
        // mesh (console 24)
        push_u32(&mut stream, 24);
        push_u32(&mut stream, 0);
        push_u64(&mut stream, ms.as_ptr() as u64);
        push_u64(&mut stream, ms.len() as u64);
        let desc = StreamDesc { size: stream.len(), stream: stream.as_ptr() };
        let mut out: This = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), (&raw const desc).cast(), std::ptr::null(), &mut out), crate::object::S_OK);
        let p = pipeline(out).unwrap();
        assert_eq!(p.kind, Kind::Graphics);
        assert_eq!(p.root as usize, 0x1234);
        assert_eq!(p.shaders.iter().map(|s| s.stage).collect::<Vec<_>>(), ["vertex", "mesh"]);
        let g = p.graphics.as_ref().unwrap();
        assert_eq!((g.targets, g.target_formats[0], g.depth_format), (1, 28, 40));
        assert_eq!(g.input.len(), 1);
        assert_eq!(g.input[0].semantic.to_str().unwrap(), "POSITION");
        assert_eq!(g.input[0].format, 6);
        // The default state is D3D12's: back culling, depth LESS.
        assert_eq!(u32::from_le_bytes(g.rasterizer[4..8].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(g.depth_stencil[8..12].try_into().unwrap()), 2);
        // A second pipeline with the same vertex shader shares it.
        let mut out2: This = std::ptr::null();
        create_stream(std::ptr::null(), (&raw const desc).cast(), std::ptr::null(), &mut out2);
        assert!(Arc::ptr_eq(&p.shaders[0], &pipeline(out2).unwrap().shaders[0]));
    }

    #[test]
    fn graphics_descriptions_are_read_at_the_pc_offsets() {
        // D3D12_GRAPHICS_PIPELINE_STATE_DESC on x64: 656 bytes.
        let mut d = vec![0u8; 656];
        d[576..580].copy_from_slice(&2u32.to_le_bytes()); // NumRenderTargets
        d[580..584].copy_from_slice(&10u32.to_le_bytes()); // RTVFormats[0]
        d[612..616].copy_from_slice(&45u32.to_le_bytes()); // DSVFormat
        d[572..576].copy_from_slice(&3u32.to_le_bytes()); // topology type
        let mut out: This = std::ptr::null();
        assert_eq!(create_graphics(std::ptr::null(), d.as_ptr(), std::ptr::null(), &mut out), crate::object::S_OK);
        let g = pipeline(out).unwrap().graphics.clone().unwrap();
        assert_eq!((g.targets, g.target_formats[0], g.depth_format, g.topology_type), (2, 10, 45, 3));
        assert!(pipeline(out).unwrap().shaders.is_empty());
    }
}
