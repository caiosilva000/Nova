//! Nova's runtime on VIctory-NVIDIA 5fabb46e: the entry points the HLE's scarlett-re hooks call (victory-hle
//! xmem.rs, runtime.rs), kept as no-ops. Nova's bundled runtime before this (VIctory-NVIDIA 8fc22547 plus
//! ImperialSpy's scarlett-re work) had them in victory-gpu's readtrace.rs, nova.rs, watch.rs and lib.rs; they fed
//! VIctory's own renderer (a memory-class census, write-watch sweeps, the `VICTORY_NOVA=1` stage-A arena), which
//! does not draw under `VICTORY_RENDERER=nova`. Rebuilt on 5fabb46e they no longer merged, so this crate is
//! 5fabb46e's as it is plus this file.

/// Memory classes the title declares (xmem.rs `declared_class`).
pub const CLASS_CPU: u8 = 1;
pub const CLASS_GPU: u8 = 2;
pub const CLASS_SHARED: u8 = 3;
pub const CLASS_SHARED_WC: u8 = 4;

/// The title declared `class` for `[at, at + len)`: not recorded here.
pub fn title_memory_class(_at: usize, _len: usize, _class: u8) {}

/// The class declared for `address`: none recorded (0).
pub fn title_memory_class_of(_address: usize) -> u8 {
    0
}

/// A GPU-only alias of title memory: not tracked here.
pub fn title_memory_gpu_only_alias(_at: usize, _len: usize) {}

/// A map of title pages, timed by the census before: nothing to time here.
pub fn title_map_noted(_base: usize, _n: usize) {}

/// A private reservation with write watching (the scarlett-re sweep): not swept here.
pub fn title_memory_watched(_at: usize, _len: usize) {}

/// Sections committed whole for in-place views (scarlett-re C5): off here.
pub fn inplace_views_on() -> bool {
    false
}

/// The `VICTORY_NOVA=1` stage-A arena: off here (`VICTORY_RENDERER=nova` is Nova itself, not this).
pub fn nova_on() -> bool {
    false
}

pub fn nova_in_arena(_at: usize, _len: usize) -> bool {
    false
}

pub fn nova_arena(_bytes: usize) -> Option<usize> {
    None
}

/// Where the title's main image is mapped (the scarlett-re globals reader): not used here.
pub fn set_title_image(_base: usize) {}
