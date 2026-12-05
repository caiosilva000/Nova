//! Lightweight in-game F3 stats bar and F1 settings menu for `nova-host`.
//!
//! Designed for **zero GPU/CPU cost when closed**: when both F1 and F3 are hidden,
//! `poll_hotkeys()` performs only two edge-triggered `GetAsyncKeyState` checks and
//! `is_open()` is a pair of relaxed atomic loads. No D3D12 buffers, shaders, PSOs,
//! or pixel canvases are allocated until the user opens an overlay.
//!
//! When open, a built-in 5x7 bitmap font renders onto a small CPU RGBA8 canvas,
//! packs into the swap chain's exact DXGI format (`RGBA8`, `BGRA8`, `R10G10B10A2`,
//! or `R16G16B16A16F`), uploads into a 3-slot upload buffer ring, and composites
//! onto the backbuffer via `CopyTextureRegion` right before `Present`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Once;

#[cfg(windows)]
use std::ffi::c_void;
#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;

#[cfg(windows)]
use crate::present::Gpu;

// ---------- Palette (twilight plum & neon) ----------

#[cfg(windows)]
type Rgb = (u8, u8, u8);

#[cfg(windows)]
mod theme {
    use super::Rgb;
    pub const BG: Rgb = (17, 13, 28);
    pub const BORDER: Rgb = (58, 43, 82);
    pub const DIVIDER: Rgb = (42, 32, 61);
    pub const ROW_HI: Rgb = (38, 28, 62);
    pub const PINK: Rgb = (255, 79, 163);
    pub const CYAN: Rgb = (92, 235, 255);
    pub const MINT: Rgb = (92, 255, 184);
    pub const AMBER: Rgb = (255, 184, 92);
    pub const TEXT: Rgb = (232, 226, 244);
    pub const LABEL: Rgb = (198, 190, 218);
    pub const MUTED: Rgb = (146, 136, 172);
    pub const SHADOW: Rgb = (5, 3, 10);
}

// ---------- Settings catalog & persistence ----------

/// One configurable knob exposed in the F1 settings menu.
#[derive(Clone, Copy, Debug)]
pub struct SettingDef {
    pub key: &'static str,
    pub label: &'static str,
    pub values: &'static [(&'static str, &'static str)],
    pub default_value: &'static str,
    pub live: bool,
}

pub const SETTINGS: &[SettingDef] = &[
    SettingDef {
        key: "NOVA_VSYNC",
        label: "VSYNC",
        values: &[("1", "ON"), ("0", "OFF")],
        default_value: "1",
        live: true,
    },
    SettingDef {
        key: "NOVA_AMBIENT",
        label: "AMBIENT GI",
        values: &[("0.8", "0.8 (DEF)"), ("1.0", "1.0"), ("0.5", "0.5"), ("0", "OFF")],
        default_value: "0.8",
        live: false,
    },
    SettingDef {
        key: "NOVA_AMBIENT_SPECULAR",
        label: "SPECULAR GI",
        values: &[("0.8,0.1", "ON (DEF)"), ("0.5,0.1", "LOW"), ("1.0,0.2", "HIGH"), ("0", "OFF")],
        default_value: "0.8,0.1",
        live: false,
    },
    SettingDef {
        key: "NOVA_DETILE_BUDGET_MB",
        label: "DETILE BUDGET",
        values: &[("16", "16 MB"), ("8", "8 MB"), ("32", "32 MB"), ("64", "64 MB"), ("128", "128 MB")],
        default_value: "16",
        live: false,
    },
    SettingDef {
        key: "NOVA_MIRRORS_L0",
        label: "MIRRORS L0",
        values: &[("0", "OFF"), ("1", "ON")],
        default_value: "0",
        live: false,
    },
    SettingDef {
        key: "NOVA_VRAM_EVICT",
        label: "VRAM EVICT",
        values: &[("1", "ON"), ("0", "OFF")],
        default_value: "1",
        live: false,
    },
    SettingDef {
        key: "NOVA_RT_SKIP_DEAD",
        label: "RT SKIP DEAD",
        values: &[("1", "ON"), ("0", "OFF")],
        default_value: "1",
        live: false,
    },
    SettingDef {
        key: "NVRT_CONTROLS",
        label: "CONTROLS",
        values: &[("", "AUTO"), ("keyboard", "KEYBOARD"), ("gamepad", "GAMEPAD"), ("dualsense", "DUALSENSE")],
        default_value: "",
        live: false,
    },
    SettingDef {
        key: "NVRT_NATIVE_MOUSE",
        label: "NATIVE MOUSE",
        values: &[("1", "ON"), ("0", "OFF")],
        default_value: "1",
        live: false,
    },
    SettingDef {
        key: "NOVA_LANG",
        label: "LANGUAGE",
        values: &[
            ("en", "English"),
            ("pt", "Português"),
            ("es", "Español"),
            ("ru", "Русский"),
            ("zh", "中文"),
        ],
        default_value: "en",
        live: true,
    },
];

/// Returns `%LOCALAPPDATA%\Nova\nova-settings.txt` when `LOCALAPPDATA` is set.
pub fn settings_path() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(base).join("Nova").join("nova-settings.txt"))
}

/// Parses `KEY=VALUE` lines from a settings file, keeping only known `SETTINGS` keys.
pub fn parse_settings(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if !SETTINGS.iter().any(|s| s.key == key) {
            continue;
        }
        if let Some(existing) = out.iter_mut().find(|(ek, _)| ek == key) {
            existing.1 = val.to_owned();
        } else {
            out.push((key.to_owned(), val.to_owned()));
        }
    }
    out
}

/// Serialises `(key, value)` entries in `KEY=VALUE` format.
pub fn format_settings(entries: &[(String, String)]) -> String {
    let mut out = String::from("# Nova settings (managed by F1 menu; env vars take precedence)\n");
    for (k, v) in entries {
        out.push_str(k);
        out.push('=');
        out.push_str(v);
        out.push('\n');
    }
    out
}

/// Writes settings entries to `path`, creating parent directories as needed.
pub fn save_settings_to(path: &Path, entries: &[(String, String)]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, format_settings(entries))
}

/// Loads saved settings from `path` (returns empty vec if missing or unreadable).
pub fn load_settings_from(path: &Path) -> Vec<(String, String)> {
    std::fs::read_to_string(path).map(|s| parse_settings(&s)).unwrap_or_default()
}

/// Live VSync override: `0` = use env/default, `1` = OFF (interval 0), `2` = ON (interval 1).
static VSYNC_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Returns the live VSync sync interval (`Some(0)` or `Some(1)`) if overridden by the F1 menu or saved settings.
pub fn vsync_interval() -> Option<u32> {
    match VSYNC_OVERRIDE.load(Ordering::Relaxed) {
        1 => Some(0),
        2 => Some(1),
        _ => None,
    }
}

fn apply_live_setting(key: &str, val: &str) {
    if key == "NOVA_VSYNC" {
        VSYNC_OVERRIDE.store(if val == "0" { 1 } else { 2 }, Ordering::Relaxed);
    } else if key == "NOVA_LANG" {
        crate::i18n::set(crate::i18n::Lang::parse(val));
    }
}

/// Persists `NOVA_LANG` to `nova-settings.txt` without disturbing other saved settings.
#[cfg(windows)]
pub(crate) fn persist_lang(lang: crate::i18n::Lang) {
    let code = lang.code();
    // SAFETY: updated on the present thread during splash/UI interaction.
    unsafe { std::env::set_var("NOVA_LANG", code) };
    let Some(path) = settings_path() else {
        return;
    };
    let mut entries = load_settings_from(&path);
    if let Some(existing) = entries.iter_mut().find(|(k, _)| k == "NOVA_LANG") {
        existing.1 = code.to_owned();
    } else {
        entries.push(("NOVA_LANG".to_owned(), code.to_owned()));
    }
    let _ = save_settings_to(&path, &entries);
}

/// Loads `%LOCALAPPDATA%\Nova\nova-settings.txt` once at startup and applies any key
/// not already set in the process environment.
pub fn load_saved_settings() {
    static LOADED: Once = Once::new();
    LOADED.call_once(|| {
        let Some(path) = settings_path() else {
            return;
        };
        let entries = load_settings_from(&path);
        if entries.is_empty() {
            return;
        }
        let mut applied = 0usize;
        for (k, v) in entries {
            if std::env::var_os(&k).is_none() {
                if !v.is_empty() {
                    // SAFETY: called once during host initialisation before background threads read these vars.
                    unsafe { std::env::set_var(&k, &v) };
                }
                apply_live_setting(&k, &v);
                applied += 1;
            }
        }
        if applied > 0 {
            tracing::info!(target: "nova", applied, path = %path.display(), "nova osd: loaded saved settings");
        }
    });
}

// ---------- Menu state & navigation ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Escape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuEvent {
    None,
    Changed { index: usize, live: bool },
    SaveRequested,
    ResetRequested,
    CloseRequested,
}

pub const ACTION_SAVE: usize = SETTINGS.len();
pub const ACTION_RESET: usize = SETTINGS.len() + 1;
pub const TOTAL_ROWS: usize = SETTINGS.len() + 2;

#[derive(Clone, Debug)]
pub struct MenuState {
    pub values: Vec<String>,
    pub initial: Vec<String>,
    pub selected: usize,
    pub status: String,
    pub dirty: bool,
}

impl MenuState {
    pub fn from_values(values: Vec<String>) -> Self {
        Self {
            initial: values.clone(),
            values,
            selected: 0,
            status: String::new(),
            dirty: true,
        }
    }

    pub fn from_env() -> Self {
        let values: Vec<String> = SETTINGS
            .iter()
            .map(|def| {
                if def.key == "NOVA_LANG" {
                    crate::i18n::current().code().to_owned()
                } else {
                    std::env::var(def.key)
                        .ok()
                        .map(|v| v.trim().to_owned())
                        .unwrap_or_else(|| def.default_value.to_owned())
                }
            })
            .collect();
        Self::from_values(values)
    }

    pub fn display_value(&self, idx: usize) -> String {
        let def = &SETTINGS[idx];
        let val = self.values[idx].as_str();
        let fallback = if let Some((_, label)) = def.values.iter().find(|(v, _)| *v == val) {
            (*label).to_owned()
        } else if val.is_empty() {
            "AUTO".to_owned()
        } else {
            val.to_ascii_uppercase()
        };
        crate::i18n::value_label(crate::i18n::current(), def.key, val, &fallback)
    }

    pub fn is_modified(&self, idx: usize) -> bool {
        self.values[idx] != self.initial[idx]
    }

    fn step_setting(&mut self, idx: usize, delta: isize) -> MenuEvent {
        let def = &SETTINGS[idx];
        let len = def.values.len();
        if len == 0 {
            return MenuEvent::None;
        }
        let cur = def.values.iter().position(|(v, _)| *v == self.values[idx]).unwrap_or(0);
        let next = ((cur as isize + delta).rem_euclid(len as isize)) as usize;
        self.values[idx] = def.values[next].0.to_owned();
        if def.key == "NOVA_LANG" {
            crate::i18n::set(crate::i18n::Lang::parse(def.values[next].0));
        }
        let lang = crate::i18n::current();
        let loc = crate::i18n::osd(lang);
        let label = crate::i18n::setting_label(lang, def.key, def.label);
        let val_label = crate::i18n::value_label(lang, def.key, def.values[next].0, def.values[next].1);
        self.status = if def.live {
            format!("{label}: {val_label} ({})", loc.status_live_tag)
        } else {
            format!("{label}: {val_label} ({})", loc.status_restart_tag)
        };
        self.dirty = true;
        MenuEvent::Changed { index: idx, live: def.live }
    }

    pub fn handle_action(&mut self, action: MenuAction) -> MenuEvent {
        match action {
            MenuAction::Up => {
                self.selected = (self.selected + TOTAL_ROWS - 1) % TOTAL_ROWS;
                self.dirty = true;
                MenuEvent::None
            }
            MenuAction::Down => {
                self.selected = (self.selected + 1) % TOTAL_ROWS;
                self.dirty = true;
                MenuEvent::None
            }
            MenuAction::Left => {
                if self.selected < SETTINGS.len() {
                    self.step_setting(self.selected, -1)
                } else {
                    MenuEvent::None
                }
            }
            MenuAction::Right => {
                if self.selected < SETTINGS.len() {
                    self.step_setting(self.selected, 1)
                } else {
                    MenuEvent::None
                }
            }
            MenuAction::Enter => {
                if self.selected < SETTINGS.len() {
                    self.step_setting(self.selected, 1)
                } else if self.selected == ACTION_SAVE {
                    self.status = crate::i18n::osd(crate::i18n::current()).status_saved.to_owned();
                    self.dirty = true;
                    MenuEvent::SaveRequested
                } else {
                    for (i, def) in SETTINGS.iter().enumerate() {
                        self.values[i] = def.default_value.to_owned();
                    }
                    self.status = crate::i18n::osd(crate::i18n::current()).status_reset.to_owned();
                    self.dirty = true;
                    MenuEvent::ResetRequested
                }
            }
            MenuAction::Escape => MenuEvent::CloseRequested,
        }
    }

    pub fn to_entries(&self) -> Vec<(String, String)> {
        SETTINGS
            .iter()
            .enumerate()
            .map(|(i, def)| (def.key.to_owned(), self.values[i].clone()))
            .collect()
    }
}

// ---------- Built-in 5x7 bitmap font & CPU RGBA8 canvas ----------

#[cfg(windows)]
#[rustfmt::skip]
const fn glyph_5x7(c: u8) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00010, 0b00100, 0b00100, 0b00100],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        b'A' => [0b00100, 0b01010, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        b'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01111],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b11001, 0b10101, 0b10011, 0b10011, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        b'/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        b'%' => [0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011],
        b'-' => [0, 0, 0, 0b11111, 0, 0, 0],
        b'>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        b'<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        b'*' => [0, 0b00100, 0b10101, 0b01110, 0b10101, 0b00100, 0],
        b':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        b'_' => [0, 0, 0, 0, 0, 0, 0b11111],
        b'=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        b'[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        b']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        b'|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        b',' => [0, 0, 0, 0, 0b01100, 0b00100, 0b01000],
        b'!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        b'?' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0, 0b00100],
        b' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111],
    }
}

#[cfg(windows)]
struct PixelCanvas {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

#[cfg(windows)]
impl PixelCanvas {
    fn new(width: u32, height: u32) -> Self {
        Self { width, height, rgba: vec![0u8; (width as usize) * (height as usize) * 4] }
    }

    fn clear(&mut self, (r, g, b): Rgb) {
        let px = [r, g, b, 0xFF];
        for chunk in self.rgba.chunks_exact_mut(4) {
            chunk.copy_from_slice(&px);
        }
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, (r, g, b): Rgb) {
        let x0 = x.min(self.width);
        let y0 = y.min(self.height);
        let x1 = x.saturating_add(w).min(self.width);
        let y1 = y.saturating_add(h).min(self.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let px = [r, g, b, 0xFF];
        let stride = self.width as usize;
        for yy in y0..y1 {
            let row = (yy as usize) * stride * 4;
            for xx in x0..x1 {
                let at = row + (xx as usize) * 4;
                self.rgba[at..at + 4].copy_from_slice(&px);
            }
        }
    }

    fn stroke_border(&mut self, t: u32, col: Rgb) {
        let t = t.max(1);
        let (w, h) = (self.width, self.height);
        self.fill_rect(0, 0, w, t, col);
        self.fill_rect(0, h.saturating_sub(t), w, t, col);
        self.fill_rect(0, 0, t, h, col);
        self.fill_rect(w.saturating_sub(t), 0, t, h, col);
    }

    fn top_gradient_bar(&mut self, bar_h: u32, left: Rgb, right: Rgb) {
        let h = bar_h.min(self.height);
        let w = self.width.max(1);
        let span = (w - 1).max(1) as f32;
        for x in 0..w {
            let t = x as f32 / span;
            let r = (f32::from(left.0) + (f32::from(right.0) - f32::from(left.0)) * t).round() as u8;
            let g = (f32::from(left.1) + (f32::from(right.1) - f32::from(left.1)) * t).round() as u8;
            let b = (f32::from(left.2) + (f32::from(right.2) - f32::from(left.2)) * t).round() as u8;
            let px = [r, g, b, 0xFF];
            for y in 0..h {
                let at = ((y as usize) * (w as usize) + (x as usize)) * 4;
                self.rgba[at..at + 4].copy_from_slice(&px);
            }
        }
    }

    fn draw_text_raw(&mut self, x: u32, y: u32, text: &str, scale: u32, col: Rgb) {
        let step = 6 * scale;
        let mut cx = x;
        for b in text.bytes() {
            if cx >= self.width {
                break;
            }
            let rows = glyph_5x7(b);
            for (ry, &bits) in rows.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                for rx in 0..5u32 {
                    if (bits & (1 << (4 - rx))) != 0 {
                        self.fill_rect(cx + rx * scale, y + (ry as u32) * scale, scale, scale, col);
                    }
                }
            }
            cx = cx.saturating_add(step);
        }
    }

    fn draw_text(&mut self, x: u32, y: u32, text: &str, scale: u32, col: Rgb) {
        let sh = scale.min(2);
        self.draw_text_raw(x + sh, y + sh, text, scale, theme::SHADOW);
        self.draw_text_raw(x, y, text, scale, col);
    }

    fn draw_text_right(&mut self, right_x: u32, y: u32, text: &str, scale: u32, col: Rgb) {
        let w = (text.len() as u32).saturating_mul(6 * scale);
        let x = right_x.saturating_sub(w);
        self.draw_text(x, y, text, scale, col);
    }
}

#[cfg(windows)]
#[inline]
fn srgb_to_lin(c: u8) -> f32 {
    let x = f32::from(c) / 255.0;
    x * x
}

#[cfg(windows)]
#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[cfg(windows)]
fn format_bpp(format: DXGI_FORMAT) -> Option<u32> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(8),
        _ => None,
    }
}

#[cfg(windows)]
impl PixelCanvas {
    fn pack_for_format(&self, format: DXGI_FORMAT, pitch: usize) -> Option<Vec<u8>> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = vec![0u8; pitch * h];
        match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => {
                for y in 0..h {
                    let srow = y * w * 4;
                    let drow = y * pitch;
                    out[drow..drow + w * 4].copy_from_slice(&self.rgba[srow..srow + w * 4]);
                }
            }
            DXGI_FORMAT_B8G8R8A8_UNORM => {
                for y in 0..h {
                    let srow = y * w * 4;
                    let drow = y * pitch;
                    for x in 0..w {
                        let s = srow + x * 4;
                        let d = drow + x * 4;
                        out[d] = self.rgba[s + 2];
                        out[d + 1] = self.rgba[s + 1];
                        out[d + 2] = self.rgba[s];
                        out[d + 3] = 0xFF;
                    }
                }
            }
            DXGI_FORMAT_R10G10B10A2_UNORM => {
                for y in 0..h {
                    let srow = y * w * 4;
                    let drow = y * pitch;
                    for x in 0..w {
                        let s = srow + x * 4;
                        let r10 = (u32::from(self.rgba[s]) * 1023 + 127) / 255;
                        let g10 = (u32::from(self.rgba[s + 1]) * 1023 + 127) / 255;
                        let b10 = (u32::from(self.rgba[s + 2]) * 1023 + 127) / 255;
                        let packed = r10 | (g10 << 10) | (b10 << 20) | (3u32 << 30);
                        let d = drow + x * 4;
                        out[d..d + 4].copy_from_slice(&packed.to_le_bytes());
                    }
                }
            }
            DXGI_FORMAT_R16G16B16A16_FLOAT => {
                for y in 0..h {
                    let srow = y * w * 4;
                    let drow = y * pitch;
                    for x in 0..w {
                        let s = srow + x * 4;
                        let r = f32_to_f16(srgb_to_lin(self.rgba[s]));
                        let g = f32_to_f16(srgb_to_lin(self.rgba[s + 1]));
                        let b = f32_to_f16(srgb_to_lin(self.rgba[s + 2]));
                        let d = drow + x * 8;
                        out[d..d + 2].copy_from_slice(&r.to_le_bytes());
                        out[d + 2..d + 4].copy_from_slice(&g.to_le_bytes());
                        out[d + 4..d + 6].copy_from_slice(&b.to_le_bytes());
                        out[d + 6..d + 8].copy_from_slice(&0x3C00u16.to_le_bytes());
                    }
                }
            }
            _ => return None,
        }
        Some(out)
    }
}

// ---------- Visibility atomics (zero-cost fast path) ----------

static SHOW_STATS: AtomicBool = AtomicBool::new(false);
static SHOW_MENU: AtomicBool = AtomicBool::new(false);

/// Returns `true` when either the F3 stats bar or F1 settings menu is currently open.
#[inline]
pub fn is_open() -> bool {
    SHOW_STATS.load(Ordering::Relaxed) || SHOW_MENU.load(Ordering::Relaxed)
}

// ---------- Windows input polling & D3D12 overlay rendering ----------

#[cfg(windows)]
mod win {
    use super::*;

    const STATS_W: u32 = 768;
    const STATS_H: u32 = 54;
    const MENU_W: u32 = 680;
    const MENU_H: u32 = 440;
    const UPLOAD_SLOTS: usize = 3;
    const STATS_PERIOD: Duration = Duration::from_millis(250);

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        header: BitmapInfoHeader,
        colors: [u32; 1],
    }

    #[repr(C)]
    struct Size {
        cx: i32,
        cy: i32,
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        fn DeleteDC(hdc: *mut c_void) -> i32;
        fn CreateDIBSection(
            hdc: *mut c_void,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            hsection: *mut c_void,
            offset: u32,
        ) -> *mut c_void;
        fn SelectObject(hdc: *mut c_void, h: *mut c_void) -> *mut c_void;
        fn DeleteObject(ho: *mut c_void) -> i32;
        fn CreateFontW(
            height: i32,
            width: i32,
            escapement: i32,
            orientation: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strikeout: u32,
            charset: u32,
            out_prec: u32,
            clip_prec: u32,
            quality: u32,
            pitch_family: u32,
            face: *const u16,
        ) -> *mut c_void;
        fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
        fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
        fn TextOutW(hdc: *mut c_void, x: i32, y: i32, s: *const u16, len: i32) -> i32;
        fn GetTextExtentPoint32W(hdc: *mut c_void, s: *const u16, len: i32, size: *mut Size) -> i32;
        fn GdiFlush() -> i32;
    }

    const VK_RETURN: i32 = 0x0D;
    const VK_ESCAPE: i32 = 0x1B;
    const VK_LEFT: i32 = 0x25;
    const VK_UP: i32 = 0x26;
    const VK_RIGHT: i32 = 0x27;
    const VK_DOWN: i32 = 0x28;
    const VK_F1: i32 = 0x70;
    const VK_F3: i32 = 0x72;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetAsyncKeyState(vkey: i32) -> i16;
        fn GetForegroundWindow() -> *mut c_void;
        fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
    }

    #[inline]
    fn key_down(vk: i32) -> bool {
        // SAFETY: plain Win32 key state query.
        unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
    }

    fn window_focused() -> bool {
        // SAFETY: plain Win32 foreground window query.
        unsafe {
            let fg = GetForegroundWindow();
            if fg.is_null() {
                return false;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(fg, &mut pid);
            pid == std::process::id()
        }
    }

    static F1_WAS_DOWN: AtomicBool = AtomicBool::new(false);
    static F3_WAS_DOWN: AtomicBool = AtomicBool::new(false);
    static MENU_KEYS_DOWN: [AtomicBool; 6] = [
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false),
    ];

    struct OverlayBuffer {
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        pitch: u32,
        uploads: [(ID3D12Resource, *mut u8); UPLOAD_SLOTS],
        turn: usize,
        has_data: bool,
    }

    // SAFETY: accessed only under the single `OSD` mutex on the present thread.
    unsafe impl Send for OverlayBuffer {}

    impl OverlayBuffer {
        fn new(g: &Gpu, width: u32, height: u32, format: DXGI_FORMAT) -> Option<Self> {
            let bpp = format_bpp(format)?;
            let pitch = (width * bpp).next_multiple_of(256);
            let bytes = u64::from(pitch) * u64::from(height);
            let _va = crate::mem::driver_allocates();
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut vec = Vec::with_capacity(UPLOAD_SLOTS);
            for _ in 0..UPLOAD_SLOTS {
                let mut res: Option<ID3D12Resource> = None;
                // SAFETY: valid device, heap, desc, and out pointer.
                unsafe {
                    g.device
                        .CreateCommittedResource(
                            &heap,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_GENERIC_READ,
                            None,
                            &mut res,
                        )
                        .ok()?;
                }
                let res = res?;
                let mut ptr: *mut c_void = std::ptr::null_mut();
                let empty = D3D12_RANGE { Begin: 0, End: 0 };
                // SAFETY: mapping an upload buffer we own for CPU writes.
                unsafe { res.Map(0, Some(&empty), Some(&mut ptr)).ok()? };
                if ptr.is_null() {
                    return None;
                }
                vec.push((res, ptr.cast::<u8>()));
            }
            let uploads: [(ID3D12Resource, *mut u8); UPLOAD_SLOTS] = vec.try_into().ok()?;
            Some(Self { format, width, height, pitch, uploads, turn: 0, has_data: false })
        }

        fn upload(&mut self, packed: &[u8]) {
            let max = (self.pitch as usize) * (self.height as usize);
            if packed.len() > max {
                return;
            }
            self.turn = (self.turn + 1) % UPLOAD_SLOTS;
            // SAFETY: `self.uploads[self.turn].1` is persistently mapped with size `max >= packed.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(packed.as_ptr(), self.uploads[self.turn].1, packed.len());
            }
            self.has_data = true;
        }

        fn copy_to(
            &self,
            list: &ID3D12GraphicsCommandList,
            back: &ID3D12Resource,
            at_x: u32,
            at_y: u32,
            back_w: u32,
            back_h: u32,
        ) {
            if !self.has_data || at_x >= back_w || at_y >= back_h {
                return;
            }
            let right = self.width.min(back_w - at_x);
            let bottom = self.height.min(back_h - at_y);
            if right == 0 || bottom == 0 {
                return;
            }
            // SAFETY: `back` is in `COPY_DEST`, upload buffer is in `GENERIC_READ`, box fits both.
            unsafe {
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.uploads[self.turn].0),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: self.format,
                                Width: self.width,
                                Height: self.height,
                                Depth: 1,
                                RowPitch: self.pitch,
                            },
                        },
                    },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(back),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let part = D3D12_BOX { left: 0, top: 0, front: 0, right, bottom, back: 1 };
                list.CopyTextureRegion(&to, at_x, at_y, 0, &from, Some(&part));
            }
        }
    }

    struct StatsSampler {
        last_at: Option<Instant>,
        last_frame: u64,
        last_record_ns: u64,
        last_exec_ns: u64,
        line1: String,
        line2: String,
        dirty: bool,
    }

    impl StatsSampler {
        fn new() -> Self {
            Self {
                last_at: None,
                last_frame: 0,
                last_record_ns: 0,
                last_exec_ns: 0,
                line1: String::new(),
                line2: String::new(),
                dirty: true,
            }
        }

        fn reset(&mut self) {
            self.last_at = None;
            self.dirty = true;
        }

        fn sample(&mut self, g: &Gpu, frame: u64) {
            let now = Instant::now();
            let rec_ns = crate::present::TIMING[3].load(Ordering::Relaxed);
            let exec_ns = crate::present::EXEC[0].load(Ordering::Relaxed);

            let (fps, frame_ms, record_ms, exec_ms) = match self.last_at {
                Some(prev) => {
                    let elapsed = now.duration_since(prev);
                    if elapsed < STATS_PERIOD && !self.line1.is_empty() {
                        return;
                    }
                    let dt = elapsed.as_secs_f64();
                    let df = frame.saturating_sub(self.last_frame);
                    let fps = if dt > 0.0 { df as f64 / dt } else { 0.0 };
                    let frame_ms = if df > 0 { (dt * 1000.0) / df as f64 } else { 0.0 };
                    let record_ms = if df > 0 { rec_ns.saturating_sub(self.last_record_ns) as f64 / 1e6 / df as f64 } else { 0.0 };
                    let exec_ms = if df > 0 { exec_ns.saturating_sub(self.last_exec_ns) as f64 / 1e6 / df as f64 } else { 0.0 };
                    (fps, frame_ms, record_ms, exec_ms)
                }
                None => (0.0, 0.0, 0.0, 0.0),
            };

            self.last_at = Some(now);
            self.last_frame = frame;
            self.last_record_ns = rec_ns;
            self.last_exec_ns = exec_ns;

            let vram_str = if let Some((used, budget, _, _)) = g.vram_info() {
                let gb = 1024.0 * 1024.0 * 1024.0;
                format!("{:.2}/{:.2}G", used as f64 / gb, budget as f64 / gb)
            } else {
                "N/A".to_owned()
            };
            let (_, placed_mb) = crate::placed::live_stats();
            let tex_gb = placed_mb as f64 / 1024.0;
            let psos = crate::pso::COUNTS[2].load(Ordering::Relaxed);
            let rt_psos = crate::pso::RT_DEAD_PSOS_SKIPPED.load(Ordering::Relaxed);
            let rt_disp = crate::draw::RT_DEAD_SKIPPED.load(Ordering::Relaxed);

            self.line1 = format!(
                "FPS {:5.1} ({:4.1}MS) | REC {:4.1}MS | EXEC {:4.1}MS",
                fps, frame_ms, record_ms, exec_ms
            );
            self.line2 = format!(
                "VRAM {} | TEX {:.2}G | PSO {} | RT-SKIP {}/{}",
                vram_str, tex_gb, psos, rt_psos, rt_disp
            );
            self.dirty = true;
        }
    }

    /// Lazy-initialised Win32 GDI DIB surface for the F1 settings menu, enabling anti-aliased
    /// Unicode rendering (Latin accents, Cyrillic, Simplified Chinese) with zero allocation while
    /// the F1 menu is closed.
    struct MenuGdiCanvas {
        hdc: *mut c_void,
        hbmp: *mut c_void,
        old_bmp: *mut c_void,
        bits: *mut u8,
        font_title: *mut c_void,
        font_body: *mut c_void,
        font_small: *mut c_void,
    }

    // SAFETY: accessed only under the single `OSD` mutex on the present thread.
    unsafe impl Send for MenuGdiCanvas {}

    impl MenuGdiCanvas {
        fn new() -> Option<Self> {
            // SAFETY: Win32 GDI calls with validated handles and properly sized structs.
            unsafe {
                let hdc = CreateCompatibleDC(std::ptr::null_mut());
                if hdc.is_null() {
                    return None;
                }
                let bmi = BitmapInfo {
                    header: BitmapInfoHeader {
                        bi_size: size_of::<BitmapInfoHeader>() as u32,
                        bi_width: MENU_W as i32,
                        bi_height: -(MENU_H as i32), // top-down BGRA
                        bi_planes: 1,
                        bi_bit_count: 32,
                        bi_compression: 0, // BI_RGB
                        bi_size_image: MENU_W * MENU_H * 4,
                        bi_x_pels_per_meter: 0,
                        bi_y_pels_per_meter: 0,
                        bi_clr_used: 0,
                        bi_clr_important: 0,
                    },
                    colors: [0],
                };
                let mut bits: *mut c_void = std::ptr::null_mut();
                let hbmp = CreateDIBSection(hdc, &bmi, 0, &mut bits, std::ptr::null_mut(), 0);
                if hbmp.is_null() || bits.is_null() {
                    DeleteDC(hdc);
                    return None;
                }
                let old_bmp = SelectObject(hdc, hbmp);
                SetBkMode(hdc, 1); // TRANSPARENT

                let make_font = |face: &str, px: i32, weight: i32| -> *mut c_void {
                    let wide: Vec<u16> = face.encode_utf16().chain(std::iter::once(0)).collect();
                    CreateFontW(
                        -px,
                        0,
                        0,
                        0,
                        weight,
                        0,
                        0,
                        0,
                        1, // DEFAULT_CHARSET
                        0,
                        0,
                        4, // ANTIALIASED_QUALITY
                        0,
                        wide.as_ptr(),
                    )
                };

                Some(Self {
                    hdc,
                    hbmp,
                    old_bmp,
                    bits: bits.cast::<u8>(),
                    font_title: make_font("Segoe UI", 21, 700),
                    font_body: make_font("Segoe UI", 18, 600),
                    font_small: make_font("Segoe UI", 15, 400),
                })
            }
        }

        fn pixels_mut(&mut self) -> &mut [u8] {
            // SAFETY: valid DIB allocation of `MENU_W * MENU_H * 4` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.bits, (MENU_W * MENU_H * 4) as usize) }
        }

        fn clear(&mut self, c: Rgb) {
            let px = [c.2, c.1, c.0, 0xFF];
            for chunk in self.pixels_mut().chunks_exact_mut(4) {
                chunk.copy_from_slice(&px);
            }
        }

        fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, c: Rgb) {
            let x0 = x.min(MENU_W);
            let y0 = y.min(MENU_H);
            let x1 = x.saturating_add(w).min(MENU_W);
            let y1 = y.saturating_add(h).min(MENU_H);
            if x0 >= x1 || y0 >= y1 {
                return;
            }
            let px = [c.2, c.1, c.0, 0xFF];
            let stride = (MENU_W * 4) as usize;
            let buf = self.pixels_mut();
            for yy in y0..y1 {
                let row = (yy as usize) * stride;
                for xx in x0..x1 {
                    let at = row + (xx as usize) * 4;
                    buf[at..at + 4].copy_from_slice(&px);
                }
            }
        }

        fn stroke_border(&mut self, t: u32, c: Rgb) {
            let t = t.max(1);
            self.fill_rect(0, 0, MENU_W, t, c);
            self.fill_rect(0, MENU_H.saturating_sub(t), MENU_W, t, c);
            self.fill_rect(0, 0, t, MENU_H, c);
            self.fill_rect(MENU_W.saturating_sub(t), 0, t, MENU_H, c);
        }

        fn top_gradient_bar(&mut self, bar_h: u32, left: Rgb, right: Rgb) {
            let h = bar_h.min(MENU_H);
            let w = MENU_W.max(1);
            let span = (w - 1).max(1) as f32;
            let buf = self.pixels_mut();
            for x in 0..w {
                let t = x as f32 / span;
                let r = (f32::from(left.0) + (f32::from(right.0) - f32::from(left.0)) * t).round() as u8;
                let g = (f32::from(left.1) + (f32::from(right.1) - f32::from(left.1)) * t).round() as u8;
                let b = (f32::from(left.2) + (f32::from(right.2) - f32::from(left.2)) * t).round() as u8;
                let px = [b, g, r, 0xFF];
                for y in 0..h {
                    let at = ((y as usize) * (w as usize) + (x as usize)) * 4;
                    buf[at..at + 4].copy_from_slice(&px);
                }
            }
        }

        fn text(&mut self, font: *mut c_void, x: i32, y: i32, s: &str, c: Rgb) {
            let wide: Vec<u16> = s.encode_utf16().collect();
            if wide.is_empty() {
                return;
            }
            let to_colorref = |rgb: Rgb| (rgb.0 as u32) | ((rgb.1 as u32) << 8) | ((rgb.2 as u32) << 16);
            // SAFETY: valid GDI DC, font handle, and UTF-16 slice.
            unsafe {
                let old = SelectObject(self.hdc, font);
                SetTextColor(self.hdc, to_colorref(theme::SHADOW));
                TextOutW(self.hdc, x + 1, y + 1, wide.as_ptr(), wide.len() as i32);
                SetTextColor(self.hdc, to_colorref(c));
                TextOutW(self.hdc, x, y, wide.as_ptr(), wide.len() as i32);
                SelectObject(self.hdc, old);
            }
        }

        fn text_right(&mut self, font: *mut c_void, right_x: i32, y: i32, s: &str, c: Rgb) {
            let wide: Vec<u16> = s.encode_utf16().collect();
            if wide.is_empty() {
                return;
            }
            let mut sz = Size { cx: 0, cy: 0 };
            // SAFETY: valid GDI DC, font handle, and UTF-16 slice.
            unsafe {
                let old = SelectObject(self.hdc, font);
                let _ = GetTextExtentPoint32W(self.hdc, wide.as_ptr(), wide.len() as i32, &mut sz);
                SelectObject(self.hdc, old);
            }
            self.text(font, right_x - sz.cx, y, s, c);
        }

        fn to_pixel_canvas(&mut self) -> PixelCanvas {
            // SAFETY: flush pending GDI drawing before reading DIB section pixels.
            unsafe {
                GdiFlush();
            }
            let mut out = PixelCanvas::new(MENU_W, MENU_H);
            let src = self.pixels_mut();
            for (d, s) in out.rgba.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 0xFF;
            }
            out
        }
    }

    impl Drop for MenuGdiCanvas {
        fn drop(&mut self) {
            // SAFETY: restoring and freeing GDI handles owned exclusively by `MenuGdiCanvas`.
            unsafe {
                SelectObject(self.hdc, self.old_bmp);
                for f in [self.font_title, self.font_body, self.font_small] {
                    if !f.is_null() {
                        DeleteObject(f);
                    }
                }
                DeleteObject(self.hbmp);
                DeleteDC(self.hdc);
            }
        }
    }

    struct OsdRuntime {
        stats: StatsSampler,
        stats_buf: Option<OverlayBuffer>,
        stats_failed: bool,
        menu: MenuState,
        menu_buf: Option<OverlayBuffer>,
        menu_failed: bool,
        menu_gdi: Option<MenuGdiCanvas>,
        menu_gdi_failed: bool,
    }

    impl OsdRuntime {
        fn new() -> Self {
            Self {
                stats: StatsSampler::new(),
                stats_buf: None,
                stats_failed: false,
                menu: MenuState::from_env(),
                menu_buf: None,
                menu_failed: false,
                menu_gdi: None,
                menu_gdi_failed: false,
            }
        }
    }

    static OSD: Mutex<Option<OsdRuntime>> = Mutex::new(None);

    fn render_stats_canvas(line1: &str, line2: &str) -> PixelCanvas {
        let mut c = PixelCanvas::new(STATS_W, STATS_H);
        c.clear(theme::BG);
        c.stroke_border(1, theme::BORDER);
        c.top_gradient_bar(3, theme::PINK, theme::CYAN);
        c.draw_text(12, 10, line1, 2, theme::CYAN);
        c.draw_text(12, 30, line2, 2, theme::TEXT);
        c
    }

    fn render_menu_gdi(c: &mut MenuGdiCanvas, menu: &MenuState) {
        let lang = crate::i18n::current();
        let loc = crate::i18n::osd(lang);

        c.clear(theme::BG);
        c.stroke_border(2, theme::BORDER);
        c.top_gradient_bar(3, theme::PINK, theme::CYAN);

        c.text(c.font_title, 18, 10, loc.title, theme::CYAN);
        c.text_right(c.font_small, MENU_W as i32 - 18, 14, loc.close_hint, theme::MUTED);
        c.fill_rect(14, 38, MENU_W - 28, 2, theme::DIVIDER);

        let mut y = 48u32;
        for (i, def) in SETTINGS.iter().enumerate() {
            let sel = menu.selected == i;
            if sel {
                c.fill_rect(10, y.saturating_sub(3), MENU_W - 20, 24, theme::ROW_HI);
                c.fill_rect(10, y.saturating_sub(3), 4, 24, theme::PINK);
            }
            let prefix = if sel { "> " } else { "  " };
            let mark = if menu.is_modified(i) { "*" } else { "" };
            let name = crate::i18n::setting_label(lang, def.key, def.label);
            let label = format!("{prefix}{name}{mark}");
            let label_col = if sel { theme::TEXT } else { theme::LABEL };
            c.text(c.font_body, 18, y as i32, &label, label_col);

            let val_str = format!("< {} >", menu.display_value(i));
            let val_col = if def.live {
                theme::MINT
            } else if menu.is_modified(i) {
                theme::AMBER
            } else if sel {
                theme::CYAN
            } else {
                theme::TEXT
            };
            c.text_right(c.font_body, MENU_W as i32 - 18, y as i32, &val_str, val_col);
            y += 26;
        }

        y += 4;
        c.fill_rect(14, y, MENU_W - 28, 2, theme::DIVIDER);
        y += 8;

        let actions = [(ACTION_SAVE, loc.action_save), (ACTION_RESET, loc.action_reset)];
        for (idx, title) in actions {
            let sel = menu.selected == idx;
            if sel {
                c.fill_rect(10, y.saturating_sub(3), MENU_W - 20, 24, theme::ROW_HI);
                c.fill_rect(10, y.saturating_sub(3), 4, 24, theme::CYAN);
            }
            let text = format!("{}{title}", if sel { "> " } else { "  " });
            c.text(c.font_body, 18, y as i32, &text, if sel { theme::MINT } else { theme::LABEL });
            y += 26;
        }

        y += 4;
        if !menu.status.is_empty() {
            c.text(c.font_small, 18, y as i32, &menu.status, theme::AMBER);
        }
        c.fill_rect(14, MENU_H - 34, MENU_W - 28, 2, theme::DIVIDER);
        c.text(c.font_small, 18, (MENU_H - 25) as i32, loc.footer, theme::MUTED);
    }

    fn render_menu_canvas(menu: &MenuState) -> PixelCanvas {
        let mut c = PixelCanvas::new(MENU_W, MENU_H);
        c.clear(theme::BG);
        c.stroke_border(2, theme::BORDER);
        c.top_gradient_bar(3, theme::PINK, theme::CYAN);

        c.draw_text(16, 12, "NOVA SETTINGS", 2, theme::CYAN);
        c.draw_text_right(MENU_W - 16, 12, "F1 CLOSE", 2, theme::MUTED);
        c.fill_rect(14, 34, MENU_W - 28, 2, theme::DIVIDER);

        let mut y = 44u32;
        for (i, def) in SETTINGS.iter().enumerate() {
            let sel = menu.selected == i;
            if sel {
                c.fill_rect(10, y.saturating_sub(3), MENU_W - 20, 22, theme::ROW_HI);
                c.fill_rect(10, y.saturating_sub(3), 4, 22, theme::PINK);
            }
            let prefix = if sel { "> " } else { "  " };
            let mark = if menu.is_modified(i) { "*" } else { "" };
            let label = format!("{prefix}{}{mark}", def.label);
            let label_col = if sel { theme::TEXT } else { theme::LABEL };
            c.draw_text(18, y, &label, 2, label_col);

            let val_str = format!("< {} >", menu.display_value(i));
            let val_col = if def.live {
                theme::MINT
            } else if menu.is_modified(i) {
                theme::AMBER
            } else if sel {
                theme::CYAN
            } else {
                theme::TEXT
            };
            c.draw_text_right(MENU_W - 18, y, &val_str, 2, val_col);
            y += 24;
        }

        y += 4;
        c.fill_rect(14, y, MENU_W - 28, 2, theme::DIVIDER);
        y += 10;

        let actions = [(ACTION_SAVE, "SAVE SETTINGS"), (ACTION_RESET, "RESET DEFAULTS")];
        for (idx, title) in actions {
            let sel = menu.selected == idx;
            if sel {
                c.fill_rect(10, y.saturating_sub(3), MENU_W - 20, 22, theme::ROW_HI);
                c.fill_rect(10, y.saturating_sub(3), 4, 22, theme::CYAN);
            }
            let text = format!("{}{title}", if sel { "> " } else { "  " });
            c.draw_text(18, y, &text, 2, if sel { theme::MINT } else { theme::LABEL });
            y += 24;
        }

        y += 4;
        if !menu.status.is_empty() {
            c.draw_text(18, y, &menu.status, 2, theme::AMBER);
        }
        c.draw_text(18, MENU_H - 22, "UP/DN MOVE  LT/RT SET  ENTER/ESC", 2, theme::MUTED);
        c
    }

    /// Cheap per-present hotkey check: edge-triggered F1 (settings menu) and F3 (stats bar).
    /// When both overlays are closed, returns immediately after two `GetAsyncKeyState` calls.
    pub fn poll_hotkeys() {
        if crate::splash::active() {
            return;
        }
        let f1 = key_down(VK_F1);
        let f1_edge = !F1_WAS_DOWN.swap(f1, Ordering::Relaxed) && f1;
        let f3 = key_down(VK_F3);
        let f3_edge = !F3_WAS_DOWN.swap(f3, Ordering::Relaxed) && f3;

        if (f1_edge || f3_edge) && window_focused() {
            if f1_edge {
                let was = SHOW_MENU.fetch_xor(true, Ordering::Relaxed);
                if !was {
                    let mut guard = OSD.lock().unwrap_or_else(|e| e.into_inner());
                    let osd = guard.get_or_insert_with(OsdRuntime::new);
                    if let Some(lang_idx) = SETTINGS.iter().position(|s| s.key == "NOVA_LANG") {
                        osd.menu.values[lang_idx] = crate::i18n::current().code().to_owned();
                    }
                    osd.menu.dirty = true;
                }
            }
            if f3_edge {
                let was = SHOW_STATS.fetch_xor(true, Ordering::Relaxed);
                if !was {
                    let mut guard = OSD.lock().unwrap_or_else(|e| e.into_inner());
                    let osd = guard.get_or_insert_with(OsdRuntime::new);
                    osd.stats.reset();
                }
            }
        }

        if !SHOW_MENU.load(Ordering::Relaxed) {
            return;
        }

        // Only poll menu navigation keys while the F1 menu is open and the window is focused.
        const KEYS: [(i32, MenuAction); 6] = [
            (VK_UP, MenuAction::Up),
            (VK_DOWN, MenuAction::Down),
            (VK_LEFT, MenuAction::Left),
            (VK_RIGHT, MenuAction::Right),
            (VK_RETURN, MenuAction::Enter),
            (VK_ESCAPE, MenuAction::Escape),
        ];
        let focused = window_focused();
        for (i, &(vk, action)) in KEYS.iter().enumerate() {
            let down = focused && key_down(vk);
            let edge = !MENU_KEYS_DOWN[i].swap(down, Ordering::Relaxed) && down;
            if !edge {
                continue;
            }
            let event = {
                let mut guard = OSD.lock().unwrap_or_else(|e| e.into_inner());
                let osd = guard.get_or_insert_with(OsdRuntime::new);
                let ev = osd.menu.handle_action(action);
                match ev {
                    MenuEvent::Changed { index, live } => {
                        let key = SETTINGS[index].key;
                        let val = osd.menu.values[index].clone();
                        // SAFETY: single-writer F1 menu update on the present thread.
                        unsafe {
                            if val.is_empty() {
                                std::env::remove_var(key);
                            } else {
                                std::env::set_var(key, &val);
                            }
                        }
                        if live {
                            apply_live_setting(key, &val);
                        }
                        if let Some(path) = settings_path() {
                            let _ = save_settings_to(&path, &osd.menu.to_entries());
                        }
                    }
                    MenuEvent::SaveRequested => {
                        if let Some(path) = settings_path()
                            && let Err(e) = save_settings_to(&path, &osd.menu.to_entries())
                        {
                            let prefix = crate::i18n::osd(crate::i18n::current()).status_save_err;
                            osd.menu.status = format!("{prefix}: {e}");
                        }
                    }
                    MenuEvent::ResetRequested => {
                        apply_live_setting("NOVA_VSYNC", "1");
                        apply_live_setting("NOVA_LANG", "en");
                        osd.menu.status = crate::i18n::osd(crate::i18n::current()).status_reset.to_owned();
                        if let Some(path) = settings_path() {
                            let _ = std::fs::remove_file(path);
                        }
                    }
                    MenuEvent::CloseRequested | MenuEvent::None => {}
                }
                ev
            };
            if event == MenuEvent::CloseRequested {
                SHOW_MENU.store(false, Ordering::Relaxed);
                break;
            }
        }
    }

    /// Uploads and copies any open OSD overlay onto `back` (which must be in `COPY_DEST`).
    /// Never panics and gracefully degrades if overlay allocation fails.
    pub fn draw(
        g: &Gpu,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        frame: u64,
    ) {
        let want_stats = SHOW_STATS.load(Ordering::Relaxed);
        let want_menu = SHOW_MENU.load(Ordering::Relaxed);
        if !want_stats && !want_menu {
            return;
        }
        let mut guard = OSD.lock().unwrap_or_else(|e| e.into_inner());
        let osd = guard.get_or_insert_with(OsdRuntime::new);

        if want_stats && !osd.stats_failed {
            if osd.stats_buf.as_ref().is_none_or(|b| b.format != format) {
                g.wait_for(g.submitted());
                osd.stats_buf = OverlayBuffer::new(g, STATS_W, STATS_H, format);
                osd.stats_failed = osd.stats_buf.is_none();
                osd.stats.dirty = true;
            }
            if let Some(buf) = &mut osd.stats_buf {
                osd.stats.sample(g, frame);
                if osd.stats.dirty {
                    let canvas = render_stats_canvas(&osd.stats.line1, &osd.stats.line2);
                    if let Some(packed) = canvas.pack_for_format(format, buf.pitch as usize) {
                        buf.upload(&packed);
                    }
                    osd.stats.dirty = false;
                }
                buf.copy_to(list, back, 12, 12, width, height);
            }
        }

        if want_menu && !osd.menu_failed {
            if osd.menu_buf.as_ref().is_none_or(|b| b.format != format) {
                g.wait_for(g.submitted());
                osd.menu_buf = OverlayBuffer::new(g, MENU_W, MENU_H, format);
                osd.menu_failed = osd.menu_buf.is_none();
                osd.menu.dirty = true;
            }
            if let Some(buf) = &mut osd.menu_buf {
                if osd.menu.dirty {
                    if osd.menu_gdi.is_none() && !osd.menu_gdi_failed {
                        osd.menu_gdi = MenuGdiCanvas::new();
                        osd.menu_gdi_failed = osd.menu_gdi.is_none();
                    }
                    let canvas = if let Some(gdi) = osd.menu_gdi.as_mut() {
                        render_menu_gdi(gdi, &osd.menu);
                        gdi.to_pixel_canvas()
                    } else {
                        render_menu_canvas(&osd.menu)
                    };
                    if let Some(packed) = canvas.pack_for_format(format, buf.pitch as usize) {
                        buf.upload(&packed);
                    }
                    osd.menu.dirty = false;
                }
                let mx = width.saturating_sub(MENU_W) / 2;
                let my = height.saturating_sub(MENU_H) / 2;
                buf.copy_to(list, back, mx, my, width, height);
            }
        }
    }
}

#[cfg(windows)]
pub use win::{draw, poll_hotkeys};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_roundtrips_settings() {
        let raw = "\
# comment line
NOVA_VSYNC=0
UNKNOWN_KNOB=999
  NOVA_AMBIENT = 0.5
NVRT_CONTROLS=keyboard
NOVA_VSYNC=1
MALFORMED_LINE_WITHOUT_EQUALS
";
        let parsed = parse_settings(raw);
        assert_eq!(
            parsed,
            vec![
                ("NOVA_VSYNC".to_owned(), "1".to_owned()),
                ("NOVA_AMBIENT".to_owned(), "0.5".to_owned()),
                ("NVRT_CONTROLS".to_owned(), "keyboard".to_owned()),
            ]
        );
        let formatted = format_settings(&parsed);
        assert_eq!(parse_settings(&formatted), parsed);
    }

    #[test]
    fn saves_and_loads_settings_file_roundtrip() {
        let dir = std::env::temp_dir().join(format!("nova-osd-test-{}", std::process::id()));
        let file = dir.join("nova-settings.txt");
        let entries = vec![
            ("NOVA_VSYNC".to_owned(), "0".to_owned()),
            ("NOVA_DETILE_BUDGET_MB".to_owned(), "32".to_owned()),
            ("NVRT_NATIVE_MOUSE".to_owned(), "0".to_owned()),
        ];
        save_settings_to(&file, &entries).expect("save settings");
        let loaded = load_settings_from(&file);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(loaded, entries);
    }

    #[test]
    fn menu_navigation_wraps_and_cycles_values() {
        let defaults: Vec<String> = SETTINGS.iter().map(|s| s.default_value.to_owned()).collect();
        let mut menu = MenuState::from_values(defaults);
        assert_eq!(menu.selected, 0);

        // Wrapping up from 0 lands on last row (ACTION_RESET).
        assert_eq!(menu.handle_action(MenuAction::Up), MenuEvent::None);
        assert_eq!(menu.selected, ACTION_RESET);

        // Wrapping down from last row lands back on 0 (NOVA_VSYNC).
        assert_eq!(menu.handle_action(MenuAction::Down), MenuEvent::None);
        assert_eq!(menu.selected, 0);

        // Right toggles NOVA_VSYNC from "1" -> "0" and marks it live.
        assert_eq!(
            menu.handle_action(MenuAction::Right),
            MenuEvent::Changed { index: 0, live: true }
        );
        assert_eq!(menu.values[0], "0");
        assert!(menu.is_modified(0));

        // Left toggles NOVA_VSYNC back to "1".
        assert_eq!(
            menu.handle_action(MenuAction::Left),
            MenuEvent::Changed { index: 0, live: true }
        );
        assert_eq!(menu.values[0], "1");
        assert!(!menu.is_modified(0));

        // Navigate to SAVE SETTINGS and press Enter.
        menu.selected = ACTION_SAVE;
        assert_eq!(menu.handle_action(MenuAction::Enter), MenuEvent::SaveRequested);

        // Change a non-live setting then reset defaults.
        menu.selected = 1;
        assert_eq!(
            menu.handle_action(MenuAction::Enter),
            MenuEvent::Changed { index: 1, live: false }
        );
        assert_ne!(menu.values[1], SETTINGS[1].default_value);

        menu.selected = ACTION_RESET;
        assert_eq!(menu.handle_action(MenuAction::Enter), MenuEvent::ResetRequested);
        assert_eq!(menu.values[1], SETTINGS[1].default_value);

        // Escape requests close.
        assert_eq!(menu.handle_action(MenuAction::Escape), MenuEvent::CloseRequested);
    }
}
