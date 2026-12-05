//! Startup shader & pipeline pre-build prompt, progress screen, and live F11 borderless fullscreen
//! toggle (twilight plum & neon theme, native 1920x1080 anti-aliased GDI canvas).
//!
//! Shown on the black screen before the title's menu so the user can choose to wait while queued
//! shaders and pipelines finish compiling (with a live progress bar + ETA) or skip immediately and
//! let them build on background threads.
//!
//! Env control:
//! - `NOVA_STARTUP_PREWARM=0`: skip the startup screen completely.
//! - `NOVA_STARTUP_PREWARM=all`: full pre-compile of all registered pipelines & shaders automatically.
//! - `NOVA_STARTUP_PREWARM=1`: fast pre-warm of previously used pipelines (`pipelines.used`) automatically.
//! - `NOVA_STARTUP_PREWARM=shaders`: start pre-translating shaders only automatically.
//! - default (unset): show the interactive 4-option choice prompt before the menu.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::present::Gpu;
use crate::pso::{PrewarmMode, Progress};

pub const WIDTH: u32 = 1920;
pub const HEIGHT: u32 = 1080;
/// Row pitch aligned to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256 bytes): 1920 * 4 = 7680 = 30 * 256.
const ROW_PITCH: u32 = WIDTH * 4;

type Rgb = (u8, u8, u8);

/// Twilight plum & neon palette (matching the F1 settings menu).
mod theme {
    use super::Rgb;
    pub const BG: Rgb = (17, 13, 28);       // #110D1C deep twilight plum
    pub const CARD: Rgb = (24, 18, 40);     // #181228 card / progress track
    pub const BORDER: Rgb = (58, 43, 82);   // #3A2B52 subtle border
    pub const DIVIDER: Rgb = (42, 32, 61);  // #2A203D divider line
    pub const ROW_HI: Rgb = (35, 26, 56);   // #231A38 active option highlight
    pub const PINK: Rgb = (255, 79, 163);   // #FF4FA3 neon pink
    pub const CYAN: Rgb = (92, 235, 255);   // #5CEBFF electric cyan
    pub const MINT: Rgb = (92, 255, 184);   // #5CFFB8 active / ready
    pub const AMBER: Rgb = (255, 184, 92);  // #FFB85C notice
    pub const TEXT: Rgb = (232, 226, 244);  // #E8E2F4 crisp off-white
    pub const LABEL: Rgb = (198, 190, 218); // #C6BEDA secondary text
    pub const MUTED: Rgb = (146, 136, 172); // #9288AC hints / footer
    pub const SHADOW: Rgb = (5, 3, 10);     // #05030A drop shadow
}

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
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: RECT,
    rc_work: RECT,
    dw_flags: u32,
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
    fn GdiFlush() -> i32;
}

#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn GetAsyncKeyState(vkey: i32) -> i16;
    fn GetForegroundWindow() -> *mut c_void;
    fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
    fn GetWindowLongW(hwnd: *mut c_void, index: i32) -> i32;
    fn SetWindowLongW(hwnd: *mut c_void, index: i32, new_long: i32) -> i32;
    fn GetWindowRect(hwnd: *mut c_void, rect: *mut RECT) -> i32;
    fn GetClientRect(hwnd: *mut c_void, rect: *mut RECT) -> i32;
    fn GetCursorPos(pt: *mut Point) -> i32;
    fn ScreenToClient(hwnd: *mut c_void, pt: *mut Point) -> i32;
    fn SetWindowPos(
        hwnd: *mut c_void,
        insert_after: *mut c_void,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        flags: u32,
    ) -> i32;
    fn MonitorFromWindow(hwnd: *mut c_void, flags: u32) -> *mut c_void;
    fn GetMonitorInfoW(hmonitor: *mut c_void, info: *mut MonitorInfo) -> i32;
}

const VK_LBUTTON: i32 = 0x01;
const VK_RETURN: i32 = 0x0D;
const VK_ESCAPE: i32 = 0x1B;
const VK_SPACE: i32 = 0x20;
const VK_UP: i32 = 0x26;
const VK_DOWN: i32 = 0x28;
const VK_1: i32 = 0x31;
const VK_2: i32 = 0x32;
const VK_3: i32 = 0x33;
const VK_4: i32 = 0x34;
const VK_L: i32 = 0x4C;
const VK_W: i32 = 0x57;
const VK_S: i32 = 0x53;
const VK_F11: i32 = 0x7A;

// Shared card & header badge geometry in native 1920x1080 canvas coordinates.
const CARD_X: i32 = 200;
const CARD_Y: i32 = 88;
const CARD_W: i32 = WIDTH as i32 - 400; // 1520
const CARD_H: i32 = HEIGHT as i32 - 176; // 904
const FS_BADGE_W: i32 = 360;
const FS_BADGE_H: i32 = 54;
const FS_BADGE_X: i32 = CARD_X + CARD_W - FS_BADGE_W - 64;
const FS_BADGE_Y: i32 = CARD_Y + 46;
const LANG_BADGE_W: i32 = 220;
const LANG_BADGE_H: i32 = 54;
const LANG_BADGE_X: i32 = FS_BADGE_X - LANG_BADGE_W - 14;
const LANG_BADGE_Y: i32 = FS_BADGE_Y;

const GWL_STYLE: i32 = -16;
const GWL_EXSTYLE: i32 = -20;
const WS_POPUP: u32 = 0x8000_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_CAPTION: u32 = 0x00C0_0000;
const WS_THICKFRAME: u32 = 0x0004_0000;
const WS_EX_DLGMODALFRAME: u32 = 0x0000_0001;
const WS_EX_WINDOWEDGE: u32 = 0x0000_0100;
const WS_EX_CLIENTEDGE: u32 = 0x0000_0200;
const MONITOR_DEFAULTTONEAREST: u32 = 2;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_NOACTIVATE: u32 = 0x0010;
const SWP_FRAMECHANGED: u32 = 0x0020;
const SWP_SHOWWINDOW: u32 = 0x0040;
const SWP_NOOWNERZORDER: u32 = 0x0200;
const SWP_ASYNCWINDOWPOS: u32 = 0x4000;

fn window_focused() -> bool {
    // SAFETY: Win32 window query.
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

fn key_down(vk: i32) -> bool {
    // SAFETY: Win32 key state query.
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

fn cursor_in_lang_badge() -> bool {
    // SAFETY: Win32 cursor and client rect queries on the foreground window owned by this process.
    unsafe {
        let fg = GetForegroundWindow();
        if fg.is_null() {
            return false;
        }
        let mut pt = Point { x: 0, y: 0 };
        let mut rc = RECT::default();
        if GetCursorPos(&mut pt) == 0 || ScreenToClient(fg, &mut pt) == 0 || GetClientRect(fg, &mut rc) == 0 {
            return false;
        }
        let cw = rc.right - rc.left;
        let ch = rc.bottom - rc.top;
        if cw <= 0 || ch <= 0 {
            return false;
        }
        let cx = ((pt.x as i64) * (WIDTH as i64) / (cw as i64)) as i32;
        let cy = ((pt.y as i64) * (HEIGHT as i64) / (ch as i64)) as i32;
        cx >= LANG_BADGE_X
            && cx <= LANG_BADGE_X + LANG_BADGE_W
            && cy >= LANG_BADGE_Y
            && cy <= LANG_BADGE_Y + LANG_BADGE_H
    }
}

// ---------- Live F11 borderless fullscreen toggle (persisted to %LOCALAPPDATA%\nova\display.txt) ----------

struct DisplayState {
    initialized: bool,
    fullscreen: bool,
    saved_style: i32,
    saved_exstyle: i32,
    saved_rect: RECT,
    f11_was_down: bool,
    just_saved_at: Option<Instant>,
}

static DISPLAY: Mutex<DisplayState> = Mutex::new(DisplayState {
    initialized: false,
    fullscreen: false,
    saved_style: 0,
    saved_exstyle: 0,
    saved_rect: RECT { left: 100, top: 100, right: 1380, bottom: 820 },
    f11_was_down: false,
    just_saved_at: None,
});

fn display_pref_path() -> Option<PathBuf> {
    let dir = std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("nova"))?;
    let _ = std::fs::create_dir_all(&dir);
    Some(dir.join("display.txt"))
}

fn load_fullscreen_pref() -> bool {
    let Some(path) = display_pref_path() else {
        return false;
    };
    std::fs::read_to_string(path)
        .map(|s| s.lines().any(|l| l.trim() == "fullscreen=1"))
        .unwrap_or(false)
}

fn save_fullscreen_pref(fullscreen: bool) {
    if let Some(path) = display_pref_path() {
        let _ = std::fs::write(path, if fullscreen { "fullscreen=1\n" } else { "fullscreen=0\n" });
    }
}

fn apply_fullscreen(hwnd: HWND, d: &mut DisplayState, want_fs: bool) {
    let raw = hwnd.0;
    if raw.is_null() || d.fullscreen == want_fs {
        return;
    }
    unsafe {
        if want_fs {
            d.saved_style = GetWindowLongW(raw, GWL_STYLE);
            d.saved_exstyle = GetWindowLongW(raw, GWL_EXSTYLE);
            let _ = GetWindowRect(raw, &mut d.saved_rect);
            let mon = MonitorFromWindow(raw, MONITOR_DEFAULTTONEAREST);
            let mut mi = MonitorInfo {
                cb_size: size_of::<MonitorInfo>() as u32,
                rc_monitor: RECT::default(),
                rc_work: RECT::default(),
                dw_flags: 0,
            };
            if !mon.is_null() && GetMonitorInfoW(mon, &mut mi) != 0 {
                let r = mi.rc_monitor;
                let w = r.right - r.left;
                let h = r.bottom - r.top;
                if w >= 640 && h >= 360 {
                    let new_style = ((d.saved_style as u32) & !(WS_CAPTION | WS_THICKFRAME)) | WS_POPUP | WS_VISIBLE;
                    let new_ex = (d.saved_exstyle as u32) & !(WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE);
                    SetWindowLongW(raw, GWL_STYLE, new_style as i32);
                    SetWindowLongW(raw, GWL_EXSTYLE, new_ex as i32);
                    // SWP_ASYNCWINDOWPOS avoids cross-thread SendMessage deadlocks/crashes from the present thread.
                    SetWindowPos(
                        raw,
                        std::ptr::null_mut(),
                        r.left,
                        r.top,
                        w,
                        h,
                        SWP_ASYNCWINDOWPOS | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
                    );
                    d.fullscreen = true;
                }
            }
        } else {
            if d.saved_style != 0 {
                SetWindowLongW(raw, GWL_STYLE, d.saved_style);
                SetWindowLongW(raw, GWL_EXSTYLE, d.saved_exstyle);
            }
            let r = d.saved_rect;
            let w = (r.right - r.left).max(640);
            let h = (r.bottom - r.top).max(360);
            SetWindowPos(
                raw,
                std::ptr::null_mut(),
                r.left,
                r.top,
                w,
                h,
                SWP_ASYNCWINDOWPOS | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
            );
            d.fullscreen = false;
        }
    }
}

/// Polls global live hotkeys (currently `F11` for instant Borderless Fullscreen / Windowed toggle)
/// and applies the saved display preference on the first present. Safe to call every frame.
pub fn poll_hotkeys(hwnd: HWND) {
    let mut d = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    if !d.initialized {
        d.initialized = true;
        if load_fullscreen_pref() {
            apply_fullscreen(hwnd, &mut d, true);
        }
    }
    if !window_focused() {
        d.f11_was_down = false;
        return;
    }
    let down = key_down(VK_F11);
    if down && !d.f11_was_down {
        let want = !d.fullscreen;
        apply_fullscreen(hwnd, &mut d, want);
        save_fullscreen_pref(d.fullscreen);
        d.just_saved_at = Some(Instant::now());
        tracing::warn!(target: "nova", fullscreen = d.fullscreen, "nova display: F11 toggled borderless fullscreen");
    }
    d.f11_was_down = down;
}

fn display_status() -> (bool, bool) {
    let d = DISPLAY.lock().unwrap_or_else(|e| e.into_inner());
    let recently_saved = d.just_saved_at.is_some_and(|t| t.elapsed() < Duration::from_secs(4));
    (d.fullscreen, recently_saved)
}

// ---------- Native 1080p GDI anti-aliased canvas ----------

struct Canvas {
    hdc: *mut c_void,
    hbmp: *mut c_void,
    old_bmp: *mut c_void,
    bits: *mut u8,
    font_title: *mut c_void,
    font_head: *mut c_void,
    font_body: *mut c_void,
    font_small: *mut c_void,
    font_mono: *mut c_void,
}

// SAFETY: only used inside the single `STATE` mutex.
unsafe impl Send for Canvas {}

impl Canvas {
    fn new() -> Option<Self> {
        unsafe {
            let hdc = CreateCompatibleDC(std::ptr::null_mut());
            if hdc.is_null() {
                return None;
            }
            let bmi = BitmapInfo {
                header: BitmapInfoHeader {
                    bi_size: size_of::<BitmapInfoHeader>() as u32,
                    bi_width: WIDTH as i32,
                    bi_height: -(HEIGHT as i32), // top-down BGRA
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: 0, // BI_RGB
                    bi_size_image: ROW_PITCH * HEIGHT,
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
                font_title: make_font("Segoe UI", 54, 700),
                font_head: make_font("Segoe UI", 36, 700),
                font_body: make_font("Segoe UI", 28, 500),
                font_small: make_font("Segoe UI", 24, 400),
                font_mono: make_font("Consolas", 26, 700),
            })
        }
    }

    fn pixels_mut(&mut self) -> &mut [u8] {
        // SAFETY: valid DIB allocation of ROW_PITCH * HEIGHT bytes.
        unsafe { std::slice::from_raw_parts_mut(self.bits, (ROW_PITCH * HEIGHT) as usize) }
    }

    fn clear(&mut self, c: Rgb) {
        let px = self.pixels_mut();
        for chunk in px.chunks_exact_mut(4) {
            chunk[0] = c.2;
            chunk[1] = c.1;
            chunk[2] = c.0;
            chunk[3] = 255;
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: Rgb) {
        let x0 = x.max(0) as u32;
        let y0 = y.max(0) as u32;
        let x1 = (x + w).clamp(0, WIDTH as i32) as u32;
        let y1 = (y + h).clamp(0, HEIGHT as i32) as u32;
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let px = self.pixels_mut();
        for yy in y0..y1 {
            let row = (yy * ROW_PITCH) as usize;
            for xx in x0..x1 {
                let i = row + (xx as usize) * 4;
                px[i] = c.2;
                px[i + 1] = c.1;
                px[i + 2] = c.0;
                px[i + 3] = 255;
            }
        }
    }

    fn fill_gradient_h(&mut self, x: i32, y: i32, w: i32, h: i32, left: Rgb, right: Rgb) {
        let x0 = x.max(0) as u32;
        let y0 = y.max(0) as u32;
        let x1 = (x + w).clamp(0, WIDTH as i32) as u32;
        let y1 = (y + h).clamp(0, HEIGHT as i32) as u32;
        if x0 >= x1 || y0 >= y1 || w <= 0 {
            return;
        }
        let span = (w - 1).max(1) as f32;
        let px = self.pixels_mut();
        for yy in y0..y1 {
            let row = (yy * ROW_PITCH) as usize;
            for xx in x0..x1 {
                let t = ((xx as i32 - x) as f32 / span).clamp(0.0, 1.0);
                let r = (left.0 as f32 + (right.0 as f32 - left.0 as f32) * t) as u8;
                let g = (left.1 as f32 + (right.1 as f32 - left.1 as f32) * t) as u8;
                let b = (left.2 as f32 + (right.2 as f32 - left.2 as f32) * t) as u8;
                let i = row + (xx as usize) * 4;
                px[i] = b;
                px[i + 1] = g;
                px[i + 2] = r;
                px[i + 3] = 255;
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, t: i32, c: Rgb) {
        self.fill_rect(x, y, w, t, c);
        self.fill_rect(x, y + h - t, w, t, c);
        self.fill_rect(x, y, t, h, c);
        self.fill_rect(x + w - t, y, t, h, c);
    }

    fn text(&mut self, font: *mut c_void, x: i32, y: i32, s: &str, c: Rgb) {
        let wide: Vec<u16> = s.encode_utf16().collect();
        if wide.is_empty() {
            return;
        }
        let to_colorref = |rgb: Rgb| (rgb.0 as u32) | ((rgb.1 as u32) << 8) | ((rgb.2 as u32) << 16);
        unsafe {
            let old = SelectObject(self.hdc, font);
            SetTextColor(self.hdc, to_colorref(theme::SHADOW));
            TextOutW(self.hdc, x + 2, y + 2, wide.as_ptr(), wide.len() as i32);
            SetTextColor(self.hdc, to_colorref(c));
            TextOutW(self.hdc, x, y, wide.as_ptr(), wide.len() as i32);
            SelectObject(self.hdc, old);
        }
    }

    fn finalize_alpha(&mut self) {
        unsafe {
            GdiFlush();
        }
        let px = self.pixels_mut();
        for chunk in px.chunks_exact_mut(4) {
            chunk[3] = 255;
        }
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.hdc, self.old_bmp);
            for f in [self.font_title, self.font_head, self.font_body, self.font_small, self.font_mono] {
                if !f.is_null() {
                    DeleteObject(f);
                }
            }
            DeleteObject(self.hbmp);
            DeleteDC(self.hdc);
        }
    }
}

/// GPU upload buffer + default texture for the startup splash screen.
struct GpuSurface {
    texture: ID3D12Resource,
    upload: ID3D12Resource,
    mapped: *mut u8,
}

// SAFETY: only accessed under `STATE` mutex on the present thread.
unsafe impl Send for GpuSurface {}

impl GpuSurface {
    fn new(g: &Gpu) -> Option<Self> {
        unsafe {
            let mut texture: Option<ID3D12Resource> = None;
            let tex_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(WIDTH),
                Height: HEIGHT,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            g.device
                .CreateCommittedResource(
                    &tex_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut texture,
                )
                .ok()?;
            let texture = texture?;

            let mut upload: Option<ID3D12Resource> = None;
            let up_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
            let up_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(ROW_PITCH) * u64::from(HEIGHT),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            g.device
                .CreateCommittedResource(
                    &up_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &up_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut upload,
                )
                .ok()?;
            let upload = upload?;

            let mut ptr: *mut c_void = std::ptr::null_mut();
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            upload.Map(0, Some(&empty), Some(&mut ptr)).ok()?;
            Some(Self { texture, upload, mapped: ptr.cast::<u8>() })
        }
    }

    fn upload_pixels(&self, list: &ID3D12GraphicsCommandList, src: &[u8]) {
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.mapped, src.len());
            list.ResourceBarrier(&[crate::present::transition(
                &self.texture,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                            Width: WIDTH,
                            Height: HEIGHT,
                            Depth: 1,
                            RowPitch: ROW_PITCH,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            list.ResourceBarrier(&[crate::present::transition(
                &self.texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BuildMode {
    /// Translate all shaders and compile every registered pipeline (zero-skip full pre-compile).
    All,
    /// Translate queued shaders and compile previously used pipelines (`pipelines.used`).
    UsedOnly,
    /// Translate console shaders to DXIL cache only (faster; PSOs compile in background).
    ShadersOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prompt,
    Building(BuildMode),
    Complete(BuildMode),
    Done,
}

#[derive(Default)]
struct KeyEdges {
    up: bool,
    down: bool,
    enter: bool,
    esc: bool,
    k1: bool,
    k2: bool,
    k3: bool,
    k4: bool,
    lang: bool,
    lmb: bool,
}

#[derive(Default)]
struct Keys {
    up: bool,
    down: bool,
    enter: bool,
    esc: bool,
    k1: bool,
    k2: bool,
    k3: bool,
    k4: bool,
    lang: bool,
    lmb: bool,
}

impl Keys {
    fn poll(&mut self) -> KeyEdges {
        if !window_focused() {
            *self = Self::default();
            return KeyEdges::default();
        }
        let u = key_down(VK_UP) || key_down(VK_W);
        let d = key_down(VK_DOWN) || key_down(VK_S);
        let e = key_down(VK_RETURN) || key_down(VK_SPACE);
        let x = key_down(VK_ESCAPE);
        let n1 = key_down(VK_1);
        let n2 = key_down(VK_2);
        let n3 = key_down(VK_3);
        let n4 = key_down(VK_4);
        let l = key_down(VK_L);
        let m = key_down(VK_LBUTTON);
        let edges = KeyEdges {
            up: u && !self.up,
            down: d && !self.down,
            enter: e && !self.enter,
            esc: x && !self.esc,
            k1: n1 && !self.k1,
            k2: n2 && !self.k2,
            k3: n3 && !self.k3,
            k4: n4 && !self.k4,
            lang: l && !self.lang,
            lmb: m && !self.lmb,
        };
        *self = Self { up: u, down: d, enter: e, esc: x, k1: n1, k2: n2, k3: n3, k4: n4, lang: l, lmb: m };
        edges
    }
}

struct SplashState {
    phase: Phase,
    selected: usize, // 0 = Full Pre-Compile, 1 = Fast Pre-Warm, 2 = Shaders Only, 3 = Skip
    keys: Keys,
    canvas: Option<Canvas>,
    gpu: Option<GpuSurface>,
    started_build: Option<Instant>,
    completed_at: Option<Instant>,
    last_library_save: Option<Instant>,
    peak_remaining: u64,
    smooth_eta_secs: Option<f64>,
    idle_ticks: u32,
}

static STATE: Mutex<Option<SplashState>> = Mutex::new(None);
static SAVING_LIBRARY: AtomicBool = AtomicBool::new(false);

fn trigger_library_save_async() {
    if SAVING_LIBRARY.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
        let _ = std::thread::Builder::new().name("nova-lib-save".into()).spawn(|| {
            crate::library::save();
            SAVING_LIBRARY.store(false, Ordering::Release);
        });
    }
}

fn initial_phase() -> Phase {
    match std::env::var("NOVA_STARTUP_PREWARM").as_deref() {
        Ok("0") => Phase::Done,
        Ok("all" | "ALL" | "full" | "FULL") => {
            crate::pso::begin_full_precompile();
            Phase::Building(BuildMode::All)
        }
        Ok("1") => {
            crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
            Phase::Building(BuildMode::UsedOnly)
        }
        Ok("shaders" | "SHADERS") => {
            crate::pso::set_prewarm_mode(PrewarmMode::ShadersOnly);
            Phase::Building(BuildMode::ShadersOnly)
        }
        _ => {
            crate::pso::set_workers_paused(true);
            Phase::Prompt
        }
    }
}

pub fn active() -> bool {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(|| SplashState {
        phase: initial_phase(),
        selected: 0,
        keys: Keys::default(),
        canvas: None,
        gpu: None,
        started_build: None,
        completed_at: None,
        last_library_save: None,
        peak_remaining: 0,
        smooth_eta_secs: None,
        idle_ticks: 0,
    });
    s.phase != Phase::Done
}

pub fn is_building() -> bool {
    let guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|s| matches!(s.phase, Phase::Building(_) | Phase::Complete(_)))
}

/// Allow background PSO building when presentation cannot continue showing the splash.
pub(crate) fn dismiss() {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = guard.as_mut() {
        s.phase = Phase::Done;
    }
    crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
}

fn format_num(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn format_mmss(secs: u64) -> String {
    let capped = secs.min(99 * 60 + 59);
    format!("{:02}:{:02}", capped / 60, capped % 60)
}

fn draw_ui(
    c: &mut Canvas,
    phase: Phase,
    selected: usize,
    p: Progress,
    peak: u64,
    elapsed: Duration,
    eta_secs: Option<u64>,
) {
    let lang = crate::i18n::current();
    let tr = crate::i18n::splash(lang);

    c.clear(theme::BG);

    // Subtle top/bottom neon accent strips across the screen.
    c.fill_gradient_h(0, 0, WIDTH as i32, 6, theme::PINK, theme::CYAN);
    c.fill_gradient_h(0, HEIGHT as i32 - 4, WIDTH as i32, 4, theme::CYAN, theme::PINK);

    // Centered card (native 1080p layout).
    let cx = CARD_X;
    let cy = CARD_Y;
    let cw = CARD_W;
    let ch = CARD_H;
    c.fill_rect(cx, cy, cw, ch, theme::CARD);
    c.stroke_rect(cx, cy, cw, ch, 2, theme::BORDER);
    c.fill_gradient_h(cx + 2, cy + 2, cw - 4, 8, theme::PINK, theme::CYAN);

    // Header.
    c.text(c.font_title, cx + 64, cy + 40, "NOVA", theme::PINK);
    c.text(c.font_body, cx + 224, cy + 56, tr.header_title, theme::CYAN);
    c.text(c.font_small, cx + 64, cy + 104, tr.header_subtitle, theme::MUTED);

    // Clickable live language toggle badge (`[L]` cycles EN -> PT -> ES -> RU -> ZH).
    c.fill_rect(LANG_BADGE_X, LANG_BADGE_Y, LANG_BADGE_W, LANG_BADGE_H, theme::ROW_HI);
    c.stroke_rect(LANG_BADGE_X, LANG_BADGE_Y, LANG_BADGE_W, LANG_BADGE_H, 2, theme::PINK);
    let lang_badge = format!("[L]  {} · {}", lang.short_code(), lang.label());
    c.text(c.font_small, LANG_BADGE_X + 18, LANG_BADGE_Y + 15, &lang_badge, theme::TEXT);

    // Top-right live display mode badge (F11 toggles immediately and persists).
    let (is_fs, recently_saved) = display_status();
    c.fill_rect(FS_BADGE_X, FS_BADGE_Y, FS_BADGE_W, FS_BADGE_H, theme::ROW_HI);
    c.stroke_rect(FS_BADGE_X, FS_BADGE_Y, FS_BADGE_W, FS_BADGE_H, 2, if is_fs { theme::MINT } else { theme::BORDER });
    let mode_text = if is_fs { tr.badge_fullscreen } else { tr.badge_windowed };
    c.text(c.font_small, FS_BADGE_X + 20, FS_BADGE_Y + 15, mode_text, if is_fs { theme::MINT } else { theme::CYAN });
    if recently_saved {
        c.text(c.font_small, FS_BADGE_X, FS_BADGE_Y + FS_BADGE_H + 6, tr.saved_next_launch, theme::AMBER);
    }

    c.fill_rect(cx + 64, cy + 150, cw - 128, 2, theme::DIVIDER);

    let rem_fast = p.remaining();

    match phase {
        Phase::Prompt => {
            c.text(c.font_head, cx + 64, cy + 174, tr.prompt_heading, theme::TEXT);
            let status = format!(
                "{}: {} {}  |  {}: {}  |  {}: {}  |  {}: {}",
                tr.stat_registered,
                format_num(p.registered_pipelines),
                tr.stat_pipelines_unit,
                tr.stat_fast_queue,
                format_num(rem_fast),
                tr.stat_built,
                format_num(p.pipelines_made),
                tr.stat_shaders,
                format_num(p.shaders_translated)
            );
            c.text(c.font_body, cx + 64, cy + 224, &status, theme::LABEL);

            let options: [(&str, &str, Rgb); 4] = [
                (tr.opt1_title, tr.opt1_desc, theme::MINT),
                (tr.opt2_title, tr.opt2_desc, theme::CYAN),
                (tr.opt3_title, tr.opt3_desc, theme::PINK),
                (tr.opt4_title, tr.opt4_desc, theme::AMBER),
            ];

            let oh = 114;
            let gap = 16;
            let base_y = cy + 276;
            for (idx, (title, desc, accent)) in options.iter().enumerate() {
                let oy = base_y + idx as i32 * (oh + gap);
                let active = selected == idx;
                if active {
                    c.fill_rect(cx + 64, oy, cw - 128, oh, theme::ROW_HI);
                    c.fill_rect(cx + 64, oy, 8, oh, *accent);
                    c.stroke_rect(cx + 64, oy, cw - 128, oh, 2, theme::BORDER);
                } else {
                    c.stroke_rect(cx + 64, oy, cw - 128, oh, 2, theme::DIVIDER);
                }
                let prefix = if active { ">  " } else { "   " };
                c.text(
                    c.font_head,
                    cx + 100,
                    oy + 18,
                    &format!("{prefix}{title}"),
                    if active { *accent } else { theme::TEXT },
                );
                c.text(c.font_small, cx + 148, oy + 66, desc, theme::LABEL);
            }

            // Footer hints.
            c.fill_rect(cx + 64, cy + ch - 84, cw - 128, 2, theme::DIVIDER);
            c.text(
                c.font_small,
                cx + 64,
                cy + ch - 56,
                tr.prompt_footer,
                theme::MUTED,
            );
        }
        Phase::Building(mode) | Phase::Complete(mode) => {
            let done_phase = matches!(phase, Phase::Complete(_));
            let rem = match mode {
                BuildMode::All => p.remaining_all(),
                BuildMode::UsedOnly => p.remaining(),
                BuildMode::ShadersOnly => p.remaining_shaders(),
            };
            let total = peak.max(rem).max(1);
            let completed = total.saturating_sub(rem);
            let frac = if done_phase { 1.0 } else { (completed as f32 / total as f32).clamp(0.0, 1.0) };
            let pct = if done_phase { 100 } else { (frac * 100.0).round() as u32 };

            let heading = match (done_phase, mode) {
                (true, BuildMode::All) => tr.done_all,
                (true, BuildMode::UsedOnly) => tr.done_used,
                (true, BuildMode::ShadersOnly) => tr.done_shaders,
                (false, BuildMode::All) => tr.building_all,
                (false, BuildMode::UsedOnly) => tr.building_used,
                (false, BuildMode::ShadersOnly) => tr.building_shaders,
            };
            c.text(
                c.font_head,
                cx + 64,
                cy + 206,
                heading,
                if done_phase { theme::MINT } else { theme::TEXT },
            );
            c.text(
                c.font_body,
                cx + 64,
                cy + 264,
                if done_phase {
                    tr.done_subtitle
                } else {
                    match mode {
                        BuildMode::All => tr.building_all_sub,
                        BuildMode::UsedOnly => tr.building_used_sub,
                        BuildMode::ShadersOnly => tr.building_shaders_sub,
                    }
                },
                theme::LABEL,
            );

            // Progress bar track + gradient fill.
            let bx = cx + 64;
            let by = cy + 350;
            let bw = cw - 128;
            let bh = 58;
            c.fill_rect(bx, by, bw, bh, theme::BG);
            c.stroke_rect(bx, by, bw, bh, 2, theme::BORDER);
            let fill_w = ((bw - 8) as f32 * frac).round() as i32;
            if fill_w > 0 {
                c.fill_gradient_h(bx + 4, by + 4, fill_w, bh - 8, theme::PINK, if done_phase { theme::MINT } else { theme::CYAN });
            }

            // Percentage + Elapsed + ETA row.
            let pct_line = format!("{pct:3}%   ({} / {})", format_num(completed), format_num(total));
            c.text(c.font_mono, bx, by + bh + 24, &pct_line, if done_phase { theme::MINT } else { theme::CYAN });

            let eta_str = if done_phase {
                "00:00".to_owned()
            } else {
                eta_secs.map_or_else(|| "--:--".to_owned(), format_mmss)
            };
            let timing_line = format!("{}  {}     {}  {}", tr.elapsed_label, format_mmss(elapsed.as_secs()), tr.eta_label, eta_str);
            c.text(c.font_body, bx + bw - 520, by + bh + 22, &timing_line, theme::LABEL);

            // Stats boxes.
            let sy = by + bh + 106;
            let col_w = (bw - 48) / 3;
            let cards = [
                (tr.card_shaders, format_num(p.shaders_translated), theme::CYAN),
                (tr.card_pipelines, format_num(p.pipelines_made), theme::MINT),
                (tr.card_remaining, format_num(rem), if rem == 0 { theme::MINT } else { theme::PINK }),
            ];
            for (idx, (label, val, col)) in cards.iter().enumerate() {
                let x = bx + idx as i32 * (col_w + 24);
                c.fill_rect(x, sy, col_w, 128, theme::ROW_HI);
                c.stroke_rect(x, sy, col_w, 128, 2, theme::BORDER);
                c.text(c.font_small, x + 28, sy + 20, label, theme::MUTED);
                c.text(c.font_head, x + 28, sy + 64, val, *col);
            }

            // Footer.
            c.fill_rect(cx + 64, cy + ch - 84, cw - 128, 2, theme::DIVIDER);
            c.text(
                c.font_small,
                cx + 64,
                cy + ch - 56,
                if done_phase {
                    tr.footer_starting
                } else {
                    tr.footer_building
                },
                theme::MUTED,
            );
        }
        Phase::Done => {}
    }
}

/// Polls input, updates state, redraws the 1080p canvas, uploads it to the GPU texture, and returns
/// the texture to composite onto the backbuffer (or `None` once dismissed).
pub fn step_and_upload(g: &Gpu, list: &ID3D12GraphicsCommandList) -> Option<ID3D12Resource> {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(|| SplashState {
        phase: initial_phase(),
        selected: 0,
        keys: Keys::default(),
        canvas: None,
        gpu: None,
        started_build: None,
        completed_at: None,
        last_library_save: None,
        peak_remaining: 0,
        smooth_eta_secs: None,
        idle_ticks: 0,
    });
    if s.phase == Phase::Done {
        return None;
    }

    let mut p = crate::pso::progress();
    let k = s.keys.poll();

    if matches!(s.phase, Phase::Prompt | Phase::Building(_)) && (k.lang || (k.lmb && cursor_in_lang_badge())) {
        let next = crate::i18n::cycle_next();
        crate::osd::persist_lang(next);
        tracing::info!(target: "nova", lang = next.code(), "nova splash: switched UI language");
    }

    match s.phase {
        Phase::Prompt => {
            if k.up {
                s.selected = (s.selected + 3) % 4;
            } else if k.down {
                s.selected = (s.selected + 1) % 4;
            }
            if k.k4 || k.esc || (k.enter && s.selected == 3) {
                tracing::warn!(target: "nova", "nova splash: user skipped startup pre-build");
                crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
                crate::pso::set_workers_paused(false);
                s.phase = Phase::Done;
                return None;
            }
            if k.k1 || (k.enter && s.selected == 0) {
                crate::pso::begin_full_precompile();
                crate::pso::set_workers_paused(false);
                p = crate::pso::progress();
                let rem = p.remaining_all();
                tracing::warn!(target: "nova", remaining = rem, registered = p.registered_pipelines, "nova splash: starting FULL pipeline + shader pre-compile");
                s.phase = Phase::Building(BuildMode::All);
                s.started_build = Some(Instant::now());
                s.last_library_save = Some(Instant::now());
                s.peak_remaining = rem;
                s.smooth_eta_secs = None;
                s.idle_ticks = 0;
            } else if k.k2 || (k.enter && s.selected == 1) {
                let rem = p.remaining();
                tracing::warn!(target: "nova", remaining = rem, "nova splash: starting fast used-only shader + pipeline pre-warm");
                crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
                crate::pso::set_workers_paused(false);
                s.phase = Phase::Building(BuildMode::UsedOnly);
                s.started_build = Some(Instant::now());
                s.last_library_save = Some(Instant::now());
                s.peak_remaining = rem;
                s.smooth_eta_secs = None;
                s.idle_ticks = 0;
            } else if k.k3 || (k.enter && s.selected == 2) {
                let rem = p.remaining_shaders();
                tracing::warn!(target: "nova", remaining_shaders = rem, "nova splash: starting shaders-only pre-translation");
                crate::pso::set_prewarm_mode(PrewarmMode::ShadersOnly);
                crate::pso::set_workers_paused(false);
                s.phase = Phase::Building(BuildMode::ShadersOnly);
                s.started_build = Some(Instant::now());
                s.last_library_save = None;
                s.peak_remaining = rem;
                s.smooth_eta_secs = None;
                s.idle_ticks = 0;
            }
        }
        Phase::Building(mode) => {
            let rem = match mode {
                BuildMode::All => p.remaining_all(),
                BuildMode::UsedOnly => p.remaining(),
                BuildMode::ShadersOnly => p.remaining_shaders(),
            };
            if k.esc {
                tracing::warn!(target: "nova", remaining = rem, "nova splash: user cancelled pre-build (saving progress and continuing in background)");
                crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
                if matches!(mode, BuildMode::All | BuildMode::UsedOnly) {
                    trigger_library_save_async();
                }
                s.phase = Phase::Done;
                return None;
            }
            if s.started_build.is_none() {
                s.started_build = Some(Instant::now());
            }
            if matches!(mode, BuildMode::All | BuildMode::UsedOnly) {
                if s.last_library_save.is_none() {
                    s.last_library_save = Some(Instant::now());
                } else if s.last_library_save.is_some_and(|t| t.elapsed() >= Duration::from_secs(65)) {
                    s.last_library_save = Some(Instant::now());
                    trigger_library_save_async();
                }
            }
            if rem > s.peak_remaining {
                s.peak_remaining = rem;
            }
            // Smoothed ETA estimate once we have >= 2 seconds of progress.
            let elapsed_f = s.started_build.map_or(0.0, |t| t.elapsed().as_secs_f64());
            let completed = s.peak_remaining.saturating_sub(rem);
            if elapsed_f >= 2.0 && completed >= 10 && rem > 0 {
                let raw_eta = (rem as f64) * (elapsed_f / completed as f64);
                s.smooth_eta_secs = Some(match s.smooth_eta_secs {
                    Some(prev) => prev * 0.85 + raw_eta * 0.15,
                    None => raw_eta,
                });
            }
            if rem == 0 {
                s.idle_ticks += 1;
                if s.idle_ticks >= 3 {
                    crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
                    if matches!(mode, BuildMode::All | BuildMode::UsedOnly) {
                        crate::library::save();
                    }
                    tracing::warn!(
                        target: "nova",
                        full_precompile = mode == BuildMode::All,
                        shaders_only = mode == BuildMode::ShadersOnly,
                        pipelines_made = p.pipelines_made,
                        shaders_translated = p.shaders_translated,
                        elapsed_ms = s.started_build.map_or(0, |t| t.elapsed().as_millis() as u64),
                        "nova splash: startup pre-build finished"
                    );
                    s.phase = Phase::Complete(mode);
                    s.completed_at = Some(Instant::now());
                }
            } else {
                s.idle_ticks = 0;
            }
        }
        Phase::Complete(_) => {
            if k.esc || s.completed_at.is_some_and(|t| t.elapsed() >= Duration::from_millis(450)) {
                crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
                s.phase = Phase::Done;
                return None;
            }
        }
        Phase::Done => return None,
    }

    if s.canvas.is_none() {
        s.canvas = Canvas::new();
    }
    if s.gpu.is_none() {
        s.gpu = GpuSurface::new(g);
    }
    let (Some(canvas), Some(surface)) = (s.canvas.as_mut(), s.gpu.as_ref()) else {
        // A dismissed splash must let priority PSOs compile, including when surface allocation failed.
        crate::pso::set_prewarm_mode(PrewarmMode::UsedOnly);
        s.phase = Phase::Done;
        return None;
    };

    let elapsed = s.started_build.map_or(Duration::ZERO, |t| t.elapsed());
    let eta = s.smooth_eta_secs.map(|v| v.round().max(0.0) as u64);
    draw_ui(canvas, s.phase, s.selected, p, s.peak_remaining, elapsed, eta);
    canvas.finalize_alpha();
    surface.upload_pixels(list, canvas.pixels_mut());
    Some(surface.texture.clone())
}
