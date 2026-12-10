//! Image attachment loading, clipboard paste (`arboard`), drag-and-drop path parsing,
//! inline truecolor half-block thumbnail rendering, and native iTerm2/Kitty/Sixel
//! floating preview support via `ratatui-image`.

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use better_protocol::ImageAttachment;
use image::{DynamicImage, ImageFormat, ImageReader, Limits, RgbaImage};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui_image::picker::{Picker, ProtocolType};
use ratatui_image::protocol::StatefulProtocol;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::transcript::sanitize_single_line;

/// Hard cap per attached image file (10 MiB).
pub const MAX_IMAGE_FILE_BYTES: usize = 10 * 1024 * 1024;
/// Maximum images attached to a single prompt.
pub const MAX_IMAGES_PER_PROMPT: usize = 4;
/// Maximum decoded preview images kept in memory per session gallery.
pub const MAX_GALLERY_IMAGES: usize = 24;
/// Maximum pixel edge length for clipboard screenshots before auto-downscaling.
const MAX_CLIPBOARD_EDGE_PX: u32 = 2048;
/// Maximum pixel edge length kept in memory for floating modal preview.
const MAX_PREVIEW_EDGE_PX: u32 = 2048;
/// Maximum accepted single image edge during decoding (guards against decompression bombs).
const MAX_DECODE_DIMENSION: u32 = 8192;
/// Maximum accepted total decoded pixels (16 MP ≈ 64 MiB RGBA).
const MAX_DECODE_PIXELS: u64 = 16_777_216;
/// Maximum memory allocation allowed inside `image` decoders (64 MiB).
const MAX_DECODE_ALLOC_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum base64 character length corresponding to `MAX_IMAGE_FILE_BYTES`.
const MAX_BASE64_LEN: usize = MAX_IMAGE_FILE_BYTES.div_ceil(3) * 4;
/// Default inline thumbnail dimensions in terminal cells (width cols × height rows).
/// Each row encodes 2 vertical pixels via `▀`, so 22×6 cells = 22×12 truecolor pixels.
const INLINE_THUMB_MAX_COLS: u32 = 22;
const INLINE_THUMB_MAX_ROWS: u32 = 6;

/// Lightweight image metadata + precomputed half-block thumbnail stored inside transcript blocks.
/// Retains zero decoded pixel buffers and zero base64 payload.
#[derive(Clone)]
pub struct InlineImageMeta {
    pub label: String,
    pub media_type: String,
    pub width: u32,
    pub height: u32,
    pub raw_bytes_len: usize,
    pub inline_thumb: Vec<Line<'static>>,
}

impl std::fmt::Debug for InlineImageMeta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InlineImageMeta")
            .field("label", &self.label)
            .field("media_type", &self.media_type)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("raw_bytes_len", &self.raw_bytes_len)
            .finish()
    }
}

/// Decoded preview image retained in a session's bounded gallery (`MAX_GALLERY_IMAGES`).
/// Keeps only a preview-sized `Arc<DynamicImage>` (no base64 copy).
#[derive(Clone)]
pub struct GalleryImage {
    pub meta: InlineImageMeta,
    pub decoded: Arc<DynamicImage>,
}

impl std::fmt::Debug for GalleryImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GalleryImage")
            .field("meta", &self.meta)
            .finish()
    }
}

/// A validated pending image ready for API submission and floating preview.
#[derive(Clone)]
pub struct AttachedImage {
    pub attachment: ImageAttachment,
    pub meta: InlineImageMeta,
    pub decoded: Arc<DynamicImage>,
}

impl AttachedImage {
    /// Convert into a read-only `GalleryImage`, dropping the large base64 payload.
    pub fn into_gallery(self) -> GalleryImage {
        GalleryImage {
            meta: self.meta,
            decoded: self.decoded,
        }
    }
}

impl std::fmt::Debug for AttachedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttachedImage")
            .field("meta", &self.meta)
            .finish()
    }
}

/// Manages terminal graphics protocol detection (iTerm2 / Kitty / Halfblocks)
/// and holds the active `StatefulProtocol` for the centered floating preview modal.
pub struct ImagePreviewState {
    pub picker: Picker,
    pub active_protocol: Option<StatefulProtocol>,
    pub active_key: Option<(usize, usize)>,
}

impl ImagePreviewState {
    /// Detect terminal pixel cell dimensions (`TIOCGWINSZ`) and graphics protocol from
    /// environment variables without touching stdin or spawning background threads.
    pub fn detect_stdio() -> Self {
        let font_size = detect_font_size();
        let mut picker = Picker::from_fontsize(font_size);
        picker.set_protocol_type(detect_protocol_from_env());
        Self {
            picker,
            active_protocol: None,
            active_key: None,
        }
    }

    /// Headless/test constructor that never touches stdio or environment.
    pub fn headless_halfblocks() -> Self {
        let mut picker = Picker::from_fontsize((8, 16));
        picker.set_protocol_type(ProtocolType::Halfblocks);
        Self {
            picker,
            active_protocol: None,
            active_key: None,
        }
    }

    pub fn protocol_type(&self) -> ProtocolType {
        self.picker.protocol_type()
    }

    pub fn protocol_label(&self) -> &'static str {
        match self.picker.protocol_type() {
            ProtocolType::Iterm2 => "iTerm2 Native",
            ProtocolType::Kitty => "Kitty Native",
            ProtocolType::Sixel => "Sixel Native",
            ProtocolType::Halfblocks => "Halfblocks Color",
        }
    }

    /// Ensure `active_protocol` is prepared for the requested `(generation, image_idx)`.
    pub fn ensure_protocol(&mut self, key: (usize, usize), img: &DynamicImage) {
        if self.active_key == Some(key) && self.active_protocol.is_some() {
            return;
        }
        self.active_protocol = Some(self.picker.new_resize_protocol(img.clone()));
        self.active_key = Some(key);
    }

    pub fn clear_active(&mut self) {
        self.active_protocol = None;
        self.active_key = None;
    }
}

fn detect_font_size() -> (u16, u16) {
    if let Ok(ws) = crossterm::terminal::window_size()
        && ws.width > 0
        && ws.height > 0
        && ws.columns > 0
        && ws.rows > 0
    {
        let cw = (ws.width / ws.columns).clamp(4, 64);
        let ch = (ws.height / ws.rows).clamp(6, 128);
        return (cw, ch);
    }
    (8, 16)
}

fn detect_protocol_from_env() -> ProtocolType {
    let term_prog = std::env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let lc_term = std::env::var("LC_TERMINAL")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let term = std::env::var("TERM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let in_multiplexer = std::env::var_os("TMUX").is_some_and(|v| !v.is_empty())
        || std::env::var_os("STY").is_some_and(|v| !v.is_empty())
        || term.starts_with("tmux")
        || term.starts_with("screen");
    if in_multiplexer {
        // Inside tmux/screen, outer terminal env vars (ITERM_SESSION_ID, KITTY_WINDOW_ID,
        // TERM_PROGRAM) remain inherited, yet raw Kitty/iTerm2 sequences are stripped or garbled
        // without explicit DCS passthrough. Fall back safely to Halfblocks.
        return ProtocolType::Halfblocks;
    }
    let has_iterm_sid = std::env::var("ITERM_SESSION_ID")
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    let has_kitty_wid = std::env::var("KITTY_WINDOW_ID")
        .map(|v| !v.is_empty())
        .unwrap_or(false);

    if has_iterm_sid
        || term_prog.contains("iterm")
        || lc_term.contains("iterm")
        || term_prog.contains("wezterm")
        || term_prog.contains("mintty")
    {
        ProtocolType::Iterm2
    } else if has_kitty_wid
        || term.contains("kitty")
        || term_prog.contains("kitty")
        || term_prog.contains("ghostty")
    {
        ProtocolType::Kitty
    } else {
        ProtocolType::Halfblocks
    }
}

/// Load and validate a local image file (bounded to `MAX_IMAGE_FILE_BYTES`).
pub fn load_image_from_path(path: &Path) -> Result<AttachedImage> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("cannot access image file: {}", path.display()))?;
    if !meta.is_file() {
        bail!("not a regular file: {}", path.display());
    }
    if meta.len() > MAX_IMAGE_FILE_BYTES as u64 {
        bail!(
            "image exceeds {} MiB limit ({} bytes)",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024),
            meta.len()
        );
    }
    let file = File::open(path)
        .with_context(|| format!("failed to open image file: {}", path.display()))?;
    let mut raw = Vec::new();
    file.take((MAX_IMAGE_FILE_BYTES + 1) as u64)
        .read_to_end(&mut raw)
        .with_context(|| format!("failed to read image file: {}", path.display()))?;
    if raw.len() > MAX_IMAGE_FILE_BYTES {
        bail!(
            "image exceeds {} MiB limit",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        );
    }
    let label = sanitize_single_line(
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("image"),
    );
    from_encoded_bytes(raw, None, label)
}

/// Decode a read-only `GalleryImage` from base64 data (used for persisted transcript replay).
/// Rejects oversized base64 BEFORE allocating and skips re-encoding base64.
pub fn load_gallery_image_from_base64(
    media_type: &str,
    b64: &str,
    label: Option<String>,
) -> Result<GalleryImage> {
    let raw = decode_bounded_base64(b64)?;
    let lbl = normalize_label(label);
    let (resolved_mime, width, height, preview_img) = decode_bounded_image(&raw, Some(media_type))?;
    let inline_thumb =
        render_halfblock_thumbnail(&preview_img, INLINE_THUMB_MAX_COLS, INLINE_THUMB_MAX_ROWS);
    Ok(GalleryImage {
        meta: InlineImageMeta {
            label: lbl,
            media_type: resolved_mime.to_string(),
            width,
            height,
            raw_bytes_len: raw.len(),
            inline_thumb,
        },
        decoded: Arc::new(preview_img),
    })
}

fn decode_bounded_base64(b64: &str) -> Result<Vec<u8>> {
    let trimmed = b64.trim();
    if trimmed.is_empty() {
        bail!("empty base64 image payload");
    }
    if trimmed.len() > MAX_BASE64_LEN {
        bail!(
            "base64 image payload exceeds {} MiB limit",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        );
    }
    let raw = base64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .context("invalid base64 image payload")?;
    if raw.len() > MAX_IMAGE_FILE_BYTES {
        bail!(
            "image exceeds {} MiB limit",
            MAX_IMAGE_FILE_BYTES / (1024 * 1024)
        );
    }
    Ok(raw)
}

fn normalize_label(label: Option<String>) -> String {
    label
        .map(|s| sanitize_single_line(&s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "image".to_string())
}

/// Read an image from the OS clipboard (macOS NSPasteboard / Windows / X11 / Wayland).
/// Checks copied Finder/file-manager file URLs BEFORE bitmap data so Finder `Cmd+C`
/// loads the actual image file rather than a tiny Finder thumbnail icon.
pub fn read_clipboard_image() -> Result<AttachedImage> {
    let mut clipboard =
        arboard::Clipboard::new().context("failed to access system clipboard")?;

    // 1. Check file list first (Finder Cmd+C on macOS / Explorer Ctrl+C on Windows).
    if let Ok(files) = clipboard.get().file_list()
        && !files.is_empty()
    {
        for path in &files {
            if has_image_extension(path) && path.is_file() {
                return load_image_from_path(path);
            }
        }
        // Finder/Explorer also puts a generic file-type icon bitmap onto the pasteboard when
        // copying non-image files (e.g. PDF/code). Refuse to fall through to that icon bitmap.
        bail!("clipboard contains non-image file(s)");
    }

    // 2. Check raw clipboard bitmap (macOS screenshot Cmd+Ctrl+Shift+4, browser Copy Image).
    if let Ok(img_data) = clipboard.get_image() {
        let w = u32::try_from(img_data.width).context("clipboard image width overflow")?;
        let h = u32::try_from(img_data.height).context("clipboard image height overflow")?;
        if w == 0 || h == 0 {
            bail!("clipboard image has zero dimensions");
        }
        if w > MAX_DECODE_DIMENSION || h > MAX_DECODE_DIMENSION {
            bail!("clipboard image dimensions {w}×{h} exceed {MAX_DECODE_DIMENSION}px limit");
        }
        if (w as u64).saturating_mul(h as u64) > MAX_DECODE_PIXELS {
            bail!(
                "clipboard image {w}×{h} exceeds {} MP limit",
                MAX_DECODE_PIXELS / 1_000_000
            );
        }
        let rgba = RgbaImage::from_raw(w, h, img_data.bytes.into_owned())
            .ok_or_else(|| anyhow!("invalid RGBA buffer from clipboard"))?;
        let mut dyn_img = DynamicImage::ImageRgba8(rgba);
        if w > MAX_CLIPBOARD_EDGE_PX || h > MAX_CLIPBOARD_EDGE_PX {
            dyn_img = dyn_img.resize(
                MAX_CLIPBOARD_EDGE_PX,
                MAX_CLIPBOARD_EDGE_PX,
                image::imageops::FilterType::Triangle,
            );
        }
        let out_w = dyn_img.width();
        let out_h = dyn_img.height();
        let mut png_bytes = Vec::new();
        dyn_img
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .context("failed to encode clipboard image as PNG")?;
        if png_bytes.len() > MAX_IMAGE_FILE_BYTES {
            bail!(
                "clipboard PNG exceeds {} MiB limit",
                MAX_IMAGE_FILE_BYTES / (1024 * 1024)
            );
        }
        return build_attached_image(
            dyn_img,
            out_w,
            out_h,
            "image/png",
            png_bytes,
            "clipboard.png".to_string(),
        );
    }

    // 3. Fallback: clipboard text holding an image file path or `file://` URI.
    if let Ok(text) = clipboard.get_text() {
        let paths = parse_pasted_image_paths(&text);
        if let Some(first) = paths.into_iter().next() {
            return load_image_from_path(&first);
        }
    }

    bail!("No image found in clipboard (take a screenshot and press Ctrl+V, or drop a PNG/JPG/WebP/GIF file)")
}

/// Pure syntactic parser extracting candidate image file paths from pasted text (does NO filesystem I/O).
/// Returns non-empty only when every shell token ends with a supported image extension.
pub fn parse_candidate_image_paths(raw: &str) -> Vec<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 8192 {
        return Vec::new();
    }
    let tokens = split_shell_tokens(trimmed);
    if tokens.is_empty() || tokens.len() > 64 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let candidate = if let Some(rest) = tok.strip_prefix("file://localhost/") {
            format!("/{}", percent_decode_path(rest))
        } else if let Some(rest) = tok.strip_prefix("file://") {
            percent_decode_path(rest)
        } else {
            tok
        };
        let path = PathBuf::from(&candidate);
        if !has_image_extension(&path) {
            return Vec::new();
        }
        out.push(path);
    }
    out
}

/// Parse pasted text into verified existing local image file paths (performs filesystem `is_file()` checks).
/// Returns non-empty only when EVERY token resolves to an existing image file on disk.
pub fn parse_pasted_image_paths(raw: &str) -> Vec<PathBuf> {
    let candidates = parse_candidate_image_paths(raw);
    if candidates.is_empty() {
        return Vec::new();
    }
    if candidates.iter().all(|p| p.is_file()) {
        candidates
    } else {
        Vec::new()
    }
}

/// Map a MIME type to a clean default file extension.
pub fn extension_for_mime(mime: &str) -> &'static str {
    match mime.trim().to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "png",
    }
}

fn from_encoded_bytes(
    raw: Vec<u8>,
    explicit_mime: Option<&str>,
    label: String,
) -> Result<AttachedImage> {
    let (media_type, orig_w, orig_h, preview_img) = decode_bounded_image(&raw, explicit_mime)?;
    build_attached_image(preview_img, orig_w, orig_h, media_type, raw, label)
}

fn decode_bounded_image(
    raw: &[u8],
    explicit_mime: Option<&str>,
) -> Result<(&'static str, u32, u32, DynamicImage)> {
    let format = image::guess_format(raw)
        .or_else(|_| match explicit_mime.unwrap_or("") {
            "image/png" => Ok(ImageFormat::Png),
            "image/jpeg" | "image/jpg" => Ok(ImageFormat::Jpeg),
            "image/gif" => Ok(ImageFormat::Gif),
            "image/webp" => Ok(ImageFormat::WebP),
            _ => Err(image::ImageError::Unsupported(
                image::error::UnsupportedError::from_format_and_kind(
                    image::error::ImageFormatHint::Unknown,
                    image::error::UnsupportedErrorKind::Format(
                        image::error::ImageFormatHint::Unknown,
                    ),
                ),
            )),
        })
        .context("unsupported or corrupt image format (expected PNG, JPEG, WebP, or GIF)")?;

    let media_type = match format {
        ImageFormat::Png => "image/png",
        ImageFormat::Jpeg => "image/jpeg",
        ImageFormat::Gif => "image/gif",
        ImageFormat::WebP => "image/webp",
        other => bail!("unsupported image format `{other:?}` (use PNG, JPEG, WebP, or GIF)"),
    };

    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIMENSION);
    limits.max_image_height = Some(MAX_DECODE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);

    let mut dim_reader = ImageReader::with_format(Cursor::new(raw), format);
    dim_reader.limits(limits.clone());
    let (orig_w, orig_h) = dim_reader
        .into_dimensions()
        .context("failed to read image header dimensions")?;
    if orig_w == 0 || orig_h == 0 {
        bail!("image has zero dimensions");
    }
    if orig_w > MAX_DECODE_DIMENSION || orig_h > MAX_DECODE_DIMENSION {
        bail!(
            "image dimensions {orig_w}×{orig_h} exceed {MAX_DECODE_DIMENSION}px limit"
        );
    }
    if (orig_w as u64).saturating_mul(orig_h as u64) > MAX_DECODE_PIXELS {
        bail!(
            "image dimensions {orig_w}×{orig_h} exceed {} MP decode limit",
            MAX_DECODE_PIXELS / 1_000_000
        );
    }

    let mut reader = ImageReader::with_format(Cursor::new(raw), format);
    reader.limits(limits);
    let decoded = reader.decode().context("failed to decode image pixels")?;
    let preview_img =
        if decoded.width() > MAX_PREVIEW_EDGE_PX || decoded.height() > MAX_PREVIEW_EDGE_PX {
            decoded.resize(
                MAX_PREVIEW_EDGE_PX,
                MAX_PREVIEW_EDGE_PX,
                image::imageops::FilterType::Triangle,
            )
        } else {
            decoded
        };
    Ok((media_type, orig_w, orig_h, preview_img))
}

fn build_attached_image(
    preview_img: DynamicImage,
    orig_w: u32,
    orig_h: u32,
    media_type: &str,
    raw: Vec<u8>,
    label: String,
) -> Result<AttachedImage> {
    let raw_bytes_len = raw.len();
    let base64_data = base64::engine::general_purpose::STANDARD.encode(&raw);
    let inline_thumb =
        render_halfblock_thumbnail(&preview_img, INLINE_THUMB_MAX_COLS, INLINE_THUMB_MAX_ROWS);

    Ok(AttachedImage {
        attachment: ImageAttachment {
            media_type: media_type.to_string(),
            base64_data,
            label: Some(label.clone()),
        },
        meta: InlineImageMeta {
            label,
            media_type: media_type.to_string(),
            width: orig_w,
            height: orig_h,
            raw_bytes_len,
            inline_thumb,
        },
        decoded: Arc::new(preview_img),
    })
}

/// Render a compact truecolor Unicode half-block (`▀`) thumbnail for smooth scrolling inside
/// transcript panes without overlapping winbars or borders.
pub fn render_halfblock_thumbnail(
    img: &DynamicImage,
    max_cols: u32,
    max_rows: u32,
) -> Vec<Line<'static>> {
    let max_px_w = max_cols.max(2);
    let max_px_h = (max_rows.max(1)) * 2;
    let resized = img.resize(max_px_w, max_px_h, image::imageops::FilterType::Triangle);
    let rgba = resized.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let bg_fallback = (0x1a_u8, 0x1b_u8, 0x26_u8);
    let mut lines = Vec::with_capacity(h.div_ceil(2) as usize);
    let mut y = 0u32;
    while y < h {
        let mut spans = Vec::with_capacity(w as usize);
        for x in 0..w {
            let top = blend_alpha(rgba.get_pixel(x, y).0, bg_fallback);
            let bot = if y + 1 < h {
                blend_alpha(rgba.get_pixel(x, y + 1).0, bg_fallback)
            } else {
                bg_fallback
            };
            spans.push(Span::styled(
                "▀",
                Style::default()
                    .fg(Color::Rgb(top.0, top.1, top.2))
                    .bg(Color::Rgb(bot.0, bot.1, bot.2)),
            ));
        }
        lines.push(Line::from(spans));
        y += 2;
    }
    lines
}

fn blend_alpha(px: [u8; 4], bg: (u8, u8, u8)) -> (u8, u8, u8) {
    let a = px[3] as u16;
    if a == 255 {
        return (px[0], px[1], px[2]);
    }
    let inv = 255 - a;
    let r = ((px[0] as u16 * a + bg.0 as u16 * inv) / 255) as u8;
    let g = ((px[1] as u16 * a + bg.1 as u16 * inv) / 255) as u8;
    let b = ((px[2] as u16 * a + bg.2 as u16 * inv) / 255) as u8;
    (r, g, b)
}

fn has_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "gif"
            )
        })
        .unwrap_or(false)
}

/// Shell-style token splitter handling single quotes, double quotes, and `\`-escaped spaces
/// (matching what iTerm2 / macOS Finder produces on drag-and-drop).
fn split_shell_tokens(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = input.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
            } else if ch == '\\'
                && let Some(next) = chars.next()
            {
                cur.push(next);
            } else {
                cur.push(ch);
            }
            continue;
        }
        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            '\\' => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn percent_decode_path(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn format_bytes_human(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{}KB", bytes / 1024)
    } else {
        format!("{bytes}B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_png_bytes() -> Vec<u8> {
        let mut rgba = RgbaImage::new(8, 6);
        for (x, y, px) in rgba.enumerate_pixels_mut() {
            *px = image::Rgba([(x * 30) as u8, (y * 40) as u8, 180, 255]);
        }
        let mut buf = Vec::new();
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .unwrap();
        buf
    }

    #[test]
    fn loads_png_builds_inline_halfblock_thumbnail_and_parses_escaped_paths() {
        let dir = tempfile::tempdir().unwrap();
        let img_path = dir.path().join("my shot 1.png");
        std::fs::write(&img_path, sample_png_bytes()).unwrap();

        let escaped = img_path.display().to_string().replace(' ', "\\ ");
        let parsed = parse_pasted_image_paths(&escaped);
        assert_eq!(parsed, vec![img_path.clone()]);

        let quoted = format!("'{}'", img_path.display());
        assert_eq!(parse_pasted_image_paths(&quoted), vec![img_path.clone()]);

        // file://localhost/ URI parsing
        let file_uri = format!(
            "file://localhost/{}",
            img_path
                .display()
                .to_string()
                .trim_start_matches('/')
                .replace(' ', "%20")
        );
        assert_eq!(parse_pasted_image_paths(&file_uri), vec![img_path.clone()]);

        // Non-image text must never be misdetected as an image path.
        assert!(parse_pasted_image_paths("hello world\nline2").is_empty());

        let attached = load_image_from_path(&img_path).unwrap();
        assert_eq!(attached.attachment.media_type, "image/png");
        assert_eq!((attached.meta.width, attached.meta.height), (8, 6));
        assert!(!attached.meta.inline_thumb.is_empty());
        assert!(!attached.attachment.base64_data.is_empty());
    }

    #[test]
    fn rejects_oversized_base64_and_extreme_dimension_png_header() {
        // 1. Oversized base64 rejected BEFORE decoding
        let huge_b64 = "A".repeat(MAX_BASE64_LEN + 8);
        let err = load_gallery_image_from_base64("image/png", &huge_b64, None).unwrap_err();
        assert!(err.to_string().contains("exceeds"));

        // 2. Synthesize a valid PNG header claiming 20000x20000 pixels (decompression bomb)
        let mut fake_png = sample_png_bytes();
        // PNG IHDR starts at byte 8 (4 len + 4 "IHDR" + 4 width + 4 height)
        fake_png[16..20].copy_from_slice(&20_000u32.to_be_bytes());
        fake_png[20..24].copy_from_slice(&20_000u32.to_be_bytes());
        let err = decode_bounded_image(&fake_png, Some("image/png")).unwrap_err();
        assert!(
            err.to_string().contains("exceed") || err.to_string().contains("dimensions"),
            "expected bomb rejection, got: {err}"
        );
    }

    #[test]
    fn parses_more_than_max_images_per_prompt_as_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let mut parts = Vec::new();
        for i in 0..6 {
            let p = dir.path().join(format!("img_{i}.png"));
            std::fs::write(&p, sample_png_bytes()).unwrap();
            parts.push(p.display().to_string());
        }
        let pasted = parts.join(" ");
        let parsed = parse_pasted_image_paths(&pasted);
        assert_eq!(parsed.len(), 6);
    }
}
