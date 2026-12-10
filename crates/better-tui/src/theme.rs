//! Direction A ("Lunar Surface") color palette and style helpers.
//! Mirrors LunarVim's borderless dark layered surfaces (TokyoNight base + Better teal brand).

use ratatui::style::{Color, Modifier, Style};

/// Deepest surface: left tree rail, inactive bufferline tabs, bottom lualine statusbar.
pub const BG_RAIL: Color = Color::Rgb(0x13, 0x16, 0x1f);
/// Main workspace surface: active bufferline tab, split panes, content area.
pub const BG_MAIN: Color = Color::Rgb(0x1a, 0x1b, 0x26);
/// Slightly elevated surface: winbar, floating terminal header, modal panels.
pub const BG_ELEVATED: Color = Color::Rgb(0x16, 0x19, 0x25);
/// Floating PTY interior surface.
pub const BG_FLOAT: Color = Color::Rgb(0x12, 0x14, 0x1c);
/// Active tree row / selected item highlight.
pub const BG_ACTIVE_ROW: Color = Color::Rgb(0x26, 0x2e, 0x45);
/// Composer input bar background.
pub const BG_INPUT: Color = Color::Rgb(0x16, 0x18, 0x22);
/// Subtle code/tool output block background.
pub const BG_CODE: Color = Color::Rgb(0x14, 0x16, 0x20);
/// Focused pane header bar surface.
pub const BG_WINBAR_ACTIVE: Color = Color::Rgb(0x21, 0x27, 0x3b);
/// Inactive pane header bar surface.
pub const BG_WINBAR_INACTIVE: Color = Color::Rgb(0x16, 0x19, 0x25);
/// Crisp high-contrast pane divider separator color.
pub const BORDER_HAIR: Color = Color::Rgb(0x3e, 0x4b, 0x6b);
/// Active / focused pane separator accent.
pub const BORDER_ACTIVE: Color = Color::Rgb(0x00, 0xd7, 0xaf);
/// Active mouse-drag divider highlight.
pub const BORDER_DRAG: Color = Color::Rgb(0xe0, 0xaf, 0x68);

pub const TEXT_PRIMARY: Color = Color::Rgb(0xc0, 0xca, 0xf5);
pub const TEXT_BRIGHT: Color = Color::Rgb(0xe6, 0xed, 0xff);
pub const TEXT_MUTED: Color = Color::Rgb(0x78, 0x82, 0xa8);
pub const TEXT_DIM: Color = Color::Rgb(0x52, 0x5b, 0x7c);

/// Better brand teal (#00d7af).
pub const BRAND: Color = Color::Rgb(0x00, 0xd7, 0xaf);
/// TokyoNight primary blue (#7aa2f7).
pub const BLUE: Color = Color::Rgb(0x7a, 0xa2, 0xf7);
pub const CYAN: Color = Color::Rgb(0x7d, 0xcf, 0xff);
pub const GREEN: Color = Color::Rgb(0x9e, 0xce, 0x6a);
pub const AMBER: Color = Color::Rgb(0xe0, 0xaf, 0x68);
pub const ORANGE: Color = Color::Rgb(0xff, 0x9e, 0x64);
pub const PURPLE: Color = Color::Rgb(0xbb, 0x9a, 0xf7);
pub const RED: Color = Color::Rgb(0xf7, 0x76, 0x8e);

pub const DIFF_ADD_BG: Color = Color::Rgb(0x1e, 0x2a, 0x24);
pub const DIFF_DEL_BG: Color = Color::Rgb(0x2d, 0x1d, 0x27);
pub const PROMPT_BG: Color = Color::Rgb(0x1d, 0x23, 0x36);
pub const NOTICE_BG: Color = Color::Rgb(0x16, 0x26, 0x2a);
pub const MODE_DARK_FG: Color = Color::Rgb(0x0b, 0x14, 0x16);

pub fn main_bg() -> Style {
    Style::default().bg(BG_MAIN).fg(TEXT_PRIMARY)
}

pub fn rail_bg() -> Style {
    Style::default().bg(BG_RAIL).fg(TEXT_MUTED)
}

pub fn hairline() -> Style {
    Style::default().bg(BG_MAIN).fg(BORDER_HAIR)
}

pub fn winbar_style(focused: bool) -> Style {
    if focused {
        Style::default().bg(BG_MAIN).fg(TEXT_BRIGHT)
    } else {
        Style::default().bg(BG_MAIN).fg(TEXT_MUTED)
    }
}

pub fn bold_fg(color: Color) -> Style {
    Style::default().fg(color).add_modifier(Modifier::BOLD)
}
