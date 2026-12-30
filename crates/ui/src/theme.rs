//! Colors, sizes and type of the design. Dark only.
use gpui::{App, FontWeight, Pixels, Rgba, Styled, px, relative};
use icepick_model::Provider;
use icepick_view::Tone;

/// `0xrrggbb`
pub const fn hex(c: u32) -> Rgba {
    hexa(c << 8 | 0xff)
}
/// `0xrrggbbaa`
pub const fn hexa(c: u32) -> Rgba {
    let [r, g, b, a] = c.to_be_bytes();
    Rgba {
        r: r as f32 / 255.0,
        g: g as f32 / 255.0,
        b: b as f32 / 255.0,
        a: a as f32 / 255.0,
    }
}

// Surfaces, from the deepest to the highest (V3 obsidian/ice palette).
pub const CANVAS: Rgba = hex(0x050711);
pub const RAIL: Rgba = hex(0x080c17);
pub const WINDOW: Rgba = hex(0x050711);
pub const RAISED: Rgba = hex(0x0d101d);
pub const RAISED_2: Rgba = hex(0x13182a);
pub const RAISED_HOVER: Rgba = hex(0x1a2238);
pub const PICKED: Rgba = hex(0x0f2536);
/// A disabled button on a raised surface.
pub const SUNK: Rgba = hex(0x090d19);
// Lines.
pub const LINE: Rgba = hex(0x232a3d);
pub const EDGE: Rgba = hex(0x39445e);
pub const SHEET_EDGE: Rgba = hex(0x39445e);
// Text, from the most to the least important.
pub const PAPER: Rgba = hex(0xf4f7ff);
pub const SOFT: Rgba = hex(0xc4cde0);
pub const FOG: Rgba = hex(0x8c98b3);
/// On a light or colored surface.
pub const INK: Rgba = hex(0x04161f);
// Meaning. Red is only for trouble.
pub const ICE: Rgba = hex(0x6cfcff);
pub const ICE_HOVER: Rgba = hex(0xb2ffff);
pub const PRISM: Rgba = hex(0xa282ff);
pub const MINT: Rgba = hex(0x7ff0b0);
pub const AMBER: Rgba = hex(0xffb84d);
pub const RED: Rgba = hex(0xff6a83);
pub const RED_HOVER: Rgba = hex(0xff8fa3);
/// Behind a sheet or a question.
pub const VEIL: Rgba = hexa(0x02050db0);
pub const CLEAR: Rgba = hexa(0);

/// The color of a meaning.
pub const fn color(tone: Tone) -> Rgba {
    match tone {
        Tone::Plain => FOG,
        Tone::Ice => ICE,
        Tone::Mint => MINT,
        Tone::Amber => AMBER,
        Tone::Red => RED,
    }
}
/// How far the money at a provider goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Funds {
    Enough,
    /// For less than four hours.
    Low,
    Empty,
}
impl Funds {
    pub const fn color(self) -> Rgba {
        match self {
            Funds::Enough => MINT,
            Funds::Low => AMBER,
            Funds::Empty => RED,
        }
    }
}
/// Never without the name or the letter of the provider beside it.
pub const fn provider(p: Provider) -> Rgba {
    match p {
        Provider::Lium => hex(0xd3ec74),
        Provider::Vast => hex(0x62b0ff),
        Provider::RunPod => hex(0xb39bff),
    }
}

// The window.
pub const WIDTH: Pixels = px(960.0);
pub const HEIGHT: Pixels = px(640.0);
pub const MIN_WIDTH: Pixels = px(720.0);
pub const MIN_HEIGHT: Pixels = px(580.0);
pub const MAX_WIDTH: Pixels = px(1200.0);
/// The height of the title bar / top header area.
pub const TOP: Pixels = px(52.0);
/// Collapsible left sidebar widths.
pub const SIDEBAR_WIDE: Pixels = px(186.0);
pub const SIDEBAR_SLIM: Pixels = px(if cfg!(target_os = "macos") { 80.0 } else { 56.0 });
pub const SIDEBAR_COLLAPSE_AT: Pixels = px(820.0);
/// The space left and right of the content.
pub const RAIL_SIDE: Pixels = px(12.0);
pub const PANE_SIDE: Pixels = px(28.0);
pub const PANE_SIDE_NARROW: Pixels = px(20.0);
pub const PANE_BOTTOM: Pixels = px(22.0);

/// Whether the sidebar is collapsed at this viewport width and user toggle state.
pub fn sidebar_collapsed(window: Pixels, user: Option<bool>) -> bool {
    user.unwrap_or(window < SIDEBAR_COLLAPSE_AT)
}
/// Active sidebar width for the viewport and optional manual collapse override.
pub fn sidebar_width(window: Pixels, user: Option<bool>) -> Pixels {
    if sidebar_collapsed(window, user) {
        SIDEBAR_SLIM
    } else {
        SIDEBAR_WIDE
    }
}
/// Horizontal padding inside the main content pane.
pub fn pane_side(window: Pixels) -> Pixels {
    if window < SIDEBAR_COLLAPSE_AT {
        PANE_SIDE_NARROW
    } else {
        PANE_SIDE
    }
}
/// Default sidebar width when no manual collapse override is active.
pub fn rail_width(window: Pixels) -> Pixels {
    sidebar_width(window, None)
}

pub const DISPLAY: &str = "Icepick Display";
/// The font of the system on a Mac, Inter elsewhere. Pictures are made on Linux, so they look like Linux.
pub const SANS: &str = if cfg!(target_os = "macos") { ".SystemUIFont" } else { "Inter" };
pub const MONO: &str = if cfg!(target_os = "macos") {
    "Menlo"
} else {
    "JetBrains Mono"
};

/// Every font that is not part of the system.
pub(crate) fn add_fonts(cx: &App) -> gpui::Result<()> {
    // macOS uses `.SystemUIFont` and `Menlo`, so embedding Inter and JetBrains Mono there would only bloat the app.
    let files: &[&'static [u8]] = &[
        include_bytes!("../assets/fonts/IcepickDisplay.ttf"),
        #[cfg(not(target_os = "macos"))]
        include_bytes!("../assets/fonts/Inter-Regular.ttf"),
        #[cfg(not(target_os = "macos"))]
        include_bytes!("../assets/fonts/Inter-Medium.ttf"),
        #[cfg(not(target_os = "macos"))]
        include_bytes!("../assets/fonts/Inter-SemiBold.ttf"),
        #[cfg(not(target_os = "macos"))]
        include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf"),
    ];
    cx.text_system()
        .add_fonts(files.iter().copied().map(std::borrow::Cow::Borrowed).collect())
}

/// The styles of text that occur more than once.
pub trait Type: Styled + Sized {
    /// What the whole window starts with: 13 px, and digits of one width, so that changing numbers do not shake.
    fn body(mut self) -> Self {
        self.text_style().font_features = Some(gpui::FontFeatures(std::sync::Arc::new(vec![("tnum".into(), 1)])));
        self.font_family(SANS)
            .text_size(px(13.0))
            .line_height(px(19.0))
            .text_color(PAPER)
    }
    /// The large letters and numbers. Only capitals, digits and `$ . , : % - –`.
    fn display(self, size: f32) -> Self {
        self.font_family(DISPLAY)
            .font_weight(FontWeight::NORMAL)
            .text_size(px(size))
            .line_height(relative(1.0))
            .whitespace_nowrap()
    }
    fn mono(self) -> Self {
        self.font_family(MONO).text_size(px(12.5)).line_height(px(19.0))
    }
    fn medium(self) -> Self {
        self.font_weight(FontWeight::MEDIUM)
    }
    fn strong(self) -> Self {
        self.font_weight(FontWeight::SEMIBOLD)
    }
    /// The title of a page or of a sheet.
    fn title(self) -> Self {
        self.strong().text_size(px(22.0)).line_height(px(28.0))
    }
    /// The title of a part of a page.
    fn heading(self) -> Self {
        self.strong().text_size(px(15.0)).line_height(px(20.0))
    }
    /// The quiet second line of an item.
    fn sub(self) -> Self {
        self.text_size(px(13.0)).line_height(px(18.0)).text_color(FOG)
    }
    /// One line, with an ellipsis when it is too long.
    fn one_line(self) -> Self {
        self.min_w_0().whitespace_nowrap().truncate()
    }
}
impl<T: Styled> Type for T {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colors_are_read_from_hex() {
        assert_eq!(hexa(0xffb84d17), gpui::rgba(0xffb84d17));
        assert_eq!(hex(0x6cfcff), gpui::rgb(0x6cfcff));
    }
    #[test]
    fn the_sidebar_collapses_below_threshold_or_when_toggled() {
        let slim = if cfg!(target_os = "macos") { 80.0 } else { 56.0 };
        let at = |w: f32, user| f32::from(sidebar_width(px(w), user));
        assert_eq!(
            (at(720.0, None), at(819.0, None), at(820.0, None), at(960.0, None)),
            (slim, slim, 186.0, 186.0)
        );
        assert_eq!((at(960.0, Some(true)), at(760.0, Some(false))), (slim, 186.0));
    }
}
