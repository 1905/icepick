//! The icons and brand artwork of the design. Each icon is drawn in the color of the text around it.
use crate::theme::{AMBER, ICE, PRISM};
use gpui::{
    Hsla, IntoElement, ParentElement, Styled, Svg, TimedTransformation, Transformation, div, prelude::FluentBuilder, px, svg,
};
use icepick_model::EDITION;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Play,
    Stop,
    Bin,
    Check,
    /// The step that is next to go on, when nothing moves.
    Now,
    Wait,
    /// Turns, unless motion is reduced.
    Ring,
    Minus,
    Plus,
    Down,
    Back,
    Forward,
    Gear,
    Stats,
    /// The arrow of a select.
    Open,
    Card,
    Usdt,
    Crypto,
    // V3 sidebar and UI icons.
    Dashboard,
    Market,
    Connect,
    SidebarCollapse,
    SidebarExpand,
    Reset,
    Shield,
    Terminal,
    Code,
    External,
    Copy,
    Eye,
    Hide,
    Model,
    Gpu,
    Sparkle,
    Link,
    Laptop,
    Alert,
    Refresh,
    Close,
}
impl From<icepick_view::Icon> for Icon {
    fn from(icon: icepick_view::Icon) -> Self {
        match icon {
            icepick_view::Icon::Start => Icon::Play,
            icepick_view::Icon::Stop => Icon::Stop,
            icepick_view::Icon::Ring => Icon::Ring,
            icepick_view::Icon::Check => Icon::Check,
            icepick_view::Icon::Reconnect => Icon::Refresh,
        }
    }
}
macro_rules! line_icon {
    ($size:literal, $width:literal, $body:literal) => {
        concat!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 "##,
            $size,
            r##"" fill="none" stroke="#000" stroke-width=""##,
            $width,
            r##"" stroke-linecap="round" stroke-linejoin="round">"##,
            $body,
            "</svg>"
        )
    };
}
impl Icon {
    pub const ALL: [Icon; 39] = [
        Icon::Play,
        Icon::Stop,
        Icon::Bin,
        Icon::Check,
        Icon::Now,
        Icon::Wait,
        Icon::Ring,
        Icon::Minus,
        Icon::Plus,
        Icon::Down,
        Icon::Back,
        Icon::Forward,
        Icon::Gear,
        Icon::Stats,
        Icon::Open,
        Icon::Card,
        Icon::Usdt,
        Icon::Crypto,
        Icon::Dashboard,
        Icon::Market,
        Icon::Connect,
        Icon::SidebarCollapse,
        Icon::SidebarExpand,
        Icon::Reset,
        Icon::Shield,
        Icon::Terminal,
        Icon::Code,
        Icon::External,
        Icon::Copy,
        Icon::Eye,
        Icon::Hide,
        Icon::Model,
        Icon::Gpu,
        Icon::Sparkle,
        Icon::Link,
        Icon::Laptop,
        Icon::Alert,
        Icon::Refresh,
        Icon::Close,
    ];
    const fn source(self) -> &'static str {
        match self {
            Icon::Play => line_icon!("24 24", "1.9", r##"<path d="M6 4l13 8-13 8z"/>"##),
            Icon::Stop => line_icon!(
                "24 24",
                "1.9",
                r##"<rect x="5" y="5" width="14" height="14" rx="1.5" fill="white" stroke="none"/>"##
            ),
            Icon::Bin => line_icon!(
                "16 16",
                "1.8",
                r##"<path d="M2 4h12M6 4V2h4v2M4 4l1 10h6l1-10M7 7v4M9 7v4"/>"##
            ),
            Icon::Check => line_icon!("14 14", "2.4", r##"<path d="M1 7l4 5 8-10"/>"##),
            Icon::Now => line_icon!("14 14", "2.4", r##"<path d="M4 1l7 6-7 6"/>"##),
            Icon::Wait => line_icon!("14 14", "1.6", r##"<circle cx="7" cy="7" r="4" opacity=".6"/>"##),
            Icon::Ring => line_icon!(
                "14 14",
                "2",
                r##"<circle cx="7" cy="7" r="5.4" opacity=".28"/><path d="M7 1.6A5.4 5.4 0 0 1 12.4 7"/>"##
            ),
            Icon::Minus => line_icon!("14 14", "2.2", r##"<path d="M2 7h10"/>"##),
            Icon::Plus => line_icon!("14 14", "2.2", r##"<path d="M2 7h10M7 2v10"/>"##),
            Icon::Down => line_icon!("24 24", "1.8", r##"<path d="M6 9l6 6 6-6"/>"##),
            Icon::Back => line_icon!("12 12", "2", r##"<path d="M8 1L3 6l5 5"/>"##),
            Icon::Forward => line_icon!("24 24", "1.8", r##"<path d="M9 6l6 6-6 6"/>"##),
            Icon::Gear => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M9 4l1-2h4l1 2 3 2 2-.2 2 3.5-1.7 2v2l1.7 2-2 3.4-2-.3-3 1.6-1 2h-4l-1-2-3-1.6-2 .3-2-3.4 1.6-2v-2L2 9.3l2-3.5 2 .2z"/><circle cx="12" cy="12" r="3.5"/>"##
            ),
            Icon::Stats => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M4 20v-7h3v7zM10.5 20V4h3v16zM17 20V9h3v11z"/>"##
            ),
            Icon::Open => line_icon!("10 6", "1.6", r##"<path d="M1 1l4 4 4-4"/>"##),
            Icon::Card => line_icon!(
                "16 16",
                "1.6",
                r##"<rect x="1.5" y="3.5" width="13" height="9" rx="1.6"/><path d="M1.5 6.8h13M4.2 9.8h2.8"/>"##
            ),
            Icon::Usdt => line_icon!(
                "16 16",
                "1.5",
                r##"<polygon points="8,1.6 13.6,4.8 13.6,11.2 8,14.4 2.4,11.2 2.4,4.8"/><path d="M5.2 6h5.6M8 6v5.2"/>"##
            ),
            Icon::Crypto => line_icon!(
                "16 16",
                "1.5",
                r##"<circle cx="8" cy="8" r="6"/><path d="M8 4.4l2.7 3.6L8 11.6 5.3 8z"/>"##
            ),
            Icon::Dashboard => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"/>"##
            ),
            Icon::Market => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M3 10l2-6h14l2 6M5 13v7h14v-7M3 10a3 3 0 0 0 6 0a3 3 0 0 0 6 0a3 3 0 0 0 6 0M10 20v-5h4v5"/>"##
            ),
            Icon::Connect => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M8 5h5a6 6 0 0 1 6 6v2m-3-3 3 3 3-3M16 19h-5a6 6 0 0 1-6-6v-2m-3 3 3-3 3 3"/><circle cx="5" cy="5" r="2"/><circle cx="19" cy="19" r="2"/>"##
            ),
            Icon::SidebarCollapse => line_icon!("24 24", "1.65", r##"<path d="M3 4h18v16H3zM9 4v16M16.5 9l-3 3 3 3"/>"##),
            Icon::SidebarExpand => line_icon!("24 24", "1.65", r##"<path d="M3 4h18v16H3zM9 4v16M14 9l3 3-3 3"/>"##),
            Icon::Reset => line_icon!("24 24", "1.75", r##"<path d="M3 4v6h6M3.5 10a9 9 0 1 1 .6 6"/>"##),
            Icon::Shield => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM9 11l2 2 4-4"/>"##
            ),
            Icon::Terminal => line_icon!("24 24", "1.7", r##"<path d="M3 3h18v18H3zM8 8h8v9H8z"/>"##),
            Icon::Code => line_icon!("24 24", "1.7", r##"<path d="M8 5l-6 7 6 7M16 5l6 7-6 7M14 3l-4 18"/>"##),
            Icon::External => line_icon!("24 24", "1.8", r##"<path d="M5 19L19 5M6 5h13v13"/>"##),
            Icon::Copy => line_icon!("24 24", "1.7", r##"<path d="M8 8h12v13H8zM4 16H3V3h12v1"/>"##),
            Icon::Eye => line_icon!(
                "24 24",
                "1.7",
                r##"<path d="M2 12Q12 2 22 12Q12 22 2 12"/><circle cx="12" cy="12" r="3"/>"##
            ),
            Icon::Hide => line_icon!(
                "24 24",
                "1.7",
                r##"<path d="M3 3l18 18M3 9l-1 3q5 7 12 6M9 6q7-2 13 6l-2 3"/>"##
            ),
            Icon::Model => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M3 7l9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5"/>"##
            ),
            Icon::Gpu => line_icon!(
                "24 24",
                "1.65",
                r##"<path d="M3 5h18v12H3zM6 17v3h7v-3M17 17v3M6 9h3m-3 3h2"/><circle cx="15" cy="11" r="3"/>"##
            ),
            Icon::Sparkle => line_icon!("24 24", "1.7", r##"<path d="M12 2l3 7 7 3-7 3-3 7-3-7-7-3 7-3z"/>"##),
            Icon::Link => line_icon!(
                "24 24",
                "1.7",
                r##"<path d="M10 13a5 5 0 0 0 7.5 0l3-3a5 5 0 0 0-7-7l-1.7 1.7M14 11a5 5 0 0 0-7.5 0l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>"##
            ),
            Icon::Laptop => line_icon!("24 24", "1.65", r##"<path d="M4 5h16v11H4zM2 19h20"/>"##),
            Icon::Alert => line_icon!("24 24", "1.7", r##"<path d="M12 3L2 20h20zM12 9v4M12 16v.5"/>"##),
            Icon::Refresh => line_icon!(
                "24 24",
                "1.7",
                r##"<path d="M3 10a9 9 0 0 1 16-4l2 3M21 3v6h-6M21 14a9 9 0 0 1-16 4l-2-3m0 6v-6h6"/>"##
            ),
            Icon::Close => line_icon!("24 24", "1.8", r##"<path d="M6 6l12 12M6 18L18 6"/>"##),
        }
    }
}
/// `color` is needed: an icon does not know the color of the text around it.
pub fn icon(icon: Icon, size: f32, color: impl Into<Hsla>) -> Svg {
    let turn = TimedTransformation::rotation(Duration::from_millis(950), Transformation::default()).with_max_fps(30.0);
    svg()
        .data(icon.source().as_bytes())
        .size(px(size))
        .flex_none()
        .text_color(color)
        // The window turns the finished picture by itself: this draws no new frame of the view.
        .when(icon == Icon::Ring, |s| s.with_timed_transformation(turn))
}

const SPLINTERS: [&str; 3] = [
    "M0 36L20 7 54 1 39 14 25 14ZM44 14L54 5 58 19Z",
    "M2 41L25 17 36 17 19 51 22 28Z",
    "M24 48L40 17 47 17Z",
];
const LETTERS: &str = r##"<g transform="translate(67 13) skewX(-8)" fill-rule="evenodd"><path d="M0 0H8V28H0ZM12 5L17 0H32V7H20V21H32V28H12ZM36 0H56V6H44V11H54V17H44V22H56V28H36ZM60 0H78L82 4V16L78 20H68V28H60ZM68 6V14H74V6ZM86 0H94V28H86ZM98 5L103 0H118V7H106V21H118V28H98ZM122 0H130V11L138 0H147L137 13L147 28H137L130 17V28H122Z"/></g>"##;

/// The same letters.
const DEV: &str = r##"<g transform="translate(227 13) skewX(-8)" fill-rule="evenodd"><path d="M0 0H17L22 5V23L17 28H0ZM8 6V22H12L14 20V8L12 6ZM26 0H46V6H34V11H44V17H34V22H46V28H26ZM49 0H58L64 17 70 0H79L68 28H60Z"/></g>"##;

/// The three splinters and the name. An SVG in GPUI has one color, so several of them lie on each other.
pub fn logo(color: impl Into<Hsla>) -> impl IntoElement {
    let (width, word) = if EDITION.marked { (303.0, Some(DEV)) } else { (216.0, None) };
    let h = if EDITION.marked { 21.5 } else { 25.0 };
    logo_with(color.into(), width, word, width * h / 53.0, h)
}
/// Only the three Icepick splinters, for the collapsed 56 px sidebar.
pub fn logo_mark(color: impl Into<Hsla>) -> impl IntoElement {
    let layers = [
        (color.into(), SPLINTERS[0]),
        (ICE.into(), SPLINTERS[1]),
        (PRISM.into(), SPLINTERS[2]),
    ];
    let layer = |(color, path): (Hsla, &str)| {
        let source = format!(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 58 53"><path d="{path}"/></svg>"##);
        svg().data(source.as_bytes()).absolute().size_full().text_color(color)
    };
    div()
        .relative()
        .flex_none()
        .w(px(26.0))
        .h(px(23.8))
        .children(layers.map(layer))
}
fn logo_with(color: Hsla, view_w: f32, word: Option<&'static str>, draw_w: f32, draw_h: f32) -> impl IntoElement {
    let layers = [
        (color, SPLINTERS[0], LETTERS),
        (ICE.into(), SPLINTERS[1], ""),
        (PRISM.into(), SPLINTERS[2], ""),
    ];
    let layers = layers.into_iter().chain(word.map(|word| (AMBER.into(), "", word)));
    let layer = |(color, path, letters): (Hsla, &str, &str)| {
        let source =
            format!(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_w} 53"><path d="{path}"/>{letters}</svg>"##);
        svg().data(source.as_bytes()).absolute().size_full().text_color(color)
    };
    div()
        .relative()
        .flex_none()
        .w(px(draw_w))
        .h(px(draw_h))
        .children(layers.map(layer))
}
