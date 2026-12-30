use super::press::{Click, Press};
use super::tooltip;
use crate::icon::{Icon, icon};
use crate::theme::*;
use gpui::{
    AnyElement, App, Bounds, ClickEvent, ElementId, FocusHandle, InteractiveElement, IntoElement, ParentElement, PathBuilder,
    Pixels, RenderOnce, Rgba, Role, SharedString, StatefulInteractiveElement, Styled, Window, canvas, div, point,
    prelude::FluentBuilder, px,
};

/// The meaning of a button. Red only means trouble, so a normal stop is white.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Look {
    #[default]
    Quiet,
    /// Subtle navigation button: transparent with hairline border.
    Ghost,
    /// The next good step: signature chamfered ice blue.
    Go,
    /// White.
    Plain,
    /// Red (confirmations & urgent retry).
    Danger,
    /// Muted crimson outline for Stop GPU on the Dashboard.
    DangerOutline,
}
impl Look {
    /// Surface, surface under the mouse, text.
    const fn colors(self) -> (Rgba, Rgba, Rgba) {
        match self {
            Look::Quiet => (RAISED_2, RAISED_HOVER, PAPER),
            Look::Ghost => (CLEAR, RAISED, SOFT),
            Look::Go => (ICE, ICE_HOVER, INK),
            Look::Plain => (PAPER, hex(0xffffff), INK),
            Look::Danger => (RED, RED_HOVER, INK),
            Look::DangerOutline => (hex(0x281b28), hex(0x43242e), hex(0xffafb4)),
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Main,
    Hero,
    Ignition,
    Normal,
    Filter,
    Question,
    Icon,
    Link,
}

#[derive(IntoElement)]
pub struct Button {
    id: ElementId,
    label: SharedString,
    name: Option<SharedString>,
    tip: Option<SharedString>,
    look: Look,
    shape: Shape,
    icon: Option<Icon>,
    trailing_icon: Option<Icon>,
    disabled: bool,
    sunk: bool,
    focus: Option<FocusHandle>,
    ring: bool,
    on_click: Option<Click>,
}
fn new(id: impl Into<ElementId>, label: impl Into<SharedString>, shape: Shape) -> Button {
    Button {
        id: id.into(),
        label: label.into(),
        name: None,
        tip: None,
        look: Look::Quiet,
        shape,
        icon: None,
        trailing_icon: None,
        disabled: false,
        sunk: false,
        focus: None,
        ring: false,
        on_click: None,
    }
}
pub fn button(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Button {
    new(id, label, Shape::Normal)
}
/// The one large button of the left column. It fills the width.
pub fn main_button(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Button {
    new(id, label, Shape::Main).look(Look::Plain)
}
/// Only an icon. `name` is for screen readers and shows up under the mouse.
pub fn icon_button(id: impl Into<ElementId>, icon: Icon, name: impl Into<SharedString>) -> Button {
    let name = name.into();
    new(id, "", Shape::Icon).icon(icon).name(name.clone()).tip(name)
}
pub fn link(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Button {
    new(id, label, Shape::Link)
}
impl Button {
    pub fn look(mut self, look: Look) -> Self {
        self.look = look;
        self
    }
    /// Before the label.
    pub fn icon(mut self, icon: Icon) -> Self {
        self.icon = Some(icon);
        self
    }
    /// After the label (e.g. external arrow on Open in OpenCode).
    pub fn trailing_icon(mut self, icon: Icon) -> Self {
        self.trailing_icon = Some(icon);
        self
    }
    /// For screen readers, if the label alone is not enough: "Copy the address".
    pub fn name(mut self, name: impl Into<SharedString>) -> Self {
        self.name = Some(name.into());
        self
    }
    pub fn tip(mut self, tip: impl Into<SharedString>) -> Self {
        self.tip = Some(tip.into());
        self
    }
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
    /// On a raised surface a disabled button is darker than the surface.
    pub fn on_card(mut self) -> Self {
        self.sunk = true;
        self
    }
    /// Matches the compact dropdowns in Market.
    pub fn filter(mut self) -> Self {
        self.shape = Shape::Filter;
        self
    }
    /// The size of the buttons in a question.
    pub fn tall(mut self) -> Self {
        self.shape = Shape::Question;
        self
    }
    /// Large primary action size (Dashboard Ready actions).
    pub fn hero(mut self) -> Self {
        self.shape = Shape::Hero;
        self
    }
    /// Full 54 px ignition button flush with Model & GPU dropdown triggers on Dashboard Off.
    pub fn ignition(mut self) -> Self {
        self.shape = Shape::Ignition;
        self
    }
    pub fn focus(mut self, focus: &FocusHandle) -> Self {
        self.focus = Some(focus.clone());
        self
    }
    /// Shows the focus also if the keyboard was not used: Enter does this now.
    pub fn ring(mut self) -> Self {
        self.ring = true;
        self
    }
    pub fn on_click(mut self, f: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static) -> Self {
        self.on_click = Some(Box::new(f));
        self
    }
    fn colors(&self) -> (Rgba, Rgba, Rgba) {
        let (surface, hover, text) = self.look.colors();
        match (self.shape, self.disabled) {
            (Shape::Link, _) => (CLEAR, CLEAR, if self.disabled { FOG } else { ICE }),
            (Shape::Filter, false) => (CANVAS, RAISED_HOVER, PAPER),
            (Shape::Icon, false) => (RAISED_2, RAISED_HOVER, SOFT),
            (Shape::Main | Shape::Hero | Shape::Ignition, true) => (RAISED_2, RAISED_2, FOG),
            (_, true) if self.sunk => (SUNK, SUNK, FOG),
            (_, true) => (RAISED, RAISED, FOG),
            _ => (surface, hover, text),
        }
    }
}
/// The icon changes its color together with the button around it.
const GROUP: &str = "button";

fn paint_chamfer(bounds: Bounds<Pixels>, chamfer: Pixels, fill_color: Rgba, window: &mut Window) {
    let w = bounds.size.width;
    let h = bounds.size.height;
    let c = chamfer.min(w * 0.35).min(h * 0.45);
    let (l, t, r, b) = (bounds.left(), bounds.top(), bounds.right(), bounds.bottom());
    // V3 signature silhouette: chamfered top-right (NE) and bottom-left (SW) corners.
    let mut path = PathBuilder::fill();
    path.add_polygon(
        &[
            point(l, t),
            point(r - c, t),
            point(r, t + c),
            point(r, b),
            point(l + c, b),
            point(l, b - c),
        ],
        true,
    );
    if let Ok(path) = path.build() {
        window.paint_path(path, fill_color);
    }
}

impl RenderOnce for Button {
    fn render(mut self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let ((surface, hover, text), shape, enabled) = (self.colors(), self.shape, !self.disabled);
        let chamfered = enabled && self.look == Look::Go && shape != Shape::Link && shape != Shape::Icon;
        let hovered = window.use_keyed_state(ElementId::from((self.id.clone(), "hover")), cx, |_, _| false);
        let is_hovered = enabled && *hovered.read(cx);
        let radius = px(match shape {
            Shape::Main | Shape::Hero | Shape::Ignition => 8.0,
            Shape::Link => 3.0,
            _ => 7.0,
        });
        let press = Press {
            id: self.id,
            name: self.name.unwrap_or_else(|| self.label.clone()),
            role: if shape == Shape::Link { Role::Link } else { Role::Button },
            radius,
            focus: self.focus,
            ring: self.ring,
            on_click: self.on_click.take().filter(|_| enabled),
        };
        let large = matches!(shape, Shape::Main | Shape::Hero | Shape::Ignition);
        let icon_size = if large {
            if self.icon == Some(Icon::Ring) { 15.0 } else { 14.0 }
        } else {
            14.0
        };
        let chamfer_px = if large { px(10.0) } else { px(7.0) };
        let chamfer_fill = if is_hovered { hover } else { surface };
        let chamfer_bg = chamfered.then(|| {
            canvas(
                |_, _, _| (),
                move |bounds, _, window, _| paint_chamfer(bounds, chamfer_px, chamfer_fill, window),
            )
            .absolute()
            .inset_0()
        });
        let outline_border = match (self.look, enabled) {
            (Look::Ghost, _) => Some((LINE, EDGE)),
            (Look::Quiet, true) if shape != Shape::Link => Some((EDGE.alpha(0.75), FOG)),
            (Look::DangerOutline, true) => Some((hex(0x6b3f50), hex(0xbd6278))),
            (_, false) if !matches!(shape, Shape::Icon | Shape::Link) => Some((EDGE, EDGE)),
            _ => None,
        };
        press
            .build(window, cx)
            .flex()
            .flex_none()
            .items_center()
            .justify_center()
            .whitespace_nowrap()
            .when(!chamfered, |b| b.rounded(radius).bg(surface))
            .text_color(text)
            .map(|b| match shape {
                Shape::Main => b.w_full().h(px(44.0)).gap(px(9.0)).text_size(px(14.5)).strong(),
                Shape::Hero => b.h(px(46.0)).px(px(18.0)).gap(px(8.0)).text_size(px(13.5)).strong(),
                Shape::Ignition => b.w_full().h(px(54.0)).px(px(16.0)).gap(px(8.0)).text_size(px(14.0)).strong(),
                Shape::Filter => b.h(px(34.0)).px(px(12.0)).gap(px(6.0)).text_size(px(12.5)).medium(),
                Shape::Normal => b.h(px(32.0)).px(px(12.0)).gap(px(6.0)).medium(),
                Shape::Question => b.h(px(34.0)).px(px(16.0)).medium(),
                Shape::Icon => b.size(px(30.0)),
                Shape::Link => b.gap(px(4.0)).medium(),
            })
            .when_some(outline_border, |b, (border, _)| b.border_1().border_color(border))
            .when(!matches!(self.look, Look::Quiet | Look::Ghost | Look::DangerOutline), |b| {
                b.strong()
            })
            .when(chamfered && enabled, |b| {
                let hovered = hovered.clone();
                b.on_hover(move |over, _, cx| {
                    hovered.update(cx, |h, cx| {
                        if *h != *over {
                            *h = *over;
                            cx.notify();
                        }
                    });
                })
            })
            .when(enabled && !chamfered, |b| {
                let ghost = self.look == Look::Ghost;
                let hover_border = outline_border.map(|(_, hb)| hb);
                b.hover(move |s| match shape {
                    Shape::Link => s.underline(),
                    _ if ghost => s.bg(hover).border_color(EDGE).text_color(PAPER),
                    _ => match hover_border {
                        Some(hb) => s.bg(hover).border_color(hb),
                        None => s.bg(hover),
                    },
                })
            })
            .when(enabled && shape != Shape::Link, |b| b.active(|s| s.top(px(1.0))))
            .group(GROUP)
            .children(chamfer_bg)
            .children(self.icon.map(|i| {
                let hover_color = if i == Icon::Bin { RED } else { PAPER };
                let ghost = self.look == Look::Ghost;
                icon(i, icon_size, text).when(enabled && (shape == Shape::Icon || ghost), |i| {
                    i.group_hover(GROUP, |s| s.text_color(hover_color))
                })
            }))
            .when(!self.label.is_empty(), |b| b.child(div().relative().child(self.label)))
            .children(self.trailing_icon.map(|i| icon(i, 13.0, text)))
            .when_some(self.tip, |b, tip| b.tooltip(tooltip(tip)))
    }
}

/// A raised line over the whole width that can be pressed. It says more than a button.
pub fn line_button(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    content: impl IntoElement,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> LineButton {
    LineButton {
        id: id.into(),
        name: name.into(),
        content: content.into_any_element(),
        on_click: Box::new(on_click),
    }
}
#[derive(IntoElement)]
pub struct LineButton {
    id: ElementId,
    name: SharedString,
    content: AnyElement,
    on_click: Click,
}
impl RenderOnce for LineButton {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        const RADIUS: Pixels = px(9.0);
        let press = Press {
            id: self.id,
            name: self.name,
            role: Role::Button,
            radius: RADIUS,
            focus: None,
            ring: false,
            on_click: Some(self.on_click),
        };
        press
            .build(window, cx)
            .flex()
            .flex_none()
            .items_center()
            .w_full()
            .h(px(40.0))
            .px(px(14.0))
            .rounded(RADIUS)
            .border_1()
            .border_color(LINE)
            .bg(RAISED)
            .hover(|s| s.bg(RAISED_2).border_color(EDGE))
            .child(self.content)
    }
}
