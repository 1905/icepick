//! What the window holds: the UI, and over it what only some windows have. A demo has a sign that says so, and a window without
//! a border of the desktop has edges to pull.
use crate::{place::Place, program};
use gpui::{
    Bounds, Context, Decorations, Entity, InteractiveElement, IntoElement, MouseButton, ParentElement, Pixels, Render,
    ResizeEdge, Size, Styled, Subscription, Window, div, point, prelude::FluentBuilder, px, size,
};
use icepick_ui::{Root, theme::*};

pub struct Frame {
    pub root: Entity<Root>,
    demo: bool,
    _moved: Subscription,
}
impl Frame {
    pub fn new(root: Entity<Root>, demo: bool, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let _moved = cx.observe_window_bounds(window, |_, window, cx| program::moved(Place::of(window, cx), cx));
        Self { root, demo, _moved }
    }
}
impl Render for Frame {
    fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        // GNOME on Wayland. Elsewhere the desktop has a border that can be pulled.
        let bare = matches!(window.window_decorations(), Decorations::Client { .. });
        let free = !window.is_maximized() && !window.is_fullscreen();
        div()
            .relative()
            .size_full()
            .child(self.root.clone())
            .when(self.demo, |d| d.child(sign()))
            .when(bare && free, |d| {
                let line = div().absolute().inset_0().border_1().border_color(LINE);
                d.child(line)
                    .children(edges(window.viewport_size()).map(|(edge, at)| handle(edge, at)))
            })
    }
}
/// Below the logo, where no page has anything.
fn sign() -> impl IntoElement {
    div()
        .absolute()
        .top(TOP)
        .left(RAIL_SIDE)
        .body()
        .strong()
        .px(px(8.0))
        .rounded(px(5.0))
        .bg(AMBER)
        .text_color(INK)
        .child("Demo")
}

/// Where the mouse takes hold of a side or a corner.
fn edges(window: Size<Pixels>) -> [(ResizeEdge, Bounds<Pixels>); 8] {
    const WIDE: Pixels = px(5.0);
    /// Smaller than the space around everything that can be pressed.
    const CORNER: Pixels = px(14.0);
    let (zero, right, bottom) = (px(0.0), window.width - CORNER, window.height - CORNER);
    let (across, down) = (size(right - CORNER, WIDE), size(WIDE, bottom - CORNER));
    let corner = size(CORNER, CORNER);
    [
        (ResizeEdge::Top, Bounds::new(point(CORNER, zero), across)),
        (ResizeEdge::Bottom, Bounds::new(point(CORNER, window.height - WIDE), across)),
        (ResizeEdge::Left, Bounds::new(point(zero, CORNER), down)),
        (ResizeEdge::Right, Bounds::new(point(window.width - WIDE, CORNER), down)),
        (ResizeEdge::TopLeft, Bounds::new(point(zero, zero), corner)),
        (ResizeEdge::TopRight, Bounds::new(point(right, zero), corner)),
        (ResizeEdge::BottomLeft, Bounds::new(point(zero, bottom), corner)),
        (ResizeEdge::BottomRight, Bounds::new(point(right, bottom), corner)),
    ]
}
fn handle(edge: ResizeEdge, at: Bounds<Pixels>) -> impl IntoElement {
    let area = div()
        .absolute()
        .occlude()
        .left(at.left())
        .top(at.top())
        .w(at.size.width)
        .h(at.size.height)
        .on_mouse_down(MouseButton::Left, move |_, window, _| window.start_window_resize(edge));
    match edge {
        ResizeEdge::Top | ResizeEdge::Bottom => area.cursor_ns_resize(),
        ResizeEdge::Left | ResizeEdge::Right => area.cursor_ew_resize(),
        ResizeEdge::TopLeft | ResizeEdge::BottomRight => area.cursor_nwse_resize(),
        ResizeEdge::TopRight | ResizeEdge::BottomLeft => area.cursor_nesw_resize(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32, y: f32) -> Vec<ResizeEdge> {
        let here = edges(size(px(860.0), px(580.0)))
            .into_iter()
            .filter(|(_, b)| b.contains(&point(px(x), px(y))));
        here.map(|(edge, _)| edge).collect()
    }
    #[test]
    fn each_side_and_each_corner_can_be_pulled() {
        for (x, y, edge) in [
            (400.0, 1.0, ResizeEdge::Top),
            (400.0, 579.0, ResizeEdge::Bottom),
            (1.0, 300.0, ResizeEdge::Left),
            (859.0, 300.0, ResizeEdge::Right),
            (2.0, 9.0, ResizeEdge::TopLeft),
            (850.0, 2.0, ResizeEdge::TopRight),
            (9.0, 570.0, ResizeEdge::BottomLeft),
            (858.0, 578.0, ResizeEdge::BottomRight),
        ] {
            assert_eq!(at(x, y), [edge], "{x}, {y}");
        }
    }
    #[test]
    fn nothing_that_can_be_pressed_lies_under_an_edge() {
        // The first window button, the big button, Settings, and the middle of the title bar.
        for (x, y) in [(20.0, 20.0), (20.0, 550.0), (832.0, 26.0), (400.0, 26.0)] {
            assert_eq!(at(x, y), [], "{x}, {y}");
        }
    }
}
