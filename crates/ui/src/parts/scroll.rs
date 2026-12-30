use super::progress::paint_line;
use crate::theme::*;
use gpui::{
    AnyElement, App, Bounds, ElementId, InteractiveElement, IntoElement, ParentElement, Pixels, RenderOnce, ScrollHandle,
    StatefulInteractiveElement, Styled, Window, canvas, div, fill, point, prelude::FluentBuilder, px, size,
};

/// A page that can be longer than the window. A line at the top or at the bottom and a thin bar show that there is more.
/// The focus never leaves the visible part: what gets it by keyboard scrolls into view.
pub fn scroll_area(id: impl Into<ElementId>, content: impl IntoElement) -> ScrollArea {
    ScrollArea {
        id: id.into(),
        content: vec![content.into_any_element()],
        handle: None,
        fit: false,
        column_gutter: None,
    }
}
#[derive(IntoElement)]
pub struct ScrollArea {
    id: ElementId,
    content: Vec<AnyElement>,
    handle: Option<ScrollHandle>,
    fit: bool,
    column_gutter: Option<Pixels>,
}
impl ScrollArea {
    /// Shrink rows to their minimum heights before scrolling. Track each row so overflow stays reachable.
    pub(crate) fn column(id: impl Into<ElementId>, rows: impl IntoIterator<Item = impl IntoElement>, gutter: Pixels) -> Self {
        Self {
            id: id.into(),
            content: rows.into_iter().map(IntoElement::into_any_element).collect(),
            handle: None,
            fit: false,
            column_gutter: Some(gutter),
        }
    }
    /// Below the first content. `h_full` of each one is the height of the visible part.
    pub fn below(mut self, content: impl IntoElement) -> Self {
        self.content.push(content.into_any_element());
        self
    }
    /// To move the page from outside.
    pub fn handle(mut self, handle: &ScrollHandle) -> Self {
        self.handle = Some(handle.clone());
        self
    }
    /// Not higher than its content.
    pub fn fit(mut self) -> Self {
        self.fit = true;
        self
    }
}
impl RenderOnce for ScrollArea {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let own = window.use_keyed_state(ElementId::from((self.id.clone(), "scroll")), cx, |_, _| ScrollHandle::new());
        let handle = self.handle.unwrap_or_else(|| own.read(cx).clone());
        let page = div()
            .id(self.id)
            .map(|d| if self.fit { d.min_h_0() } else { d.size_full() })
            .when_some(self.column_gutter, |d, gutter| d.flex().flex_col().pr(gutter))
            .overflow_y_scroll()
            .track_scroll(&handle)
            .children(self.content);
        let edges = canvas(
            {
                let handle = handle.clone();
                move |_, window, _| follow_focus(&handle, window)
            },
            move |bounds, _, window, _| paint_edges(&handle, bounds, window),
        );
        div()
            .relative()
            .map(|d| if self.fit { d.flex().flex_col() } else { d.flex_1() })
            .min_h_0()
            .child(page)
            .child(edges.absolute().inset_0())
    }
}
/// A part inside got the focus and says where it is.
fn follow_focus(handle: &ScrollHandle, window: &mut Window) {
    let Some(part) = window.take_autoscroll() else { return };
    let offset = handle.offset();
    let to = visible_offset(offset.y, handle.bounds(), part, handle.max_offset().y);
    if to != offset.y {
        handle.set_offset(point(offset.x, to));
        window.request_animation_frame();
    }
}
/// The smallest move that shows all of `part`, with some space around it.
fn visible_offset(offset: Pixels, area: Bounds<Pixels>, part: Bounds<Pixels>, max: Pixels) -> Pixels {
    const SPACE: Pixels = px(12.0);
    let up = (area.top() + SPACE - part.top()).max(px(0.0));
    let down = (part.bottom() + SPACE - area.bottom()).max(px(0.0));
    let to = if up > px(0.0) { offset + up } else { offset - down };
    to.clamp(-max, px(0.0))
}
pub(super) fn paint_edges(handle: &ScrollHandle, area: Bounds<Pixels>, window: &mut Window) {
    let (scrolled, max) = (-handle.offset().y, handle.max_offset().y);
    if max < px(1.0) {
        return;
    }
    if scrolled > px(0.5) {
        paint_line(area.origin, area.size.width, LINE, window);
    }
    if scrolled < max - px(0.5) {
        paint_line(area.bottom_left() - point(px(0.0), px(1.0)), area.size.width, LINE, window);
    }
    let seen = area.size.height / (area.size.height + max);
    let length = (area.size.height * seen).max(px(24.0));
    let way = (area.size.height - length - px(8.0)) * (scrolled / max);
    let at = point(area.right() - px(7.0), area.top() + px(4.0) + way);
    window.paint_quad(fill(Bounds::new(at, size(px(4.0), length)), LINE).corner_radii(px(2.0)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrolls_no_more_than_needed() {
        let area = Bounds::new(point(px(0.0), px(100.0)), size(px(300.0), px(200.0)));
        let part = |y: f32| Bounds::new(point(px(0.0), px(y)), size(px(50.0), px(30.0)));
        let to = |y: f32| f32::from(visible_offset(px(-50.0), area, part(y), px(400.0)));
        assert_eq!(to(150.0), -50.0);
        assert_eq!(to(300.0), -92.0);
        assert_eq!(to(80.0), -18.0);
        assert_eq!((to(-500.0), to(5000.0)), (0.0, -400.0));
    }
}
