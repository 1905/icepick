//! Surfaces and small signs that do nothing.
use crate::theme::{self, *};
use gpui::{AnyElement, Div, IntoElement, ParentElement, Rgba, SharedString, Styled, div, prelude::FluentBuilder, px};
use icepick_model::Provider;

/// A raised surface, for a tile or for one provider.
pub fn card() -> Div {
    div()
        .bg(RAISED)
        .border_1()
        .border_color(LINE)
        .rounded(px(10.0))
        .px(px(16.0))
        .py(px(13.0))
}
/// A raised surface with one [`item`] below the other and lines between them.
pub fn item_list(items: impl IntoIterator<Item = AnyElement>) -> Div {
    let lines = items.into_iter().enumerate();
    div()
        .bg(RAISED)
        .border_1()
        .border_color(LINE)
        .rounded(px(10.0))
        // The line lies on the item: it takes no space of its own.
        .children(lines.map(|(i, item)| {
            div()
                .relative()
                .child(item)
                .when(i > 0, |d| d.child(div().absolute().top_0().w_full().h(px(1.0)).bg(LINE)))
        }))
}
/// Name and quiet line on the left. Controls come as children, on the right.
pub fn item(name: impl Into<SharedString>, line: impl IntoElement) -> Div {
    let text = div()
        .flex_1()
        .min_w_0()
        .child(div().strong().text_size(px(14.0)).one_line().child(name.into()))
        .child(div().sub().child(line));
    div()
        .flex()
        .items_center()
        .gap(px(12.0))
        .min_h(px(58.0))
        .py(px(8.0))
        .pl(px(16.0))
        .pr(px(12.0))
        .child(text)
}
/// One fact on a page: what it is on the left, `side` wide, then the value. A line is above it.
pub fn line_row(label: impl Into<SharedString>, side: f32, value: impl IntoElement) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(14.0))
        .min_h(px(40.0))
        .border_t_1()
        .border_color(LINE)
        .child(div().w(px(side)).flex_none().text_color(FOG).child(label.into()))
        .child(div().flex_1().one_line().child(value))
}
/// Something the user should read before going on.
pub fn note(text: impl Into<SharedString>) -> Div {
    div()
        .px(px(14.0))
        .py(px(10.0))
        .rounded(px(7.0))
        .bg(AMBER.alpha(0.09))
        .border_1()
        .border_color(AMBER.alpha(0.33))
        .text_color(AMBER)
        .child(text.into())
}
/// The first letter of the provider on its color.
pub fn badge(p: Provider) -> Div {
    div()
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .size(px(30.0))
        .rounded(px(8.0))
        .bg(theme::provider(p))
        .text_color(INK)
        .text_size(px(14.0))
        .strong()
        .child(SharedString::from(p.name()[..1].to_owned()))
}
pub fn provider_name(p: Provider) -> Div {
    div().strong().text_color(theme::provider(p)).child(p.name())
}
/// "Best pick"
pub fn tag(text: impl Into<SharedString>) -> Div {
    small_tag(text, ICE, INK)
}
/// "Can be taken away"
pub fn tag_quiet(text: impl Into<SharedString>) -> Div {
    small_tag(text, AMBER.alpha(0.17), AMBER)
}
/// "$0.99 download fee": something that costs more than it seems.
pub fn tag_red(text: impl Into<SharedString>) -> Div {
    small_tag(text, RED, INK)
}
fn small_tag(text: impl Into<SharedString>, surface: Rgba, color: Rgba) -> Div {
    div()
        .flex_none()
        .px(px(6.5))
        .py(px(1.0))
        .rounded(px(5.0))
        .bg(surface)
        .text_color(color)
        .text_size(px(11.0))
        .line_height(px(15.0))
        .strong()
        .child(text.into())
}
/// Before "Writing" or "Idle for 0:14". Full while the GPU works.
pub fn state_dot(busy: bool) -> Div {
    div().flex_none().size(px(9.0)).rounded_full().border_2().map(|d| {
        if busy {
            d.bg(ICE).border_color(ICE)
        } else {
            d.border_color(FOG)
        }
    })
}
