//! First use: no provider is connected.
use super::settings::providers::cards;
use crate::parts::said;
use crate::shell::Root;
use crate::theme::*;
use gpui::{Context, Div, ParentElement, SharedString, Styled, div, px};
use icepick_view::SetupView;

pub(super) fn page(v: &SetupView, cx: &mut Context<Root>) -> Div {
    let badge = div()
        .flex_none()
        .px(px(8.0))
        .py(px(2.0))
        .rounded(px(5.0))
        .bg(ICE.alpha(0.12))
        .border_1()
        .border_color(ICE.alpha(0.30))
        .text_color(ICE)
        .text_size(px(11.5))
        .line_height(px(16.0))
        .strong()
        .child(said("models-badge", v.note_badge));
    let callout = div()
        .mt(px(16.0))
        .px(px(16.0))
        .py(px(13.0))
        .rounded(px(10.0))
        .bg(RAISED)
        .border_1()
        .border_color(ICE.alpha(0.24))
        .child(div().flex().items_center().child(badge))
        .child(
            div()
                .mt(px(8.0))
                .text_color(SOFT)
                .text_size(px(13.0))
                .line_height(px(19.0))
                .child(said("models-note", SharedString::from(v.note_text.clone()))),
        );
    div()
        .child(div().title().mt(px(11.0)).mb(px(17.0)).child(said("title", v.title)))
        .child(cards(v.cards.clone(), cx))
        .child(callout)
}
