//! The stop. It still costs money until the provider confirms.
use super::steps;
use crate::parts::{angled_bar, note};
use crate::theme::AMBER;
use gpui::{App, Div, ParentElement, Styled, Window, div, prelude::FluentBuilder, px};
use icepick_view::StoppingView;

pub(super) fn page(v: &StoppingView, window: &mut Window, cx: &mut App) -> Div {
    let progress = steps::overall_progress(&v.steps).max(0.18);
    div()
        .flex()
        .flex_col()
        .flex_none()
        .child(steps::timer(&v.timer))
        .child(
            div().mt(px(14.0)).child(
                angled_bar("stopping-progress", "Stopping GPU")
                    .segments(40)
                    .height(20.0)
                    .value(progress)
                    .color(AMBER)
                    .running(true),
            ),
        )
        .when(!v.note.is_empty(), |d| {
            d.child(div().mt(px(14.0)).child(note(v.note.clone())))
        })
        .child(steps::list(&v.steps, true, window, cx).mt(px(14.0)))
}
