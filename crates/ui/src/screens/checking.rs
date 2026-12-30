//! After the launch: is a GPU of an earlier session still on?
use super::steps;
use crate::theme::*;
use gpui::{App, Div, ParentElement, Styled, Window, div, px};
use icepick_view::CheckingView;

pub(super) fn page(v: &CheckingView, window: &mut Window, cx: &mut App) -> Div {
    div()
        .child(div().mt(px(11.0)).mb(px(14.0)).title().child(v.title))
        .child(steps::list(&v.steps, true, window, cx))
}
