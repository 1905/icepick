//! Starting progress: live timer, V3 angled segmented progress bar, and step list.
use super::headline;
use crate::parts::{ScrollArea, StepState, angled_bar, note, step_row};
use crate::theme::*;
use gpui::{App, Div, IntoElement, ParentElement, SharedString, Styled, Window, div, prelude::FluentBuilder, px};
use icepick_view::{
    StepsView, Tone,
    steps::{self as view, DownloadView, StepRow, Timer},
};

/// `moving`: the GPU answers.
pub(super) fn page(v: &StepsView, moving: bool, window: &mut Window, cx: &mut App) -> Div {
    let progress = overall_progress(&v.steps);
    let gutter = px(12.0);
    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .child(timer(&v.timer))
        .child(
            div().mt(px(10.0)).child(
                angled_bar("starting-progress", "Starting progress")
                    .segments(40)
                    .height(20.0)
                    .value(progress)
                    .color(if v.timer.tone == Tone::Amber { AMBER } else { ICE })
                    .running(moving),
            ),
        )
        .when(!v.note.is_empty(), |d| {
            d.child(div().flex_none().mt(px(14.0)).child(note(v.note.clone())))
        })
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .mt(px(10.0))
                // Keep the scrollbar in the card padding, clear of the durations and download bar.
                .mr(-gutter)
                .child(ScrollArea::column(
                    "starting-steps",
                    rows(&v.steps, moving, window, cx),
                    gutter,
                )),
        )
}

pub(super) fn overall_progress(steps: &[StepRow]) -> f32 {
    if steps.is_empty() {
        return 0.0;
    }
    let done = steps.iter().filter(|s| s.state == view::StepState::Done).count() as f32;
    let active = steps
        .iter()
        .find(|s| s.state == view::StepState::Now)
        .and_then(|s| s.download.as_ref().map(|d| d.part))
        .unwrap_or(0.0);
    ((done + active) / steps.len() as f32).clamp(0.0, 1.0)
}

pub(super) fn timer(t: &Timer) -> Div {
    let color = if t.tone == Tone::Plain { SOFT } else { color(t.tone) };
    let state = div()
        .text_size(px(12.5))
        .text_color(color)
        .child(SharedString::from(t.state.clone()));
    headline(&t.big, PAPER, &t.unit, state)
}

pub(super) fn list(steps: &[StepRow], moving: bool, window: &mut Window, cx: &mut App) -> Div {
    div().children(rows(steps, moving, window, cx))
}

fn rows<'a>(
    steps: &'a [StepRow],
    moving: bool,
    window: &mut Window,
    cx: &mut App,
) -> impl Iterator<Item = crate::parts::StepRow> + use<'a> {
    let done = steps.iter().filter(|s| s.state == view::StepState::Done).count();
    // Only what gets done while the page is open draws its check.
    let before = *window.use_keyed_state("done", cx, |_, _| done).read(cx);
    steps.iter().enumerate().map(move |(i, step)| {
        let state = match step.state {
            view::StepState::Done if i >= before => StepState::JustDone,
            view::StepState::Done => StepState::Done,
            view::StepState::Now => StepState::Now { moving },
            view::StepState::Wait => StepState::Wait,
        };
        let right = SharedString::from(step.right.clone());
        let row = step_row(("step", i), state, step.name.clone());
        match &step.download {
            Some(d) => row
                .right(div().display(28.0).text_color(ICE).child(right))
                .more(download(d, moving)),
            None => row.right(right),
        }
    })
}

fn download(d: &DownloadView, moving: bool) -> impl IntoElement {
    let numbers = div()
        .flex()
        .justify_between()
        .text_color(SOFT)
        .text_size(px(12.0))
        .line_height(px(17.4))
        .child(SharedString::from(d.got.clone()))
        .child(SharedString::from(d.left.clone()));
    div()
        .flex()
        .flex_col()
        .gap(px(7.0))
        .child(
            angled_bar("download", "Download")
                .segments(32)
                .height(10.0)
                .value(d.part)
                .color(PRISM)
                .running(moving),
        )
        .child(numbers)
}
