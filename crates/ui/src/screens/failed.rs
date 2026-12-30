//! What went wrong, what it means for the money, primary recovery/stop button, and the last lines of the log.
use super::dashboard::{end_notice, open_console, render_main_button};
use super::settings::log;
use crate::parts::{Look, button, copy_button, link, said, words};
use crate::shell::{Page, Root, Tab};
use crate::theme::*;
use gpui::{Context, Div, InteractiveElement, ParentElement, Role, StatefulInteractiveElement, Styled, div, px};
use icepick_view::{
    Act, FailedView, LogView,
    rail::{End, MainButton},
};

pub(super) fn page(v: &FailedView, action: Option<&MainButton>, end: &End, root: &Root, cx: &mut Context<Root>) -> Div {
    let terms = v.retry_terms.as_ref().map(|terms| {
        div()
            .id("failed-retry-terms")
            .role(Role::Status)
            .aria_label(terms.to_string())
            .flex_none()
            .mt(px(12.0))
            .px(px(12.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(CANVAS)
            .border_1()
            .border_color(LINE)
            .text_size(px(12.5))
            .line_height(px(18.0))
            .text_color(SOFT)
            .child(words(terms))
    });
    let primary = action.map(|btn| render_main_button("main", btn, cx));
    let choose = v.choose.clone().map(|(label, act)| {
        let look = if primary.is_some() || matches!(act, Act::Ask(_)) {
            Look::Quiet
        } else {
            Look::Go
        };
        let choose = cx.listener(move |root, _: &_, window, cx| root.act(act.clone(), window, cx));
        button("choose", label).hero().look(look).on_click(choose)
    });
    let actions = (primary.is_some() || choose.is_some()).then(|| {
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(10.0))
            .mt(px(14.0))
            .children(primary)
            .children(choose)
    });
    let extra_end = (!end.text.0.is_empty() && end.text.to_string().contains("Also running")
        || end.more.contains("Also running"))
    .then(|| end_notice(end))
    .flatten();
    let open_log = cx.listener(|root, _: &_, _, cx| root.go(Page::Settings(Tab::Log), cx));
    let full_log = LogView::of(&root.snapshot, root.now()).lines;
    let copy_log = (!full_log.is_empty()).then(|| {
        let text = full_log.join("\n");
        copy_button("copy-failed-log", "Copy log", move |_| text.clone()).label("Copy log")
    });
    div()
        .w_full()
        .flex()
        .flex_col()
        .min_h_0()
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .p(px(22.0))
        .child(div().title().child(v.title))
        .child(lead().mt(px(10.0)).child(words(&v.text)))
        .children(v.help.as_ref().map(|help| {
            div()
                .flex()
                .flex_none()
                .items_center()
                .gap(px(16.0))
                .mt(px(10.0))
                .child(open_console(help.provider, cx))
                .children(help.pod.as_deref().map(|id| {
                    div()
                        .flex()
                        .min_w_0()
                        .items_center()
                        .gap(px(8.0))
                        .child(div().flex_none().text_color(FOG).child("Pod ID"))
                        .child(pod_actions(id))
                }))
        }))
        .children(terms)
        .children(extra_end.map(|el| div().mt(px(10.0)).child(el)))
        .children(actions)
        .child(
            div()
                .flex()
                .flex_none()
                .items_center()
                .gap(px(12.0))
                .mt(px(18.0))
                .h(px(32.0))
                .child(div().flex_1().strong().text_size(px(14.0)).child(v.log_title))
                .child(link("open-log", v.open_log).on_click(open_log))
                .children(copy_log),
        )
        .child(log::frame(&v.log, None).mt(px(4.0)))
}
pub(super) fn pod_actions(id: &str) -> Div {
    let pod = id.to_owned();
    div()
        .flex()
        .min_w_0()
        .items_center()
        .gap(px(10.0))
        .child(div().min_w_0().mono().one_line().child(said("pod-id", pod.clone())))
        .child(copy_button("copy-pod-id", "Copy pod ID", move |_| pod.clone()).label("Copy pod ID"))
}

/// The text of a page with trouble.
pub(super) fn lead() -> Div {
    div()
        .flex_none()
        .max_w(px(620.0))
        .text_color(SOFT)
        .text_size(px(14.0))
        .line_height(px(21.0))
}
