//! Nobody has the session. What that means for the money, a way to try again, stop a paid GPU, and the last news with its time.
use crate::parts::{Look, button, line_row, words};
use crate::shell::Root;
use crate::theme::*;
use gpui::{Context, Div, InteractiveElement, ParentElement, Role, SharedString, StatefulInteractiveElement, Styled, div, px};
use icepick_view::LostView;

pub(super) fn page(v: &LostView, cx: &mut Context<Root>) -> Div {
    let again = v.again.clone().map(|(label, act)| {
        let again = cx.listener(move |root, _: &_, window, cx| root.act(act.clone(), window, cx));
        button("again", label).hero().look(Look::Go).on_click(again)
    });
    let stop = v.stop.clone().map(|btn| {
        let act = btn.act.clone();
        let look = if act.is_some() { Look::DangerOutline } else { Look::Quiet };
        let b = button("lost-stop", btn.label)
            .hero()
            .look(look)
            .disabled(act.is_none())
            .on_click(cx.listener(move |root, _: &_, window, cx| {
                root.press_action(act.clone(), window, cx);
            }));
        match btn.icon {
            Some(i) => b.icon(i.into()),
            None => b,
        }
    });
    let actions = (again.is_some() || stop.is_some()).then(|| {
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(10.0))
            .mt(px(16.0))
            .children(again)
            .children(stop)
    });
    let known = v.known.iter().map(|(name, value)| line_row(*name, 90.0, words(value)));
    div()
        .w_full()
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .p(px(22.0))
        .flex()
        .flex_col()
        // A screen reader says it at once.
        .child(div().id("lost").role(Role::Alert).aria_label(SharedString::from(format!(
            "{}. {}{}",
            v.title,
            v.text,
            v.warning.as_ref().map(ToString::to_string).unwrap_or_default()
        ))))
        .child(div().title().child(v.title))
        .child(super::failed::lead().mt(px(11.0)).child(words(&v.text)))
        .children(v.warning.as_ref().map(|warning| {
            div()
                .mt(px(12.0))
                .px(px(12.0))
                .py(px(10.0))
                .rounded(px(8.0))
                .bg(RED.alpha(0.10))
                .border_1()
                .border_color(RED.alpha(0.32))
                .text_size(px(13.0))
                .line_height(px(19.0))
                .text_color(hex(0xffafb4))
                .child(words(warning).strong_color(hex(0xffafb4)))
        }))
        .children(actions)
        .child(
            div()
                .mt(px(24.0))
                .mb(px(6.0))
                .heading()
                .child(SharedString::from(v.known_title.clone())),
        )
        .children(known)
        .children(v.help.as_ref().map(|help| {
            line_row(
                "Provider",
                90.0,
                div().flex().child(super::dashboard::open_console(help.provider, cx)),
            )
        }))
        .children(
            v.help
                .as_ref()
                .and_then(|help| help.pod.as_deref())
                .map(|id| line_row("Pod ID", 90.0, super::failed::pod_actions(id))),
        )
}
