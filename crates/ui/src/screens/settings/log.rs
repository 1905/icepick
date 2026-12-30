use crate::parts::{ScrollArea, button, copy_button, said, scroll_area, words};
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    AnyElement, Div, InteractiveElement, IntoElement, ParentElement, Role, ScrollHandle, StatefulInteractiveElement, Styled, div,
    prelude::FluentBuilder, px,
};
use icepick_view::LogView;

pub(super) fn page(root: &Root, scroll: &ScrollHandle) -> AnyElement {
    let view = LogView::of(&root.snapshot, root.now());
    let pod = (!view.pod.0.is_empty()).then(|| {
        div()
            .id("pod")
            .role(Role::Label)
            .aria_label(view.pod.to_string())
            .one_line()
            .text_color(FOG)
            .child(words(&view.pod))
    });
    let copy_all = (!view.lines.is_empty()).then(|| {
        let all = view.lines.join("\n");
        copy_button("copy-log", "Copy all logs", move |_| all.clone()).label(view.copy_all)
    });
    let open_folder = root.hooks.log_path().map(|path| {
        let hooks = root.hooks.clone();
        button("open-log-folder", view.open_folder).on_click(move |_, _, cx| hooks.open_path(&path, cx))
    });
    let actions = div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(6.0))
        .children(copy_all)
        .children(open_folder);
    let head = div()
        .flex()
        .flex_none()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .mt(px(8.0))
        .min_h(px(32.0))
        .child(
            div()
                .flex()
                .flex_1()
                .min_w_0()
                .items_baseline()
                .gap(px(10.0))
                .child(div().flex_none().title().child(view.title))
                .children(pod),
        )
        .child(actions);
    let page = div().flex().flex_col().flex_1().min_h_0().child(head);
    if view.lines.is_empty() {
        let text = div().mt(px(8.0)).text_size(px(14.0)).line_height(px(21.0)).text_color(SOFT);
        return page.child(text.child(said("empty", view.empty))).into_any_element();
    }
    page.child(frame(&view.lines, Some(scroll)).mt(px(14.0))).into_any_element()
}
/// As high as its lines. If the window is too low for them, it scrolls.
pub(in crate::screens) fn frame(lines: &[String], scroll: Option<&ScrollHandle>) -> Div {
    let line = |(i, text): (usize, &String)| {
        let line = div().id(i).role(Role::Label).aria_label(text.clone());
        line.child(text.clone())
    };
    let lines = div().px(px(14.0)).py(px(12.0)).children(lines.iter().enumerate().map(line));
    div()
        .flex()
        .flex_col()
        .min_h_0()
        .rounded(px(6.0))
        .border_1()
        .border_color(LINE)
        .bg(CANVAS)
        .mono()
        .text_size(px(12.0))
        .line_height(px(21.0))
        .text_color(SOFT)
        .child(scroll_area("log", lines).fit().when_some(scroll, ScrollArea::handle))
}
