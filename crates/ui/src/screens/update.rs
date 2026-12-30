//! The line about a newer Icepick, which is on every page, and the sheet that says what is new.
use crate::parts::{self, button, link, said, scroll_area};
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    AppContext, Context, Div, FocusHandle, InteractiveElement, IntoElement, ParentElement, Render, Role, SharedString,
    StatefulInteractiveElement, Styled, WeakEntity, Window, div, prelude::FluentBuilder, px,
};
use icepick_view::update::{Do, NewsView, UpdateView};

pub(super) fn notice(root: &Root, cx: &mut Context<Root>) -> Option<Div> {
    let update = root.hooks.update()?;
    let v = UpdateView::of(&update, &root.snapshot);
    let news = NewsView::of(&update);
    let read = (!news.lines.is_empty())
        .then(|| link("news", v.news).on_click(cx.listener(move |root, _, window, cx| root.read_news(news.clone(), window, cx))));
    let page = update.page;
    let act = v.button.map(|(label, what)| {
        let page = page.clone();
        button("update", label).on_click(cx.listener(move |root, _, _, cx| match what {
            Do::Download => {
                root.hooks.open_link(&page, cx);
                root.hooks.close_update(cx);
            }
            Do::Install => root.hooks.install_update(cx),
            Do::Restart => root.hooks.restart_to_update(cx),
        }))
    });
    let close = v.close.map(|label| {
        let close = cx.listener(|root, _: &gpui::ClickEvent, _, cx| root.hooks.close_update(cx));
        button("close-update", label).on_click(close)
    });
    let title = div()
        .flex()
        .items_center()
        .gap(px(10.0))
        .child(div().strong().child(said("update", v.title)))
        .children(read);
    let words = div().flex_1().min_w_0().child(title).when(!v.line.is_empty(), |d| {
        d.child(div().sub().child(said("update-line", v.line)))
    });
    Some(
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(10.0))
            .min_h(px(44.0))
            .mb(px(8.0))
            .pl(px(14.0))
            .pr(px(8.0))
            .py(px(6.0))
            .rounded(px(9.0))
            .border_1()
            .border_color(LINE)
            .bg(RAISED)
            .child(words)
            .children(act)
            .children(close),
    )
}

/// What is new. It can be long, so it scrolls.
struct News {
    root: WeakEntity<Root>,
    over: FocusHandle,
    close: FocusHandle,
    view: NewsView,
}
impl Root {
    fn read_news(&mut self, view: NewsView, window: &mut Window, cx: &mut Context<Self>) {
        let (root, over, close) = (cx.weak_entity(), self.over_focus().clone(), cx.focus_handle());
        let first = close.clone();
        let news = cx.new(|_| News { root, over, close, view });
        self.open_sheet(news.into(), &first, window, cx);
    }
    /// There is news about a newer Icepick, or no more.
    pub fn update_changed(&mut self, cx: &mut Context<Self>) {
        cx.notify();
    }
}
impl Render for News {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let line = |(i, text): (usize, &String)| {
            let text = SharedString::from(text.clone());
            div().id(i).role(Role::Label).aria_label(text.clone()).child(text)
        };
        let lines = self.view.lines.iter().enumerate().map(line);
        let text = div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .pr(px(14.0))
            .text_color(SOFT)
            .children(lines);
        let close = button("close", self.view.close)
            .tall()
            .focus(&self.close)
            .ring()
            .on_click(cx.listener(|news, _, window, cx| {
                news.root.update(cx, |root, cx| root.close_sheet(window, cx)).ok();
            }));
        let content = div()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .mt(px(12.0))
                    .max_h(px(300.0))
                    .child(scroll_area("news", text).fit()),
            )
            .child(div().flex().mt(px(18.0)).child(close));
        parts::sheet(&self.over, self.view.title.clone(), content)
    }
}
