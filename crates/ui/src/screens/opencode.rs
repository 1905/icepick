//! Sheet for naming, configuring, and launching OpenCode (Desktop & CLI) with Icepick.
use crate::icon::{Icon, icon};
use crate::parts::{self, InputEvent, Look, TextInput, button, copy_button, link, said, scroll_area, words};
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    AppContext, ClickEvent, Context, Div, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement, ParentElement, Render,
    Role, SharedString, StatefulInteractiveElement, Styled, Subscription, WeakEntity, Window, div, prelude::FluentBuilder, px,
};
use icepick_view::{
    OpenCodeView,
    opencode::{DesktopAction, effective_name},
};

pub struct OpenCodeSheet {
    root: WeakEntity<Root>,
    over: FocusHandle,
    name: Entity<TextInput>,
    saved: bool,
    _typing: Subscription,
}

impl Root {
    /// Opens the OpenCode setup and guide sheet.
    pub fn open_opencode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.close_pickers(cx);
        let initial = effective_name(&self.snapshot.settings.opencode_name);
        let (root, over) = (cx.weak_entity(), self.over_focus().clone());
        let name = cx.new(|cx| {
            let mut input = TextInput::new("Name in OpenCode", cx).placeholder(icepick_model::EDITION.name);
            input.set_text(initial, cx);
            input
        });
        let first = name.focus_handle(cx);
        let sheet = cx.new(|cx| OpenCodeSheet {
            _typing: cx.subscribe_in(&name, window, OpenCodeSheet::typed),
            root,
            over,
            name,
            saved: false,
        });
        self.open_sheet(sheet.into(), &first, window, cx);
    }
}

impl OpenCodeSheet {
    fn typed(&mut self, _: &Entity<TextInput>, event: &InputEvent, _: &mut Window, cx: &mut Context<Self>) {
        match event {
            InputEvent::Changed => {
                self.saved = false;
                cx.notify();
            }
            InputEvent::Pasted => {}
            InputEvent::Enter => self.save(cx),
        }
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        let trimmed = self.name.read(cx).text().trim().to_owned();
        self.saved = true;
        self.root.update(cx, |root, cx| root.setup_opencode(trimmed, cx)).ok();
        cx.notify();
    }

    fn close(&self, window: &mut Window, cx: &mut Context<Self>) {
        self.root.update(cx, |root, cx| root.close_sheet(window, cx)).ok();
    }

    fn name_section(&self, view: &OpenCodeView, cx: &mut Context<Self>) -> Div {
        let chip_label = format!("{} · {}", view.shown_name, view.preview_model);
        let chip = div()
            .id("opencode-preview")
            .role(Role::Label)
            .aria_label(chip_label)
            .flex()
            .flex_none()
            .items_center()
            .gap(px(5.0))
            .max_w(px(230.0))
            .px(px(8.0))
            .py(px(2.0))
            .rounded(px(5.0))
            .bg(CANVAS)
            .border_1()
            .border_color(LINE)
            .text_size(px(11.5))
            .line_height(px(15.0))
            .child(div().flex_none().size(px(5.0)).rounded_full().bg(ICE))
            .child(div().one_line().medium().text_color(PAPER).child(view.shown_name.clone()))
            .child(div().flex_none().text_color(FOG).child("·"))
            .child(
                div()
                    .flex_none()
                    .mono()
                    .text_size(px(11.0))
                    .text_color(FOG)
                    .child(view.preview_model),
            );
        let head = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .mb(px(6.0))
            .child(div().text_color(SOFT).child(view.name_label))
            .child(chip);
        let save = button("save-opencode", view.save_label)
            .tall()
            .look(if view.saved { Look::Quiet } else { Look::Go })
            .when(view.saved, |b| b.icon(Icon::Check))
            .on_click(cx.listener(|sheet, _: &ClickEvent, _, cx| sheet.save(cx)));
        let row = div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .child(div().flex_1().min_w_0().child(self.name.clone()))
            .child(save);
        div().child(head).child(row)
    }

    fn guide_card(&self, view: &OpenCodeView, desktop_path: Option<std::path::PathBuf>, cx: &mut Context<Self>) -> Div {
        let picker_cue = div()
            .px(px(12.0))
            .py(px(9.0))
            .bg(CANVAS)
            .border_b_1()
            .border_color(LINE)
            .child(
                div()
                    .text_size(px(11.5))
                    .line_height(px(15.0))
                    .text_color(FOG.alpha(0.55))
                    .child("Ask anything…"),
            )
            .child(
                div()
                    .mt(px(6.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .h(px(25.0))
                            .max_w(px(300.0))
                            .px(px(9.0))
                            .rounded(px(6.0))
                            .bg(PICKED)
                            .border_1()
                            .border_color(ICE.alpha(0.55))
                            .child(div().flex_none().size(px(6.0)).rounded_full().bg(ICE))
                            .child(
                                div()
                                    .one_line()
                                    .strong()
                                    .text_size(px(12.0))
                                    .text_color(PAPER)
                                    .child(SharedString::from(view.shown_name.clone())),
                            )
                            .child(
                                div()
                                    .flex_none()
                                    .mono()
                                    .text_size(px(11.0))
                                    .text_color(FOG)
                                    .child(view.preview_model),
                            )
                            .child(icon(Icon::Open, 9.0, ICE)),
                    )
                    .child(
                        div()
                            .flex_none()
                            .text_size(px(11.0))
                            .medium()
                            .text_color(ICE.alpha(0.85))
                            .child("Model selector"),
                    ),
            );

        let desktop_action = match view.desktop_action {
            DesktopAction::Open(label) => desktop_path.map(|path| {
                let open = cx.listener(move |sheet, _: &ClickEvent, _, cx| {
                    sheet.root.update(cx, |root, cx| root.hooks.open_path(&path, cx)).ok();
                });
                button("sheet-open-opencode", label).on_click(open).into_any_element()
            }),
            DesktopAction::Get(label, url) => {
                let get = cx.listener(move |sheet, _: &ClickEvent, _, cx| {
                    sheet.root.update(cx, |root, cx| root.hooks.open_link(url, cx)).ok();
                });
                Some(link("get-opencode", label).on_click(get).into_any_element())
            }
        };
        let desktop_row = div()
            .flex()
            .items_center()
            .gap(px(10.0))
            .px(px(12.0))
            .py(px(9.0))
            .border_b_1()
            .border_color(LINE)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .strong()
                            .text_size(px(13.0))
                            .line_height(px(18.0))
                            .child(view.desktop_title),
                    )
                    .child(
                        div()
                            .id("desktop-cue")
                            .role(Role::Label)
                            .aria_label(view.desktop_cue.to_string())
                            .mt(px(2.0))
                            .text_size(px(12.0))
                            .line_height(px(16.5))
                            .text_color(FOG)
                            .child(words(&view.desktop_cue)),
                    ),
            )
            .children(desktop_action);

        let cmd_text = view.cli_command.clone();
        let copy_cli = copy_button("copy-cli", "Copy OpenCode CLI command", move |_| cmd_text.clone());
        let cli_row = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .px(px(12.0))
            .py(px(9.0))
            .child(div().strong().text_size(px(13.0)).line_height(px(18.0)).child(view.cli_title))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .pl(px(10.0))
                    .pr(px(4.0))
                    .py(px(3.0))
                    .rounded(px(6.0))
                    .bg(CANVAS)
                    .border_1()
                    .border_color(LINE)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .mono()
                            .text_size(px(12.0))
                            .one_line()
                            .text_color(PAPER)
                            .child(said("cli-command", view.cli_command.clone())),
                    )
                    .child(copy_cli),
            )
            .child(
                div()
                    .id("cli-cue")
                    .role(Role::Label)
                    .aria_label(view.cli_cue.to_string())
                    .text_size(px(12.0))
                    .line_height(px(16.5))
                    .text_color(FOG)
                    .child(words(&view.cli_cue)),
            );

        div()
            .mt(px(12.0))
            .rounded(px(10.0))
            .border_1()
            .border_color(LINE)
            .bg(WINDOW)
            .overflow_hidden()
            .child(picker_cue)
            .child(desktop_row)
            .child(cli_row)
    }
}

impl Render for OpenCodeSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(root) = self.root.upgrade() else {
            return div().into_any_element();
        };
        let app = root.read(cx).hooks.opencode_app();
        let view = OpenCodeView::of(self.name.read(cx).text(), app.desktop.is_some(), self.saved);
        let body = div()
            .flex()
            .flex_col()
            .px(px(6.0))
            .py(px(4.0))
            .child(self.name_section(&view, cx))
            .child(self.guide_card(&view, app.desktop, cx));
        let close = button("close-opencode", view.close)
            .tall()
            .on_click(cx.listener(|sheet, _: &ClickEvent, window, cx| sheet.close(window, cx)));
        let content = div()
            .mt(px(10.0))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .mx(px(-6.0))
                    .max_h(px(444.0))
                    .child(scroll_area("opencode-body", body).fit()),
            )
            .child(div().flex().mt(px(12.0)).child(close));
        parts::wide_sheet(&self.over, view.title, 500.0, content)
    }
}
