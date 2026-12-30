use super::button::{Button, Look, button, icon_button};
use super::press::OnPick;
use crate::icon::Icon;
use crate::theme::{FOG, Type};
use gpui::{
    App, ClipboardItem, Div, ElementId, IntoElement, ParentElement, RenderOnce, SharedString, Styled, Task, Window, div, px,
};
use std::{rc::Rc, time::Duration};

/// Copies a text and says "Copied" for a moment. If there is no text it copies nothing, and says that.
#[derive(IntoElement)]
pub struct CopyButton {
    id: ElementId,
    label: SharedString,
    name: SharedString,
    look: Look,
    icon_only: bool,
    text: Rc<dyn Fn(&App) -> String>,
    on_copied: Option<OnPick<()>>,
}
/// `text` is asked only when somebody presses the button, so that no key waits in the window.
pub fn copy_button(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    text: impl Fn(&App) -> String + 'static,
) -> CopyButton {
    CopyButton {
        id: id.into(),
        label: "Copy".into(),
        name: name.into(),
        look: Look::Quiet,
        icon_only: false,
        text: Rc::new(text),
        on_copied: None,
    }
}
impl CopyButton {
    pub fn label(mut self, label: impl Into<SharedString>) -> Self {
        self.label = label.into();
        self
    }
    pub fn look(mut self, look: Look) -> Self {
        self.look = look;
        self
    }
    /// Compact square copy icon button (switches to a checkmark briefly after copying).
    pub fn icon_only(mut self) -> Self {
        self.icon_only = true;
        self
    }
    /// The text is in the clipboard.
    pub fn on_copied(mut self, f: impl Fn((), &mut Window, &mut App) + 'static) -> Self {
        self.on_copied = Some(Rc::new(f));
        self
    }
}
/// Runs while the button says what happened: was there a text to copy?
#[derive(Default)]
struct Copied(Option<(bool, Task<()>)>);

impl RenderOnce for CopyButton {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let copied = window.use_keyed_state(ElementId::from((self.id.clone(), "copied")), cx, |_, _| Copied::default());
        let done_ok = copied.read(cx).0.as_ref().is_some_and(|(done, _)| *done);
        let said = copied
            .read(cx)
            .0
            .as_ref()
            .map(|(done, _)| if *done { "Copied" } else { "Not copied" });
        let label = said.map_or(self.label, Into::into);
        let name = if said.is_some() { label.clone() } else { self.name };
        let copy = move |_: &_, window: &mut Window, cx: &mut App| {
            let text = (self.text)(cx);
            let done = !text.is_empty();
            if done {
                cx.write_to_clipboard(ClipboardItem::new_string(text));
                if let Some(f) = &self.on_copied {
                    f((), window, cx);
                }
            }
            copied.update(cx, |copied, cx| {
                let end = cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(Duration::from_millis(1800)).await;
                    this.update(cx, |this, cx| {
                        this.0 = None;
                        cx.notify();
                    })
                    .ok();
                });
                copied.0 = Some((done, end));
                cx.notify();
            });
        };
        let button: Button = if self.icon_only {
            let glyph = if done_ok { Icon::Check } else { Icon::Copy };
            icon_button(self.id, glyph, name).on_click(copy)
        } else {
            button(self.id, label).name(name).look(self.look).on_click(copy)
        };
        button
    }
}
/// Address or key: what it is, the text, and a button. `shown` can be shorter than what is copied.
pub fn copy_row(label: impl Into<SharedString>, shown: impl Into<SharedString>, copy: CopyButton) -> Div {
    super::line_row(label, 72.0, div().mono().one_line().child(shown.into())).child(copy)
}
/// Compact row for use inside an [`item_list`](super::item_list) card.
pub fn copy_card_row(label: impl Into<SharedString>, shown: impl Into<SharedString>, copy: CopyButton) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(12.0))
        .h(px(42.0))
        .pl(px(14.0))
        .pr(px(10.0))
        .child(div().w(px(72.0)).flex_none().text_color(FOG).child(label.into()))
        .child(div().flex_1().mono().one_line().child(shown.into()))
        .child(copy)
}
