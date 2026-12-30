//! What lies over the window: a sheet, a question, a tooltip, and floating picker backdrops.
use crate::theme::*;
use gpui::{
    AnyElement, AnyView, App, AppContext, BoxShadow, Div, ElementId, EntityId, FocusHandle, Global, InteractiveElement,
    IntoElement, MouseButton, ParentElement, Pixels, Render, Role, SharedString, Size, Stateful, StatefulInteractiveElement,
    Styled, Window, WindowId, anchored, black, deferred, div, point, px,
};
use std::rc::Rc;

struct PickerEntry {
    window: WindowId,
    id: EntityId,
    is_open: Box<dyn Fn(&App) -> bool>,
    close: Box<dyn Fn(&mut App)>,
}
/// Tracks open dropdown popups per window so shortcuts don't fire behind them and modals close them.
#[derive(Default)]
struct PickerRegistry(Vec<PickerEntry>);
impl Global for PickerRegistry {}

pub(crate) fn register_picker(
    window_id: WindowId,
    id: EntityId,
    open: bool,
    is_open: impl Fn(&App) -> bool + 'static,
    close: impl Fn(&mut App) + 'static,
    cx: &mut App,
) {
    let reg = cx.default_global::<PickerRegistry>();
    reg.0.retain(|e| !(e.window == window_id && e.id == id));
    if open {
        reg.0.push(PickerEntry {
            window: window_id,
            id,
            is_open: Box::new(is_open),
            close: Box::new(close),
        });
    }
}

pub(crate) fn has_open_picker(window_id: WindowId, cx: &App) -> bool {
    cx.try_global::<PickerRegistry>()
        .is_some_and(|reg| reg.0.iter().any(|e| e.window == window_id && (e.is_open)(cx)))
}

pub(crate) fn close_all_pickers(window_id: WindowId, cx: &mut App) {
    if !cx.has_global::<PickerRegistry>() {
        return;
    }
    let reg = cx.global_mut::<PickerRegistry>();
    let mut closing = Vec::new();
    let mut keep = Vec::new();
    for entry in reg.0.drain(..) {
        if entry.window == window_id {
            closing.push(entry.close);
        } else {
            keep.push(entry);
        }
    }
    reg.0 = keep;
    for close in closing {
        close(cx);
    }
}

/// Full-viewport transparent backdrop that intercepts outside clicks while a picker is open so underlying buttons
/// (like Start GPU) never fire accidentally. Painted below the popup (priority 1 vs 2) and well below modals (priority 10).
pub(super) fn dismiss_backdrop(
    id: ElementId,
    vp: Size<Pixels>,
    on_dismiss: impl Fn(&mut Window, &mut App) + 'static,
) -> AnyElement {
    let left = Rc::new(on_dismiss);
    let right = left.clone();
    deferred(
        anchored().position(point(px(0.0), px(0.0))).child(
            div()
                .id((id, "backdrop"))
                .w(vp.width)
                .h(vp.height)
                .occlude()
                .on_mouse_down(MouseButton::Left, move |_, window, cx| {
                    left(window, cx);
                    cx.stop_propagation();
                })
                .on_mouse_down(MouseButton::Right, move |_, window, cx| {
                    right(window, cx);
                    cx.stop_propagation();
                }),
        ),
    )
    .with_priority(1)
    .into_any_element()
}

/// Covers everything and catches the mouse. `focus` holds the keyboard: `Root` keeps Tab inside of it.
fn over(focus: &FocusHandle, role: Role, name: SharedString, width: f32, content: Div) -> AnyElement {
    deferred(
        div()
            .absolute()
            .inset_0()
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .bg(VEIL)
            .child(
                content
                    .id("over")
                    .role(role)
                    .aria_label(name)
                    .track_focus(focus)
                    .w(px(width))
                    .bg(RAISED)
                    .border_1()
                    .border_color(SHEET_EDGE)
                    .rounded(px(12.0))
                    .px(px(24.0))
                    .py(px(22.0))
                    .shadow(vec![shadow(px(20.0), px(50.0))]),
            ),
    )
    .with_priority(10)
    .into_any_element()
}
fn shadow(down: Pixels, blur: Pixels) -> BoxShadow {
    BoxShadow {
        offset: point(px(0.0), down),
        // CSS counts the blur twice as wide.
        ..BoxShadow::new(px(0.0), px(0.0), black()).blur_radius(blur / 2.0)
    }
}
/// A form of its own, 430 px wide.
pub fn sheet(focus: &FocusHandle, title: impl Into<SharedString>, content: impl IntoElement) -> AnyElement {
    wide_sheet(focus, title, 430.0, content)
}
/// A form of its own, with a chosen width.
pub fn wide_sheet(focus: &FocusHandle, title: impl Into<SharedString>, width: f32, content: impl IntoElement) -> AnyElement {
    let title = title.into();
    let content = div().child(div().title().child(title.clone())).child(content);
    over(focus, Role::Dialog, title, width, content)
}
/// A question with room for a third action. The safe answer is the last button and has the focus.
pub fn ask(
    focus: &FocusHandle,
    title: impl Into<SharedString>,
    text: impl Into<SharedString>,
    buttons: impl IntoIterator<Item = super::Button>,
) -> AnyElement {
    let (title, text) = (title.into(), text.into());
    let buttons = buttons.into_iter();
    let width = if buttons.size_hint().0 > 2 { 528.0 } else { 400.0 };
    let content = div()
        .child(div().title().child(title.clone()))
        .child(
            div()
                .mt(px(8.0))
                .mb(px(18.0))
                .text_color(SOFT)
                .child(super::said("question", text)),
        )
        .child(div().flex().flex_wrap().gap(px(8.0)).children(buttons));
    over(focus, Role::AlertDialog, title, width, content)
}

struct Tip(SharedString);
impl Render for Tip {
    fn render(&mut self, _: &mut Window, _: &mut gpui::Context<Self>) -> impl IntoElement {
        // The space is for the pointer.
        div().pt(px(6.0)).child(bubble().child(self.0.clone()))
    }
}
/// The light bubble of tooltips and charts.
pub(super) fn bubble() -> Div {
    div()
        .bg(PAPER)
        .text_color(INK)
        .rounded(px(5.0))
        .px(px(8.0))
        .py(px(3.0))
        .font_family(SANS)
        .text_size(px(12.0))
        .line_height(px(17.0))
        .medium()
        .whitespace_nowrap()
}
/// For `.tooltip(…)` of any element.
pub fn tooltip(text: impl Into<SharedString>) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    let text = text.into();
    move |_, cx| cx.new(|_| Tip(text.clone())).into()
}
/// A menu that floats over the page.
pub(super) fn floating(id: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .occlude()
        .bg(RAISED)
        .border_1()
        .border_color(SHEET_EDGE)
        .rounded(px(8.0))
        .p(px(4.0))
        .shadow(vec![shadow(px(8.0), px(24.0))])
}
