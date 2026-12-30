//! The window has no title bar of the system: the top of both sides moves it.
use crate::shell::Hooks;
use crate::theme::*;
use gpui::{
    AnyElement, App, Decorations, Div, ElementId, InteractiveElement, IntoElement, MouseButton, MouseDownEvent, ParentElement,
    Role, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};
use std::{cell::Cell, rc::Rc};

/// 52 px high. Pull it to move the window, click it twice to zoom.
pub fn title_bar(id: impl Into<ElementId>, window: &mut Window, cx: &mut App) -> Stateful<Div> {
    let id = id.into();
    let held = window.use_keyed_state((id.clone(), "held"), cx, |_, _| Rc::new(Cell::new(false)));
    let held = held.read(cx).clone();
    let (moved, up, away) = (held.clone(), held.clone(), held.clone());
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .h(TOP)
        .on_mouse_down(MouseButton::Left, move |e: &MouseDownEvent, window, _| {
            held.set(e.click_count == 1);
            if e.click_count == 2 {
                if cfg!(target_os = "macos") {
                    window.titlebar_double_click();
                } else {
                    window.zoom_window();
                }
            }
        })
        .on_mouse_move(move |_, window, _| {
            if moved.replace(false) {
                window.start_window_move();
            }
        })
        .on_mouse_up(MouseButton::Left, move |_, _, _| up.set(false))
        .on_mouse_up_out(MouseButton::Left, move |_, _, _| away.set(false))
}

/// The space for the three buttons of a Mac. Where the desktop draws none (GNOME on Wayland), they are ours.
pub fn window_buttons(hooks: &Rc<dyn Hooks>, slim: bool, window: &Window) -> Option<AnyElement> {
    if cfg!(target_os = "macos") {
        let place = if slim { px(48.0) } else { px(72.0) };
        return Some(div().flex_none().w(place).into_any_element());
    }
    if window.window_decorations() == Decorations::Server {
        return None;
    }
    let hooks = hooks.clone();
    let dot = |id: &'static str, color| {
        div()
            .id(id)
            .role(Role::Button)
            .aria_label(id)
            .size(px(12.0))
            .rounded_full()
            .bg(hex(color))
    };
    let (width, gap) = if slim { (px(48.0), px(6.0)) } else { (px(52.0), px(8.0)) };
    let buttons = div()
        .flex()
        .flex_none()
        .w(width)
        .gap(gap)
        .child(dot("Close", 0xff5f57).on_click(move |_, window, cx| hooks.close(window, cx)))
        .child(dot("Minimize", 0xfebc2e).on_click(|_, window, _| window.minimize_window()))
        .child(dot("Zoom", 0x28c840).on_click(|_, window, _| window.zoom_window()));
    Some(buttons.into_any_element())
}
