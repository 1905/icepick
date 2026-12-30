use super::press::{Click, Press};
use crate::theme::*;
use gpui::{
    App, ClickEvent, ElementId, InteractiveElement, IntoElement, ParentElement, RenderOnce, Role, SharedString,
    StatefulInteractiveElement, Styled, Window, prelude::FluentBuilder, px,
};

/// The name of one page beside the names of the others.
#[derive(IntoElement)]
pub struct Tab {
    id: ElementId,
    label: SharedString,
    /// This page is open.
    current: bool,
    on_click: Option<Click>,
}
pub fn tab(id: impl Into<ElementId>, label: impl Into<SharedString>, current: bool) -> Tab {
    Tab {
        id: id.into(),
        label: label.into(),
        current,
        on_click: None,
    }
}
impl Tab {
    pub fn on_click(mut self, f: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static) -> Self {
        self.on_click = Some(Box::new(f));
        self
    }
}
impl RenderOnce for Tab {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let press = Press {
            id: self.id,
            name: self.label.clone(),
            role: Role::Tab,
            radius: px(7.0),
            focus: None,
            ring: false,
            on_click: self.on_click,
        };
        press
            .build(window, cx)
            .aria_selected(self.current)
            .flex_none()
            .px(px(11.0))
            .py(px(5.0))
            .rounded(px(7.0))
            .border_1()
            .whitespace_nowrap()
            .map(|d| {
                if self.current {
                    d.bg(ICE.alpha(0.12)).border_color(ICE.alpha(0.32)).text_color(ICE).strong()
                } else {
                    d.border_color(CLEAR)
                        .medium()
                        .text_color(FOG)
                        .hover(|s| s.bg(RAISED.alpha(0.6)).text_color(PAPER))
                }
            })
            .child(self.label)
    }
}
