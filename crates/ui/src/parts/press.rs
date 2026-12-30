//! What everything that can be pressed has in common: a name for screen readers, the focus and its ring, the keyboard.
use crate::theme::PAPER;
use gpui::{
    App, BorderStyle, Bounds, ClickEvent, Div, ElementId, FocusHandle, InteractiveElement, IntoElement, ParentElement, Pixels,
    Role, SharedString, Stateful, StatefulInteractiveElement, Styled, Window, canvas, div, outline, px,
};
use std::{cell::Cell, rc::Rc};

pub(crate) type Click = Box<dyn Fn(&ClickEvent, &mut Window, &mut App)>;
/// Gets the new value: an index, or on and off.
pub(crate) type OnPick<T> = Rc<dyn Fn(T, &mut Window, &mut App)>;

pub(crate) struct Press {
    pub id: ElementId,
    pub name: SharedString,
    pub role: Role,
    pub radius: Pixels,
    /// If somebody outside wants to move the focus here.
    pub focus: Option<FocusHandle>,
    /// Shows the focus also if the keyboard was not used.
    pub ring: bool,
    /// `None`: disabled. It has no focus then.
    pub on_click: Option<Click>,
}
impl Press {
    pub fn build(self, window: &mut Window, cx: &mut App) -> Stateful<Div> {
        // Tests find a part by its name.
        let selector = self.name.to_string();
        let base = div().id(self.id.clone()).relative().role(self.role).aria_label(self.name);
        let base = base.debug_selector(|| selector);
        let Some(click) = self.on_click else { return base };
        let focus = focus_of(&self.id, self.focus, window, cx);
        base.track_focus(&focus.handle)
            .cursor_pointer()
            .on_click(click)
            .child(focus.ring(self.radius, self.ring))
    }
    /// Inert background element behind a modal: preserves its keyed `FocusHandle` so closing
    /// the modal restores focus cleanly, without registering clicks or colliding a11y labels.
    pub fn build_inert(self, window: &mut Window, cx: &mut App) -> Stateful<Div> {
        let _ = focus_of(&self.id, self.focus, window, cx);
        div().id((self.id, "inert")).relative()
    }
}

/// The focus of one part. It lives as long as the part is drawn.
#[derive(Clone)]
pub(crate) struct Focus {
    pub handle: FocusHandle,
    was_here: Rc<Cell<bool>>,
}
pub(crate) fn focus_of(id: &ElementId, given: Option<FocusHandle>, window: &mut Window, cx: &mut App) -> Focus {
    let own = window.use_keyed_state(ElementId::from((id.clone(), "focus")), cx, |_, cx| {
        Focus::new(cx.focus_handle().tab_stop(true))
    });
    let own = own.read(cx).clone();
    Focus {
        handle: given.map_or(own.handle, |g| g.tab_stop(true)),
        ..own
    }
}
impl Focus {
    pub fn new(handle: FocusHandle) -> Self {
        Self {
            handle,
            was_here: Rc::default(),
        }
    }
    /// The focus arrived since the last call.
    pub fn came(&self, window: &Window) -> bool {
        let here = self.handle.is_focused(window);
        !self.was_here.replace(here) && here
    }
    /// The ring around the part while the keyboard is used. Its parent must be `relative`.
    /// `always`: for the mouse too.
    pub fn ring(&self, radius: Pixels, always: bool) -> impl IntoElement + use<> {
        let (handle, seen) = (self.handle.clone(), self.clone());
        canvas(
            move |bounds, window, _| {
                if seen.came(window) && window.last_input_was_keyboard() {
                    // A scroll area around it brings it into view.
                    window.request_autoscroll(bounds);
                }
            },
            move |bounds, _, window, _| {
                if handle.is_focused(window) && (always || window.last_input_was_keyboard()) {
                    paint_ring(bounds, radius, window);
                }
            },
        )
        .absolute()
        .inset_0()
    }
}
/// Two pixels wide, two pixels away.
fn paint_ring(bounds: Bounds<Pixels>, radius: Pixels, window: &mut Window) {
    let ring = outline(bounds.dilate(px(4.0)), PAPER, BorderStyle::Solid);
    window.paint_quad(ring.border_widths(px(2.0)).corner_radii(radius + px(4.0)));
}
