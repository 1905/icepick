use super::{
    overlay::{dismiss_backdrop, floating, register_picker},
    press::{OnPick, Press},
};
use crate::icon::{Icon, icon};
use crate::keys::{self, Cancel, Down, First, Last, Next, Pick, Previous, Up};
use crate::theme::*;
use gpui::{
    Anchor, App, Bounds, Context, ElementId, Entity, FocusHandle, InteractiveElement, IntoElement, KeyContext, ParentElement,
    Pixels, RenderOnce, Rgba, Role, ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Window, WindowId, anchored,
    canvas, deferred, div, point, prelude::FluentBuilder, px,
};
use std::{cell::Cell, rc::Rc};

/// One value out of a short list. The list opens below it, or above it if there is no room.
#[derive(IntoElement)]
pub struct Select {
    id: ElementId,
    name: SharedString,
    options: Vec<SharedString>,
    selected: usize,
    focus: Option<FocusHandle>,
    on_pick: Option<OnPick<usize>>,
    notes: Vec<Option<(SharedString, Rgba)>>,
    compact: bool,
}
pub fn select(id: impl Into<ElementId>, name: impl Into<SharedString>, options: Vec<SharedString>, selected: usize) -> Select {
    Select {
        id: id.into(),
        name: name.into(),
        options,
        selected,
        focus: None,
        on_pick: None,
        notes: vec![],
        compact: false,
    }
}
impl Select {
    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }
    /// On the right side of each option, in this color.
    pub fn notes(mut self, notes: Vec<Option<(SharedString, Rgba)>>) -> Self {
        self.notes = notes;
        self
    }
    /// Allows moving keyboard focus directly to this select.
    pub fn focus(mut self, focus: &FocusHandle) -> Self {
        self.focus = Some(focus.clone());
        self
    }
    /// Without it the select is disabled.
    pub fn on_pick(mut self, f: impl Fn(usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_pick = Some(Rc::new(f));
        self
    }
}

#[derive(Default)]
struct Menu {
    open: bool,
    /// Stable option label under the keyboard or mouse (survives live option list changes).
    at: Option<SharedString>,
    /// Where the closed select is.
    field: Rc<Cell<Bounds<Pixels>>>,
    scroll: ScrollHandle,
}
impl Menu {
    fn go(&mut self, to: Option<(usize, SharedString)>, cx: &mut Context<Self>) {
        self.at = to.as_ref().map(|(_, label)| label.clone());
        if let Some((idx, _)) = to {
            self.scroll.scroll_to_item(idx);
        }
        cx.notify();
    }
    fn set_open(&mut self, open: bool, to: Option<(usize, SharedString)>, window_id: WindowId, cx: &mut Context<Self>) {
        self.open = open;
        let weak = cx.weak_entity();
        let id = cx.entity_id();
        let is_open_weak = weak.clone();
        register_picker(
            window_id,
            id,
            open,
            move |cx| is_open_weak.upgrade().is_some_and(|e| e.read(cx).open),
            move |cx| {
                weak.update(cx, |m, cx| {
                    if m.open {
                        m.open = false;
                        cx.notify();
                    }
                })
                .ok();
            },
            cx,
        );
        self.go(to, cx);
    }
    fn close(&mut self, window_id: WindowId, cx: &mut Context<Self>) {
        if self.open {
            self.set_open(false, None, window_id, cx);
        }
    }
}
fn index_of(options: &[SharedString], label: Option<&SharedString>) -> Option<usize> {
    let label = label?;
    options.iter().position(|o| o == label)
}
impl Select {
    fn field(&self, menu: &Entity<Menu>, window: &mut Window, cx: &mut App) -> impl IntoElement + use<> {
        let selected = self.selected.min(self.options.len().saturating_sub(1));
        let selected_target = self.options.get(selected).cloned().map(|l| (selected, l));
        let window_id = window.window_handle().window_id();
        let (open, bounds, enabled) = (menu.read(cx).open, menu.read(cx).field.clone(), self.on_pick.is_some());
        let toggle = window.listener_for(menu, move |m, _, _, cx| {
            m.set_open(!m.open, selected_target.clone(), window_id, cx);
        });
        let value = self.options.get(selected).cloned().unwrap_or_default();
        let press = Press {
            id: self.id.clone(),
            name: self.name.clone(),
            role: Role::ComboBox,
            radius: px(8.0),
            focus: self.focus.clone(),
            ring: false,
            on_click: enabled.then(|| Box::new(toggle) as _),
        };
        press
            .build(window, cx)
            .aria_expanded(open)
            .aria_value(value.clone())
            .flex()
            .items_center()
            .gap(px(6.0))
            .w_full()
            .h(if self.compact { px(34.0) } else { px(36.0) })
            .pl(px(10.0))
            .pr(px(9.0))
            .rounded(px(8.0))
            .border_1()
            .border_color(if open { ICE } else { EDGE })
            .bg(CANVAS)
            .text_size(if self.compact { px(12.5) } else { px(14.0) })
            .text_color(if enabled { PAPER } else { FOG })
            .when(enabled && !open, |d| d.hover(|s| s.border_color(FOG)))
            .child(div().flex_1().one_line().child(value))
            .child(icon(Icon::Open, 10.0, SOFT))
            .child(canvas(move |b, _, _| bounds.set(b), |_, _, _, _| ()).absolute().inset_0())
    }
    fn list(&self, menu: &Entity<Menu>, pick: &OnPick<usize>, window: &Window, cx: &App) -> impl IntoElement + use<> {
        let Menu { at, field, scroll, .. } = menu.read(cx);
        let at_idx = index_of(&self.options, at.as_ref());
        let (field, scroll) = (field.get(), scroll.clone());
        let option = |(i, label): (usize, &SharedString)| {
            let pick = pick.clone();
            let hover_label = label.clone();
            let note = self.notes.get(i).cloned().flatten();
            let name = match &note {
                Some((note, _)) => format!("{label}, {note}").into(),
                None => label.clone(),
            };
            let check = (i == self.selected).then(|| icon(Icon::Check, 11.0, ICE));
            div()
                .id(i)
                .role(Role::ListBoxOption)
                .aria_label(name)
                .aria_selected(i == self.selected)
                .when(at_idx == Some(i), |d| d.aria_active_descendant().bg(RAISED_HOVER))
                .flex()
                .items_center()
                .flex_none()
                .h(px(32.0))
                .px(px(8.0))
                .gap(px(8.0))
                .rounded(px(5.0))
                .cursor_pointer()
                .child(div().flex_1().whitespace_nowrap().child(label.clone()))
                .children(note.map(|(note, color)| div().flex_none().text_color(color).child(note)))
                // All notes end at the same place, with or without the check.
                .map(|d| match self.notes.is_empty() {
                    true => d.children(check),
                    false => d.child(div().flex_none().w(px(11.0)).children(check)),
                })
                .on_mouse_move(window.listener_for(menu, move |m, _, _, cx| {
                    if m.at.as_ref() != Some(&hover_label) {
                        m.at = Some(hover_label.clone());
                        cx.notify();
                    }
                }))
                .on_click(move |_, window, cx| pick(i, window, cx))
        };
        let list = floating("list")
            .role(Role::ListBox)
            .aria_label(self.name.clone())
            // A long name makes the list wider than its field.
            .min_w(field.size.width)
            .max_h(px(280.0))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .text_size(px(14.0))
            .children(self.options.iter().enumerate().map(option));
        deferred(
            anchored()
                .attach(field, Anchor::BottomLeft)
                .offset(point(px(0.0), px(4.0)))
                .child(list),
        )
        .with_priority(2)
    }
}
impl RenderOnce for Select {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let menu = window.use_keyed_state(ElementId::from((self.id.clone(), "menu")), cx, |_, _| Menu::default());
        let window_id = window.window_handle().window_id();
        let len = self.options.len();
        let last = len.saturating_sub(1);
        let selected = self.selected.min(last);
        let selected_target = self.options.get(selected).cloned().map(|l| (selected, l));
        let base = div().relative().w_full().child(self.field(&menu, window, cx));
        let Some(on_pick) = &self.on_pick else { return base };
        if !menu.read(cx).open {
            let up_target = selected_target.clone();
            return base
                .key_context(keys::CHOICE)
                .on_action(window.listener_for(&menu, move |m, _: &Up, _, cx| {
                    m.set_open(true, up_target.clone(), window_id, cx);
                }))
                .on_action(window.listener_for(&menu, move |m, _: &Down, _, cx| {
                    m.set_open(true, selected_target.clone(), window_id, cx);
                }));
        }
        // Clear highlight if the tracked option label disappeared on live refresh.
        if menu.read(cx).at.is_some() && index_of(&self.options, menu.read(cx).at.as_ref()).is_none() {
            menu.update(cx, |m, _| m.at = None);
        }
        let options = self.options.clone();
        let pick: OnPick<usize> = {
            let (menu, on_pick, options) = (menu.clone(), on_pick.clone(), options.clone());
            Rc::new(move |i, window, cx| {
                let target = options.get(i).cloned().map(|l| (i, l));
                menu.update(cx, |m, cx| m.set_open(false, target, window_id, cx));
                if i < len && i != selected {
                    on_pick(i, window, cx);
                }
            })
        };
        // Tab leaves the list and goes on.
        let leave = move |m: &mut Menu, cx: &mut Context<Menu>| {
            m.close(window_id, cx);
            cx.propagate();
        };
        let backdrop = dismiss_backdrop(self.id.clone(), window.viewport_size(), {
            let menu = menu.clone();
            move |_, cx| {
                menu.update(cx, |m, cx| m.close(window_id, cx));
            }
        });
        let mut both = KeyContext::default();
        both.add(keys::CHOICE);
        both.add(keys::MENU);
        let opts_up = options.clone();
        let opts_dn = options.clone();
        let opts_first = options.clone();
        let opts_last = options.clone();
        let opts_pick = options;
        base.key_context(both)
            .on_action(window.listener_for(&menu, move |m, _: &Up, _, cx| {
                let next = match index_of(&opts_up, m.at.as_ref()) {
                    Some(i) => i.saturating_sub(1),
                    None => selected,
                };
                m.go(opts_up.get(next).cloned().map(|l| (next, l)), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Down, _, cx| {
                let next = match index_of(&opts_dn, m.at.as_ref()) {
                    Some(i) => (i + 1).min(last),
                    None => selected,
                };
                m.go(opts_dn.get(next).cloned().map(|l| (next, l)), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &First, _, cx| {
                m.go(opts_first.first().cloned().map(|l| (0, l)), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Last, _, cx| {
                m.go(opts_last.get(last).cloned().map(|l| (last, l)), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Cancel, _, cx| {
                m.set_open(false, selected_target.clone(), window_id, cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Next, _, cx| leave(m, cx)))
            .on_action(window.listener_for(&menu, move |m, _: &Previous, _, cx| leave(m, cx)))
            .on_action({
                let (menu, pick) = (menu.clone(), pick.clone());
                move |_: &Pick, window, cx| {
                    if let Some(i) = index_of(&opts_pick, menu.read(cx).at.as_ref()) {
                        pick(i, window, cx);
                    }
                }
            })
            .child(backdrop)
            .child(self.list(&menu, &pick, window, cx))
    }
}
