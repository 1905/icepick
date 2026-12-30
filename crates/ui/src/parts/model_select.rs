//! V3 custom floating Model selector (`Qwen4-35B-A3B · Heretic v3`, `Muse-Glimmer-1.5-30B · Unbound`).
use super::{
    overlay::{dismiss_backdrop, floating, register_picker},
    press::{OnPick, Press},
};
use crate::icon::{Icon, icon};
use crate::keys::{self, Cancel, Down, First, Last, Next, Pick, Previous, Up};
use crate::theme::*;
use gpui::{
    Anchor, App, Bounds, Context, ElementId, Entity, InteractiveElement, IntoElement, KeyContext, ParentElement, Pixels,
    RenderOnce, Role, ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Window, WindowId, anchored, canvas,
    deferred, div, point, prelude::FluentBuilder, px,
};
use icepick_model::Settings;
use icepick_view::{ModelOptionView, ModelSelectorView};
use std::{cell::Cell, rc::Rc};

#[derive(IntoElement)]
pub struct ModelSelect {
    id: ElementId,
    view: ModelSelectorView,
    compact: bool,
    lead_icon: Option<Icon>,
    on_pick: Option<OnPick<Settings>>,
}
pub fn model_select(id: impl Into<ElementId>, view: ModelSelectorView) -> ModelSelect {
    ModelSelect {
        id: id.into(),
        view,
        compact: false,
        lead_icon: None,
        on_pick: None,
    }
}
impl ModelSelect {
    /// Slightly shorter height for the Market filter bar.
    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }
    pub fn lead_icon(mut self, icon: Icon) -> Self {
        self.lead_icon = Some(icon);
        self
    }
    pub fn on_pick(mut self, f: impl Fn(Settings, &mut Window, &mut App) + 'static) -> Self {
        self.on_pick = Some(Rc::new(f));
        self
    }
}

#[derive(Default)]
struct Menu {
    open: bool,
    at: usize,
    field: Rc<Cell<Bounds<Pixels>>>,
    scroll: ScrollHandle,
}
impl Menu {
    fn go(&mut self, to: usize, cx: &mut Context<Self>) {
        self.at = to;
        self.scroll.scroll_to_item(to);
        cx.notify();
    }
    fn set_open(&mut self, open: bool, selected: usize, window_id: WindowId, cx: &mut Context<Self>) {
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
        self.go(selected, cx);
    }
    fn close(&mut self, window_id: WindowId, cx: &mut Context<Self>) {
        if self.open {
            let at = self.at;
            self.set_open(false, at, window_id, cx);
        }
    }
}

impl ModelSelect {
    fn field(&self, menu: &Entity<Menu>, window: &mut Window, cx: &mut App) -> impl IntoElement + use<> {
        let selected = self.view.selected.min(self.view.options.len().saturating_sub(1));
        let window_id = window.window_handle().window_id();
        let (open, bounds, enabled) = (menu.read(cx).open, menu.read(cx).field.clone(), self.on_pick.is_some());
        let toggle = window.listener_for(menu, move |m, _, _, cx| m.set_open(!m.open, selected, window_id, cx));
        let value = format!("{} · {}", self.view.current_name, self.view.current_variant);
        let press = Press {
            id: self.id.clone(),
            name: "Model".into(),
            role: Role::ComboBox,
            radius: px(8.0),
            focus: None,
            ring: false,
            on_click: enabled.then(|| Box::new(toggle) as _),
        };
        press
            .build(window, cx)
            .aria_expanded(open)
            .aria_value(value)
            .flex()
            .items_center()
            .gap(px(9.0))
            .w_full()
            .h(if self.compact { px(48.0) } else { px(54.0) })
            .px(px(12.0))
            .rounded(px(8.0))
            .border_1()
            .border_color(if open { ICE } else { EDGE })
            .bg(RAISED_2)
            .when(enabled && !open, |d| d.hover(|s| s.border_color(FOG).bg(RAISED_HOVER)))
            .children(self.lead_icon.map(|i| icon(i, 16.0, FOG)))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .justify_center()
                    .child(
                        div()
                            .strong()
                            .text_size(if self.compact { px(12.5) } else { px(13.0) })
                            .line_height(px(17.0))
                            .text_color(PAPER)
                            .one_line()
                            .child(self.view.current_name),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(15.0))
                            .text_color(FOG)
                            .one_line()
                            .child(self.view.current_variant),
                    ),
            )
            .child(icon(Icon::Down, 14.0, FOG))
            .child(canvas(move |b, _, _| bounds.set(b), |_, _, _, _| ()).absolute().inset_0())
    }

    fn list(&self, menu: &Entity<Menu>, pick: &OnPick<usize>, window: &Window, cx: &App) -> impl IntoElement + use<> {
        let Menu { at, field, scroll, .. } = menu.read(cx);
        let last = self.view.options.len().saturating_sub(1);
        let (at, field, scroll) = ((*at).min(last), field.get(), scroll.clone());
        let vp = window.viewport_size();
        let pop_w = px(404.0).max(field.size.width).min(vp.width - px(24.0));
        let flip_left = field.left() + pop_w > vp.width - px(12.0);
        let est_h = px(12.0 + self.view.options.len() as f32 * 58.0);
        let flip_up = field.bottom() + px(6.0) + est_h > vp.height - px(10.0) && field.top() > est_h + px(16.0);
        let (el_anchor, target_corner) = match (flip_up, flip_left) {
            (false, false) => (Anchor::TopLeft, Anchor::BottomLeft),
            (false, true) => (Anchor::TopRight, Anchor::BottomRight),
            (true, false) => (Anchor::BottomLeft, Anchor::TopLeft),
            (true, true) => (Anchor::BottomRight, Anchor::TopRight),
        };
        let offset = point(px(0.0), if flip_up { px(-6.0) } else { px(6.0) });

        let option = |(i, opt): (usize, &ModelOptionView)| {
            let pick = pick.clone();
            let label: SharedString = format!("{} · {}", opt.name, opt.variant).into();
            let detail = format!("{} · {}", opt.tags, opt.fit_note);
            div()
                .id(("model-opt", i))
                .role(Role::ListBoxOption)
                .aria_label(label.clone())
                .debug_selector(move || label.to_string())
                .aria_selected(opt.selected)
                .when(i == at, |d| d.aria_active_descendant())
                .flex()
                .items_center()
                .gap(px(10.0))
                .w_full()
                .min_h(px(56.0))
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(7.0))
                .border_1()
                .border_color(if opt.selected {
                    ICE.alpha(0.35)
                } else if i == at {
                    EDGE
                } else {
                    CLEAR
                })
                .bg(if opt.selected {
                    PICKED
                } else if i == at {
                    RAISED_HOVER
                } else {
                    CLEAR
                })
                .cursor_pointer()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .flex()
                                .items_baseline()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .strong()
                                        .text_size(px(13.0))
                                        .line_height(px(18.0))
                                        .text_color(if opt.selected { ICE } else { PAPER })
                                        .child(opt.name),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .line_height(px(16.0))
                                        .text_color(FOG)
                                        .one_line()
                                        .child(format!("· {}", opt.variant)),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .line_height(px(16.0))
                                .text_color(FOG)
                                .one_line()
                                .child(detail),
                        ),
                )
                .when(opt.selected, |d| d.child(icon(Icon::Check, 13.0, ICE)))
                .on_mouse_move(window.listener_for(menu, move |m, _, _, cx| {
                    if m.at != i {
                        m.at = i;
                        cx.notify();
                    }
                }))
                .on_click(move |_, window, cx| pick(i, window, cx))
        };

        let list = floating("model-list")
            .role(Role::ListBox)
            .aria_label("Choose model")
            .w(pop_w)
            .max_h(px(300.0))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .flex()
            .flex_col()
            .gap(px(3.0))
            .p(px(5.0))
            .children(self.view.options.iter().enumerate().map(option));

        deferred(
            anchored()
                .anchor(el_anchor)
                .attach(field, target_corner)
                .offset(offset)
                .snap_to_window_with_margin(px(12.0))
                .child(list),
        )
        .with_priority(2)
    }
}

impl RenderOnce for ModelSelect {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let menu = window.use_keyed_state(ElementId::from((self.id.clone(), "menu")), cx, |_, _| Menu::default());
        let window_id = window.window_handle().window_id();
        let len = self.view.options.len();
        let last = len.saturating_sub(1);
        let selected = self.view.selected.min(last);
        if menu.read(cx).at > last {
            menu.update(cx, |m, _| m.at = last);
        }
        let base = div().relative().w_full().child(self.field(&menu, window, cx));
        let Some(on_pick) = &self.on_pick else { return base };
        if !menu.read(cx).open {
            return base
                .key_context(keys::CHOICE)
                .on_action(window.listener_for(&menu, move |m, _: &Up, _, cx| {
                    m.set_open(true, selected, window_id, cx);
                }))
                .on_action(window.listener_for(&menu, move |m, _: &Down, _, cx| {
                    m.set_open(true, selected, window_id, cx);
                }));
        }
        let options = self.view.options.clone();
        let pick: OnPick<usize> = {
            let (menu, on_pick) = (menu.clone(), on_pick.clone());
            Rc::new(move |i, window, cx| {
                let clamped = i.min(last);
                menu.update(cx, |m, cx| m.set_open(false, clamped, window_id, cx));
                if let Some(opt) = options.get(i)
                    && i != selected
                {
                    on_pick(opt.settings.clone(), window, cx);
                }
            })
        };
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
        base.key_context(both)
            .on_action(window.listener_for(&menu, move |m, _: &Up, _, cx| m.go(m.at.min(last).saturating_sub(1), cx)))
            .on_action(window.listener_for(&menu, move |m, _: &Down, _, cx| m.go((m.at + 1).min(last), cx)))
            .on_action(window.listener_for(&menu, |m, _: &First, _, cx| m.go(0, cx)))
            .on_action(window.listener_for(&menu, move |m, _: &Last, _, cx| m.go(last, cx)))
            .on_action(window.listener_for(&menu, move |m, _: &Cancel, _, cx| {
                m.set_open(false, selected, window_id, cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Next, _, cx| leave(m, cx)))
            .on_action(window.listener_for(&menu, move |m, _: &Previous, _, cx| leave(m, cx)))
            .on_action({
                let (menu, pick) = (menu.clone(), pick.clone());
                move |_: &Pick, window, cx| pick(menu.read(cx).at.min(last), window, cx)
            })
            .child(backdrop)
            .child(self.list(&menu, &pick, window, cx))
    }
}
