//! V3 4-column rich GPU dropdown (`GPU · VRAM` | `Price` | `Avg tok/s` | `~$/1M`).
use super::{
    overlay::{dismiss_backdrop, floating, register_picker},
    press::{OnPick, Press},
    scroll::paint_edges,
};
use crate::icon::{Icon, icon};
use crate::keys::{self, Cancel, Down, First, Last, Next, Pick, Previous, Up};
use crate::theme::{self, *};
use gpui::{
    Anchor, App, Bounds, Context, ElementId, Entity, InteractiveElement, IntoElement, KeyContext, ParentElement, Pixels,
    RenderOnce, Role, ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Window, WindowId, anchored, canvas,
    deferred, div, point, prelude::FluentBuilder, px,
};
use icepick_model::GpuPreference;
use icepick_view::{GpuOptionView, GpuPickerView};
use std::{cell::Cell, rc::Rc};

#[derive(IntoElement)]
pub struct GpuSelect {
    id: ElementId,
    view: GpuPickerView,
    compact: bool,
    lead_icon: Option<Icon>,
    on_pick: Option<OnPick<GpuPreference>>,
}
pub fn gpu_select(id: impl Into<ElementId>, view: GpuPickerView) -> GpuSelect {
    GpuSelect {
        id: id.into(),
        view,
        compact: false,
        lead_icon: None,
        on_pick: None,
    }
}
impl GpuSelect {
    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }
    pub fn lead_icon(mut self, icon: Icon) -> Self {
        self.lead_icon = Some(icon);
        self
    }
    pub fn on_pick(mut self, f: impl Fn(GpuPreference, &mut Window, &mut App) + 'static) -> Self {
        self.on_pick = Some(Rc::new(f));
        self
    }
}

#[derive(Default)]
struct Menu {
    open: bool,
    /// Stable GPU family identity under keyboard/mouse highlight (survives live offer reordering).
    at: Option<GpuPreference>,
    field: Rc<Cell<Bounds<Pixels>>>,
    scroll: ScrollHandle,
}
impl Menu {
    fn go(&mut self, to: Option<(usize, GpuPreference)>, cx: &mut Context<Self>) {
        self.at = to.map(|(_, pref)| pref);
        if let Some((idx, _)) = to {
            self.scroll.scroll_to_item(idx);
        }
        cx.notify();
    }
    fn set_open(&mut self, open: bool, to: Option<(usize, GpuPreference)>, window_id: WindowId, cx: &mut Context<Self>) {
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

fn selectable(opt: &GpuOptionView) -> bool {
    opt.pref == GpuPreference::Any || opt.available || opt.selected
}
fn index_of(options: &[GpuOptionView], pref: Option<GpuPreference>) -> Option<usize> {
    let pref = pref?;
    options.iter().position(|o| o.pref == pref && selectable(o))
}
fn next_selectable(
    options: &[GpuOptionView],
    from: Option<usize>,
    fallback: usize,
    forward: bool,
) -> Option<(usize, GpuPreference)> {
    if options.is_empty() {
        return None;
    }
    let idx = match from {
        Some(i) if forward => (i + 1..options.len()).find(|&j| selectable(&options[j])).unwrap_or(i),
        Some(i) => (0..i).rev().find(|&j| selectable(&options[j])).unwrap_or(i),
        None => {
            let base = fallback.min(options.len() - 1);
            if forward {
                (base..options.len())
                    .find(|&j| selectable(&options[j]))
                    .or_else(|| options.iter().position(selectable))?
            } else {
                (0..=base)
                    .rev()
                    .find(|&j| selectable(&options[j]))
                    .or_else(|| options.iter().rposition(selectable))?
            }
        }
    };
    Some((idx, options[idx].pref))
}
fn edge_selectable(options: &[GpuOptionView], first: bool) -> Option<(usize, GpuPreference)> {
    let idx = if first {
        options.iter().position(selectable)?
    } else {
        options.iter().rposition(selectable)?
    };
    Some((idx, options[idx].pref))
}

impl GpuSelect {
    fn field(&self, menu: &Entity<Menu>, window: &mut Window, cx: &mut App) -> impl IntoElement + use<> {
        let selected = self.view.selected.min(self.view.options.len().saturating_sub(1));
        let selected_target = self.view.options.get(selected).map(|o| (selected, o.pref));
        let window_id = window.window_handle().window_id();
        let (open, bounds, enabled) = (menu.read(cx).open, menu.read(cx).field.clone(), self.on_pick.is_some());
        let toggle = window.listener_for(menu, move |m, _, _, cx| {
            m.set_open(!m.open, selected_target, window_id, cx);
        });
        let value = format!("{} · {}", self.view.title, self.view.subtitle);
        let press = Press {
            id: self.id.clone(),
            name: "GPU".into(),
            role: Role::ComboBox,
            radius: px(8.0),
            focus: None,
            ring: false,
            on_click: enabled.then(|| Box::new(toggle) as _),
        };
        let subtitle_row = div()
            .flex()
            .items_center()
            .gap(px(5.0))
            .min_w_0()
            .when_some(self.view.provider, |d, p| {
                d.child(div().flex_none().size(px(6.5)).rounded_full().bg(theme::provider(p)))
            })
            .child(
                div()
                    .text_size(px(11.5))
                    .line_height(px(15.0))
                    .text_color(FOG)
                    .one_line()
                    .child(SharedString::from(self.view.subtitle.clone())),
            );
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
                            .child(SharedString::from(self.view.title.clone())),
                    )
                    .child(subtitle_row),
            )
            .child(icon(Icon::Down, 14.0, FOG))
            .child(canvas(move |b, _, _| bounds.set(b), |_, _, _, _| ()).absolute().inset_0())
    }

    fn list(&self, menu: &Entity<Menu>, pick: &OnPick<GpuPreference>, window: &Window, cx: &App) -> impl IntoElement + use<> {
        let Menu { at, field, scroll, .. } = menu.read(cx);
        let at_idx = index_of(&self.view.options, *at);
        let (field, scroll) = (field.get(), scroll.clone());
        let vp = window.viewport_size();
        let pop_w = px(560.0).min(vp.width - px(24.0));
        let cap_h = (vp.height - px(36.0)).min(px(460.0));
        let wanted_h = px(44.0 + self.view.options.len() as f32 * 36.0).min(cap_h);
        let (flip_up, max_h) = if field.size.height > px(0.0) {
            let avail_below = (vp.height - field.bottom() - px(16.0)).max(px(140.0));
            let avail_above = (field.top() - px(16.0)).max(px(140.0));
            if wanted_h <= avail_below {
                (false, avail_below.min(px(460.0)))
            } else if avail_above > avail_below {
                (true, avail_above.min(px(460.0)))
            } else {
                (false, avail_below.min(px(460.0)))
            }
        } else {
            (false, cap_h)
        };
        let flip_left = field.left() + pop_w > vp.width - px(12.0);
        let (el_anchor, target_corner) = match (flip_up, flip_left) {
            (false, false) => (Anchor::TopLeft, Anchor::BottomLeft),
            (false, true) => (Anchor::TopRight, Anchor::BottomRight),
            (true, false) => (Anchor::BottomLeft, Anchor::TopLeft),
            (true, true) => (Anchor::BottomRight, Anchor::TopRight),
        };
        let offset = point(px(0.0), if flip_up { px(-6.0) } else { px(6.0) });

        let header = div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(8.0))
            .h(px(30.0))
            .px(px(12.0))
            .border_b_1()
            .border_color(LINE)
            .text_size(px(11.0))
            .text_color(FOG)
            .child(div().flex_1().min_w_0().child("GPU · VRAM"))
            .child(div().flex_none().w(px(74.0)).text_right().child("Price"))
            .child(div().flex_none().w(px(94.0)).text_right().child("Avg tok/s"))
            .child(div().flex_none().w(px(84.0)).text_right().child("~$/1M"));

        let option = |(i, opt): (usize, &GpuOptionView)| {
            let pick = pick.clone();
            let pref = opt.pref;
            let enabled = selectable(opt);
            let is_any = opt.pref == GpuPreference::Any;
            let is_at = at_idx == Some(i);
            let unmeasured = opt.avg_tps == "Unmeasured" || opt.avg_tps == "—";
            let name: SharedString = format!(
                "{}, {}, {}, {}, {}",
                opt.name, opt.vram, opt.hourly, opt.avg_tps, opt.per_million
            )
            .into();
            let selector = opt.name.clone();
            let best_pill = opt.is_best.then(|| {
                div()
                    .flex_none()
                    .px(px(5.0))
                    .py(px(1.0))
                    .rounded(px(4.0))
                    .bg(hex(0x102531))
                    .border_1()
                    .border_color(hex(0x265461))
                    .text_size(px(10.0))
                    .line_height(px(13.0))
                    .medium()
                    .text_color(ICE)
                    .child("Best pick")
            });
            let row = div()
                .id(("gpu-opt", i))
                .role(Role::ListBoxOption)
                .aria_label(name)
                .debug_selector(move || selector)
                .aria_selected(opt.selected)
                .when(is_at, |d| d.aria_active_descendant())
                .flex()
                .flex_none()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .h(px(35.0))
                .px(px(12.0))
                .rounded(px(6.0))
                .border_1()
                .border_color(if opt.selected {
                    ICE.alpha(0.45)
                } else if is_at && enabled {
                    EDGE
                } else {
                    CLEAR
                })
                .bg(if opt.selected {
                    PICKED
                } else if is_at && enabled {
                    RAISED_HOVER
                } else {
                    CLEAR
                })
                .when(!enabled, |d| d.opacity(0.48))
                .when(enabled, |d| d.cursor_pointer())
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .strong()
                                .text_size(px(12.5))
                                .text_color(if opt.selected { ICE } else { PAPER })
                                .whitespace_nowrap()
                                .child(SharedString::from(opt.name.clone())),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(FOG)
                                .one_line()
                                .child(SharedString::from(opt.vram.clone())),
                        )
                        .children(best_pill),
                )
                .child(
                    div()
                        .flex_none()
                        .w(px(74.0))
                        .text_right()
                        .mono()
                        .text_size(px(11.5))
                        .text_color(if opt.selected { ICE } else { PAPER })
                        .child(SharedString::from(opt.hourly.clone())),
                )
                .child(
                    div()
                        .flex_none()
                        .w(px(94.0))
                        .text_right()
                        .mono()
                        .text_size(px(11.5))
                        .text_color(if unmeasured {
                            FOG
                        } else if opt.selected {
                            ICE
                        } else {
                            SOFT
                        })
                        .child(SharedString::from(opt.avg_tps.clone())),
                )
                .child(
                    div()
                        .flex_none()
                        .w(px(84.0))
                        .text_right()
                        .mono()
                        .text_size(px(11.5))
                        .text_color(if opt.is_best || (opt.selected && opt.per_million != "—") {
                            ICE
                        } else if opt.per_million == "—" {
                            FOG
                        } else {
                            SOFT
                        })
                        .child(SharedString::from(opt.per_million.clone())),
                )
                .when(enabled, |d| {
                    d.on_mouse_move(window.listener_for(menu, move |m, _, _, cx| {
                        if m.at != Some(pref) {
                            m.at = Some(pref);
                            cx.notify();
                        }
                    }))
                    .on_click(move |_, window, cx| pick(pref, window, cx))
                });
            if is_any {
                div()
                    .flex_none()
                    .pb(px(4.0))
                    .mb(px(3.0))
                    .border_b_1()
                    .border_color(LINE)
                    .child(row)
                    .into_any_element()
            } else {
                row.into_any_element()
            }
        };

        let edges_scroll = scroll.clone();
        let scroll_cue = canvas(
            |_, _, _| (),
            move |bounds, _, window, _| paint_edges(&edges_scroll, bounds, window),
        )
        .absolute()
        .inset_0();
        let list = floating("gpu-list")
            .role(Role::ListBox)
            .aria_label("Choose GPU")
            .w(pop_w)
            .max_h(max_h)
            .flex()
            .flex_col()
            .p(px(5.0))
            .child(header)
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .id("gpu-list-scroll")
                            .flex_1()
                            .min_h_0()
                            .pt(px(3.0))
                            .overflow_y_scroll()
                            .track_scroll(&scroll)
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .children(self.view.options.iter().enumerate().map(option)),
                    )
                    .child(scroll_cue),
            );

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

impl RenderOnce for GpuSelect {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let menu = window.use_keyed_state(ElementId::from((self.id.clone(), "menu")), cx, |_, _| Menu::default());
        let window_id = window.window_handle().window_id();
        let len = self.view.options.len();
        let last = len.saturating_sub(1);
        let selected = self.view.selected.min(last);
        let selected_target = self.view.options.get(selected).map(|o| (selected, o.pref));
        let base = div().relative().w_full().child(self.field(&menu, window, cx));
        let Some(on_pick) = &self.on_pick else { return base };
        if !menu.read(cx).open {
            return base
                .key_context(keys::CHOICE)
                .on_action(window.listener_for(&menu, move |m, _: &Up, _, cx| {
                    m.set_open(true, selected_target, window_id, cx);
                }))
                .on_action(window.listener_for(&menu, move |m, _: &Down, _, cx| {
                    m.set_open(true, selected_target, window_id, cx);
                }));
        }
        // Clear highlight if the tracked GPU family disappeared or became unselectable on live refresh.
        let current_at = menu.read(cx).at;
        let current_idx = index_of(&self.view.options, current_at);
        if current_at.is_some() && current_idx.is_none() {
            menu.update(cx, |m, _| m.at = None);
        }
        let options = self.view.options.clone();
        let pick: OnPick<GpuPreference> = {
            let (menu, on_pick, options) = (menu.clone(), on_pick.clone(), options.clone());
            Rc::new(move |pref, window, cx| {
                let Some((i, opt)) = options.iter().enumerate().find(|(_, o)| o.pref == pref) else {
                    return;
                };
                if !selectable(opt) {
                    return;
                }
                menu.update(cx, |m, cx| m.set_open(false, Some((i, pref)), window_id, cx));
                on_pick(pref, window, cx);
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
        let opts_up = options.clone();
        let opts_dn = options.clone();
        let opts_first = options.clone();
        let opts_last = options;
        base.key_context(both)
            .on_action(window.listener_for(&menu, move |m, _: &Up, _, cx| {
                let from = index_of(&opts_up, m.at);
                m.go(next_selectable(&opts_up, from, selected, false), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Down, _, cx| {
                let from = index_of(&opts_dn, m.at);
                m.go(next_selectable(&opts_dn, from, selected, true), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &First, _, cx| {
                m.go(edge_selectable(&opts_first, true), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Last, _, cx| {
                m.go(edge_selectable(&opts_last, false), cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Cancel, _, cx| {
                m.set_open(false, selected_target, window_id, cx);
            }))
            .on_action(window.listener_for(&menu, move |m, _: &Next, _, cx| leave(m, cx)))
            .on_action(window.listener_for(&menu, move |m, _: &Previous, _, cx| leave(m, cx)))
            .on_action({
                let (menu, pick) = (menu.clone(), pick.clone());
                move |_: &Pick, window, cx| {
                    if let Some(pref) = menu.read(cx).at {
                        pick(pref, window, cx);
                    }
                }
            })
            .child(backdrop)
            .child(self.list(&menu, &pick, window, cx))
    }
}
