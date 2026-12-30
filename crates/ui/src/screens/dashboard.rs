//! V3 Dashboard screen (`Page::Main`): Off hero ignition, Ready live telemetry, Starting/Stopping/Failed/Setup/Checking.
use super::{checking, failed, setup, steps, stopping};
use crate::hero::HeroField;
use crate::icon::{Icon, icon};
use crate::parts::{
    Look, Press, angled_bar, button, columns_sparse, gpu_select, link, model_select, radio_group, said, state_dot, tooltip, words,
};
use crate::shell::{Page, Picked, Root, Tab};
use crate::theme::{self, *};
use gpui::{
    AnyElement, ClickEvent, Context, Div, InteractiveElement, IntoElement, MouseButton, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, Window, div, linear_color_stop, linear_gradient, prelude::FluentBuilder, px,
};
use icepick_model::{Command, GpuPreference, Provider, Settings};
use icepick_view::{
    BudgetKind, BudgetNotice, DashboardBody, DashboardOff, DashboardReady, DashboardView, Tone,
    dashboard::{RentalWarning, console_url},
    rail::{End, Look as MainLook, MainButton},
    speed::Chart,
};

/// Header right-hand live summary strip when a GPU is running or transitioning.
pub fn header_right(v: &DashboardView, window: &mut Window, cx: &mut Context<Root>) -> Option<AnyElement> {
    if matches!(v.body, DashboardBody::Setup(_)) || matches!(v.body, DashboardBody::Off(_)) && v.status.1 == Tone::Plain {
        return None;
    }
    let pill = status_pill(v.status);
    let Some(r) = &v.hardware else {
        return Some(pill.into_any_element());
    };
    Some(
        div()
            .flex()
            .min_w_0()
            .items_center()
            .gap(px(10.0))
            .child(pill)
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_baseline()
                    .gap(px(6.0))
                    .child(div().strong().text_size(px(13.0)).text_color(PAPER).child(r.gpu_name.clone()))
                    .child(div().text_size(px(12.0)).text_color(FOG).child(format!("· {}", r.hourly))),
            )
            .child(provider_pill(r.provider, &r.provider_place, window, cx))
            .into_any_element(),
    )
}

pub(super) fn status_pill((label, tone): (&'static str, Tone)) -> Div {
    let tint = color(tone);
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(6.0))
        .px(px(10.0))
        .py(px(4.0))
        .rounded(px(14.0))
        .bg(tint.alpha(0.11))
        .border_1()
        .border_color(tint.alpha(0.32))
        .text_size(px(11.5))
        .medium()
        .text_color(tint)
        .child(div().size(px(6.5)).rounded_full().bg(tint))
        .child(said("gpu-status", label))
}

fn provider_pill(p: Provider, label: &str, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let selector = format!("{p} settings");
    let aria = format!("{label}, {selector}");
    Press {
        id: ("dash-provider", p as usize).into(),
        name: selector.into(),
        role: Role::Link,
        radius: px(6.0),
        focus: None,
        ring: false,
        on_click: Some(Box::new(cx.listener(|root, _: &ClickEvent, _, cx| {
            root.go(Page::Settings(Tab::Providers), cx);
        }))),
    }
    .build(window, cx)
    .aria_label(aria)
    .tooltip(tooltip(label.to_owned()))
    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
    .flex()
    .min_w_0()
    .max_w(px(240.0))
    .items_center()
    .gap(px(6.0))
    .px(px(9.0))
    .py(px(4.0))
    .rounded(px(6.0))
    .bg(hex(0x0d1221))
    .border_1()
    .border_color(LINE)
    .text_size(px(11.5))
    .line_height(px(15.0))
    .text_color(PAPER)
    .hover(|s| s.border_color(EDGE).bg(RAISED_2))
    .child(div().flex_none().size(px(6.5)).rounded_full().bg(theme::provider(p)))
    .child(said("dash-provider-place", label.to_owned()).one_line())
    .into_any_element()
}

pub(super) fn end_notice(end: &End) -> Option<gpui::Stateful<Div>> {
    let main = end.text.to_string();
    if main.is_empty() && end.more.is_empty() {
        return None;
    }
    let urgent = matches!(end.tone, Tone::Amber | Tone::Red);
    let tint = if urgent { color(end.tone) } else { SOFT };
    Some(
        div()
            .id("dash-end-notice")
            .role(Role::Status)
            .aria_label(if end.more.is_empty() {
                main
            } else {
                format!("{main} · {}", end.more)
            })
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .when(urgent, |d| {
                d.px(px(10.0))
                    .py(px(6.0))
                    .rounded(px(8.0))
                    .bg(tint.alpha(0.10))
                    .border_1()
                    .border_color(tint.alpha(0.32))
            })
            .child(
                div()
                    .text_size(px(12.0))
                    .line_height(px(17.0))
                    .when(urgent, |d| d.medium())
                    .text_color(tint)
                    .map(|d| {
                        if urgent {
                            d.child(SharedString::from(end.text.to_string()))
                        } else {
                            d.child(words(&end.text))
                        }
                    }),
            )
            .when(!end.more.is_empty(), |d| {
                d.child(
                    div()
                        .text_size(px(11.5))
                        .line_height(px(16.0))
                        .text_color(if end.more.contains("Also running") { AMBER } else { FOG })
                        .child(SharedString::from(end.more.clone())),
                )
            }),
    )
}

pub fn page(v: &DashboardView, root: &Root, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let narrow = window.viewport_size().width < SIDEBAR_COLLAPSE_AT;
    match &v.body {
        DashboardBody::Off(off) => draw_off(off, root, narrow, window, cx),
        DashboardBody::Ready(ready) => draw_ready(ready, root, narrow, window, cx),
        DashboardBody::Starting(s) => {
            let moving = root.snapshot.phase.moving();
            let card = div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .overflow_hidden()
                .rounded(px(13.0))
                .border_1()
                .border_color(LINE)
                .bg(RAISED)
                .px(px(22.0))
                // The narrow header is 10 px shorter. Keep the same step viewport at either width.
                .py(if narrow { px(21.0) } else { px(16.0) })
                .child(steps::page(s, moving, window, cx));
            let footer = div()
                .flex()
                .flex_none()
                .items_center()
                .gap(px(12.0))
                .children(v.action.as_ref().map(|btn| render_main_button("dash-action", btn, cx)))
                .when(s.timer.tone != Tone::Amber || !root.snapshot.others.is_empty(), |d| {
                    d.children(end_notice(&v.end))
                })
                .when_some(s.footer_billing.clone(), |d, billing| {
                    d.child(
                        div()
                            .ml_auto()
                            .text_size(px(12.5))
                            .text_color(SOFT)
                            .child(said("start-billing", billing)),
                    )
                });
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .gap(px(14.0))
                .child(card)
                .child(footer)
                .into_any_element()
        }
        DashboardBody::Stopping(s) => div()
            .flex()
            .flex_col()
            .flex_none()
            .rounded(px(13.0))
            .border_1()
            .border_color(LINE)
            .bg(RAISED)
            .p(px(22.0))
            .child(stopping::page(s, window, cx))
            .when(!root.snapshot.others.is_empty(), |d| {
                d.child(div().mt(px(14.0)).text_color(AMBER).child(v.end.text.to_string()))
            })
            .into_any_element(),
        DashboardBody::Failed(f) => failed::page(f, v.action.as_ref(), &v.end, root, cx).into_any_element(),
        DashboardBody::Setup(s) => setup::page(s, cx).into_any_element(),
        DashboardBody::Checking(c) => {
            let card = div()
                .flex()
                .flex_col()
                .rounded(px(13.0))
                .border_1()
                .border_color(LINE)
                .bg(RAISED)
                .p(px(22.0))
                .child(checking::page(c, window, cx));
            let footer = v.action.as_ref().map(|btn| render_main_button("dash-action", btn, cx));
            let warning = (!root.snapshot.others.is_empty()).then(|| end_notice(&v.end)).flatten();
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .gap(px(14.0))
                .child(card)
                .when(footer.is_some() || warning.is_some(), |d| {
                    d.child(
                        div()
                            .flex()
                            .flex_none()
                            .items_center()
                            .gap(px(12.0))
                            .children(footer)
                            .children(warning),
                    )
                })
                .into_any_element()
        }
    }
}

pub(super) fn render_main_button(id: &'static str, btn: &MainButton, cx: &mut Context<Root>) -> crate::parts::Button {
    let look = match btn.look {
        MainLook::Start => Look::Go,
        MainLook::Stop => Look::DangerOutline,
        MainLook::Danger => Look::Danger,
    };
    let act = btn.act.clone();
    let b = button(id, btn.label)
        .hero()
        .look(look)
        .disabled(act.is_none())
        .on_click(cx.listener(move |root, event: &ClickEvent, window, cx| {
            root.press_click(act.clone(), event, window, cx);
        }));
    match btn.icon {
        Some(i) => b.icon(i.into()),
        None => b,
    }
}

fn warning_banner(text: String) -> Div {
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(10.0))
        .px(px(12.0))
        .py(px(7.0))
        .rounded(px(8.0))
        .bg(AMBER.alpha(0.10))
        .border_1()
        .border_color(AMBER.alpha(0.32))
        .text_size(px(12.0))
        .line_height(px(16.0))
        .medium()
        .text_color(AMBER)
        .child(icon(Icon::Alert, 13.5, AMBER))
        .child(div().flex_1().min_w_0().child(said("dash-warning", text)))
}

pub(super) fn open_console(p: Provider, cx: &mut Context<Root>) -> crate::parts::Button {
    link(("open-console", p as usize), format!("Open {p}"))
        .trailing_icon(Icon::External)
        .on_click(cx.listener(move |root, _, _, cx| root.hooks.open_link(console_url(p), cx)))
}

fn rental_banner(warning: &RentalWarning, check: bool, cx: &mut Context<Root>) -> Div {
    warning_banner(warning.text.clone())
        .when(check, |d| {
            d.child(link("check-again", "Check again").on_click(cx.listener(|root, _, _, _| root.send(Command::Refresh(None)))))
        })
        .children(warning.providers.iter().map(|&p| open_console(p, cx)))
}

/* ---------- Off state ---------- */

fn draw_off(v: &DashboardOff, root: &Root, narrow: bool, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let hero_pad_x = if narrow { px(22.0) } else { px(30.0) };
    let hero_pad_y = if narrow { px(18.0) } else { px(24.0) };
    let width = window.viewport_size().width;
    let pane_w = width - sidebar_width(width, root.local.sidebar_collapsed) - pane_side(width) * 2.0;
    let compact = pane_w < px(730.0);
    let ig_pad_x = if compact { px(16.0) } else { px(22.0) };
    let cta_w = if compact { px(130.0) } else { px(148.0) };

    let pick_badge = {
        let is_best = !v.is_selected_offer && v.provider.is_some();
        let glyph = if is_best { Icon::Sparkle } else { Icon::Gpu };
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(5.0))
            .px(px(8.0))
            .py(px(4.0))
            .rounded(px(5.0))
            .bg(if is_best { hex(0x102531) } else { hex(0x142534) })
            .border_1()
            .border_color(if is_best { hex(0x265461) } else { hex(0x3e566b) })
            .text_size(px(11.0))
            .line_height(px(14.0))
            .medium()
            .text_color(ICE)
            .child(icon(glyph, 12.5, ICE))
            .child(said("dash-badge", v.badge))
    };

    let reset_btn = v.can_reset_pick.then(|| {
        Press {
            id: "reset-pick".into(),
            name: "Reset to Best pick".into(),
            role: Role::Button,
            radius: px(5.0),
            focus: None,
            ring: false,
            on_click: Some(Box::new(|_, _, cx| Picked::set(None, cx))),
        }
        .build(window, cx)
        .flex()
        .flex_none()
        .items_center()
        .gap(px(5.0))
        .px(px(8.0))
        .py(px(4.0))
        .rounded(px(5.0))
        .bg(hex(0x0d1221))
        .border_1()
        .border_color(LINE)
        .text_size(px(11.5))
        .line_height(px(14.0))
        .medium()
        .text_color(ICE)
        .hover(|s| s.bg(PICKED))
        .child(icon(Icon::Reset, 12.5, ICE))
        .child("Reset to Best pick")
    });

    let meta_row = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(px(8.0))
        .child(pick_badge)
        .when_some(v.provider, |d, p| d.child(provider_pill(p, &v.provider_place, window, cx)));

    let gpu_upper = v.gpu_name.to_uppercase();
    let display_size = match (narrow, gpu_upper.len() > 10) {
        (true, true) => 48.0,
        (true, false) => 64.0,
        (false, true) => 60.0,
        (false, false) => 80.0,
    };
    let title_el = div()
        .id("dash-gpu-title")
        .role(Role::Heading)
        .aria_label(v.gpu_name.clone())
        .display(display_size)
        .text_color(PAPER)
        .child(gpu_upper);

    let rates_row = {
        let hourly = div()
            .flex()
            .items_end()
            .gap(px(2.0))
            .child(
                div()
                    .strong()
                    .text_size(px(25.0))
                    .line_height(px(30.0))
                    .text_color(PAPER)
                    .child(said("dash-hourly", v.hourly.clone())),
            )
            .when(!v.hourly_unit.is_empty(), |d| {
                d.child(
                    div()
                        .pb(px(2.0))
                        .text_size(px(14.0))
                        .line_height(px(18.0))
                        .text_color(FOG)
                        .child(v.hourly_unit),
                )
            });
        let per_m = v.provider.and_then(|_| {
            v.per_million.as_ref().map(|price| {
                div()
                    .flex()
                    .items_end()
                    .pb(px(1.0))
                    .gap(px(2.0))
                    .child(
                        div()
                            .medium()
                            .text_size(px(17.0))
                            .line_height(px(22.0))
                            .text_color(ICE)
                            .child(said("dash-perm", price.clone())),
                    )
                    .child(
                        div()
                            .pb(px(1.0))
                            .text_size(px(14.0))
                            .line_height(px(18.0))
                            .text_color(FOG)
                            .child("/1M"),
                    )
            })
        });
        div()
            .flex()
            .items_end()
            .gap(px(13.0))
            .child(hourly)
            .when_some(per_m, |d, pm| {
                d.child(div().w(px(1.0)).h(px(18.0)).mb(px(6.0)).bg(EDGE)).child(pm)
            })
    };

    let hero_scrim = div().absolute().inset_0().bg(linear_gradient(
        90.0,
        linear_color_stop(hex(0x060813), 0.0),
        linear_color_stop(hexa(0x06081314), 0.72),
    ));
    let hero_left_solid = div().absolute().top_0().bottom_0().left_0().w(px(170.0)).bg(linear_gradient(
        90.0,
        linear_color_stop(hex(0x060813), 0.0),
        linear_color_stop(hexa(0x06081300), 1.0),
    ));

    let reticles = div()
        .absolute()
        .inset(px(16.0))
        // Top-right bracket
        .child(div().absolute().top_0().right_0().w(px(11.0)).h(px(1.0)).bg(EDGE))
        .child(div().absolute().top_0().right_0().w(px(1.0)).h(px(11.0)).bg(EDGE))
        // Bottom-right bracket
        .child(div().absolute().bottom_0().right_0().w(px(11.0)).h(px(1.0)).bg(EDGE))
        .child(div().absolute().bottom_0().right_0().w(px(1.0)).h(px(11.0)).bg(EDGE));

    let hero = div()
        .relative()
        .flex()
        .flex_col()
        .flex_1()
        .justify_center()
        .min_h(px(195.0))
        .bg(hex(0x060813))
        .when(!v.no_offers, |d| d.border_b_1().border_color(LINE))
        .overflow_hidden()
        .child(HeroField::canvas(None, root.is_covered()))
        .child(hero_scrim)
        .child(hero_left_solid)
        .child(reticles)
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .gap(px(12.0))
                .px(hero_pad_x)
                .py(hero_pad_y)
                .when(!v.no_offers && !v.badge.is_empty(), |d| d.child(meta_row))
                .child(title_el)
                .when(v.provider.is_some(), |d| d.child(rates_row))
                .when(v.no_offers, |d| {
                    d.child(
                        div()
                            .flex()
                            .gap(px(8.0))
                            .child(
                                button("refresh-offers", "Refresh")
                                    .icon(Icon::Refresh)
                                    .on_click(cx.listener(|root, _, _, _| root.send(Command::Refresh(None)))),
                            )
                            .child(
                                button("open-market", "Open Market")
                                    .look(Look::Go)
                                    .on_click(cx.listener(|root, _, _, cx| root.go(Page::Market, cx))),
                            ),
                    )
                }),
        )
        .when_some(reset_btn, |d, btn| {
            d.child(div().absolute().right(px(32.0)).top(px(16.0)).child(btn))
        });

    let model_picker =
        model_select("dash-model", v.model_selector.clone()).on_pick(cx.processor(|root, settings: Settings, _, cx| {
            root.save_settings(settings, cx);
        }));
    let gpu_picker = gpu_select("dash-gpu", v.gpu_picker.clone()).on_pick(cx.processor(|root, pref: GpuPreference, _, cx| {
        root.select_gpu(pref, cx);
    }));
    let start_act = v.start_button.act.clone();
    let start_btn = button("main", v.start_button.label)
        .ignition()
        .look(Look::Go)
        .icon(v.start_button.icon.map(Icon::from).unwrap_or(Icon::Play))
        .disabled(start_act.is_none())
        .on_click(cx.listener(move |root, event: &ClickEvent, window, cx| {
            root.press_click(start_act.clone(), event, window, cx);
        }));

    let field_box = |label: &'static str, control: AnyElement| {
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w_0()
            .gap(px(6.0))
            .child(div().text_size(px(12.0)).medium().text_color(FOG).child(label))
            .child(control)
    };
    let ignition = div()
        .flex()
        .flex_none()
        .items_end()
        .gap(if compact { px(10.0) } else { px(12.0) })
        .px(ig_pad_x)
        .pt(px(18.0))
        .pb(px(14.0))
        .child(field_box("Model", model_picker.into_any_element()))
        .child(
            field_box("GPU", gpu_picker.into_any_element())
                .when(v.provider.is_none() && pane_w >= px(576.0), |d| d.min_w(px(244.0))),
        )
        .child(
            div()
                .flex_none()
                .w(cta_w)
                .h(px(54.0))
                .flex()
                .items_stretch()
                .child(div().w_full().child(start_btn)),
        );

    let fit_row = div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(7.0))
        .px(ig_pad_x)
        .pb(if v.status_note.is_some() { px(10.0) } else { px(18.0) })
        .text_size(px(12.0))
        .text_color(FOG)
        .child(icon(Icon::Shield, 14.5, FOG))
        .child(div().one_line().child(said("dash-fit", v.fit_line.clone())));

    let status_note = v.status_note.as_ref().map(|(text, tone)| {
        let tint = if *tone == Tone::Plain { SOFT } else { color(*tone) };
        div()
            .flex_none()
            .mx(ig_pad_x)
            .mb(px(16.0))
            .pl(px(10.0))
            .py(px(3.0))
            .border_l_2()
            .border_color(tint)
            .text_size(px(12.0))
            .line_height(px(17.0))
            .text_color(tint)
            .child(said("dash-note", text.to_string()))
    });

    let equipment = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .overflow_hidden()
        .child(hero)
        .when(!v.no_offers, |d| d.child(ignition).child(fit_row))
        .children(status_note);

    let today_bar = v.today_budget.as_ref().map(|b| {
        let kind = if b.label == "Today" {
            BudgetKind::Daily
        } else {
            BudgetKind::Monthly
        };
        let aria = format!("{} spending {} of {}", b.label, b.spent, b.limit);
        let focus = root.stats.dash_today_focus.clone();
        Press {
            id: "dash-today".into(),
            name: aria.into(),
            role: Role::Link,
            radius: px(8.0),
            focus: Some(focus.clone()),
            ring: false,
            on_click: Some(Box::new(cx.listener(move |root, _: &ClickEvent, window, cx| {
                root.open_stats_from(Some(kind), Some(focus.clone()), window, cx);
            }))),
        }
        .build(window, cx)
        .flex()
        .flex_none()
        .items_center()
        .gap(px(16.0))
        .min_h(px(34.0))
        .px(px(2.0))
        .rounded(px(8.0))
        .text_size(px(12.5))
        .text_color(FOG)
        .hover(|s| s.text_color(PAPER))
        .child(div().flex_none().child(b.label))
        .child(
            div().flex_1().min_w_0().child(
                angled_bar("dash-today-bar", format!("{} spending", b.label))
                    .segments(if narrow { 32 } else { 44 })
                    .height(9.0)
                    .value(b.ratio)
                    .color(color(b.tone)),
            ),
        )
        .child(
            div()
                .flex()
                .flex_none()
                .items_baseline()
                .mono()
                .text_size(px(12.0))
                .child(div().text_color(PAPER).child(b.spent.clone()))
                .child(div().text_color(FOG).child(format!(" / {}", b.limit))),
        )
        .child(icon(Icon::Forward, 14.0, FOG))
    });

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap(px(14.0))
        .when_some(v.uncertain.as_ref(), |d, w| d.child(rental_banner(w, true, cx)))
        .when_some(v.trouble.clone(), |d, text| {
            d.child(
                warning_banner(text).child(
                    link("provider-trouble", "Providers")
                        .trailing_icon(Icon::Forward)
                        .on_click(cx.listener(|root, _, _, cx| root.go(Page::Settings(Tab::Providers), cx))),
                ),
            )
        })
        .child(equipment)
        .children(today_bar)
        .into_any_element()
}

/* ---------- Ready state ---------- */

fn ready_budget_banner(
    notice: &BudgetNotice,
    focus: gpui::FocusHandle,
    window: &mut Window,
    cx: &mut Context<Root>,
) -> AnyElement {
    let tint = color(notice.tone);
    let bg = if notice.tone == Tone::Red {
        RED.alpha(0.11)
    } else {
        AMBER.alpha(0.10)
    };
    let kind = notice.kind;
    let return_focus = focus.clone();
    Press {
        id: "dash-budget".into(),
        name: notice.text.clone().into(),
        role: Role::Link,
        radius: px(8.0),
        focus: Some(focus),
        ring: false,
        on_click: Some(Box::new(cx.listener(move |root, _: &ClickEvent, window, cx| {
            root.open_stats_from(Some(kind), Some(return_focus.clone()), window, cx);
        }))),
    }
    .build(window, cx)
    .aria_label(notice.spoken.clone())
    .flex()
    .flex_none()
    .items_center()
    .gap(px(8.0))
    .px(px(12.0))
    .py(px(7.0))
    .rounded(px(8.0))
    .bg(bg)
    .border_1()
    .border_color(tint.alpha(0.32))
    .text_size(px(12.0))
    .line_height(px(16.0))
    .medium()
    .text_color(tint)
    .hover(move |s| s.bg(tint.alpha(0.18)))
    .child(icon(Icon::Alert, 13.5, tint))
    .child(div().flex_1().min_w_0().child(SharedString::from(notice.text.clone())))
    .child(icon(Icon::Forward, 13.0, tint))
    .into_any_element()
}

fn draw_ready(v: &DashboardReady, root: &Root, narrow: bool, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let vp_w = window.viewport_size().width;
    let pane_w = vp_w - sidebar_width(vp_w, root.local.sidebar_collapsed) - pane_side(vp_w) * 2.0;
    let tight = pane_w < px(680.0);
    let compact = narrow || (v.others.is_some() && v.budget.is_some()) || window.viewport_size().height <= px(600.0);
    let hero_scrim = div().absolute().inset_0().bg(linear_gradient(
        90.0,
        linear_color_stop(hex(0x060813), 0.28),
        linear_color_stop(hexa(0x06081326), 0.88),
    ));
    let spend_card = div()
        .relative()
        .flex()
        .flex_none()
        .items_center()
        .justify_between()
        .min_h(if compact { px(90.0) } else { px(112.0) })
        .px(if narrow { px(20.0) } else { px(24.0) })
        .py(if compact { px(10.0) } else { px(16.0) })
        .rounded(px(12.0))
        .border_1()
        .border_color(LINE)
        .bg(hex(0x060813))
        .overflow_hidden()
        .child(HeroField::canvas(Some(v.writing_ratio), root.is_covered()))
        .child(hero_scrim)
        .child(
            div()
                .relative()
                .flex()
                .items_center()
                .gap(if narrow { px(24.0) } else { px(38.0) })
                .child(
                    div()
                        .child(div().text_size(px(12.0)).text_color(FOG).child("Session spend"))
                        .child(
                            div()
                                .mt(px(4.0))
                                .medium()
                                .text_size(if narrow { px(32.0) } else { px(38.0) })
                                .line_height(px(42.0))
                                .text_color(PAPER)
                                .child(said("ready-spend", v.spend.clone())),
                        ),
                )
                .child(
                    div().child(div().text_size(px(12.0)).text_color(FOG).child("Uptime")).child(
                        div()
                            .mt(px(4.0))
                            .medium()
                            .text_size(if narrow { px(32.0) } else { px(38.0) })
                            .line_height(px(42.0))
                            .text_color(PAPER)
                            .child(said("ready-uptime", v.uptime.clone())),
                    ),
                ),
        )
        .child(
            div()
                .relative()
                .flex_none()
                .px(px(9.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .bg(hex(0x0d1221))
                .border_1()
                .border_color(LINE)
                .text_size(px(11.5))
                .medium()
                .text_color(PAPER)
                .child(said("ready-model", v.model_name)),
        );

    let meter = |id: &'static str, title: &'static str, value: &str, ratio: f32, tint: gpui::Rgba| {
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .min_w_0()
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .justify_between()
                    .gap(px(8.0))
                    .child(div().strong().text_size(px(13.0)).text_color(PAPER).child(title))
                    .child(
                        div()
                            .mono()
                            .text_size(px(12.0))
                            .text_color(if value == "Unmeasured" || value == "—" { FOG } else { tint })
                            .child(said(id, value.to_owned())),
                    ),
            )
            .child(
                angled_bar(id, title)
                    .segments(if narrow { 22 } else { 28 })
                    .height(14.0)
                    .value(ratio)
                    .color(tint),
            )
    };

    let meters = div()
        .grid()
        .grid_cols(2)
        .gap(if narrow { px(16.0) } else { px(22.0) })
        .flex_none()
        .child(meter("ready-writing", "Writing", &v.writing_tps, v.writing_ratio, ICE))
        .child(meter(
            "ready-reading",
            v.reading_label,
            &v.reading_tps,
            v.reading_ratio,
            PRISM,
        ));

    let state_color = match v.state.tone {
        Tone::Plain => FOG,
        Tone::Ice => ICE,
        other => color(other),
    };
    let chart_header = div()
        .flex()
        .flex_none()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .child(div().text_size(px(11.5)).text_color(FOG).child("Writing · last 5m"))
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .text_size(px(11.5))
                .text_color(state_color)
                .child(state_dot(v.state.tone == Tone::Ice))
                .child(said("ready-state", v.state.text.to_string())),
        );

    let end_color = match v.end.tone {
        Tone::Plain | Tone::Ice => SOFT,
        other => color(other),
    };
    let end_info = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .child(
            div()
                .text_size(px(12.0))
                .line_height(px(17.0))
                .text_color(end_color)
                .child(said("ready-end", v.end.text.to_string())),
        )
        .when(!v.end.more.is_empty(), |d| {
            d.child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(15.0))
                    .text_color(FOG)
                    .one_line()
                    .child(said("ready-end-more", v.end.more.clone())),
            )
        });

    let (effort_names, effort_vals): (Vec<String>, Vec<Settings>) = v.effort.options.iter().cloned().unzip();
    let effort_control = radio_group("reasoning", v.effort.label, Some(v.effort.selected))
        .segments(effort_names)
        .on_pick(cx.processor(move |root, i: usize, _, cx| {
            if let Some(val) = effort_vals.get(i) {
                root.save_settings(val.clone(), cx);
            }
        }));
    let telemetry_footer = div()
        .flex()
        .flex_none()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .pt(px(10.0))
        .border_t_1()
        .border_color(LINE)
        .child(end_info)
        .child(
            div()
                .flex()
                .flex_none()
                .items_center()
                .gap(px(8.0))
                .when(narrow || tight, |d| d.flex_col().items_start().gap(px(3.0)))
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(FOG)
                        .child(said("reasoning-label", v.effort.label)),
                )
                .child(
                    div()
                        .w(if narrow || tight { px(228.0) } else { px(256.0) })
                        .child(effort_control),
                ),
        );

    let telemetry_card = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(210.0))
        .gap(px(12.0))
        .px(if narrow { px(16.0) } else { px(22.0) })
        .py(if compact { px(12.0) } else { px(18.0) })
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .child(meters)
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h(px(86.0))
                .gap(px(6.0))
                .child(chart_header)
                .child(div().flex().flex_1().min_h(px(62.0)).child(speed_chart(&v.chart))),
        )
        .child(telemetry_footer);

    let opencode_btns = match root.hooks.opencode_app().desktop {
        Some(path) => {
            let hooks = root.hooks.clone();
            let open = button("open-opencode", v.actions.open_opencode)
                .hero()
                .look(Look::Go)
                .icon(Icon::Terminal)
                .trailing_icon(Icon::External)
                .on_click(move |_, _, cx| hooks.open_path(&path, cx));
            let setup_text = if tight { "Setup" } else { v.actions.opencode_setup };
            let setup = button("opencode-setup", setup_text)
                .name(v.actions.opencode_setup)
                .when(tight, |b| b.tip(v.actions.opencode_setup))
                .hero()
                .look(Look::Quiet)
                .on_click(cx.listener(|root, _, window, cx| root.open_opencode(window, cx)));
            div().flex().flex_none().items_center().gap(px(8.0)).child(open).child(setup)
        }
        None => {
            let setup = button("setup-opencode", v.actions.setup_opencode)
                .hero()
                .look(Look::Go)
                .icon(Icon::Terminal)
                .on_click(cx.listener(|root, _, window, cx| root.open_opencode(window, cx)));
            div().flex().flex_none().items_center().child(setup)
        }
    };

    let stop_act = v.stop_button.act.clone();
    let stop_btn = button("main", v.stop_button.label)
        .hero()
        .look(Look::DangerOutline)
        .icon(Icon::Stop)
        .disabled(stop_act.is_none())
        .on_click(cx.listener(move |root, event: &ClickEvent, window, cx| {
            root.press_click(stop_act.clone(), event, window, cx);
        }));

    let connect_label: SharedString = v.vpn_link.clone().map_or_else(|| "Connect".into(), SharedString::from);
    let connect_link = link("dash-connect", connect_label)
        .trailing_icon(Icon::Forward)
        .on_click(cx.listener(|root, _, _, cx| root.go(Page::Connect, cx)));

    let actions = div()
        .flex()
        .flex_wrap()
        .flex_none()
        .items_center()
        .justify_between()
        .gap(if tight { px(8.0) } else { px(10.0) })
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(if tight { px(8.0) } else { px(10.0) })
                .child(opencode_btns)
                .child(stop_btn),
        )
        .child(div().flex_none().when(tight, |d| d.max_w(px(160.0))).child(connect_link));

    let budget_banner = v
        .budget
        .as_ref()
        .map(|b| ready_budget_banner(b, root.stats.dash_budget_focus.clone(), window, cx));

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap(if compact { px(9.0) } else { px(14.0) })
        .child(spend_card)
        .children(budget_banner)
        .when_some(v.others.as_ref(), |d, w| d.child(rental_banner(w, false, cx)))
        .child(telemetry_card)
        .child(actions)
        .into_any_element()
}

fn speed_chart(c: &Chart) -> impl IntoElement + use<> {
    let heights: Vec<Option<f32>> = c.columns.iter().map(|c| c.as_ref().map(|c| c.height)).collect();
    let tips: Vec<_> = c.columns.iter().map(|c| c.as_ref().map(|c| c.tip.clone().into())).collect();
    let lines = c.lines.iter().map(|(height, number)| (*height, number.clone().into()));
    columns_sparse("speed", c.spoken.clone(), &heights)
        .line_style()
        .lines(lines)
        .ends(c.from, c.to)
        .empty(c.empty)
        .live(c.columns.last().is_some_and(|c| c.as_ref().is_some_and(|c| c.live)))
        .tip(move |i| tips.get(i).cloned().flatten())
}
