//! V3 collapsible left sidebar (186 px wide, 80 px slim on macOS to clear the window buttons, 56 px slim elsewhere) with 5 navigation items and a pinned live status card.
use crate::icon::{Icon, icon, logo, logo_mark};
use crate::parts::{Press, said, tooltip};
use crate::shell::{Page, Root};
use crate::theme::*;
use crate::title_bar::{title_bar, window_buttons};
use gpui::{
    AnyElement, App, ClickEvent, Context, Div, InteractiveElement, IntoElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
};
use icepick_view::{BudgetNotice, SidebarView, Tone, rail::MainButton};
use std::time::{Duration, Instant};

/// Start and Stop share actions. After a state change a second click of a double click must not fire the new action.
#[derive(Default)]
pub(crate) struct Guard(Option<Instant>);
impl Guard {
    const TIME: Duration = Duration::from_millis(900);
    pub fn start(&mut self, cx: &App) {
        self.0 = Some(cx.background_executor().now() + Self::TIME);
    }
    /// Starts if the phase word or primary button label has changed.
    pub fn watch(&mut self, old: &icepick_view::RailView, new: &icepick_view::RailView, cx: &App) {
        if (old.word, old.button.label) != (new.word, new.button.label) {
            self.start(cx);
        }
    }
    pub fn holds(&self, cx: &App) -> bool {
        self.0.is_some_and(|until| cx.background_executor().now() < until)
    }
}

pub fn sidebar(root: &Root, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let slim = sidebar_collapsed(window.viewport_size().width, root.local.sidebar_collapsed);
    let lost = root.hooks.lost().is_some();
    let covered = root.is_covered();
    let v = root.sidebar_view(cx);
    let pad_x = if slim { px(7.0) } else { px(12.0) };

    let traffic = window_buttons(&root.hooks, slim, window).map(|btns| {
        title_bar("sidebar-top", window, cx)
            .h(px(36.0))
            .mx(-pad_x)
            .px(if slim { px(0.0) } else { px(16.0) })
            .when(slim, |d| d.justify_center())
            .child(btns)
    });

    let toggle_label = if slim { "Expand sidebar" } else { "Collapse sidebar" };
    let toggle_icon = if slim { Icon::SidebarExpand } else { Icon::SidebarCollapse };
    let toggle_press = Press {
        id: "sidebar-toggle".into(),
        name: toggle_label.into(),
        role: Role::Button,
        radius: px(6.0),
        focus: None,
        ring: false,
        on_click: (!covered).then(|| {
            Box::new(cx.listener(|root, _: &ClickEvent, window, cx| {
                root.toggle_sidebar(window, cx);
            })) as _
        }),
    };
    let toggle = if covered {
        toggle_press.build_inert(window, cx)
    } else {
        toggle_press.build(window, cx)
    }
    .flex()
    .flex_none()
    .items_center()
    .justify_center()
    .size(px(28.0))
    .rounded(px(6.0))
    .text_color(FOG)
    .when(!covered, |d| {
        d.hover(|s| s.bg(RAISED_2).text_color(PAPER)).tooltip(tooltip(toggle_label))
    })
    .child(icon(toggle_icon, 16.0, FOG));

    let identity = if slim {
        div()
            .flex()
            .flex_col()
            .flex_none()
            .items_center()
            .gap(px(10.0))
            .pt(if traffic.is_some() { px(4.0) } else { px(14.0) })
            .pb(px(16.0))
            .child(logo_mark(PAPER))
            .child(toggle)
    } else {
        div()
            .flex()
            .flex_none()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .pt(if traffic.is_some() { px(4.0) } else { px(16.0) })
            .pb(px(20.0))
            .pl(px(4.0))
            .child(logo(PAPER))
            .child(toggle)
    };

    let nav_items: [(Page, &'static str, Icon); 5] = [
        (Page::Main, "Dashboard", Icon::Dashboard),
        (Page::Market, "Market", Icon::Market),
        (Page::Connect, "Connect", Icon::Connect),
        (Page::Stats, "Stats", Icon::Stats),
        (Page::Settings(root.settings.tab), "Settings", Icon::Gear),
    ];
    let nav = div()
        .id("sidebar-nav")
        .role(Role::Navigation)
        .aria_label("Main")
        .flex()
        .flex_col()
        .gap(px(5.0))
        .children(
            nav_items
                .into_iter()
                .map(|(page, label, glyph)| nav_button(page, label, glyph, root, slim, lost, covered, window, cx)),
        );

    let pinned = div()
        .flex()
        .flex_col()
        .flex_none()
        .gap(px(8.0))
        .mt_auto()
        .children(
            v.budget
                .as_ref()
                .map(|b| budget_pill(b, !lost && !covered, slim, root.stats.rail_budget_focus.clone(), window, cx)),
        )
        .child(status_card(&v, slim, covered, window, cx));

    div()
        .id("sidebar")
        .flex()
        .flex_col()
        .size_full()
        .bg(RAIL)
        .border_r_1()
        .border_color(LINE)
        .px(pad_x)
        .pb(px(14.0))
        .children(traffic)
        .child(identity)
        .child(nav)
        .child(div().flex_1())
        .child(pinned)
        .into_any_element()
}

#[allow(clippy::too_many_arguments)]
fn nav_button(
    page: Page,
    label: &'static str,
    glyph: Icon,
    root: &Root,
    slim: bool,
    lost: bool,
    covered: bool,
    window: &mut Window,
    cx: &mut Context<Root>,
) -> AnyElement {
    let active = if lost {
        page == Page::Main
    } else {
        match (root.local.page, page) {
            (Page::Settings(_), Page::Settings(_)) => true,
            (a, b) => a == b,
        }
    };
    let enabled = !covered && (!lost || page == Page::Main);
    let fg = if active {
        ICE
    } else if !lost || page == Page::Main {
        SOFT
    } else {
        FOG.alpha(0.5)
    };
    let focus = match page {
        Page::Stats => Some(root.stats.stats_button_focus.clone()),
        _ => None,
    };
    let on_click = enabled.then(|| {
        Box::new(cx.listener(move |root, _: &ClickEvent, window, cx| match page {
            Page::Stats => root.open_stats(None, window, cx),
            Page::Settings(_) => root.open_settings(cx),
            other => root.go(other, cx),
        })) as _
    });
    let press = Press {
        id: (gpui::ElementId::from("nav"), label).into(),
        name: label.into(),
        role: Role::Button,
        radius: px(8.0),
        focus,
        ring: false,
        on_click,
    };
    let base = if covered {
        press.build_inert(window, cx)
    } else {
        press.build(window, cx).aria_selected(active)
    };
    base.flex()
        .flex_none()
        .items_center()
        .when(slim, |d| d.justify_center())
        .when(!slim, |d| d.px(px(12.0)).gap(px(12.0)))
        .w_full()
        .h(px(38.0))
        .rounded(px(8.0))
        .when(active, |d| d.bg(hex(0x12303c)))
        .text_size(px(13.5))
        .medium()
        .text_color(fg)
        .when(enabled && !active, |d| d.hover(|s| s.bg(RAISED_2).text_color(PAPER)))
        .when(active, |d| {
            d.child(
                div()
                    .absolute()
                    .left_0()
                    .top(px(10.0))
                    .h(px(18.0))
                    .w(px(2.5))
                    .rounded_r(px(3.0))
                    .bg(ICE),
            )
        })
        .child(icon(glyph, 17.0, fg))
        .when(!slim, |d| d.child(div().one_line().child(label)))
        .when(slim, |d| d.tooltip(tooltip(label)))
        .into_any_element()
}

fn budget_pill(
    notice: &BudgetNotice,
    interactive: bool,
    slim: bool,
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
    let border = tint.alpha(0.32);
    let kind = notice.kind;
    let press = Press {
        id: "rail-budget".into(),
        name: notice.spoken.clone().into(),
        role: Role::Link,
        radius: px(8.0),
        focus: Some(focus.clone()),
        ring: false,
        on_click: interactive.then(|| {
            Box::new(cx.listener(move |root, _: &ClickEvent, window, cx| {
                root.open_stats_from(Some(kind), Some(focus.clone()), window, cx);
            })) as _
        }),
    };
    press
        .build(window, cx)
        .flex()
        .flex_none()
        .when(slim, |d| d.items_center().justify_center())
        .when(!slim, |d| d.items_start())
        .gap(px(6.0))
        .w_full()
        .min_h(px(32.0))
        .px(if slim { px(4.0) } else { px(9.0) })
        .py(px(6.0))
        .rounded(px(8.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_size(px(11.5))
        .line_height(px(15.0))
        .strong()
        .text_color(tint)
        .when(interactive, |d| d.hover(|s| s.bg(tint.alpha(0.18))))
        .child(
            div()
                .flex_none()
                .when(!slim, |d| d.pt(px(1.0)))
                .child(icon(Icon::Alert, 13.0, tint)),
        )
        .when(!slim, |d| {
            d.child(div().flex_1().min_w_0().child(SharedString::from(notice.text.clone())))
        })
        .tooltip(tooltip(notice.text.clone()))
        .into_any_element()
}

fn status_card(v: &SidebarView, slim: bool, covered: bool, window: &mut Window, cx: &mut Context<Root>) -> gpui::Stateful<Div> {
    let dot_color = color(v.dot_tone);
    let dot = div().flex_none().size(px(7.0)).rounded_full().bg(dot_color);
    let mut status_tip = match &v.spend_time {
        Some(st) => format!("GPU · {} · {st}", v.status_label),
        None => format!("GPU · {}", v.status_label),
    };
    if let Some(others) = &v.others {
        status_tip.push_str(" · ");
        status_tip.push_str(others);
    }
    let head_press = Press {
        id: "sidebar-status".into(),
        name: status_tip.clone().into(),
        role: Role::Button,
        radius: px(6.0),
        focus: None,
        ring: false,
        on_click: (!covered).then(|| {
            Box::new(cx.listener(|root, _: &ClickEvent, _, cx| {
                root.go(Page::Main, cx);
            })) as _
        }),
    };
    let head_base = if covered {
        head_press.build_inert(window, cx)
    } else {
        head_press.build(window, cx)
    };
    let short_status: SharedString = if v.status_label.starts_with("Starting ") {
        v.status_label.trim_start_matches("Starting ").to_owned().into()
    } else if v.status_label == "Not monitored" {
        "Lost".into()
    } else if v.status_label == "Action needed" {
        "Action".into()
    } else if v.status_label == "No response" {
        "Stalled".into()
    } else if v.status_label == "Restarting" {
        "Restart".into()
    } else {
        v.status_label.clone().into()
    };
    let head = if slim {
        head_base
            .flex()
            .flex_col()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .text_size(if short_status.len() > 6 { px(8.5) } else { px(10.0) })
            .line_height(px(13.0))
            .medium()
            .text_color(PAPER)
            .when(!covered, |d| d.hover(|s| s.text_color(ICE)))
            .child(dot)
            .child(div().one_line().child(short_status))
            .when(!covered, |d| d.tooltip(tooltip(status_tip)))
    } else {
        head_base
            .flex()
            .items_center()
            .gap(px(8.0))
            .w_full()
            .text_size(px(13.0))
            .line_height(px(18.0))
            .medium()
            .text_color(PAPER)
            .when(!covered, |d| d.hover(|s| s.text_color(ICE)))
            .child(dot)
            .child(div().one_line().child(SharedString::from(v.status_label.clone())))
    };

    let spend_el = v.spend_time.as_ref().map(|st| {
        if slim {
            let first = st.split(" · ").next().unwrap_or(st).to_owned();
            div()
                .mono()
                .text_size(px(9.5))
                .line_height(px(13.0))
                .text_color(FOG)
                .one_line()
                .child(first)
        } else {
            div()
                .mono()
                .text_size(px(11.5))
                .line_height(px(16.0))
                .text_color(SOFT)
                .one_line()
                .child(SharedString::from(st.clone()))
        }
    });

    let others_el = v.others.as_ref().map(|text| {
        if slim {
            div()
                .id("sidebar-others")
                .role(Role::Status)
                .aria_label(text.clone())
                .flex()
                .flex_none()
                .items_center()
                .justify_center()
                .size(px(24.0))
                .rounded(px(6.0))
                .bg(AMBER.alpha(0.12))
                .border_1()
                .border_color(AMBER.alpha(0.35))
                .text_size(px(12.0))
                .strong()
                .text_color(AMBER)
                .child(format!("+{}", v.other_count))
                .when(!covered, |d| d.tooltip(tooltip(text.clone())))
        } else {
            div()
                .id("sidebar-others")
                .flex()
                .flex_none()
                .items_start()
                .gap(px(5.0))
                .px(px(7.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .bg(AMBER.alpha(0.10))
                .border_1()
                .border_color(AMBER.alpha(0.32))
                .text_size(px(11.0))
                .line_height(px(14.5))
                .medium()
                .text_color(AMBER)
                .child(div().flex_none().pt(px(1.5)).child(icon(Icon::Alert, 11.5, AMBER)))
                .child(div().flex_1().min_w_0().child(said("sidebar-others-text", text.clone())))
        }
    });

    // Rendered ONLY when SidebarView.action is Some (always None on Dashboard).
    let action_el = v.action.as_ref().map(|btn| sidebar_action(btn, slim, covered, window, cx));

    div()
        .id("sidebar-card")
        .flex()
        .flex_col()
        .when(slim, |d| d.items_center().mx(-px(3.0)).px(px(2.0)).py(px(10.0)).gap(px(6.0)))
        .when(!slim, |d| d.p(px(12.0)).gap(px(8.0)))
        .rounded(px(10.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .child(head)
        .children(spend_el)
        .children(others_el)
        .children(action_el)
}

fn sidebar_action(btn: &MainButton, slim: bool, covered: bool, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let act = (!covered).then(|| btn.act.clone()).flatten();
    let enabled = act.is_some();
    let glyph = btn.icon.map(Icon::from);
    let is_reconnect = btn.look == icepick_view::rail::Look::Start;
    let fg = if btn.act.is_none() {
        FOG
    } else if is_reconnect {
        ICE
    } else {
        hex(0xffafb4)
    };
    let press = Press {
        id: "sidebar-action".into(),
        name: btn.label.into(),
        role: Role::Button,
        radius: px(7.0),
        focus: None,
        ring: false,
        on_click: act.map(|act| {
            Box::new(cx.listener(move |root, event: &ClickEvent, window, cx| {
                root.press_click(Some(act.clone()), event, window, cx);
            })) as _
        }),
    };
    let base = if covered {
        press.build_inert(window, cx)
    } else {
        press.build(window, cx)
    };
    base.flex()
        .flex_none()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .h(px(30.0))
        .when(slim, |d| d.w(px(33.0)))
        .when(slim && !is_reconnect, |d| d.flex_col().gap(px(1.0)).h(px(40.0)))
        .when(!slim, |d| d.w_full().px(px(4.0)))
        .rounded(px(7.0))
        .border_1()
        .border_color(if enabled { EDGE } else { LINE })
        .bg(RAISED_2)
        .when(!is_reconnect && btn.act.is_some(), |d| {
            d.bg(hex(0x281b28)).border_color(hex(0x6b3f50))
        })
        .text_size(px(11.5))
        .medium()
        .text_color(fg)
        .when(enabled, |d| {
            d.hover(move |s| {
                if is_reconnect {
                    s.bg(PICKED).border_color(ICE)
                } else {
                    s.bg(hex(0x3a202b)).border_color(hex(0xb05c70)).text_color(hex(0xffafb4))
                }
            })
        })
        .children(glyph.map(|g| icon(g, 14.0, fg)))
        .when(slim && !is_reconnect, |d| {
            d.child(
                div()
                    .strong()
                    .text_size(px(10.0))
                    .line_height(px(12.0))
                    .child(if btn.label == "Cancel start" { "Cancel" } else { "Stop" }),
            )
        })
        .when(!slim, |d| d.child(btn.label))
        .when(slim, |d| d.tooltip(tooltip(btn.label)))
        .into_any_element()
}
