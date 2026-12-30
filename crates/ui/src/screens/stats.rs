//! Cumulative spend, chart, facts, spending limits, breakdown and recent session ledger.
use crate::parts::{Look, angled_bar, columns, gauge, item_list, link, radio_group, said, scroll_area, select, switch, tooltip};
use crate::shell::{Ask, Page, Root};
use crate::theme::*;
use gpui::{
    AnyElement, Context, Div, FocusHandle, InteractiveElement, IntoElement, MouseButton, ParentElement, Rgba, Role, ScrollHandle,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Window, canvas, div, point, prelude::FluentBuilder, px,
};
use icepick_model::{Period, Usd};
use icepick_view::{
    BudgetKind, Group, StatsView, Tone,
    stats::{
        GroupRow, LimitRow, LimitsView, SessionItem, SessionTag, SpendChart, next_auto_stop_settings, next_budget_settings,
        would_stop_running_gpu,
    },
};
use std::{cell::Cell, rc::Rc};

const PAGE_STEP: usize = 6;
const BAR_INDIGO: Rgba = hex(0x5f69ab);
const BAR_PRISM: Rgba = hex(0x9878ee);

/// Per-window Stats screen state (only limits & auto-stop persist in Settings).
pub struct Memory {
    pub period: Period,
    pub group: Group,
    pub shown: usize,
    pub scroll: ScrollHandle,
    pub return_to: Page,
    pub return_focus: Option<FocusHandle>,
    pub stats_button_focus: FocusHandle,
    pub rail_budget_focus: FocusHandle,
    pub dash_today_focus: FocusHandle,
    pub dash_budget_focus: FocusHandle,
    pub back_focus: FocusHandle,
    pub daily_focus: FocusHandle,
    pub monthly_focus: FocusHandle,
    pub(crate) scroll_to_limits: Rc<Cell<bool>>,
}
impl Memory {
    pub fn new(cx: &mut Context<Root>) -> Self {
        Self {
            period: Period::Days7,
            group: Group::Gpu,
            shown: PAGE_STEP,
            scroll: ScrollHandle::new(),
            return_to: Page::Main,
            return_focus: None,
            stats_button_focus: cx.focus_handle().tab_stop(true),
            rail_budget_focus: cx.focus_handle().tab_stop(true),
            dash_today_focus: cx.focus_handle().tab_stop(true),
            dash_budget_focus: cx.focus_handle().tab_stop(true),
            back_focus: cx.focus_handle(),
            daily_focus: cx.focus_handle().tab_stop(true),
            monthly_focus: cx.focus_handle().tab_stop(true),
            scroll_to_limits: Rc::new(Cell::new(false)),
        }
    }
}

impl Root {
    /// Opens Stats, preserving the originating page on re-entry.
    /// `focus_limit = Some(kind)` jumps to Spending limits with 12 px clearance and focuses that select.
    pub fn open_stats(&mut self, focus_limit: Option<BudgetKind>, window: &mut Window, cx: &mut Context<Self>) {
        self.open_stats_from(focus_limit, None, window, cx);
    }
    /// Opens Stats while remembering the exact trigger `FocusHandle` so Escape restores focus cleanly.
    pub(crate) fn open_stats_from(
        &mut self,
        focus_limit: Option<BudgetKind>,
        origin: Option<FocusHandle>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.local.page != Page::Stats {
            self.stats.return_to = self.local.page;
            self.stats.return_focus = origin.or_else(|| match (focus_limit, self.local.page) {
                (Some(_), _) => window.focused(cx).or_else(|| Some(self.stats.rail_budget_focus.clone())),
                (None, Page::Main) => Some(self.stats.stats_button_focus.clone()),
                (None, _) => window.focused(cx),
            });
        }
        self.go(Page::Stats, cx);
        match focus_limit {
            Some(kind) => {
                self.stats.scroll_to_limits.set(true);
                let target = match kind {
                    BudgetKind::Daily => &self.stats.daily_focus,
                    BudgetKind::Monthly => &self.stats.monthly_focus,
                };
                window.focus(target, cx);
            }
            None => {
                self.stats.scroll_to_limits.set(false);
                self.stats.scroll.set_offset(point(px(0.0), px(0.0)));
                window.focus(&self.stats.back_focus, cx);
            }
        }
        cx.notify();
    }
    pub(crate) fn set_stats_period(&mut self, period: Period, cx: &mut Context<Self>) {
        if self.stats.period != period {
            self.stats.period = period;
            self.stats.shown = PAGE_STEP;
            self.stats.scroll.set_offset(point(px(0.0), px(0.0)));
            cx.notify();
        }
    }
    pub(crate) fn set_stats_group(&mut self, group: Group, cx: &mut Context<Self>) {
        if self.stats.group != group {
            self.stats.group = group;
            cx.notify();
        }
    }
    pub(crate) fn show_more_stats(&mut self, cx: &mut Context<Self>) {
        self.stats.shown += PAGE_STEP;
        cx.notify();
    }
    pub(crate) fn change_budget(&mut self, kind: BudgetKind, cap: Option<Usd>, window: &mut Window, cx: &mut Context<Self>) {
        let candidate = next_budget_settings(&self.snapshot.settings, kind, cap);
        if candidate == self.snapshot.settings {
            return;
        }
        if would_stop_running_gpu(&self.snapshot, &candidate, self.now()) {
            let q = icepick_view::question::stop_for_budget(candidate);
            let ask = Ask::new(q.title, q.text, q.no).answer("Apply and stop", Look::Danger, move |root, _, cx| {
                let fresh = next_budget_settings(&root.snapshot.settings, kind, cap);
                root.save_settings(fresh, cx);
            });
            self.ask(ask, window, cx);
        } else {
            self.save_settings(candidate, cx);
        }
    }
    pub(crate) fn change_auto_stop(&mut self, on: bool, window: &mut Window, cx: &mut Context<Self>) {
        let candidate = next_auto_stop_settings(&self.snapshot.settings, on);
        if candidate == self.snapshot.settings {
            return;
        }
        if would_stop_running_gpu(&self.snapshot, &candidate, self.now()) {
            let q = icepick_view::question::stop_for_budget(candidate);
            let ask = Ask::new(q.title, q.text, q.no).answer("Apply and stop", Look::Danger, move |root, _, cx| {
                let fresh = next_auto_stop_settings(&root.snapshot.settings, on);
                root.save_settings(fresh, cx);
            });
            self.ask(ask, window, cx);
        } else {
            self.save_settings(candidate, cx);
        }
    }
}

/// Right-aligned 244 × 35 period switcher inside the 52 px pinned Stats header.
pub fn period(root: &Root, cx: &mut Context<Root>) -> impl IntoElement + use<> {
    let idx = Period::ALL.iter().position(|p| *p == root.stats.period).unwrap_or(1);
    let segments = radio_group("stats-period", "Spending period", Some(idx))
        .segments(["Today", "7d", "30d", "All"])
        .on_pick(cx.processor(|root, i: usize, _, cx| {
            if let Some(&period) = Period::ALL.get(i) {
                root.set_stats_period(period, cx);
            }
        }));
    div()
        .flex_none()
        .w(px(244.0))
        .track_focus(&root.stats.back_focus)
        // Prevent dragging or double-click zooming the title bar when interacting with period segments.
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(segments)
}

pub fn page(root: &Root, window: &Window, cx: &mut Context<Root>) -> AnyElement {
    let vp = window.viewport_size().width;
    let rail = sidebar_width(vp, root.local.sidebar_collapsed);
    let side = pane_side(vp);
    let pane_w = (vp - rail).min(MAX_WIDTH - rail);
    let inner_w = f32::from(pane_w - side * 2.0);
    let compact = inner_w < 540.0;

    let v = StatsView::of(
        &root.snapshot,
        root.now(),
        root.stats.period,
        root.stats.group,
        root.stats.shown,
    );
    let chart_el = v.chart.as_ref().map(|c| {
        div()
            .flex_none()
            .mt(px(12.0))
            .h(px(116.0))
            .flex()
            .child(spend_chart(v.period, c))
    });
    let facts_mt = if v.chart.is_some() { px(12.0) } else { px(14.0) };
    let summary_card = div()
        .flex()
        .flex_col()
        .flex_none()
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .px(if compact { px(16.0) } else { px(20.0) })
        .py(if compact { px(14.0) } else { px(16.0) })
        .child(spend_headline(&v, compact, inner_w - 40.0))
        .children(chart_el)
        .child(
            div()
                .mt(facts_mt)
                .pt(px(12.0))
                .border_t_1()
                .border_color(LINE)
                .child(facts_row(&v.facts, px(0.0))),
        );
    let breakdown_el = v
        .breakdown
        .as_ref()
        .map(|rows| breakdown_section(v.group, rows, compact, inner_w, cx));

    let content = div()
        .flex()
        .flex_col()
        .px(side)
        .pb(PANE_BOTTOM)
        .child(summary_card)
        .child(limits_section(&v.limits, root, compact, cx))
        .children(breakdown_el)
        .child(sessions_section(&v, compact, cx));

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .mx(-side)
        .mb(-PANE_BOTTOM)
        .child(scroll_area("stats-scroll", content).handle(&root.stats.scroll))
        .into_any_element()
}

fn spend_headline(v: &StatsView, compact: bool, inner_w: f32) -> Div {
    let gap = if compact { 9.0 } else { 12.0 };
    let spent_w = 42.0_f32;
    let live_w = v.live.as_ref().map_or(0.0, |(text, _)| text.len() as f32 * 7.5 + 16.0);
    let range_w = if v.range.is_empty() {
        0.0
    } else {
        v.range.len() as f32 * 7.2 + 8.0
    };
    let amount_w = |sz: f32| v.total.len() as f32 * (sz * 0.48);
    let gaps = |items: usize| gap * items.saturating_sub(1) as f32;

    let (font_size, inline_range, inline_live) = {
        let base_items = 2 + usize::from(v.live.is_some()) + usize::from(!v.range.is_empty());
        if amount_w(70.0) + spent_w + live_w + range_w + gaps(base_items) <= inner_w {
            (70.0, true, true)
        } else if amount_w(70.0) + spent_w + live_w + gaps(2 + usize::from(v.live.is_some())) <= inner_w {
            (70.0, false, true)
        } else if amount_w(56.0) + spent_w + live_w + gaps(2 + usize::from(v.live.is_some())) <= inner_w {
            (56.0, false, true)
        } else if amount_w(44.0) + spent_w + live_w + gaps(2 + usize::from(v.live.is_some())) <= inner_w {
            (44.0, false, true)
        } else {
            (44.0, false, false)
        }
    };

    let live_badge = |(text, tone): &(String, Tone)| {
        let tint = color(*tone);
        div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(6.0))
            .whitespace_nowrap()
            .child(div().flex_none().size(px(7.0)).rounded_full().bg(tint))
            .child(
                div()
                    .text_size(px(13.0))
                    .line_height(px(19.0))
                    .medium()
                    .text_color(tint)
                    .child(SharedString::from(text.clone())),
            )
    };

    let base_pb = if font_size >= 70.0 {
        px(10.0)
    } else if font_size >= 56.0 {
        px(8.0)
    } else {
        px(6.0)
    };
    let row = div()
        .id("stats-headline")
        .flex()
        .flex_none()
        .items_end()
        .h(px(66.0))
        .gap(px(gap))
        .when(!inline_range && !v.range.is_empty(), |d| d.tooltip(tooltip(v.range.clone())))
        .child(
            div()
                .flex_none()
                .display(font_size)
                .text_color(PAPER)
                .child(said("stats-total", v.total.clone())),
        )
        .child(
            div()
                .flex_none()
                .pb(base_pb)
                .text_color(SOFT)
                .text_size(px(14.0))
                .line_height(px(20.0))
                .whitespace_nowrap()
                .child("spent"),
        )
        .when(inline_live, |d| {
            d.when_some(v.live.as_ref(), |d, live| d.child(live_badge(live).pb(base_pb)))
        })
        .child(div().flex_1().min_w_0())
        .when(inline_range && !v.range.is_empty(), |d| {
            d.child(
                div()
                    .flex_none()
                    .pb(base_pb)
                    .text_color(FOG)
                    .text_size(px(13.0))
                    .line_height(px(19.0))
                    .whitespace_nowrap()
                    .child(said("stats-range", v.range.clone())),
            )
        });

    let wrap = div().flex().flex_col().flex_none().child(row);
    if !inline_live && let Some(live) = &v.live {
        wrap.child(div().flex().mt(px(4.0)).child(live_badge(live)))
    } else {
        wrap
    }
}

fn spend_chart(period: Period, c: &SpendChart) -> impl IntoElement + use<> {
    let heights: Vec<f32> = c.buckets.iter().map(|b| b.height).collect();
    let tips: Vec<SharedString> = c.buckets.iter().map(|b| b.tip.clone().into()).collect();
    let labels: Vec<SharedString> = c.labels.iter().cloned().map(Into::into).collect();
    let lines = c.lines.iter().map(|(h, text)| (*h, text.clone().into()));
    columns(("stats-chart", period as usize), c.spoken.clone(), &heights)
        .colors(BAR_INDIGO, ICE)
        .buckets(labels)
        .lines(lines)
        .ends(c.ends[0].clone(), c.ends[1].clone())
        .live(c.live_last)
        .tip(move |i| tips.get(i).cloned())
}

fn facts_row(facts: &[icepick_view::stats::Fact; 3], mt: gpui::Pixels) -> Div {
    const IDS: [&str; 3] = ["stats-fact-runtime", "stats-fact-tokens", "stats-fact-rate"];
    let one = |(i, f): (usize, &icepick_view::stats::Fact)| {
        div()
            .id(("stats-fact", i))
            .flex_none()
            .when_some(f.tip.clone(), |d, tip| d.tooltip(tooltip(tip)))
            .child(
                div()
                    .strong()
                    .text_size(px(17.0))
                    .line_height(px(22.0))
                    .text_color(PAPER)
                    .child(said(IDS[i], f.value.clone())),
            )
            .child(
                div()
                    .text_color(FOG)
                    .text_size(px(12.0))
                    .line_height(px(17.4))
                    .whitespace_nowrap()
                    .child(f.label),
            )
    };
    div()
        .flex()
        .flex_none()
        .justify_between()
        .gap(px(18.0))
        .mt(mt)
        .children(facts.iter().enumerate().map(one))
}

fn limits_section(limits: &LimitsView, root: &Root, compact: bool, cx: &mut Context<Root>) -> Div {
    let pad_x = if compact { px(12.0) } else { px(16.0) };
    let pair = div()
        .grid()
        .grid_cols(2)
        .child(limit_cell(&limits.daily, &root.stats.daily_focus, compact, cx))
        .child(
            div()
                .relative()
                .child(limit_cell(&limits.monthly, &root.stats.monthly_focus, compact, cx))
                .child(div().absolute().top_0().bottom_0().left_0().w(px(1.0)).bg(LINE)),
        );

    let sw = switch("stats-auto", "Auto-stop at limit", limits.auto_stop);
    let sw = if limits.any_set {
        sw.on_change(cx.processor(|root, on: bool, window, cx| root.change_auto_stop(on, window, cx)))
    } else {
        sw
    };
    let switch_row = div()
        .id("stats-auto-row")
        .h(px(48.0))
        .px(pad_x)
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .tooltip(tooltip(limits.auto_tip))
        .child(
            div()
                .flex()
                .items_baseline()
                .gap(px(8.0))
                .min_w_0()
                .child(
                    div()
                        .strong()
                        .text_size(px(14.0))
                        .line_height(px(19.0))
                        .text_color(if limits.any_set { PAPER } else { FOG })
                        .whitespace_nowrap()
                        .child("Auto-stop at limit"),
                )
                .when_some(limits.auto_note, |d, note| {
                    d.child(
                        div()
                            .text_size(px(12.0))
                            .line_height(px(17.0))
                            .text_color(FOG)
                            .one_line()
                            .child(said("stats-auto-note", note)),
                    )
                }),
        )
        .child(sw);

    let pending = root.stats.scroll_to_limits.clone();
    let autoscroll = canvas(
        move |bounds, window, _| {
            if pending.replace(false) {
                window.request_autoscroll(bounds);
            }
        },
        |_, _, _, _| (),
    )
    .absolute()
    .inset_0();

    div()
        .relative()
        .flex_none()
        .mt(px(22.0))
        .child(
            div()
                .id("stats-limits-heading")
                .role(Role::Heading)
                .aria_label("Spending limits")
                .heading()
                .mb(px(10.0))
                .child("Spending limits"),
        )
        .child(item_list([pair.into_any_element(), switch_row.into_any_element()]))
        .child(autoscroll)
}

fn limit_cell(row: &LimitRow, focus: &FocusHandle, compact: bool, cx: &mut Context<Root>) -> Stateful<Div> {
    let (select_id, gauge_id, cell_id, spent_id, suffix_id, pct_id) = match row.kind {
        BudgetKind::Daily => (
            "stats-daily",
            "stats-daily-used",
            "stats-daily-cell",
            "stats-daily-spent",
            "stats-daily-suffix",
            "stats-daily-pct",
        ),
        BudgetKind::Monthly => (
            "stats-monthly",
            "stats-monthly-used",
            "stats-monthly-cell",
            "stats-monthly-spent",
            "stats-monthly-suffix",
            "stats-monthly-pct",
        ),
    };
    let pad_x = if compact { px(12.0) } else { px(16.0) };
    let select_w = if compact { px(76.0) } else { px(80.0) };

    let (names, caps): (Vec<SharedString>, Vec<Option<Usd>>) =
        row.options.iter().map(|(label, cap)| (label.clone().into(), *cap)).unzip();
    let kind = row.kind;
    let picker = select(select_id, row.label, names, row.selected)
        .focus(focus)
        .on_pick(cx.processor(move |root, i: usize, window, cx| {
            if let Some(&cap) = caps.get(i) {
                root.change_budget(kind, cap, window, cx);
            }
        }));

    let (amount_color, pct_color, fill_color) = match row.tone {
        Tone::Plain => (PAPER, SOFT, LINE),
        Tone::Ice | Tone::Mint => (PAPER, SOFT, ICE),
        Tone::Amber => (AMBER, AMBER, AMBER),
        Tone::Red => (RED, RED, RED),
    };

    div()
        .id(cell_id)
        .min_w_0()
        .px(pad_x)
        .pt(px(12.0))
        .pb(px(15.0))
        .tooltip(tooltip(row.tip))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .h(px(36.0))
                .child(
                    div()
                        .min_w_0()
                        .strong()
                        .text_size(px(14.0))
                        .line_height(px(19.0))
                        .text_color(PAPER)
                        .one_line()
                        .child(row.label),
                )
                .child(div().flex_none().w(select_w).child(picker)),
        )
        .child(
            div()
                .mt(px(10.0))
                .h(px(19.0))
                .flex()
                .items_baseline()
                .justify_between()
                .gap(px(6.0))
                .child(
                    div()
                        .flex()
                        .items_baseline()
                        .min_w_0()
                        .one_line()
                        .child(
                            div()
                                .strong()
                                .text_color(amount_color)
                                .whitespace_nowrap()
                                .child(said(spent_id, row.spent.clone())),
                        )
                        .child(
                            div()
                                .text_color(FOG)
                                .whitespace_nowrap()
                                .child(said(suffix_id, row.suffix.clone())),
                        ),
                )
                .when_some(row.percent.clone(), |d, pct| {
                    d.child(
                        div()
                            .flex_none()
                            .text_color(pct_color)
                            .whitespace_nowrap()
                            .child(said(pct_id, pct)),
                    )
                }),
        )
        .child(
            div().mt(px(9.0)).child(
                angled_bar(gauge_id, row.spoken.clone())
                    .segments(if compact { 20 } else { 28 })
                    .height(13.0)
                    .value(row.fraction)
                    .color(fill_color),
            ),
        )
}

fn breakdown_section(group: Group, rows: &[GroupRow], compact: bool, inner_w: f32, cx: &mut Context<Root>) -> Div {
    let pad_x = if compact { px(12.0) } else { px(16.0) };
    let group_idx = Group::ALL.iter().position(|g| *g == group).unwrap_or(0);
    let segments = radio_group("stats-by", "Group spending", Some(group_idx))
        .segments(["By GPU", "By provider", "By model"])
        .on_pick(cx.processor(|root, i: usize, _, cx| {
            if let Some(&g) = Group::ALL.get(i) {
                root.set_stats_group(g, cx);
            }
        }));
    let header = div()
        .px(pad_x)
        .py(px(10.0))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .child(
            div()
                .id("stats-breakdown-heading")
                .role(Role::Heading)
                .aria_label("Breakdown")
                .heading()
                .whitespace_nowrap()
                .child("Breakdown"),
        )
        .child(div().flex_none().w(px(286.0)).child(segments));

    let row_inner = inner_w - 2.0 - if compact { 24.0 } else { 32.0 };
    let items = std::iter::once(header.into_any_element()).chain(
        rows.iter()
            .enumerate()
            .map(|(i, row)| breakdown_row(i, row, compact, row_inner).into_any_element()),
    );
    div().flex_none().mt(px(22.0)).child(item_list(items))
}

fn breakdown_row(i: usize, row: &GroupRow, compact: bool, row_inner: f32) -> Stateful<Div> {
    let (pad_x, gap, name_w, metrics_w, money_w) = if compact {
        (12.0_f32, 8.0_f32, 96.0_f32, 88.0_f32, 56.0_f32)
    } else {
        (16.0_f32, 12.0_f32, 102.0_f32, 99.0_f32, 60.0_f32)
    };
    let money_est = (row.money.len() as f32 * 8.5).max(money_w);
    let bar_room = row_inner - name_w - metrics_w - money_est - gap * 3.0;
    let stack_bar = bar_room < 32.0;

    let fill_color = row.provider.map_or(BAR_PRISM, provider);
    let bar = div()
        .id(("stats-share-tip", i))
        .w_full()
        .tooltip(tooltip(row.share_tip.clone()))
        .child(
            gauge(("stats-share", i), row.spoken.clone())
                .value(row.share)
                .color(fill_color),
        );

    let name_line = div()
        .flex()
        .items_center()
        .gap(px(7.0))
        .min_w_0()
        .when_some(row.provider, |d, p| {
            d.child(div().flex_none().size(px(7.0)).rounded_full().bg(provider(p)))
        })
        .child(
            div()
                .min_w_0()
                .strong()
                .text_size(px(13.0))
                .line_height(px(18.0))
                .text_color(PAPER)
                .child(SharedString::from(row.label.clone())),
        );

    let metrics = div()
        .flex_none()
        .w(px(metrics_w))
        .flex()
        .flex_col()
        .items_end()
        .child(
            div()
                .text_size(px(13.0))
                .line_height(px(19.0))
                .text_color(SOFT)
                .whitespace_nowrap()
                .child(SharedString::from(row.runtime.clone())),
        )
        .child(
            div()
                .id(("stats-group-tok", i))
                .text_size(px(12.0))
                .line_height(px(17.0))
                .text_color(FOG)
                .whitespace_nowrap()
                .when_some(row.tokens_tip.clone(), |d, tip| d.tooltip(tooltip(tip)))
                .child(SharedString::from(row.tokens.clone())),
        );

    let money_col = div().flex_none().min_w(px(money_w)).flex().justify_end().child(
        div()
            .strong()
            .text_size(px(14.0))
            .line_height(px(19.0))
            .text_color(PAPER)
            .whitespace_nowrap()
            .child(SharedString::from(row.money.clone())),
    );

    let base = div()
        .id(("stats-group", i))
        .role(Role::ListItem)
        .aria_label(row.spoken.clone())
        .min_h(px(56.0))
        .px(px(pad_x))
        .py(px(8.0))
        .flex()
        .items_center()
        .gap(px(gap));

    if stack_bar {
        base.child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(name_line)
                .child(bar),
        )
        .child(metrics)
        .child(money_col)
    } else {
        base.child(div().flex_none().w(px(name_w)).min_w_0().child(name_line))
            .child(div().flex_1().min_w(px(32.0)).child(bar))
            .child(metrics)
            .child(money_col)
    }
}

fn sessions_section(v: &StatsView, compact: bool, cx: &mut Context<Root>) -> Div {
    let head = div()
        .flex()
        .items_baseline()
        .justify_between()
        .mb(px(10.0))
        .child(
            div()
                .id("stats-sessions-heading")
                .role(Role::Heading)
                .aria_label("Recent sessions")
                .heading()
                .child("Recent sessions"),
        )
        .when(!v.sessions_meta.is_empty(), |d| {
            d.child(
                div()
                    .text_size(px(12.5))
                    .text_color(FOG)
                    .whitespace_nowrap()
                    .child(said("stats-sessions-meta", v.sessions_meta.clone())),
            )
        });

    let list = if let Some(empty) = v.empty {
        item_list([div()
            .px(px(16.0))
            .py(px(16.0))
            .text_color(FOG)
            .child(said("stats-empty", empty))
            .into_any_element()])
    } else {
        item_list(
            v.sessions
                .iter()
                .enumerate()
                .map(|(i, item)| session_row(i, item, compact).into_any_element()),
        )
    };

    let more = v.has_more.then(|| {
        div()
            .flex()
            .justify_center()
            .mt(px(10.0))
            .child(link("stats-more", "Show more").on_click(cx.listener(|root, _, _, cx| root.show_more_stats(cx))))
    });

    div().flex_none().mt(px(22.0)).child(head).child(list).children(more)
}

fn session_row(i: usize, row: &SessionItem, compact: bool) -> Stateful<Div> {
    let (pad_x, gap, start_w, metrics_w, money_w) = if compact {
        (12.0_f32, 8.0_f32, 50.0_f32, 88.0_f32, 56.0_f32)
    } else {
        (16.0_f32, 12.0_f32, 55.0_f32, 99.0_f32, 60.0_f32)
    };

    let start = div()
        .id(("stats-session-ts", i))
        .flex_none()
        .w(px(start_w))
        .tooltip(tooltip(row.timestamp_tip.clone()))
        .child(
            div()
                .strong()
                .text_size(px(13.0))
                .line_height(px(19.0))
                .text_color(PAPER)
                .whitespace_nowrap()
                .child(SharedString::from(row.time.clone())),
        )
        .child(
            div()
                .text_size(px(12.0))
                .line_height(px(17.0))
                .text_color(FOG)
                .whitespace_nowrap()
                .child(SharedString::from(row.date.clone())),
        );

    let machine = div()
        .flex_1()
        .min_w_0()
        .child(
            div()
                .strong()
                .text_size(px(13.0))
                .line_height(px(19.0))
                .text_color(PAPER)
                .child(SharedString::from(row.machine.clone())),
        )
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(6.0))
                .mt(px(1.0))
                .child(div().flex_none().size(px(7.0)).rounded_full().bg(provider(row.provider)))
                .child(
                    div()
                        .text_size(px(12.0))
                        .line_height(px(17.0))
                        .text_color(FOG)
                        .child(row.provider.name()),
                )
                .children(row.tag.map(session_tag)),
        );

    let metrics = div()
        .flex_none()
        .w(px(metrics_w))
        .flex()
        .flex_col()
        .items_end()
        .child(
            div()
                .text_size(px(13.0))
                .line_height(px(19.0))
                .text_color(SOFT)
                .whitespace_nowrap()
                .child(SharedString::from(row.runtime.clone())),
        )
        .child(
            div()
                .id(("stats-session-tok", i))
                .text_size(px(12.0))
                .line_height(px(17.0))
                .text_color(FOG)
                .whitespace_nowrap()
                .when_some(row.tokens_tip.clone(), |d, tip| d.tooltip(tooltip(tip)))
                .child(SharedString::from(row.tokens.clone())),
        );

    let money_col = div().flex_none().min_w(px(money_w)).flex().justify_end().child(
        div()
            .strong()
            .text_size(px(14.0))
            .line_height(px(19.0))
            .text_color(PAPER)
            .whitespace_nowrap()
            .child(SharedString::from(row.money.clone())),
    );

    div()
        .id(("stats-session", i))
        .role(Role::ListItem)
        .aria_label(row.spoken.clone())
        .min_h(px(58.0))
        .px(px(pad_x))
        .py(px(8.0))
        .flex()
        .items_center()
        .gap(px(gap))
        .child(start)
        .child(machine)
        .child(metrics)
        .child(money_col)
}

fn session_tag(tag: SessionTag) -> Div {
    let (bg, fg) = match tag {
        SessionTag::Active(_, tone) => (color(tone).alpha(0.12), color(tone)),
        SessionTag::Idle => (RAISED_2, SOFT),
        SessionTag::Limit => (PRISM.alpha(0.12), PRISM),
        SessionTag::Budget => (AMBER.alpha(0.14), AMBER),
        SessionTag::Error => (RED.alpha(0.14), RED),
    };
    div()
        .flex_none()
        .px(px(6.0))
        .py(px(1.0))
        .rounded(px(5.0))
        .bg(bg)
        .text_color(fg)
        .text_size(px(11.0))
        .line_height(px(15.0))
        .strong()
        .child(tag.label())
}
