//! Spend, runtime, tokens, spending limits, breakdown and session history for the Stats screen.
use crate::{
    Now, Tone,
    format::{count, money},
};
use chrono::{Datelike, FixedOffset, NaiveDate, TimeDelta, TimeZone, Utc};
use icepick_model::{
    Ai, BudgetHit, Closed, Phase, Provider, Rental, Settings, Snapshot, StopReason, Time, Totals, Usd,
    stats::{BudgetStatus, Period},
};
use std::{cmp::Reverse, collections::BTreeMap, ops::Range};

pub use icepick_model::Period as StatsPeriod;

/// How the Breakdown card groups spending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Group {
    #[default]
    Gpu,
    Provider,
    Model,
}
impl Group {
    pub const ALL: [Group; 3] = [Group::Gpu, Group::Provider, Group::Model];
    pub const fn label(self) -> &'static str {
        match self {
            Group::Gpu => "By GPU",
            Group::Provider => "By provider",
            Group::Model => "By model",
        }
    }
}

/// Which of the two spending limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BudgetKind {
    Daily,
    Monthly,
}
impl BudgetKind {
    pub const fn label(self) -> &'static str {
        match self {
            BudgetKind::Daily => "Daily limit",
            BudgetKind::Monthly => "Monthly limit",
        }
    }
    pub const fn title(self) -> &'static str {
        match self {
            BudgetKind::Daily => "Daily",
            BudgetKind::Monthly => "Monthly",
        }
    }
    pub const fn word(self) -> &'static str {
        match self {
            BudgetKind::Daily => "daily",
            BudgetKind::Monthly => "monthly",
        }
    }
    pub const fn period_word(self) -> &'static str {
        match self {
            BudgetKind::Daily => "today",
            BudgetKind::Monthly => "this month",
        }
    }
    pub const fn reset_tip(self) -> &'static str {
        match self {
            BudgetKind::Daily => "Resets at midnight",
            BudgetKind::Monthly => "Resets on the first of the month",
        }
    }
}

/// Everything the Stats screen draws. Pure function of `Snapshot`, `Now`, and window choices.
#[derive(Clone, Debug, PartialEq)]
pub struct StatsView {
    pub period: Period,
    pub group: Group,
    pub total: String,
    /// Present while a billable session is active; already included in `total`.
    pub live: Option<(String, Tone)>,
    pub range: String,
    pub facts: [Fact; 3],
    /// `None` in empty state so no invented chart is drawn.
    pub chart: Option<SpendChart>,
    pub limits: LimitsView,
    /// `None` in empty state.
    pub breakdown: Option<Vec<GroupRow>>,
    /// `{count} · {zone}` when non-empty; empty when there are no sessions.
    pub sessions_meta: String,
    pub sessions: Vec<SessionItem>,
    pub total_sessions: usize,
    pub has_more: bool,
    pub empty: Option<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fact {
    pub value: String,
    pub label: &'static str,
    pub tip: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpendChart {
    pub buckets: Vec<Bucket>,
    /// Horizontal rules at 0, ½ and 1.
    pub lines: [(f32, String); 3],
    /// Per-bucket centered labels (up to 7 slots); empty when only endpoint labels are used.
    pub labels: Vec<String>,
    /// Left and right endpoint labels when `labels` is empty.
    pub ends: [String; 2],
    pub spoken: String,
    pub live_last: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bucket {
    /// 0.0 to 1.0 of the chart upper bound.
    pub height: f32,
    pub tip: String,
    /// Exact unrounded spend in this bucket, for reconciliation checks.
    pub spent: Usd,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LimitsView {
    pub daily: LimitRow,
    pub monthly: LimitRow,
    pub any_set: bool,
    /// Rendered switch value (always false when `!any_set`).
    pub auto_stop: bool,
    /// Inline status beside the switch: `"Set a limit first"`, `"Warnings only"`, or `None`.
    pub auto_note: Option<&'static str>,
    pub auto_tip: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LimitRow {
    pub kind: BudgetKind,
    pub label: &'static str,
    pub tip: &'static str,
    pub options: Vec<(String, Option<Usd>)>,
    pub selected: usize,
    pub spent: String,
    pub suffix: String,
    pub percent: Option<String>,
    /// 0.0 to 1.0 fill fraction (`0.0` when Off).
    pub fraction: f32,
    pub tone: Tone,
    pub spoken: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GroupRow {
    pub label: String,
    pub provider: Option<Provider>,
    pub share: f32,
    pub share_tip: String,
    pub runtime: String,
    pub tokens: String,
    pub tokens_tip: Option<String>,
    pub money: String,
    pub spent: Usd,
    pub spoken: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionTag {
    Active(&'static str, Tone),
    Idle,
    Limit,
    Budget,
    Error,
}
impl SessionTag {
    pub const fn label(self) -> &'static str {
        match self {
            SessionTag::Active(label, _) => label,
            SessionTag::Idle => "Idle stop",
            SessionTag::Limit => "Max time",
            SessionTag::Budget => "Spend limit",
            SessionTag::Error => "Error",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionItem {
    pub time: String,
    pub date: String,
    pub timestamp_tip: String,
    pub machine: String,
    pub provider: Provider,
    pub tag: Option<SessionTag>,
    pub runtime: String,
    pub tokens: String,
    pub tokens_tip: Option<String>,
    pub money: String,
    pub spoken: String,
}

/// Rail budget link shown at 80%+ or 100%+ of an active limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetNotice {
    pub kind: BudgetKind,
    pub text: String,
    pub tone: Tone,
    pub spoken: String,
}

const MAX_BUCKETS: usize = 60;
const RATE_TIP: &str = "Spend per million generated tokens";
const UNKNOWN_TOKENS_TIP: &str = "Token count unavailable for older sessions.";
const AUTO_STOP_TIP: &str = "Stop the GPU and block new starts when either limit is reached.";

/// Applies a daily or monthly cap change with the rule of [`Settings::with_budgets`].
pub fn next_budget_settings(current: &Settings, kind: BudgetKind, cap: Option<Usd>) -> Settings {
    let (daily, monthly) = match kind {
        BudgetKind::Daily => (cap, current.monthly_budget),
        BudgetKind::Monthly => (current.daily_budget, cap),
    };
    current.clone().with_budgets(daily, monthly, None)
}

/// Applies a toggle of the `Auto-stop at limit` switch. No-op when both caps are Off.
pub fn next_auto_stop_settings(current: &Settings, enabled: bool) -> Settings {
    if current.daily_budget.is_none() && current.monthly_budget.is_none() {
        return current.clone();
    }
    Settings {
        stop_at_budget: enabled,
        ..current.clone()
    }
}

/// True if saving `candidate` would immediately stop an active, non-stopping billable GPU.
pub fn would_stop_running_gpu(snapshot: &Snapshot, candidate: &Settings, now: Now) -> bool {
    if !candidate.stop_at_budget {
        return false;
    }
    let Some((rental, _, stopping)) = active_rental(&snapshot.phase) else {
        return false;
    };
    if stopping {
        return false;
    }
    enforced_hit_with_live(&snapshot.history, Some(rental), candidate, now).is_some()
}

/// The active enforced spending-limit block for starting a new GPU (takes `stop_at_budget` into account).
pub(crate) fn enforced_start_block(snapshot: &Snapshot, now: Now) -> Option<BudgetHit> {
    if !snapshot.settings.stop_at_budget {
        return None;
    }
    let live = active_rental(&snapshot.phase).map(|(r, _, _)| r);
    enforced_hit_with_live(&snapshot.history, live, &snapshot.settings, now)
}

/// The spending limits as the Stats screen shows them. A GPU that is on counts.
pub(crate) fn limits(snapshot: &Snapshot, now: Now) -> LimitsView {
    let live = active_rental(&snapshot.phase).map(|(r, used, _)| r.closed(now.at, used));
    let all: Vec<&Closed> = snapshot.history.iter().chain(&live).collect();
    limits_view(&all, &snapshot.settings, LocalCal::new(now))
}

/// The rail budget warning/reached link, even in `Warnings only` mode.
pub(crate) fn rail_budget_notice(snapshot: &Snapshot, now: Now) -> Option<BudgetNotice> {
    let cal = LocalCal::new(now);
    let live = active_rental(&snapshot.phase).map(|(r, used, _)| r.closed(now.at, used));
    let all: Vec<&Closed> = snapshot.history.iter().chain(&live).collect();
    let daily_spent = Sum::of(&all, &cal.today_window()).spent;
    let monthly_spent = Sum::of(&all, &cal.month_window()).spent;
    let daily = progress_of(daily_spent, snapshot.settings.daily_budget).filter(|p| p.status != BudgetStatus::Ok);
    let monthly = progress_of(monthly_spent, snapshot.settings.monthly_budget).filter(|p| p.status != BudgetStatus::Ok);
    let (kind, prog) = match (daily, monthly) {
        (Some(d), Some(m)) => {
            if i128::from(d.spent.0) * i128::from(m.limit.0) >= i128::from(m.spent.0) * i128::from(d.limit.0) {
                (BudgetKind::Daily, d)
            } else {
                (BudgetKind::Monthly, m)
            }
        }
        (Some(d), None) => (BudgetKind::Daily, d),
        (None, Some(m)) => (BudgetKind::Monthly, m),
        (None, None) => return None,
    };
    let (text, tone) = match prog.status {
        BudgetStatus::Warning => {
            let pct = budget_percent(prog.spent, prog.limit, prog.status);
            (format!("{pct}% of {} limit used", kind.word()), Tone::Amber)
        }
        BudgetStatus::Reached => (format!("{} limit reached ({})", kind.title(), money(prog.limit)), Tone::Red),
        BudgetStatus::Ok => return None,
    };
    let spoken = format!("{text}. Open spending limits");
    Some(BudgetNotice {
        kind,
        text,
        tone,
        spoken,
    })
}

fn enforced_hit_with_live(history: &[Closed], live: Option<&Rental>, settings: &Settings, now: Now) -> Option<BudgetHit> {
    if !settings.stop_at_budget {
        return None;
    }
    let cal = LocalCal::new(now);
    let on = live.map(|r| r.closed(now.at, Totals::default()));
    let all: Vec<&Closed> = history.iter().chain(&on).collect();
    let daily = progress_of(Sum::of(&all, &cal.today_window()).spent, settings.daily_budget)
        .filter(|p| p.status == BudgetStatus::Reached);
    let monthly = progress_of(Sum::of(&all, &cal.month_window()).spent, settings.monthly_budget)
        .filter(|p| p.status == BudgetStatus::Reached);
    match (daily, monthly) {
        (Some(d), Some(m)) => {
            if i128::from(d.spent.0) * i128::from(m.limit.0) >= i128::from(m.spent.0) * i128::from(d.limit.0) {
                Some(BudgetHit::Daily {
                    spent: d.spent,
                    limit: d.limit,
                })
            } else {
                Some(BudgetHit::Monthly {
                    spent: m.spent,
                    limit: m.limit,
                })
            }
        }
        (Some(d), None) => Some(BudgetHit::Daily {
            spent: d.spent,
            limit: d.limit,
        }),
        (None, Some(m)) => Some(BudgetHit::Monthly {
            spent: m.spent,
            limit: m.limit,
        }),
        (None, None) => None,
    }
}

impl StatsView {
    pub fn of(snapshot: &Snapshot, now: Now, period: Period, group: Group, shown: usize) -> Self {
        let cal = LocalCal::new(now);
        let live_closed = active_rental(&snapshot.phase).map(|(r, used, _)| r.closed(now.at, used));
        let all: Vec<&Closed> = snapshot.history.iter().chain(&live_closed).collect();

        let limits = limits_view(&all, &snapshot.settings, cal);
        let window = cal.period_window(period);
        let total = Sum::of(&all, &window);

        let matching_past: Vec<(usize, &Closed)> = snapshot
            .history
            .iter()
            .enumerate()
            .filter(|(_, s)| touches(s, &window))
            .collect();
        let live_matches = live_closed.as_ref().filter(|c| touches(c, &window));
        let total_sessions = matching_past.len() + usize::from(live_matches.is_some());

        let (label, tone) = crate::sidebar::state(snapshot, now);
        let live_pill = live_matches.map(|c| {
            let part_spent = Usd(part(c.spent.0.into(), c, &window) as i64);
            (format!("{label} · {}", money(part_spent)), tone)
        });

        let range = format_range(period, &all, cal);

        let facts = [
            Fact {
                value: duration_short(total.seconds),
                label: "Runtime",
                tip: None,
            },
            if total.unknown_tokens {
                Fact {
                    value: "–".into(),
                    label: "Tokens",
                    tip: Some(UNKNOWN_TOKENS_TIP.into()),
                }
            } else {
                Fact {
                    value: tokens_short(total.written),
                    label: "Tokens",
                    tip: Some(format!("{} generated tokens", count(total.written))),
                }
            },
            if total.unknown_tokens {
                Fact {
                    value: "–".into(),
                    label: "Realized $/1M",
                    tip: Some(UNKNOWN_TOKENS_TIP.into()),
                }
            } else {
                let value = realized_per_1m(total.spent, total.written)
                    .map(money)
                    .unwrap_or_else(|| "–".into());
                Fact {
                    value,
                    label: "Realized $/1M",
                    tip: Some(RATE_TIP.into()),
                }
            },
        ];

        if total_sessions == 0 {
            let empty = if all.is_empty() {
                "No sessions yet."
            } else {
                "No sessions in this period."
            };
            return Self {
                period,
                group,
                total: money(Usd::ZERO),
                live: None,
                range,
                facts,
                chart: None,
                limits,
                breakdown: None,
                sessions_meta: String::new(),
                sessions: vec![],
                total_sessions: 0,
                has_more: false,
                empty: Some(empty),
            };
        }

        let chart = Some(build_chart(
            period,
            &all,
            live_closed.is_some(),
            &window,
            total.spent,
            cal,
            now,
        ));
        let breakdown = Some(build_breakdown(&all, &window, total.spent, group));

        let mut sorted_past = matching_past;
        sorted_past.sort_by_key(|(idx, s)| (Reverse(s.ended), Reverse(*idx)));

        let zone = zone_label((now.zone)(now.at));
        let sessions_meta = format!("{} · {zone}", count(total_sessions as u64));

        let mut sessions = Vec::with_capacity(shown.min(total_sessions));
        if let Some(c) = live_matches
            && shown > 0
        {
            let tag = SessionTag::Active(label, tone);
            sessions.push(session_item(c, Some(tag), &window, now));
        }
        let remaining = shown.saturating_sub(sessions.len());
        for (_, c) in sorted_past.into_iter().take(remaining) {
            sessions.push(session_item(c, stop_tag(c.reason), &window, now));
        }

        Self {
            period,
            group,
            total: money(total.spent),
            live: live_pill,
            range,
            facts,
            chart,
            limits,
            breakdown,
            sessions_meta,
            has_more: total_sessions > sessions.len(),
            sessions,
            total_sessions,
            empty: None,
        }
    }
}

/// Active billable rental, its tokens, and whether it is stopping. Excludes `Checking` and unsubmitted `Starting`.
fn active_rental(phase: &Phase) -> Option<(&Rental, Totals, bool)> {
    match phase {
        Phase::Checking { .. } | Phase::Setup | Phase::Off { .. } => None,
        Phase::Starting(s) => Some((s.rental.as_ref()?, Totals::default(), false)),
        Phase::Ready(r) => {
            let used = r.samples.last().map(|s| s.totals).unwrap_or_default();
            Some((&r.rental, used, false))
        }
        Phase::Stopping(s) => Some((&s.rental, Totals::default(), true)),
        Phase::Failed(f) => Some((f.rental.as_ref()?, Totals::default(), false)),
    }
}

#[derive(Clone, Copy)]
struct Progress {
    spent: Usd,
    limit: Usd,
    status: BudgetStatus,
}
fn progress_of(spent: Usd, limit: Option<Usd>) -> Option<Progress> {
    let limit = limit.filter(|l| *l > Usd::ZERO)?;
    let status = if spent >= limit {
        BudgetStatus::Reached
    } else if i128::from(spent.0) * 5 >= i128::from(limit.0) * 4 {
        BudgetStatus::Warning
    } else {
        BudgetStatus::Ok
    };
    Some(Progress { spent, limit, status })
}

/// Percentage rounded to nearest, capped at 79 below Warning and 99 below Reached.
pub(crate) fn budget_percent(spent: Usd, limit: Usd, status: BudgetStatus) -> u32 {
    if limit <= Usd::ZERO {
        return 0;
    }
    let raw = ((i128::from(spent.0.max(0)) * 100 + i128::from(limit.0) / 2) / i128::from(limit.0)) as u32;
    match status {
        BudgetStatus::Ok => raw.min(79),
        BudgetStatus::Warning => raw.clamp(80, 99),
        BudgetStatus::Reached => raw.max(100),
    }
}

/// Formats spent currency while avoiding a false reached readout when sub-cent rounding equals the cap.
pub(crate) fn format_limit_spent(spent: Usd, limit: Usd, status: BudgetStatus) -> String {
    let shown = money(spent);
    if status != BudgetStatus::Reached && spent < limit && shown == money(limit) {
        money(Usd((limit.0 - 10_000).max(0)))
    } else {
        shown
    }
}

fn limits_view(sessions: &[&Closed], settings: &Settings, cal: LocalCal) -> LimitsView {
    let daily_spent = Sum::of(sessions, &cal.today_window()).spent;
    let monthly_spent = Sum::of(sessions, &cal.month_window()).spent;
    let daily = limit_row(
        BudgetKind::Daily,
        daily_spent,
        settings.daily_budget,
        &Settings::DAILY_BUDGETS,
    );
    let monthly = limit_row(
        BudgetKind::Monthly,
        monthly_spent,
        settings.monthly_budget,
        &Settings::MONTHLY_BUDGETS,
    );
    let any_set = settings.daily_budget.is_some() || settings.monthly_budget.is_some();
    let auto_stop = any_set && settings.stop_at_budget;
    let auto_note = if !any_set {
        Some("Set a limit first")
    } else if !settings.stop_at_budget {
        Some("Warnings only")
    } else {
        None
    };
    LimitsView {
        daily,
        monthly,
        any_set,
        auto_stop,
        auto_note,
        auto_tip: AUTO_STOP_TIP,
    }
}

fn budget_option_label(cap: Option<Usd>) -> String {
    match cap {
        None => "Off".into(),
        Some(usd) if usd.0 % 1_000_000 == 0 => format!("${}", count((usd.0 / 1_000_000) as u64)),
        Some(usd) => money(usd),
    }
}

fn limit_row(kind: BudgetKind, spent: Usd, current: Option<Usd>, presets: &[Option<Usd>]) -> LimitRow {
    let mut caps: Vec<Option<Usd>> = presets.to_vec();
    let current = current.filter(|c| *c > Usd::ZERO);
    let selected = match caps.iter().position(|c| *c == current) {
        Some(i) => i,
        None => {
            // Preserve a custom CLI-configured amount cleanly inside the list.
            let pos = caps
                .iter()
                .position(|c| c.is_some_and(|v| current.is_some_and(|cur| v > cur)))
                .unwrap_or(caps.len());
            caps.insert(pos, current);
            pos
        }
    };
    let options: Vec<(String, Option<Usd>)> = caps.into_iter().map(|c| (budget_option_label(c), c)).collect();
    match progress_of(spent, current) {
        None => {
            let shown = money(spent);
            let spoken = format!("{} off, {shown} spent {}", kind.label(), kind.period_word());
            LimitRow {
                kind,
                label: kind.label(),
                tip: kind.reset_tip(),
                options,
                selected,
                spent: shown,
                suffix: format!(" {}", kind.period_word()),
                percent: None,
                fraction: 0.0,
                tone: Tone::Plain,
                spoken,
            }
        }
        Some(p) => {
            let shown_spent = format_limit_spent(p.spent, p.limit, p.status);
            let shown_limit = money(p.limit);
            let pct = budget_percent(p.spent, p.limit, p.status);
            let fraction = (p.spent.0.max(0) as f64 / p.limit.0 as f64).clamp(0.0, 1.0) as f32;
            let (tone, state) = match p.status {
                BudgetStatus::Ok => (Tone::Ice, ""),
                BudgetStatus::Warning => (Tone::Amber, " warning"),
                BudgetStatus::Reached => (Tone::Red, " reached"),
            };
            let spoken = format!("{}{state}: {shown_spent} of {shown_limit}, {pct}% used", kind.label());
            LimitRow {
                kind,
                label: kind.label(),
                tip: kind.reset_tip(),
                options,
                selected,
                spent: shown_spent,
                suffix: format!(" / {shown_limit}"),
                percent: Some(format!("{pct}%")),
                fraction,
                tone,
                spoken,
            }
        }
    }
}

fn build_chart(
    period: Period,
    sessions: &[&Closed],
    has_live: bool,
    window: &Range<i64>,
    total_spent: Usd,
    cal: LocalCal,
    now: Now,
) -> SpendChart {
    struct RawBucket {
        label: String,
        range_label: String,
        spent: Usd,
        seconds: i64,
    }

    let (raw, kind_name, force_ends): (Vec<RawBucket>, &str, bool) = match period {
        Period::Today => {
            let mut touching: Vec<(i64, &Closed)> = sessions
                .iter()
                .copied()
                .filter(|s| touches(s, window))
                .map(|s| {
                    let ran = span(s);
                    let clipped_start = ran.start.max(window.start);
                    (clipped_start, s)
                })
                .collect();
            // Earliest first.
            touching.sort_by_key(|(start, s)| (*start, s.ended));
            let rows = touching
                .into_iter()
                .map(|(clipped_start, s)| {
                    let start_time = Time::from_timestamp(clipped_start, 0).unwrap_or(s.ended);
                    let local = cal.local(start_time);
                    let hhmm = local.format("%H:%M").to_string();
                    let date_hhmm = local.format("%-d %b %H:%M").to_string();
                    let spent = Usd(part(s.spent.0.into(), s, window) as i64);
                    let seconds = part(s.seconds.into(), s, window) as i64;
                    RawBucket {
                        label: hhmm,
                        range_label: date_hhmm,
                        spent,
                        seconds,
                    }
                })
                .collect();
            (rows, "Spend by session", false)
        }
        Period::Days7 => {
            let rows = (0..7)
                .rev()
                .map(|ago| {
                    let d = cal.today - TimeDelta::days(ago);
                    let w = cal.day_window(d);
                    let sum = Sum::of(sessions, &w);
                    RawBucket {
                        label: d.format("%a").to_string(),
                        range_label: d.format("%-d %b").to_string(),
                        spent: sum.spent,
                        seconds: sum.seconds,
                    }
                })
                .collect();
            (rows, "Daily spend", false)
        }
        Period::Days30 => {
            let rows = (0..30)
                .rev()
                .map(|ago| {
                    let d = cal.today - TimeDelta::days(ago);
                    let w = cal.day_window(d);
                    let sum = Sum::of(sessions, &w);
                    let day = d.format("%-d %b").to_string();
                    RawBucket {
                        label: day.clone(),
                        range_label: day,
                        spent: sum.spent,
                        seconds: sum.seconds,
                    }
                })
                .collect();
            (rows, "Daily spend", true)
        }
        Period::All => {
            let first_date = sessions
                .iter()
                .map(|s| {
                    let start_ts = span(s).start;
                    cal.local(Time::from_timestamp(start_ts, 0).unwrap_or(s.ended)).date()
                })
                .min()
                .unwrap_or(cal.today);
            let last_date = sessions
                .iter()
                .map(|s| cal.local(s.ended).date())
                .max()
                .unwrap_or(cal.today)
                .max(cal.today);
            let mut months = vec![];
            let mut cur = first_of_month(first_date);
            let end_month = first_of_month(last_date);
            let crosses_year = cur.year() != end_month.year();
            while cur <= end_month {
                let next = next_month(cur);
                let w = cal.midnight(cur)..cal.midnight(next);
                let sum = Sum::of(sessions, &w);
                let short = if crosses_year {
                    cur.format("%b %y").to_string()
                } else {
                    cur.format("%b").to_string()
                };
                let full = cur.format("%b %Y").to_string();
                months.push(RawBucket {
                    label: short,
                    range_label: full,
                    spent: sum.spent,
                    seconds: sum.seconds,
                });
                cur = next;
            }
            (months, "Monthly spend", false)
        }
    };

    // Group consecutive slots into chunks of ceil(n / 60) from oldest when exceeding 60.
    let grouped: Vec<RawBucket> = if raw.len() > MAX_BUCKETS {
        let chunk = raw.len().div_ceil(MAX_BUCKETS);
        raw.chunks(chunk)
            .map(|slice| {
                let first = &slice[0];
                let last = &slice[slice.len() - 1];
                let spent = slice.iter().map(|b| b.spent).sum();
                let seconds = slice.iter().map(|b| b.seconds).sum();
                let range_label = if slice.len() == 1 || first.range_label == last.range_label {
                    first.range_label.clone()
                } else if period == Period::Today {
                    format!("{}–{}", first.label, last.label)
                } else {
                    format!("{} – {}", first.range_label, last.range_label)
                };
                RawBucket {
                    label: first.label.clone(),
                    range_label,
                    spent,
                    seconds,
                }
            })
            .collect()
    } else {
        raw
    };

    let peak = grouped.iter().map(|b| b.spent).max().unwrap_or(Usd::ZERO);
    let upper = chart_upper_bound(peak);
    let half = Usd(upper.0 / 2);
    let lines = [
        (0.0, axis_money(Usd::ZERO)),
        (0.5, axis_money(half)),
        (1.0, axis_money(upper)),
    ];

    let buckets: Vec<Bucket> = grouped
        .iter()
        .map(|b| {
            let height = if upper.0 > 0 && b.spent > Usd::ZERO {
                (b.spent.0 as f64 / upper.0 as f64).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let tip = format!("{} · {} · {}", b.range_label, money(b.spent), duration_short(b.seconds));
            Bucket {
                height,
                tip,
                spent: b.spent,
            }
        })
        .collect();

    let (labels, ends) = if !force_ends && grouped.len() <= 7 {
        (
            grouped.iter().map(|b| b.label.clone()).collect(),
            [String::new(), String::new()],
        )
    } else {
        let from = grouped
            .first()
            .map(|b| {
                if period == Period::All {
                    b.range_label.clone()
                } else {
                    b.label.clone()
                }
            })
            .unwrap_or_default();
        let to = grouped
            .last()
            .map(|b| {
                if period == Period::All {
                    b.range_label.clone()
                } else {
                    b.label.clone()
                }
            })
            .unwrap_or_default();
        (vec![], [from, to])
    };

    let spoken = format!("{kind_name}, {} total", money(total_spent));
    let _ = now;
    SpendChart {
        buckets,
        lines,
        labels,
        ends,
        spoken,
        live_last: has_live,
    }
}

fn build_breakdown(sessions: &[&Closed], window: &Range<i64>, total: Usd, group: Group) -> Vec<GroupRow> {
    let mut sums: BTreeMap<(String, Option<Provider>), Sum> = BTreeMap::new();
    for s in sessions.iter().copied().filter(|s| touches(s, window)) {
        let key = match group {
            Group::Gpu => (s.gpu.clone().unwrap_or_else(|| "Unknown".into()), None),
            Group::Provider => (s.provider.name().into(), Some(s.provider)),
            Group::Model => (s.ai.map_or("Unknown", Ai::word).into(), None),
        };
        sums.entry(key).or_default().add(s, window);
    }
    let mut rows: Vec<GroupRow> = sums
        .into_iter()
        .map(|((label, provider), sum)| {
            let share = if total > Usd::ZERO {
                (sum.spent.0.max(0) as f64 / total.0 as f64).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let pct = (share * 100.0).round() as u32;
            let share_tip = format!("{pct}% of spend");
            let runtime = duration_short(sum.seconds);
            let (tokens, tokens_tip) = if sum.unknown_tokens {
                ("–".into(), Some(UNKNOWN_TOKENS_TIP.into()))
            } else {
                (
                    format!("{} tok", tokens_short(sum.written)),
                    Some(format!("{} generated tokens", count(sum.written))),
                )
            };
            let money_str = money(sum.spent);
            let spoken = format!("{label}, {money_str}, {pct}% of spend, {runtime}");
            GroupRow {
                label,
                provider,
                share,
                share_tip,
                runtime,
                tokens,
                tokens_tip,
                money: money_str,
                spent: sum.spent,
                spoken,
            }
        })
        .collect();
    rows.sort_by(|a, b| Reverse(a.spent).cmp(&Reverse(b.spent)).then_with(|| a.label.cmp(&b.label)));
    rows
}

fn session_item(s: &Closed, tag: Option<SessionTag>, window: &Range<i64>, now: Now) -> SessionItem {
    let started = s.ended - TimeDelta::seconds(s.seconds.max(0));
    let offset = (now.zone)(started);
    let local = started.with_timezone(&offset).naive_local();
    let time = local.format("%H:%M").to_string();
    let date = local.format("%-d %b").to_string();
    let zone = zone_label(offset);
    let mut timestamp_tip = format!("{} {zone}", local.format("%-d %b %Y, %H:%M"));
    if span(s).start < window.start {
        let in_period = Usd(part(s.spent.0.into(), s, window) as i64);
        timestamp_tip.push_str(&format!(" · {} in this period", money(in_period)));
    }
    if s.at_most {
        timestamp_tip.push_str(" · Upper bound");
    }
    let machine = match (&s.gpu, s.ai) {
        (Some(gpu), Some(ai)) => format!("{gpu} · {}", ai.word()),
        (Some(gpu), None) => gpu.clone(),
        (None, Some(ai)) => ai.word().into(),
        (None, None) => "Unknown".into(),
    };
    let runtime = duration_short(s.seconds);
    let unknown = is_unknown_tokens(s);
    let (tokens, tokens_tip) = if unknown {
        ("–".into(), Some(UNKNOWN_TOKENS_TIP.into()))
    } else {
        (
            format!("{} tok", tokens_short(s.written)),
            Some(format!("{} generated tokens", count(s.written))),
        )
    };
    let money_str = if s.at_most {
        format!("≤{}", money(s.spent))
    } else {
        money(s.spent)
    };
    let tag_word = tag.map(|t| format!(", {}", t.label())).unwrap_or_default();
    let spoken = format!(
        "{date} {time}, {machine}, {}{tag_word}, {runtime}, {tokens}, {money_str}",
        s.provider.name()
    );
    SessionItem {
        time,
        date,
        timestamp_tip,
        machine,
        provider: s.provider,
        tag,
        runtime,
        tokens,
        tokens_tip,
        money: money_str,
        spoken,
    }
}

fn stop_tag(reason: Option<StopReason>) -> Option<SessionTag> {
    match reason? {
        StopReason::Idle => Some(SessionTag::Idle),
        StopReason::TimeLimit => Some(SessionTag::Limit),
        StopReason::DailyBudget | StopReason::MonthlyBudget => Some(SessionTag::Budget),
        StopReason::Failed => Some(SessionTag::Error),
        StopReason::Manual | StopReason::Recovered => None,
    }
}

/// First upper bound >= peak from `$0.10, $0.20, $0.40, $0.60, $0.80, $1, $2, $3, $4, $5, $6, $8`
/// and successive powers of ten times `1, 2, 4, 6, 8`. Uses `$1` for an all-zero series.
pub fn chart_upper_bound(peak: Usd) -> Usd {
    if peak <= Usd::ZERO {
        return Usd::cents(100);
    }
    const SMALL_CENTS: [i64; 12] = [10, 20, 40, 60, 80, 100, 200, 300, 400, 500, 600, 800];
    for cents in SMALL_CENTS {
        let cap = Usd::cents(cents);
        if cap >= peak {
            return cap;
        }
    }
    let mut mag: i128 = 10_000_000; // $10 in millionths
    loop {
        for mult in [1_i128, 2, 4, 6, 8] {
            let val = mag.saturating_mul(mult);
            if val >= i128::from(peak.0) {
                return Usd(val.min(i128::from(i64::MAX)) as i64);
            }
        }
        mag = match mag.checked_mul(10) {
            Some(next) => next,
            None => return peak,
        };
    }
}

/// Short axis currency label (`$0`, `$0.50`, `$2`, `$10`, `$1K`, `$1.5K`, `$2M`).
pub fn axis_money(v: Usd) -> String {
    if v.0 <= 0 {
        return "$0".into();
    }
    let dollars = v.dollars();
    if dollars >= 1_000_000.0 {
        format!("${}M", trim_decimals(dollars / 1_000_000.0, 1))
    } else if dollars >= 1_000.0 {
        format!("${}K", trim_decimals(dollars / 1_000.0, 1))
    } else if v.0 % 1_000_000 == 0 {
        format!("${}", v.0 / 1_000_000)
    } else {
        money(v)
    }
}

/// Compact runtime: `0s`, `42s`, `24m`, `3h 06m`.
pub fn duration_short(seconds: i64) -> String {
    let s = seconds.max(0);
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m", s / 60)
    } else {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    }
}

/// Compact generated token count: raw `< 1,000`, 1-decimal `K`, 2-decimal `M`, 2-decimal `B`, trimming trailing zeros.
pub fn tokens_short(n: u64) -> String {
    if n < 1_000 {
        return n.to_string();
    }
    if n < 1_000_000 {
        let k = (n as f64 / 100.0).round() / 10.0;
        if k >= 1000.0 {
            return "1M".into();
        }
        return format!("{}K", trim_decimals(k, 1));
    }
    if n < 1_000_000_000 {
        let m = (n as f64 / 10_000.0).round() / 100.0;
        if m >= 1000.0 {
            return "1B".into();
        }
        return format!("{}M", trim_decimals(m, 2));
    }
    let b = (n as f64 / 10_000_000.0).round() / 100.0;
    format!("{}B", trim_decimals(b, 2))
}

fn trim_decimals(v: f64, places: usize) -> String {
    let s = format!("{v:.places$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        s
    }
}

fn realized_per_1m(spent: Usd, written: u64) -> Option<Usd> {
    if written == 0 {
        return None;
    }
    let num = i128::from(spent.0.max(0)) * 1_000_000 + i128::from(written) / 2;
    Some(Usd((num / i128::from(written)) as i64))
}

fn format_range(period: Period, all: &[&Closed], cal: LocalCal) -> String {
    let today = cal.today;
    let (start, end) = match period {
        Period::Today => return today.format("%-d %b").to_string(),
        Period::Days7 => (today - TimeDelta::days(6), today),
        Period::Days30 => (today - TimeDelta::days(29), today),
        Period::All => {
            if all.is_empty() {
                return "All time".into();
            }
            let first = all
                .iter()
                .map(|s| {
                    let ts = span(s).start;
                    cal.local(Time::from_timestamp(ts, 0).unwrap_or(s.ended)).date()
                })
                .min()
                .unwrap_or(today);
            let last = all
                .iter()
                .map(|s| cal.local(s.ended).date())
                .max()
                .unwrap_or(today)
                .max(today);
            (first, last)
        }
    };
    if start == end {
        if start.year() != today.year() {
            start.format("%-d %b %Y").to_string()
        } else {
            start.format("%-d %b").to_string()
        }
    } else if start.year() != end.year() {
        format!("{} – {}", start.format("%-d %b %Y"), end.format("%-d %b %Y"))
    } else if start.month() == end.month() {
        format!("{}–{}", start.day(), end.format("%-d %b"))
    } else {
        format!("{} – {}", start.format("%-d %b"), end.format("%-d %b"))
    }
}

pub(crate) fn zone_label(offset: FixedOffset) -> String {
    let secs = offset.local_minus_utc();
    match secs {
        0 => "UTC".into(),
        28_800 => "WITA".into(),
        _ => {
            let sign = if secs >= 0 { "+" } else { "-" };
            let abs = secs.unsigned_abs();
            let (h, m) = (abs / 3600, (abs % 3600) / 60);
            if m == 0 {
                format!("UTC{sign}{h}")
            } else {
                format!("UTC{sign}{h}:{m:02}")
            }
        }
    }
}

/// Local calendar helper using `Now.zone` at every boundary (supports DST transitions).
#[derive(Clone, Copy)]
struct LocalCal {
    today: NaiveDate,
    zone: fn(Time) -> FixedOffset,
    offset_now: FixedOffset,
}
impl LocalCal {
    fn new(now: Now) -> Self {
        let offset_now = (now.zone)(now.at);
        let today = now.at.with_timezone(&offset_now).date_naive();
        Self {
            today,
            zone: now.zone,
            offset_now,
        }
    }
    fn local(self, t: Time) -> chrono::NaiveDateTime {
        t.with_timezone(&(self.zone)(t)).naive_local()
    }
    /// UTC unix timestamp of local midnight (`00:00:00`) on `date`.
    fn midnight(self, date: NaiveDate) -> i64 {
        let Some(naive) = date.and_hms_opt(0, 0, 0) else {
            return 0;
        };
        let mut guess = Utc.from_utc_datetime(&naive) - TimeDelta::seconds(i64::from(self.offset_now.local_minus_utc()));
        for _ in 0..2 {
            let off = (self.zone)(guess);
            guess = Utc.from_utc_datetime(&naive) - TimeDelta::seconds(i64::from(off.local_minus_utc()));
        }
        guess.timestamp()
    }
    fn day_window(self, date: NaiveDate) -> Range<i64> {
        self.midnight(date)..self.midnight(date + TimeDelta::days(1))
    }
    fn today_window(self) -> Range<i64> {
        self.day_window(self.today)
    }
    fn month_window(self) -> Range<i64> {
        let first = first_of_month(self.today);
        self.midnight(first)..self.midnight(next_month(first))
    }
    fn period_window(self, period: Period) -> Range<i64> {
        match period {
            Period::Today => self.today_window(),
            Period::Days7 => self.midnight(self.today - TimeDelta::days(6))..self.midnight(self.today + TimeDelta::days(1)),
            Period::Days30 => self.midnight(self.today - TimeDelta::days(29))..self.midnight(self.today + TimeDelta::days(1)),
            Period::All => i64::MIN..i64::MAX,
        }
    }
}

fn first_of_month(d: NaiveDate) -> NaiveDate {
    NaiveDate::from_ymd_opt(d.year(), d.month(), 1).unwrap_or(d)
}
fn next_month(d: NaiveDate) -> NaiveDate {
    let (y, m) = if d.month() == 12 {
        (d.year() + 1, 1)
    } else {
        (d.year(), d.month() + 1)
    };
    NaiveDate::from_ymd_opt(y, m, 1).unwrap_or(d + TimeDelta::days(31))
}

fn is_unknown_tokens(s: &Closed) -> bool {
    s.gpu.is_none() && s.written == 0
}

#[derive(Clone, Copy, Default)]
struct Sum {
    spent: Usd,
    seconds: i64,
    written: u64,
    unknown_tokens: bool,
}
impl Sum {
    fn of(sessions: &[&Closed], window: &Range<i64>) -> Self {
        let mut sum = Self::default();
        for s in sessions {
            sum.add(s, window);
        }
        sum
    }
    fn add(&mut self, s: &Closed, window: &Range<i64>) {
        if !touches(s, window) {
            return;
        }
        self.spent = self.spent + Usd(part(s.spent.0.into(), s, window) as i64);
        self.seconds += part(s.seconds.into(), s, window) as i64;
        if is_unknown_tokens(s) {
            self.unknown_tokens = true;
        } else {
            self.written += part(s.written.into(), s, window) as u64;
        }
    }
}

fn span(s: &Closed) -> Range<i64> {
    let end = s.ended.timestamp();
    end - s.seconds.max(0)..end
}
fn touches(s: &Closed, window: &Range<i64>) -> bool {
    let ran = span(s);
    ran.start < window.end && (ran.end > window.start || ran.is_empty() && ran.start >= window.start)
}
fn part(total: i128, s: &Closed, window: &Range<i64>) -> i128 {
    let ran = span(s);
    if ran.is_empty() {
        return total;
    }
    let until = |t: i64| total * i128::from(t.clamp(ran.start, ran.end) - ran.start) / i128::from(ran.end - ran.start);
    until(window.end) - until(window.start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::scene;
    use icepick_fakes::scenes;
    use icepick_model::Phase;
    use std::sync::Arc;

    fn wita(text: &str) -> Now {
        Now {
            at: text.parse().expect("valid time"),
            zone: |_| FixedOffset::east_opt(8 * 3600).expect("WITA"),
        }
    }
    fn utc(text: &str) -> Now {
        Now {
            at: text.parse().expect("valid time"),
            zone: |_| FixedOffset::east_opt(0).expect("UTC"),
        }
    }
    fn closed_at(ended: &str, cents: i64, seconds: i64, written: u64) -> Closed {
        Closed {
            provider: Provider::Lium,
            spent: Usd::cents(cents),
            seconds,
            ended: ended.parse().expect("time"),
            at_most: false,
            gpu: Some("RTX 5090".into()),
            ai: Some(Ai::Qwen),
            place: Some("South Korea".into()),
            written,
            read: 0,
            reason: Some(StopReason::Manual),
            boot_id: None,
        }
    }

    #[test]
    fn budget_thresholds_and_rounding_boundaries() {
        let cap = Usd::cents(500); // $5.00 = 5_000_000
        let cases = [
            (0_i64, BudgetStatus::Ok, 0_u32, "$0.00"),
            (3_999_999, BudgetStatus::Ok, 79, "$4.00"),
            (4_000_000, BudgetStatus::Warning, 80, "$4.00"),
            (4_250_000, BudgetStatus::Warning, 85, "$4.25"),
            (4_999_999, BudgetStatus::Warning, 99, "$4.99"),
            (5_000_000, BudgetStatus::Reached, 100, "$5.00"),
            (6_250_000, BudgetStatus::Reached, 125, "$6.25"),
        ];
        for (millionths, expected_status, expected_pct, expected_spent) in cases {
            let p = progress_of(Usd(millionths), Some(cap)).expect("progress");
            assert_eq!(p.status, expected_status, "at {millionths}");
            assert_eq!(budget_percent(p.spent, p.limit, p.status), expected_pct, "at {millionths}");
            assert_eq!(
                format_limit_spent(p.spent, p.limit, p.status),
                expected_spent,
                "at {millionths}"
            );
        }
        assert_eq!(budget_percent(Usd::ZERO, Usd::ZERO, BudgetStatus::Ok), 0);
    }

    #[test]
    fn total_and_recent_session_share_the_gpu_status() {
        for (name, label, tone) in [
            ("starting-download", "Starting", Tone::Ice),
            ("starting-silent", "No response", Tone::Amber),
            ("ready", "Live", Tone::Mint),
            ("ready-silent", "No response", Tone::Amber),
            ("ready-quiet", "Idle", Tone::Amber),
            ("stopping", "Stopping", Tone::Amber),
            ("failed-stop", "Action needed", Tone::Red),
        ] {
            let v = StatsView::of(&scene(name), crate::testing::now(), Period::Today, Group::Gpu, 1);
            let row = &v.sessions[0];
            assert_eq!(v.live, Some((format!("{label} · {}", row.money), tone)), "{name}");
            assert_eq!(row.tag, Some(SessionTag::Active(label, tone)), "{name}");
        }
    }

    #[test]
    fn stop_tags_name_the_limit_that_ended_the_session() {
        assert_eq!(
            [SessionTag::Idle, SessionTag::Limit, SessionTag::Budget].map(SessionTag::label),
            ["Idle stop", "Max time", "Spend limit"]
        );
    }
    #[test]
    fn formatters_cover_all_scales() {
        assert_eq!(duration_short(0), "0s");
        assert_eq!(duration_short(42), "42s");
        assert_eq!(duration_short(60), "1m");
        assert_eq!(duration_short(1440), "24m");
        assert_eq!(duration_short(3 * 3600 + 6 * 60 + 59), "3h 06m");
        assert_eq!(duration_short(25 * 3600 + 55 * 60), "25h 55m");

        assert_eq!(tokens_short(0), "0");
        assert_eq!(tokens_short(999), "999");
        assert_eq!(tokens_short(1_000), "1K");
        assert_eq!(tokens_short(1_500), "1.5K");
        assert_eq!(tokens_short(842_300), "842.3K");
        assert_eq!(tokens_short(999_960), "1M");
        assert_eq!(tokens_short(1_200_000), "1.2M");
        assert_eq!(tokens_short(8_450_000), "8.45M");
        assert_eq!(tokens_short(1_250_000_000), "1.25B");

        assert_eq!(chart_upper_bound(Usd::ZERO), Usd::cents(100));
        assert_eq!(chart_upper_bound(Usd::cents(9)), Usd::cents(10));
        assert_eq!(chart_upper_bound(Usd::cents(88)), Usd::cents(100));
        assert_eq!(chart_upper_bound(Usd::cents(310)), Usd::cents(400));
        assert_eq!(chart_upper_bound(Usd::cents(1_500)), Usd::cents(2_000));
        assert_eq!(axis_money(Usd::ZERO), "$0");
        assert_eq!(axis_money(Usd::cents(50)), "$0.50");
        assert_eq!(axis_money(Usd::cents(200)), "$2");
        assert_eq!(axis_money(Usd::cents(150_000)), "$1.5K");
    }

    #[test]
    fn bucket_sums_and_group_sums_equal_unrounded_total_across_midnight_and_year_end() {
        // Crosses 31 Dec 2026 -> 1 Jan 2027 in WITA (UTC+8): 15:00Z = 23:00 WITA, 17:00Z = 01:00 WITA.
        let mut s = scene("off-first");
        let cross = closed_at("2026-12-31T17:00:00Z", 333, 2 * 3600, 1_000_000);
        let earlier = closed_at("2026-12-30T10:00:00Z", 125, 3600, 500_000);
        s.history = Arc::new(vec![earlier.clone(), cross.clone()]);
        let now = wita("2027-01-01T04:00:00Z"); // 1 Jan 2027 12:00 WITA

        for period in Period::ALL {
            for group in Group::ALL {
                let v = StatsView::of(&s, now, period, group, 20);
                let chart = v.chart.as_ref().expect("chart");
                let bucket_sum: Usd = chart.buckets.iter().map(|b| b.spent).sum();
                let group_sum: Usd = v.breakdown.as_ref().expect("breakdown").iter().map(|r| r.spent).sum();
                assert_eq!(bucket_sum, group_sum, "{period:?} {group:?}");
                assert_eq!(money(bucket_sum), v.total, "{period:?} {group:?}");
            }
        }
        let d7 = StatsView::of(&s, now, Period::Days7, Group::Gpu, 6);
        assert!(d7.range.contains("2026") && d7.range.contains("2027"), "{}", d7.range);
        // Today (1 Jan 2027 WITA) gets half of the 2-hour cross-midnight session.
        let today = StatsView::of(&s, now, Period::Today, Group::Gpu, 6);
        assert_eq!(today.chart.as_ref().expect("chart").buckets.len(), 1);
        assert_eq!(today.chart.as_ref().expect("chart").labels, ["00:00"]);
        assert_eq!(today.total, "$1.67");
    }

    #[test]
    fn sixty_one_sessions_today_group_into_at_most_60_buckets_preserving_total() {
        let mut s = scene("off-first");
        let sessions: Vec<Closed> = (0..61)
            .map(|i| {
                let ts = "2026-12-23T01:00:00Z".parse::<Time>().expect("t") + TimeDelta::minutes(i * 10);
                Closed {
                    ended: ts,
                    ..closed_at("2026-12-23T01:00:00Z", 10, 300, 10_000)
                }
            })
            .collect();
        s.history = Arc::new(sessions);
        let v = StatsView::of(&s, utc("2026-12-23T14:32:10Z"), Period::Today, Group::Gpu, 6);
        let chart = v.chart.expect("chart");
        assert!(chart.buckets.len() <= 60);
        let sum: Usd = chart.buckets.iter().map(|b| b.spent).sum();
        assert_eq!(sum, Usd::cents(610));
        assert_eq!(v.total_sessions, 61);
        assert!(v.has_more);
        assert_eq!(v.sessions.len(), 6);
    }

    #[test]
    fn unknown_tokens_from_legacy_rows_produce_dash_and_tooltip() {
        let mut s = scene("off-first");
        let legacy = Closed {
            gpu: None,
            ai: None,
            written: 0,
            ..closed_at("2026-12-23T10:00:00Z", 100, 3600, 0)
        };
        s.history = Arc::new(vec![legacy]);
        let v = StatsView::of(&s, utc("2026-12-23T14:32:10Z"), Period::Days7, Group::Gpu, 6);
        assert_eq!(v.facts[1].value, "–");
        assert_eq!(v.facts[1].tip.as_deref(), Some(UNKNOWN_TOKENS_TIP));
        assert_eq!(v.facts[2].value, "–");
        assert_eq!(v.facts[2].tip.as_deref(), Some(UNKNOWN_TOKENS_TIP));
    }

    #[test]
    fn empty_states_distinguish_all_time_from_filtered_period() {
        let mut s = scene("off-first");
        s.history = Arc::default();
        let all_empty = StatsView::of(&s, utc("2026-12-23T14:32:10Z"), Period::Days7, Group::Gpu, 6);
        assert_eq!(all_empty.empty, Some("No sessions yet."));
        assert!(all_empty.chart.is_none() && all_empty.breakdown.is_none());
        assert_eq!(all_empty.facts[1].value, "0");
        assert_eq!(all_empty.facts[2].value, "–");

        s.history = Arc::new(vec![closed_at("2026-11-01T10:00:00Z", 200, 3600, 100_000)]);
        let filtered = StatsView::of(&s, utc("2026-12-23T14:32:10Z"), Period::Today, Group::Gpu, 6);
        assert_eq!(filtered.empty, Some("No sessions in this period."));
        assert!(filtered.chart.is_none() && filtered.breakdown.is_none());
    }

    #[test]
    fn first_limit_enables_auto_stop_and_last_cap_off_clears_it() {
        let s = Settings {
            daily_budget: None,
            monthly_budget: None,
            stop_at_budget: false,
            ..Settings::default()
        };
        let s1 = next_budget_settings(&s, BudgetKind::Daily, Some(Usd::cents(500)));
        assert_eq!((s1.daily_budget, s1.stop_at_budget), (Some(Usd::cents(500)), true));

        let s2 = next_auto_stop_settings(&s1, false);
        assert!(!s2.stop_at_budget);
        // Adding a second cap while one is already set preserves `stop_at_budget`.
        let s3 = next_budget_settings(&s2, BudgetKind::Monthly, Some(Usd::cents(5000)));
        assert!(!s3.stop_at_budget);
        // Turning daily off while monthly stays set preserves `stop_at_budget`.
        let s4 = next_budget_settings(&s3, BudgetKind::Daily, None);
        assert!(!s4.stop_at_budget);
        // Turning the last cap off clears `stop_at_budget`, and setting one again re-enables it.
        let s5 = next_budget_settings(&s1, BudgetKind::Daily, None);
        assert_eq!((s5.daily_budget, s5.stop_at_budget), (None, false));
        let s6 = next_budget_settings(&s5, BudgetKind::Monthly, Some(Usd::cents(2500)));
        assert_eq!((s6.monthly_budget, s6.stop_at_budget), (Some(Usd::cents(2500)), true));
    }

    #[test]
    fn rail_notice_prefers_greater_fraction_and_daily_on_tie() {
        let mut s = scene("off-first");
        s.history = Arc::new(vec![
            closed_at("2026-12-23T10:00:00Z", 425, 3600, 100_000),  // today $4.25
            closed_at("2026-12-10T10:00:00Z", 4575, 3600, 100_000), // month total $50.00
        ]);
        let now = utc("2026-12-23T14:32:10Z");
        // Daily 85%, Monthly 100% -> Monthly wins.
        s.settings.daily_budget = Some(Usd::cents(500));
        s.settings.monthly_budget = Some(Usd::cents(5000));
        let n = rail_budget_notice(&s, now).expect("notice");
        assert_eq!(
            (n.kind, n.tone, n.text.as_str()),
            (BudgetKind::Monthly, Tone::Red, "Monthly limit reached ($50.00)")
        );
        assert_eq!(n.spoken, "Monthly limit reached ($50.00). Open spending limits");

        // Tie: both 85% -> Daily wins.
        s.settings.monthly_budget = Some(Usd::cents(5882)); // 5000/5882 = 0.85005 > 0.85
        assert_eq!(rail_budget_notice(&s, now).expect("notice").kind, BudgetKind::Monthly);
        s.history = Arc::new(vec![closed_at("2026-12-23T10:00:00Z", 425, 3600, 100_000)]);
        s.settings.daily_budget = Some(Usd::cents(500));
        s.settings.monthly_budget = Some(Usd::cents(500));
        let n = rail_budget_notice(&s, now).expect("notice");
        assert_eq!(
            (n.kind, n.tone, n.text.as_str()),
            (BudgetKind::Daily, Tone::Amber, "85% of daily limit used")
        );

        // Warnings-only mode still shows the rail notice, does NOT block start.
        s.settings.stop_at_budget = false;
        s.settings.daily_budget = Some(Usd::cents(400));
        assert_eq!(rail_budget_notice(&s, now).expect("notice").tone, Tone::Red);
        assert_eq!(enforced_start_block(&s, now), None);

        // Live session triggers immediate-stop check only when stop_at_budget is true and non-stopping.
        let mut live = scene("ready");
        live.history = Arc::new(vec![closed_at("2026-12-23T10:00:00Z", 200, 3600, 100_000)]);
        let tight = next_budget_settings(&live.settings, BudgetKind::Daily, Some(Usd::cents(200)));
        assert!(would_stop_running_gpu(&live, &tight, now));
        let warn_only = next_auto_stop_settings(&tight, false);
        assert!(!would_stop_running_gpu(&live, &warn_only, now));
        live.phase = Phase::Stopping(icepick_model::Stopping {
            rental: scenes::rental(600),
            since: now.at,
            step: icepick_model::StopStep::Delete,
            note: None,
        });
        assert!(!would_stop_running_gpu(&live, &tight, now));
    }
}
