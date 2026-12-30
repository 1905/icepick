//! What was spent, on what, and how much of a spending limit is left. The time and the time zone are passed in.
//!
//! A day is a day on the calendar of the user. A session that runs past midnight counts for both days, for each with the part of its
//! time that fell on it. So it does not use up the limit of the new day with the money of the old one.
use crate::{Ai, Closed, Phase, Provider, Rental, Settings, Snapshot, StopReason, Time, Totals, Usd};
use chrono::{Datelike, FixedOffset, NaiveDate, TimeDelta, Timelike};
use std::{cmp::Reverse, collections::BTreeMap, ops::Range};

/// Which sessions count. All but `All` end with today.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Period {
    Today,
    Days7,
    #[default]
    Days30,
    All,
}
impl Period {
    pub const ALL: [Period; 4] = [Period::Today, Period::Days7, Period::Days30, Period::All];
    pub const fn as_str(self) -> &'static str {
        match self {
            Period::Today => "today",
            Period::Days7 => "7d",
            Period::Days30 => "30d",
            Period::All => "all",
        }
    }
    pub const fn label(self) -> &'static str {
        match self {
            Period::Today => "Today",
            Period::Days7 => "Last 7 days",
            Period::Days30 => "Last 30 days",
            Period::All => "All time",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|p| p.as_str() == s)
    }
    /// How many bars the chart has. One day alone would be no chart, and all time could be hundreds.
    const fn bars(self) -> i64 {
        match self {
            Period::Today | Period::Days7 => 7,
            Period::Days30 | Period::All => 30,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetStatus {
    Ok,
    /// 80 % or more is spent.
    Warning,
    Reached,
}
/// How much of a spending limit is used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetProgress {
    pub spent: Usd,
    pub limit: Usd,
    /// Never below zero.
    pub remaining: Usd,
    /// 1.0 is all of it. It can be more.
    pub ratio: f32,
    pub status: BudgetStatus,
}
impl BudgetProgress {
    fn of(spent: Usd, limit: Option<Usd>) -> Option<Self> {
        let limit = limit.filter(|l| *l > Usd::ZERO)?;
        Some(Self {
            spent,
            limit,
            remaining: (limit - spent).max(Usd::ZERO),
            ratio: share(spent, limit),
            status: if spent >= limit {
                BudgetStatus::Reached
            } else if i128::from(spent.0) * 100 >= i128::from(limit.0) * 80 {
                BudgetStatus::Warning
            } else {
                BudgetStatus::Ok
            },
        })
    }
}
/// This spending limit is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetHit {
    Daily { spent: Usd, limit: Usd },
    Monthly { spent: Usd, limit: Usd },
}
impl BudgetHit {
    fn of(daily: Option<BudgetProgress>, monthly: Option<BudgetProgress>) -> Option<Self> {
        let reached = |b: &BudgetProgress| b.status == BudgetStatus::Reached;
        match (daily.filter(reached), monthly.filter(reached)) {
            (Some(d), Some(m)) => {
                // Prefer the greater exact fraction, daily on a tie.
                if i128::from(d.spent.0) * i128::from(m.limit.0) >= i128::from(m.spent.0) * i128::from(d.limit.0) {
                    Some(Self::Daily {
                        spent: d.spent,
                        limit: d.limit,
                    })
                } else {
                    Some(Self::Monthly {
                        spent: m.spent,
                        limit: m.limit,
                    })
                }
            }
            (Some(d), None) => Some(Self::Daily {
                spent: d.spent,
                limit: d.limit,
            }),
            (None, Some(m)) => Some(Self::Monthly {
                spent: m.spent,
                limit: m.limit,
            }),
            (None, None) => None,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::Daily { .. } => "Daily",
            Self::Monthly { .. } => "Monthly",
        }
    }
    pub const fn spent(self) -> Usd {
        match self {
            Self::Daily { spent, .. } | Self::Monthly { spent, .. } => spent,
        }
    }
    pub const fn limit(self) -> Usd {
        match self {
            Self::Daily { limit, .. } | Self::Monthly { limit, .. } => limit,
        }
    }
    pub const fn reason(self) -> StopReason {
        match self {
            Self::Daily { .. } => StopReason::DailyBudget,
            Self::Monthly { .. } => StopReason::MonthlyBudget,
        }
    }
}
/// Each GPU once, in the order of the history. Lines of older versions do not say which GPU it was, so all of them count.
pub fn once<'a>(sessions: impl IntoIterator<Item = &'a Closed>) -> Vec<&'a Closed> {
    let mut places: BTreeMap<&str, usize> = BTreeMap::new();
    let mut all: Vec<&Closed> = vec![];
    for s in sessions {
        let id = s.boot_id.as_deref().filter(|id| !id.is_empty());
        match id.and_then(|id| places.get(id)) {
            Some(at) if s.corrects(all[*at]) => all[*at] = s,
            Some(_) => {}
            None => {
                if let Some(id) = id {
                    places.insert(id, all.len());
                }
                all.push(s);
            }
        }
    }
    all
}
/// Is a spending limit of the settings reached? `live`: the GPU that is on, which counts with what it has cost until now.
pub fn budget_hit(
    history: &[Closed],
    live: Option<&Rental>,
    settings: &Settings,
    now: Time,
    offset: FixedOffset,
) -> Option<BudgetHit> {
    let on = live.map(|rental| rental.closed(now, Totals::default()));
    let sessions = once(history.iter().chain(&on));
    let (_, _, daily, monthly) = budgets(&sessions, settings, Calendar::new(now, offset));
    BudgetHit::of(daily, monthly)
}
/// Is an enforced spending limit reached? Returns `None` in warnings-only mode (`!settings.stop_at_budget`).
pub fn enforced_budget_hit(
    history: &[Closed],
    live: Option<&Rental>,
    settings: &Settings,
    now: Time,
    offset: FixedOffset,
) -> Option<BudgetHit> {
    settings
        .stop_at_budget
        .then(|| budget_hit(history, live, settings, now, offset))
        .flatten()
}
/// Spend and limits for today and this calendar month.
fn budgets(
    sessions: &[&Closed],
    settings: &Settings,
    days: Calendar,
) -> (Usd, Usd, Option<BudgetProgress>, Option<BudgetProgress>) {
    let daily_spent = Sum::of(sessions, &days.last(1)).spent;
    let monthly_spent = Sum::of(sessions, &days.last(days.today.day().into())).spent;
    (
        daily_spent,
        monthly_spent,
        BudgetProgress::of(daily_spent, settings.daily_budget),
        BudgetProgress::of(monthly_spent, settings.monthly_budget),
    )
}

/// The GPU that is on, or that we cannot rule out.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveSession {
    pub provider: Provider,
    pub gpu: String,
    pub ai: Ai,
    pub place: String,
    pub price: Usd,
    pub since: Time,
    pub spent: Usd,
    pub seconds: i64,
    /// Zero until the model is ready, and while there is no connection.
    pub written: u64,
    pub read: u64,
}
impl LiveSession {
    pub fn of(snapshot: &Snapshot, now: Time) -> Option<Self> {
        let (rental, used) = running(&snapshot.phase)?;
        Some(Self {
            provider: rental.offer.provider(),
            gpu: rental.gpu().name.clone(),
            ai: rental.ai(),
            place: rental.offer.place.label.clone(),
            price: rental.offer.price,
            since: rental.since,
            spent: rental.spent(now),
            seconds: rental.seconds(now),
            written: used.written,
            read: used.read,
        })
    }
}
/// Not while the launch still asks whether the GPU of the last run is on: it may have ended long ago.
fn running(phase: &Phase) -> Option<(&Rental, Totals)> {
    let used = match phase {
        Phase::Checking { .. } => return None,
        Phase::Ready(r) => r.samples.last().map(|s| s.totals).unwrap_or_default(),
        _ => Totals::default(),
    };
    Some((phase.rental()?, used))
}

/// One bar of the chart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DayBucket {
    pub date: NaiveDate,
    pub spent: Usd,
    pub seconds: i64,
    /// That ran on this day. One that ran past midnight is on both.
    pub sessions: usize,
    pub written: u64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct BreakdownRow {
    pub label: String,
    /// Only in the list by provider.
    pub provider: Option<Provider>,
    /// Only in the list by model.
    pub ai: Option<Ai>,
    pub spent: Usd,
    pub seconds: i64,
    pub sessions: usize,
    pub written: u64,
    pub realized_usd_per_1m: Option<Usd>,
    /// Of everything that was spent in the period, 0.0 to 1.0.
    pub share: f32,
}
/// One session with all that it cost, also the part before the period.
#[derive(Clone, Debug, PartialEq)]
pub struct SessionRow {
    /// It is on now.
    pub live: bool,
    pub started: Time,
    /// `None` while it is on.
    pub ended: Option<Time>,
    pub provider: Provider,
    /// These three are missing in sessions of older versions.
    pub gpu: Option<String>,
    pub ai: Option<Ai>,
    pub place: Option<String>,
    pub spent: Usd,
    pub seconds: i64,
    pub written: u64,
    pub read: u64,
    pub realized_usd_per_1m: Option<Usd>,
    pub reason: Option<StopReason>,
    /// Nobody saw the end, so this is the most that it can have cost.
    pub at_most: bool,
}
impl SessionRow {
    fn of(s: &Closed, live: bool) -> Self {
        Self {
            live,
            started: s.ended - TimeDelta::seconds(s.seconds.max(0)),
            ended: (!live).then_some(s.ended),
            provider: s.provider,
            gpu: s.gpu.clone(),
            ai: s.ai,
            place: s.place.clone(),
            spent: s.spent,
            seconds: s.seconds,
            written: s.written,
            read: s.read,
            realized_usd_per_1m: Sum::of(&[s], &EVER).usd_per_1m(),
            reason: s.reason,
            at_most: s.at_most,
        }
    }
}

/// Everything that the statistics show for one period. The GPU that is on is in all numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct UsageStats {
    pub period: Period,
    pub total_spent: Usd,
    pub total_seconds: i64,
    pub session_count: usize,
    pub total_written: u64,
    pub total_read: u64,
    /// What a million written tokens really cost, with the start and the idle time. `None` below a thousand tokens.
    pub realized_usd_per_1m: Option<Usd>,
    /// Spend for today and this calendar month (including live spend), even when limits are off.
    pub daily_spent: Usd,
    pub monthly_spent: Usd,
    /// Of today and of this month, whatever the period is. `None`: there is no limit.
    pub daily_budget: Option<BudgetProgress>,
    pub monthly_budget: Option<BudgetProgress>,
    /// Whether limits stop a running GPU and block new starts (`false` means warnings only).
    pub stop_at_budget: bool,
    pub live: Option<LiveSession>,
    /// One for each day, oldest first, without gaps. The last one is today.
    pub daily_bars: Vec<DayBucket>,
    /// The dearest first.
    pub by_gpu: Vec<BreakdownRow>,
    pub by_provider: Vec<BreakdownRow>,
    pub by_model: Vec<BreakdownRow>,
    /// The newest first, at most [`UsageStats::RECENT`]. The one that is on stands on top.
    pub recent: Vec<SessionRow>,
}
impl UsageStats {
    pub const RECENT: usize = 50;

    pub fn compute(snapshot: &Snapshot, period: Period, now: Time, offset: FixedOffset) -> Self {
        let days = Calendar::new(now, offset);
        let window = match period {
            Period::Today => days.last(1),
            Period::Days7 => days.last(7),
            Period::Days30 => days.last(30),
            Period::All => EVER,
        };
        let on = running(&snapshot.phase).map(|(rental, used)| rental.closed(now, used));
        let all = once(snapshot.history.iter().chain(&on));
        let live = |s: &Closed| on.as_ref().is_some_and(|on| std::ptr::eq(on, s));
        let (daily_spent, monthly_spent, daily_budget, monthly_budget) = budgets(&all, &snapshot.settings, days);
        let total = Sum::of(&all, &window);
        let by = |key: &dyn Fn(&Closed) -> Group| breakdown(&all, &window, total.spent, key);

        let mut recent: Vec<(&Closed, bool)> = all.iter().map(|s| (*s, live(s))).collect();
        recent.retain(|(s, live)| *live || touches(s, &window));
        recent.sort_by_key(|(s, live)| (Reverse(*live), Reverse(s.ended)));
        Self {
            period,
            total_spent: total.spent,
            total_seconds: total.seconds,
            session_count: total.sessions,
            total_written: total.written,
            total_read: total.read,
            realized_usd_per_1m: total.usd_per_1m(),
            daily_spent,
            monthly_spent,
            daily_budget,
            monthly_budget,
            stop_at_budget: snapshot.settings.stop_at_budget,
            live: LiveSession::of(snapshot, now),
            daily_bars: (0..period.bars()).rev().map(|ago| days.bar(&all, ago)).collect(),
            by_gpu: by(&|s| (s.gpu.clone().unwrap_or_else(|| "Unknown GPU".into()), None, None)),
            by_provider: by(&|s| (s.provider.name().into(), Some(s.provider), None)),
            by_model: by(&|s| (s.ai.map_or("Unknown model", Ai::name).into(), None, s.ai)),
            recent: recent
                .into_iter()
                .take(Self::RECENT)
                .map(|(s, live)| SessionRow::of(s, live))
                .collect(),
        }
    }
    /// The enforced limit that keeps a GPU from starting now. `None` in warnings-only mode (`!stop_at_budget`).
    pub fn budget_blocked(&self) -> Option<BudgetHit> {
        self.stop_at_budget
            .then(|| BudgetHit::of(self.daily_budget, self.monthly_budget))
            .flatten()
    }
}
/// What the sessions of one row have in common: the name of the row, and what it stands for.
type Group = (String, Option<Provider>, Option<Ai>);
fn breakdown(sessions: &[&Closed], window: &Range<i64>, total: Usd, key: &dyn Fn(&Closed) -> Group) -> Vec<BreakdownRow> {
    let mut sums: BTreeMap<_, Sum> = BTreeMap::new();
    for s in sessions.iter().filter(|s| touches(s, window)) {
        sums.entry(key(s)).or_default().add(s, window);
    }
    let row = |((label, provider, ai), sum): (Group, Sum)| BreakdownRow {
        label,
        provider,
        ai,
        spent: sum.spent,
        seconds: sum.seconds,
        sessions: sum.sessions,
        written: sum.written,
        realized_usd_per_1m: sum.usd_per_1m(),
        share: share(sum.spent, total),
    };
    let mut rows: Vec<_> = sums.into_iter().map(row).collect();
    // Those that cost the same stay in the order of their names.
    rows.sort_by_key(|r| Reverse(r.spent));
    rows
}
fn share(part: Usd, whole: Usd) -> f32 {
    if whole <= Usd::ZERO {
        return 0.0;
    }
    (part.dollars() / whole.dollars()) as f32
}

const DAY: i64 = 24 * 3600;
/// In seconds, like every window here.
const EVER: Range<i64> = i64::MIN..i64::MAX;

/// The days of the user.
#[derive(Clone, Copy)]
struct Calendar {
    today: NaiveDate,
    /// When today began.
    midnight: i64,
}
impl Calendar {
    fn new(now: Time, offset: FixedOffset) -> Self {
        let local = now.with_timezone(&offset);
        Self {
            today: local.date_naive(),
            midnight: now.timestamp() - i64::from(local.num_seconds_from_midnight()),
        }
    }
    /// So many days, with today as the last one.
    fn last(self, days: i64) -> Range<i64> {
        self.midnight - (days - 1) * DAY..self.midnight + DAY
    }
    fn bar(self, sessions: &[&Closed], ago: i64) -> DayBucket {
        let begin = self.midnight - ago * DAY;
        let sum = Sum::of(sessions, &(begin..begin + DAY));
        DayBucket {
            date: self.today - TimeDelta::days(ago),
            spent: sum.spent,
            seconds: sum.seconds,
            sessions: sum.sessions,
            written: sum.written,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Sum {
    spent: Usd,
    seconds: i64,
    sessions: usize,
    written: u64,
    read: u64,
    /// The part of `spent` whose tokens were counted. Older versions did not count them, and money without tokens would make
    /// every token look dearer than it was.
    counted: Usd,
}
impl Sum {
    fn of(sessions: &[&Closed], window: &Range<i64>) -> Self {
        let mut sum = Self::default();
        sessions.iter().for_each(|s| sum.add(s, window));
        sum
    }
    fn add(&mut self, s: &Closed, window: &Range<i64>) {
        if !touches(s, window) {
            return;
        }
        let tokens = |all: u64| part(all.into(), s, window) as u64;
        let spent = Usd(part(s.spent.0.into(), s, window) as i64);
        self.spent = self.spent + spent;
        self.seconds += part(s.seconds.into(), s, window) as i64;
        self.sessions += 1;
        self.written += tokens(s.written);
        self.read += tokens(s.read);
        if s.gpu.is_some() || s.written > 0 {
            self.counted = self.counted + spent;
        }
    }
    fn usd_per_1m(&self) -> Option<Usd> {
        let price = || (i128::from(self.counted.0) * 1_000_000 / i128::from(self.written)) as i64;
        (self.written >= 1_000).then(|| Usd(price()))
    }
}
/// When the session ran.
fn span(s: &Closed) -> Range<i64> {
    let end = s.ended.timestamp();
    end - s.seconds.max(0)..end
}
fn touches(s: &Closed, window: &Range<i64>) -> bool {
    let ran = span(s);
    ran.start < window.end && (ran.end > window.start || ran.is_empty() && ran.start >= window.start)
}
/// How much of `total` belongs to a window that the session touches: it uses it up evenly. The parts of all days add up to `total`.
fn part(total: i128, s: &Closed, window: &Range<i64>) -> i128 {
    let ran = span(s);
    if ran.is_empty() {
        return total;
    }
    let until = |t: i64| total * i128::from(t.clamp(ran.start, ran.end) - ran.start) / i128::from(ran.end - ran.start);
    until(window.end) - until(window.start)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
