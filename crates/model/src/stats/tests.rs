use super::*;
use crate::{
    Failed, Failure, Gpu, Limits, Machine, Market, Offer, OfferId, Place, Ready, Sample, Samples, Starting, Step, StopStep,
    Stopping,
};
use std::sync::Arc;

const HOUR: i64 = 3600;
const UTC: i32 = 0;
/// Makassar
const WITA: i32 = 8;

fn zone(hours: i32) -> FixedOffset {
    FixedOffset::east_opt(hours * 3600).unwrap()
}
fn time(text: &str) -> Time {
    text.parse().unwrap()
}
/// A Wednesday. In Makassar it is 22:32.
fn now() -> Time {
    time("2026-12-23T14:32:10Z")
}
fn dollars(d: f64) -> Usd {
    Usd::from_dollars(d)
}
fn closed(ended: &str, spent: f64, seconds: i64) -> Closed {
    Closed {
        provider: Provider::Lium,
        spent: dollars(spent),
        seconds,
        ended: time(ended),
        at_most: false,
        gpu: Some("RTX 5090".into()),
        ai: Some(Ai::Qwen),
        place: Some("South Korea".into()),
        written: 0,
        read: 0,
        reason: Some(StopReason::Manual),
        boot_id: None,
    }
}
/// Started so many seconds ago, for a dollar an hour.
fn rental(seconds: i64) -> Rental {
    Rental {
        pod: "pod-1".into(),
        boot_id: "0123456789abcdef".into(),
        offer: Offer {
            id: OfferId {
                provider: Provider::Vast,
                reference: "42".into(),
            },
            gpu: Gpu {
                name: "RTX 3090".into(),
                vram_gb: 24,
                vram_mib: None,
            },
            place: Place {
                label: "Spain".into(),
                zone: None,
            },
            price: Usd::cents(100),
            traffic_per_gb: Usd::ZERO,
            net_mbps: None,
            reliability: None,
            interruptible: false,
            host_ram_gb: None,
        },
        since: now() - TimeDelta::seconds(seconds),
        limits: Some(Limits {
            idle_minutes: 30,
            ends: now() + TimeDelta::hours(12),
            context: 65_536,
            ai: Ai::Muse,
            vpn_port: None,
            gpu: None,
        }),
        stopping: false,
        key_tail: String::new(),
    }
}
fn ready(seconds: i64, written: u64, read: u64) -> Phase {
    let mut samples = Samples::default();
    samples.push(Sample {
        at: now(),
        writing: 0.0,
        reading: 0.0,
        busy: false,
        totals: Totals { written, read },
        gpu_load: None,
        gpu_memory_mb: None,
        power_w: None,
        temperature_c: None,
        cpu_load: None,
        memory_mb: None,
        disk_mb: None,
        net_kb_s: None,
    });
    Phase::Ready(Ready {
        rental: rental(seconds),
        machine: Machine::default(),
        samples,
        idle_since: None,
        idle_minutes: 30,
        ends: now() + TimeDelta::hours(12),
        restarting: false,
        vpn: false,
    })
}
fn off() -> Phase {
    Phase::Off { last: None }
}
fn snapshot(phase: Phase, history: Vec<Closed>) -> Snapshot {
    Snapshot {
        phase,
        accounts: vec![],
        market: Market::default(),
        settings: Settings::default(),
        icepick_key_tail: String::new(),
        unsure: vec![],
        others: vec![],
        log: Arc::default(),
        history: Arc::new(history),
    }
}
fn limits(daily: Option<f64>, monthly: Option<f64>) -> Settings {
    Settings {
        daily_budget: daily.map(dollars),
        monthly_budget: monthly.map(dollars),
        ..Settings::default()
    }
}

#[test]
fn periods_have_names() {
    for p in Period::ALL {
        assert_eq!(Period::parse(p.as_str()), Some(p));
        assert!(!p.label().is_empty());
    }
    assert_eq!((Period::parse(" 7D "), Period::parse("90d")), (Some(Period::Days7), None));
}

/// A crash between the history and the note about the running GPU leaves the same session twice.
#[test]
fn each_gpu_counts_once() {
    let with = |id: Option<&str>, spent, at_most| Closed {
        boot_id: id.map(String::from),
        at_most,
        ..closed("2026-12-23T12:00:00Z", spent, HOUR)
    };
    let (a, b) = (Some("00000000000000aa"), Some("00000000000000bb"));
    let spent = |history: &[Closed]| {
        let s = snapshot(off(), history.to_vec());
        let s = UsageStats::compute(&s, Period::All, now(), zone(UTC));
        assert_eq!((s.session_count, s.daily_spent), (s.recent.len(), s.total_spent));
        (s.session_count, s.total_spent)
    };
    assert_eq!(
        spent(&[with(a, 1.0, false), with(b, 2.0, false), with(a, 9.0, true)]),
        (2, dollars(3.0))
    );
    assert_eq!(
        spent(&[with(a, 9.0, true), with(a, 1.0, false)]),
        (1, dollars(1.0)),
        "somebody saw this end"
    );
    // Lines of older versions say nothing, and two of them can be equal.
    let old = [
        with(None, 1.0, false),
        with(None, 1.0, false),
        with(Some(""), 1.0, false),
        with(Some(""), 1.0, false),
    ];
    assert_eq!(spent(&old), (4, dollars(4.0)));

    // The limits count it once too, also if the note still says that it is on.
    let live = rental(2 * HOUR);
    let done = live.closed(now() - TimeDelta::hours(1), Totals::default());
    assert_eq!(done.boot_id.as_deref(), Some(live.boot_id.as_str()));
    let hit = |history: &[Closed], live| budget_hit(history, live, &limits(Some(1.5), None), now(), zone(UTC));
    assert_eq!(hit(&[done.clone(), done.clone()], Some(&live)), None);
    assert!(hit(&[done.clone(), with(b, 1.0, false)], None).is_some());
    assert!(hit(&[], Some(&live)).is_some());
}

#[test]
fn nothing_is_an_empty_chart_and_no_error() {
    for period in Period::ALL {
        let s = UsageStats::compute(&snapshot(off(), vec![]), period, now(), zone(UTC));
        assert_eq!((s.total_spent, s.total_seconds, s.session_count), (Usd::ZERO, 0, 0));
        assert_eq!((s.realized_usd_per_1m, s.budget_blocked(), &s.live), (None, None, &None));
        assert!(s.by_gpu.is_empty() && s.by_provider.is_empty() && s.by_model.is_empty() && s.recent.is_empty());
        assert!(s.daily_bars.iter().all(|b| b.spent == Usd::ZERO && b.sessions == 0));
    }
}

#[test]
fn a_period_is_whole_days_of_the_user() {
    // Each one costs another power of two, so a sum says which ones are in it.
    let history = vec![
        closed("2026-11-01T12:00:00Z", 16.0, HOUR),
        closed("2026-11-24T12:00:00Z", 8.0, HOUR),
        closed("2026-11-23T12:00:00Z", 32.0, HOUR),
        closed("2026-12-17T12:00:00Z", 4.0, HOUR),
        closed("2026-12-16T12:00:00Z", 64.0, HOUR),
        // 23 December in Makassar, the evening before in London.
        closed("2026-12-22T18:00:00Z", 2.0, HOUR),
        closed("2026-12-23T12:00:00Z", 1.0, HOUR),
    ];
    let snapshot = snapshot(off(), history);
    let spent = |period, hours| {
        UsageStats::compute(&snapshot, period, now(), zone(hours))
            .total_spent
            .dollars()
    };
    assert_eq!((spent(Period::Today, UTC), spent(Period::Today, WITA)), (1.0, 3.0));
    assert_eq!((spent(Period::Days7, UTC), spent(Period::Days7, WITA)), (7.0, 7.0));
    assert_eq!((spent(Period::Days30, UTC), spent(Period::Days30, WITA)), (79.0, 79.0));
    assert_eq!(spent(Period::All, UTC), 127.0);
    let s = UsageStats::compute(&snapshot, Period::Days7, now(), zone(UTC));
    assert_eq!((s.session_count, s.total_seconds), (3, 3 * HOUR));
}

#[test]
fn a_session_past_midnight_belongs_to_both_days() {
    let mut night = closed("2026-12-23T01:00:00Z", 4.0, 4 * HOUR);
    (night.written, night.read) = (400_000, 4_000_001);
    let s = snapshot(off(), vec![night]);
    let today = UsageStats::compute(&s, Period::Today, now(), zone(UTC));
    assert_eq!(
        (today.total_spent, today.total_seconds, today.session_count),
        (dollars(1.0), HOUR, 1)
    );
    assert_eq!((today.total_written, today.total_read), (100_000, 1_000_001));
    // The list has the whole session.
    assert_eq!((today.recent[0].spent, today.recent[0].seconds), (dollars(4.0), 4 * HOUR));
    let bars: Vec<_> = today
        .daily_bars
        .iter()
        .rev()
        .take(3)
        .map(|b| (b.spent.dollars(), b.sessions))
        .collect();
    assert_eq!(bars, [(1.0, 1), (3.0, 1), (0.0, 0)]);
    // Nothing is lost or counted twice, whatever the numbers are.
    let mut odd = closed("2026-12-23T01:00:07Z", 1.0, 50 * HOUR + 11);
    (odd.spent, odd.written) = (Usd(1_234_567), 7_654_321);
    let all = UsageStats::compute(&snapshot(off(), vec![odd]), Period::Days7, now(), zone(UTC));
    assert_eq!(all.daily_bars.iter().map(|b| b.spent).sum::<Usd>(), Usd(1_234_567));
    assert_eq!(all.daily_bars.iter().map(|b| b.written).sum::<u64>(), 7_654_321);
    assert_eq!(all.daily_bars.iter().map(|b| b.seconds).sum::<i64>(), 50 * HOUR + 11);
}
#[test]
fn midnight_itself_belongs_to_the_new_day() {
    let s = |ended, seconds| snapshot(off(), vec![closed(ended, 1.0, seconds)]);
    let today = |s| UsageStats::compute(&s, Period::Today, now(), zone(UTC));
    assert_eq!(
        today(s("2026-12-23T00:00:00Z", HOUR)).session_count,
        0,
        "it ended with the old day"
    );
    // A start that failed at once has no length, but it can have a price.
    assert_eq!(today(s("2026-12-23T00:00:00Z", 0)).total_spent, dollars(1.0));
    assert_eq!(today(s("2026-12-22T23:59:59Z", 0)).session_count, 0);
}

#[test]
fn the_chart_has_a_bar_for_every_day() {
    let s = snapshot(off(), vec![closed("2026-12-20T12:00:00Z", 2.0, HOUR)]);
    for (period, bars) in [
        (Period::Today, 7),
        (Period::Days7, 7),
        (Period::Days30, 30),
        (Period::All, 30),
    ] {
        let stats = UsageStats::compute(&s, period, now(), zone(WITA));
        let days: Vec<NaiveDate> = stats.daily_bars.iter().map(|b| b.date).collect();
        assert_eq!((days.len(), days.last().unwrap().to_string()), (bars, "2026-12-23".into()));
        assert!(days.windows(2).all(|d| d[1] - d[0] == TimeDelta::days(1)), "{days:?}");
        assert_eq!(stats.daily_bars[bars - 4].spent, dollars(2.0));
    }
}

#[test]
fn a_million_tokens_cost_what_was_paid_for_them() {
    let with = |written, spent| Closed {
        written,
        ..closed("2026-12-23T12:00:00Z", spent, HOUR)
    };
    let price = |history| UsageStats::compute(&snapshot(off(), history), Period::All, now(), zone(UTC)).realized_usd_per_1m;
    assert_eq!(
        price(vec![with(2_000_000, 1.0), with(0, 0.5)]),
        Some(dollars(0.75)),
        "a start that failed counts too"
    );
    assert_eq!(
        (price(vec![with(999, 1.0)]), price(vec![with(1_000, 1.0)])),
        (None, Some(dollars(1000.0)))
    );
    // Older versions did not count tokens. What was spent then says nothing about the price of the tokens of now.
    let old = Closed {
        gpu: None,
        ai: None,
        ..with(0, 30.0)
    };
    let both = UsageStats::compute(
        &snapshot(off(), vec![old, with(1_000_000, 0.6)]),
        Period::All,
        now(),
        zone(UTC),
    );
    assert_eq!(
        (both.total_spent, both.realized_usd_per_1m),
        (dollars(30.6), Some(dollars(0.6)))
    );
    let labels: Vec<_> = both
        .by_gpu
        .iter()
        .map(|r| (r.label.as_str(), r.realized_usd_per_1m))
        .collect();
    assert_eq!(labels, [("Unknown GPU", None), ("RTX 5090", Some(dollars(0.6)))]);
    assert_eq!(both.by_model[0].label, "Unknown model");
}

#[test]
fn the_dearest_stands_on_top() {
    let on = |gpu: &str, provider, ai, spent| Closed {
        provider,
        gpu: Some(gpu.into()),
        ai: Some(ai),
        written: 500_000,
        ..closed("2026-12-23T12:00:00Z", spent, HOUR)
    };
    let s = snapshot(
        off(),
        vec![
            on("RTX 3090", Provider::Vast, Ai::Muse, 1.0),
            on("RTX 5090", Provider::Lium, Ai::Qwen, 2.0),
            on("RTX 3090", Provider::Lium, Ai::Muse, 5.0),
            on("RTX 4090", Provider::RunPod, Ai::Qwen, 2.0),
        ],
    );
    let s = UsageStats::compute(&s, Period::Today, now(), zone(UTC));
    let rows = |rows: &[BreakdownRow]| -> Vec<(String, f64, usize)> {
        rows.iter()
            .map(|r| (r.label.clone(), r.spent.dollars(), r.sessions))
            .collect()
    };
    let row = |label: &str, spent, sessions| (label.to_owned(), spent, sessions);
    assert_eq!(
        rows(&s.by_gpu),
        [row("RTX 3090", 6.0, 2), row("RTX 4090", 2.0, 1), row("RTX 5090", 2.0, 1)]
    );
    assert_eq!(
        rows(&s.by_provider),
        [row("Lium", 7.0, 2), row("RunPod", 2.0, 1), row("Vast", 1.0, 1)]
    );
    assert_eq!(
        rows(&s.by_model),
        [row(Ai::Muse.name(), 6.0, 2), row(Ai::Qwen.name(), 4.0, 2)]
    );
    assert_eq!(
        (s.by_provider[0].provider, s.by_model[0].provider),
        (Some(Provider::Lium), None)
    );
    assert_eq!((s.by_model[0].ai, s.by_gpu[0].ai), (Some(Ai::Muse), None));
    let first = &s.by_gpu[0];
    assert_eq!((first.share, first.written, first.seconds), (0.6, 1_000_000, 2 * HOUR));
    assert_eq!(first.realized_usd_per_1m, Some(dollars(6.0)));
    let shares: f32 = s.by_provider.iter().map(|r| r.share).sum();
    assert!((shares - 1.0).abs() < 1e-6);
}

#[test]
fn the_gpu_that_is_on_is_in_every_number() {
    let history = vec![
        closed("2026-12-23T10:00:00Z", 3.0, HOUR),
        closed("2026-12-23T08:00:00Z", 1.0, HOUR),
    ];
    let mut on = snapshot(ready(2 * HOUR, 1_000_000, 9_000_000), history);
    on.settings = limits(Some(10.0), None);
    let s = UsageStats::compute(&on, Period::Today, now(), zone(UTC));
    assert_eq!((s.total_spent, s.total_seconds, s.session_count), (dollars(6.0), 4 * HOUR, 3));
    assert_eq!((s.total_written, s.total_read), (1_000_000, 9_000_000));
    let daily = s.daily_budget.unwrap();
    assert_eq!((daily.spent, daily.remaining), (dollars(6.0), dollars(4.0)));
    let live = s.live.unwrap();
    assert_eq!(
        (live.gpu.as_str(), live.place.as_str(), live.ai),
        ("RTX 3090", "Spain", Ai::Muse)
    );
    assert_eq!((live.spent, live.seconds, live.written), (dollars(2.0), 2 * HOUR, 1_000_000));
    let first = &s.recent[0];
    assert_eq!((first.live, first.ended, first.started), (true, None, rental(2 * HOUR).since));
    assert_eq!(first.realized_usd_per_1m, Some(dollars(2.0)));
    // Then the newest, in whatever order the file has them.
    let ended: Vec<_> = s.recent[1..].iter().map(|r| (r.live, r.spent.dollars())).collect();
    assert_eq!(ended, [(false, 3.0), (false, 1.0)]);
    assert_eq!(s.daily_bars.last().unwrap().spent, dollars(6.0));
}
#[test]
fn only_a_gpu_that_may_cost_money_is_live() {
    let failed = |rental| {
        Phase::Failed(Failed {
            why: Failure::Lost,
            offer: None,
            rental,
        })
    };
    let starting = |rental: Option<Rental>| {
        Phase::Starting(Starting {
            offer: self::rental(0).offer,
            ai: Ai::Muse,
            rental,
            since: now(),
            step: Step::Rent,
            step_since: now(),
            took: vec![],
            download: None,
            heard: now(),
            silent: false,
            attempt: 1,
            note: None,
        })
    };
    let stopping = Phase::Stopping(Stopping {
        rental: rental(HOUR),
        since: now(),
        step: StopStep::Delete,
        note: None,
    });
    let checking = Phase::Checking {
        asked: vec![],
        known: Some(rental(HOUR)),
    };
    for (phase, live) in [
        (failed(Some(rental(HOUR))), true),
        (starting(Some(rental(HOUR))), true),
        (stopping, true),
        (failed(None), false),
        (starting(None), false),
        (checking, false),
        (Phase::Setup, false),
        (off(), false),
    ] {
        let s = UsageStats::compute(&snapshot(phase.clone(), vec![]), Period::Today, now(), zone(UTC));
        assert_eq!(
            (s.live.is_some(), s.recent.len(), s.total_spent > Usd::ZERO),
            (live, live.into(), live),
            "{phase:?}"
        );
    }
}
#[test]
fn the_list_is_short() {
    let history = (0..90).map(|_| closed("2026-12-23T12:00:00Z", 0.1, 60)).collect();
    let s = UsageStats::compute(&snapshot(ready(60, 0, 0), history), Period::All, now(), zone(UTC));
    assert_eq!(
        (s.recent.len(), s.session_count, s.recent[0].live),
        (UsageStats::RECENT, 91, true)
    );
}

#[test]
fn a_limit_warns_and_then_it_is_reached() {
    for (spent, status, remaining, ratio) in [
        (3.99, BudgetStatus::Ok, 1.01, 0.798),
        (4.0, BudgetStatus::Warning, 1.0, 0.8),
        (4.999999, BudgetStatus::Warning, 0.000001, 1.0),
        (5.0, BudgetStatus::Reached, 0.0, 1.0),
        (7.5, BudgetStatus::Reached, 0.0, 1.5),
    ] {
        let mut s = snapshot(off(), vec![closed("2026-12-23T12:00:00Z", spent, HOUR)]);
        s.settings = limits(Some(5.0), Some(5.0));
        let stats = UsageStats::compute(&s, Period::All, now(), zone(UTC));
        for b in [stats.daily_budget.unwrap(), stats.monthly_budget.unwrap()] {
            assert_eq!((b.status, b.spent, b.limit), (status, dollars(spent), dollars(5.0)));
            assert_eq!(b.remaining, dollars(remaining));
            assert!((b.ratio - ratio).abs() < 1e-3, "{b:?}");
        }
        let reached = (status == BudgetStatus::Reached).then_some(BudgetHit::Daily {
            spent: dollars(spent),
            limit: dollars(5.0),
        });
        assert_eq!(stats.budget_blocked(), reached);
        assert_eq!((stats.daily_spent, stats.monthly_spent), (dollars(spent), dollars(spent)));
        // The engine asks another function, which has to say the same.
        assert_eq!(budget_hit(&s.history, None, &s.settings, now(), zone(UTC)), reached);
        assert_eq!(enforced_budget_hit(&s.history, None, &s.settings, now(), zone(UTC)), reached);

        // Warnings-only mode still reports Reached status & budget_hit, but does not block starts.
        s.settings.stop_at_budget = false;
        let warn_only = UsageStats::compute(&s, Period::All, now(), zone(UTC));
        assert_eq!(warn_only.daily_budget.unwrap().status, status);
        assert_eq!(warn_only.budget_blocked(), None);
        assert_eq!(budget_hit(&s.history, None, &s.settings, now(), zone(UTC)), reached);
        assert_eq!(enforced_budget_hit(&s.history, None, &s.settings, now(), zone(UTC)), None);
    }
    // Daily and monthly spent stay populated even when both limits are Off.
    let mut off_caps = snapshot(
        off(),
        vec![
            closed("2026-12-23T12:00:00Z", 2.40, HOUR),
            closed("2026-12-10T12:00:00Z", 12.42, HOUR),
        ],
    );
    off_caps.settings = limits(None, None);
    let stats = UsageStats::compute(&off_caps, Period::Today, now(), zone(UTC));
    assert_eq!((stats.daily_budget, stats.monthly_budget), (None, None));
    assert_eq!((stats.daily_spent, stats.monthly_spent), (dollars(2.40), dollars(14.82)));
}
#[test]
fn limits_count_the_day_and_the_month_of_the_user() {
    let hit = |ended: &str, daily, monthly, now: &str, hours| {
        budget_hit(
            &[closed(ended, 5.0, HOUR)],
            None,
            &limits(daily, monthly),
            time(now),
            zone(hours),
        )
    };
    // 17:00 in London is 01:00 of the next day in Makassar.
    let (evening, later) = ("2026-12-23T15:30:00Z", "2026-12-23T17:00:00Z");
    assert!(hit(evening, Some(5.0), None, later, UTC).is_some());
    assert_eq!(hit(evening, Some(5.0), None, later, WITA), None);
    // The month too: 31 December, 17:00 in London.
    let (evening, later) = ("2026-12-31T15:30:00Z", "2026-12-31T17:00:00Z");
    let month = hit(evening, None, Some(5.0), later, UTC).unwrap();
    assert_eq!(
        (month.name(), month.spent(), month.limit()),
        ("Monthly", dollars(5.0), dollars(5.0))
    );
    assert_eq!(month.reason(), StopReason::MonthlyBudget);
    assert_eq!(hit(evening, None, Some(5.0), later, WITA), None);
    // The first day of a month.
    assert!(hit("2026-12-01T02:00:00Z", None, Some(5.0), "2026-12-31T12:00:00Z", UTC).is_some());
    assert_eq!(
        hit("2026-11-30T23:00:00Z", None, Some(5.0), "2026-12-01T00:00:00Z", UTC),
        None
    );
    // Without a limit, or with one that makes no sense, nothing is reached.
    for daily in [None, Some(0.0), Some(-5.0)] {
        assert_eq!(hit("2026-12-23T12:00:00Z", daily, None, "2026-12-23T14:00:00Z", UTC), None);
    }
}
#[test]
fn the_gpu_that_is_on_uses_up_the_limit() {
    let history = [closed("2026-12-23T10:00:00Z", 3.5, HOUR)];
    let hit = |seconds, settings: &Settings| budget_hit(&history, Some(&rental(seconds)), settings, now(), zone(UTC));
    let daily = limits(Some(5.0), None);
    assert_eq!(hit(HOUR, &daily), None);
    let reached = hit(HOUR + HOUR / 2, &daily).unwrap();
    assert_eq!((reached.name(), reached.spent()), ("Daily", dollars(5.0)));
    assert_eq!(reached.reason(), StopReason::DailyBudget);
    assert_eq!(hit(2 * HOUR, &limits(None, Some(5.0))).unwrap().name(), "Monthly");
    // It was on since the evening before. Only what it cost since midnight is of today.
    let long = budget_hit(&[], Some(&rental(20 * HOUR)), &daily, now(), zone(UTC)).unwrap();
    assert_eq!(long.spent().to_string(), "$14.54");
    let tight = limits(Some(14.6), None);
    assert_eq!(budget_hit(&[], Some(&rental(20 * HOUR)), &tight, now(), zone(UTC)), None);
}
