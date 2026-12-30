//! What a session leaves in the history, and the spending limits that count it.
#![allow(clippy::unwrap_used)]
mod stage;
use chrono::{FixedOffset, TimeDelta};
use icepick_fakes::{
    cloud::{Health, Mood},
    now,
};
use icepick_model::{Ai, Closed, Command, Failure, Phase, Provider, Settings, Snapshot, StopReason, Usd};
use stage::*;
use std::time::Duration;

const MINUTE: u64 = 60;
const HOUR: i64 = 3600;

/// It ended so many seconds before the test begins.
fn session(cents: i64, ago: i64) -> Closed {
    Closed {
        provider: Provider::Vast,
        spent: Usd::cents(cents),
        seconds: 600,
        ended: now() - TimeDelta::seconds(ago),
        at_most: false,
        gpu: Some("RTX 5090".into()),
        ai: Some(Ai::Qwen),
        place: None,
        written: 5_000,
        read: 9_000,
        reason: Some(StopReason::Manual),
        boot_id: None,
    }
}
fn limits(daily: Option<i64>, monthly: Option<i64>) -> Settings {
    Settings {
        daily_budget: daily.map(Usd::cents),
        monthly_budget: monthly.map(Usd::cents),
        ..Settings::default()
    }
}
/// The engine is Off, with these files.
async fn off(settings: Settings, history: Vec<Closed>) -> Stage {
    let mut stage = Stage::dark();
    stage.store.edit(|f| (f.settings, f.history) = (settings, history));
    stage.launch().await;
    let rested = |s: &Snapshot| is_off(&s.phase) && s.market.asking.is_empty();
    stage.until("Off", 30, rested).await;
    stage
}
async fn start(stage: &Stage) {
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
}
fn newest(stage: &Stage) -> Closed {
    stage.now().history.last().unwrap().clone()
}

#[tokio::test(start_paused = true)]
async fn nothing_is_rented_over_a_limit() {
    let texts = [
        (
            limits(Some(500), None),
            "Daily spending limit reached ($5.12 / $5.00). Raise or clear the limit in Stats.",
        ),
        (
            limits(None, Some(500)),
            "Monthly spending limit reached ($5.12 / $5.00). Raise or clear the limit in Stats.",
        ),
    ];
    for (settings, text) in texts {
        let stage = off(settings, vec![session(512, HOUR)]).await;
        let picked = stage.cheapest(Provider::Lium);
        for command in [
            Command::Start(None),
            pick(&picked),
            Command::StartWith(Ai::Muse, None),
            Command::StartOptions {
                offer: None,
                ai: Some(Ai::Qwen),
                vpn: Some(true),
                gpu: None,
            },
        ] {
            stage.send(command);
            let failed = stage.until("a reason", 1, |s| failed_free(&s.phase)).await;
            assert_eq!(failure(&failed.phase), Some(&Failure::Start(text.into())));
            assert!(stage.log().contains(text.trim_end_matches('.')), "{}", stage.log());
            stage.pass(5).await;
            stage.send(Command::Dismiss);
            stage.until("Off", 1, |s| is_off(&s.phase)).await;
        }
        assert_eq!((stage.rented(), stage.store.files().history.len()), (0, 1));
        assert!(stage.store.files().running.is_none() && stage.launcher.folders().is_empty());
        // Without the limit it starts.
        stage.send(Command::SaveSettings(Settings::default()));
        start(&stage).await;
    }

    // Warnings-only mode (`stop_at_budget: false`) allows starts even when a limit is exceeded.
    let warn_only = Settings {
        stop_at_budget: false,
        ..limits(Some(100), Some(500))
    };
    let stage = off(warn_only, vec![session(512, HOUR)]).await;
    start(&stage).await;
    assert_eq!(stage.rented(), 1);
}

#[tokio::test(start_paused = true)]
async fn a_limit_counts_the_days_of_the_user() {
    // In the tests it is 14:32 in London on 23 December. This one ended an hour ago.
    let mut stage = off(limits(Some(500), None), vec![session(500, HOUR)]).await;
    stage.send(Command::Start(None));
    stage.until("a reason", 1, |s| failed_free(&s.phase)).await;
    stage.crash().await;
    // Ten hours further east it is a new day since half an hour.
    stage.clock.moves_to(FixedOffset::east_opt(10 * 3600).unwrap());
    stage.launch().await;
    stage
        .until("Off", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
        .await;
    start(&stage).await;
}

#[tokio::test(start_paused = true)]
async fn a_gpu_stops_when_a_limit_is_reached() {
    for (settings, name, reason) in [
        (limits(Some(500), Some(10_000)), "Daily", StopReason::DailyBudget),
        (limits(None, Some(500)), "Monthly", StopReason::MonthlyBudget),
    ] {
        // Ten cents are left. The GPU costs 45 cents an hour, so they are enough for 13 minutes.
        let stage = off(settings, vec![session(490, HOUR)]).await;
        start(&stage).await;
        stage.launcher.work(true);
        stage.pass(9 * MINUTE).await;
        assert!(is_ready(&stage.now().phase));
        let snapshot = stage.ends(3 * MINUTE).await;
        let said = format!("{name} spending limit reached ($5.00). Stopping the GPU\n");
        assert!(stage.log().contains(&said), "{}", stage.log());
        let last = newest(&stage);
        assert_eq!((last.reason, last.at_most, last.written), (Some(reason), false, 1_000));
        assert!((Usd::cents(10)..=Usd::cents(11)).contains(&last.spent), "{last:?}");
        assert!(matches!(&snapshot.phase, Phase::Off { last: Some(l) } if *l == last));
        // And no other one starts.
        stage.send(Command::Start(None));
        stage.until("a reason", 1, |s| failed_free(&s.phase)).await;
        assert_eq!(stage.rented(), 1);
        stage.launcher.work(false);
        stage.send(Command::SaveSettings(limits(Some(1_000), Some(10_000))));
        start(&stage).await;
    }
}
#[tokio::test(start_paused = true)]
async fn a_start_stops_at_a_limit_too() {
    let stage = off(limits(Some(500), None), vec![session(499, HOUR)]).await;
    stage.send(Command::Start(None));
    // One cent is enough for 80 seconds, and the model needs longer than that.
    stage.until("Stopping", 100, |s| is_stopping(&s.phase)).await;
    stage.ends(20).await;
    assert_eq!((newest(&stage).reason, stage.rented()), (Some(StopReason::DailyBudget), 1));
}
#[tokio::test(start_paused = true)]
async fn a_limit_without_the_stop_leaves_the_gpu_on() {
    let settings = Settings {
        stop_at_budget: false,
        ..limits(Some(500), None)
    };
    let stage = off(settings.clone(), vec![session(499, HOUR)]).await;
    start(&stage).await;
    stage.launcher.work(true);
    stage.pass(20 * MINUTE).await;
    assert!(
        is_ready(&stage.now().phase) && !stage.log().contains("limit"),
        "{}",
        stage.log()
    );
    // Switched on while the limit is reached already: stops immediately on SaveSettings without waiting for a beat.
    stage.send(Command::SaveSettings(Settings {
        stop_at_budget: true,
        ..settings
    }));
    stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
    stage.ends(30).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::DailyBudget));
}
#[tokio::test(start_paused = true)]
async fn lowering_a_limit_below_spent_stops_a_running_gpu_immediately() {
    let stage = off(limits(Some(1_000), None), vec![session(300, HOUR)]).await;
    start(&stage).await;
    // Lowering the daily limit below $3.00 stops immediately.
    stage.send(Command::SaveSettings(limits(Some(200), None)));
    stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
    stage.ends(30).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::DailyBudget));
}
#[tokio::test(start_paused = true)]
async fn a_lost_gpu_costs_money_too_and_stops_at_the_limit() {
    let stage = off(limits(Some(500), None), vec![session(490, HOUR)]).await;
    start(&stage).await;
    stage.launcher.offline(true);
    stage.until("Lost", 200, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    stage.ends(10 * MINUTE).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::DailyBudget));
}
#[tokio::test(start_paused = true)]
async fn the_next_best_gpu_is_not_rented_over_a_limit() {
    // The first one cannot load the model, and what it cost until then crosses the enforced limit.
    let mut prior = session(498, HOUR);
    prior.spent = Usd(4_980_000);
    let stage = off(limits(Some(500), None), vec![prior]).await;
    stage.cloud.at(Provider::Vast, |s| {
        s.machines = [Health::Fails("out of memory".into())].into()
    });
    stage.send(Command::Start(None));
    let snapshot = stage.until("a reason", 300, |s| failed_free(&s.phase)).await;
    let Some(Failure::Start(why)) = failure(&snapshot.phase) else {
        panic!("{:?}", snapshot.phase)
    };
    assert!(why.starts_with("Daily spending limit reached ($5.00 / $5.00)"), "{why}");
    assert_eq!((stage.rented(), newest(&stage).reason), (1, Some(StopReason::Failed)));

    // In warnings-only mode (`stop_at_budget: false`), fallback retry is still allowed.
    let warn_only = Settings {
        stop_at_budget: false,
        ..limits(Some(500), None)
    };
    let stage = off(warn_only, vec![session(499, HOUR)]).await;
    stage.cloud.at(Provider::Vast, |s| {
        s.machines = [Health::Fails("out of memory".into())].into()
    });
    stage.send(Command::Start(None));
    stage.until("Ready on fallback", 400, |s| is_ready(&s.phase)).await;
    assert_eq!(stage.rented(), 2);
}

/// Eight hours of sleep would be $3.60 more, but the GPU stopped itself after the idle time.
#[tokio::test(start_paused = true)]
async fn a_night_that_the_gpu_did_not_run_does_not_use_up_a_limit() {
    let stage = off(limits(Some(500), None), vec![session(300, HOUR)]).await;
    start(&stage).await;
    stage.pass(30).await;
    stage.cloud.end_pods();
    stage.clock.laptop_sleeps(Duration::from_secs(7 * HOUR as u64));
    stage.ends(30).await;
    let last = newest(&stage);
    assert_eq!((last.reason, last.at_most), (Some(StopReason::Idle), true));
    assert!((Usd::cents(24)..=Usd::cents(28)).contains(&last.spent), "{last:?}");
    assert!(!stage.log().contains("limit"), "{}", stage.log());
    start(&stage).await;
    assert_eq!(stage.rented(), 2);

    // Less than the idle time, but the sum until now is over the limit. The GPU was gone before that.
    let stage = off(limits(Some(500), None), vec![session(490, HOUR)]).await;
    start(&stage).await;
    stage.launcher.work(true);
    stage.pass(10).await;
    stage.cloud.end_pods();
    stage.clock.laptop_sleeps(Duration::from_secs(25 * MINUTE));
    stage.ends(30).await;
    let last = newest(&stage);
    assert_eq!((last.reason, last.at_most), (Some(StopReason::Recovered), true));
}
/// After a restart nobody can follow the GPU, because the list of the provider does not work. A delete does.
#[tokio::test(start_paused = true)]
async fn a_limit_counts_although_nobody_finds_the_gpu_again() {
    let one_hour = Settings {
        longest_hours: 1,
        ..Settings::default()
    };
    for (settings, spent, minutes, reason) in [
        (limits(Some(500), None), 490, 8, StopReason::DailyBudget),
        (limits(None, Some(500)), 490, 8, StopReason::MonthlyBudget),
        (one_hour, 0, 54, StopReason::TimeLimit),
    ] {
        let mut stage = off(settings, vec![session(spent, HOUR)]).await;
        stage.send(pick(&stage.cheapest(Provider::Lium)));
        stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
        stage.crash().await;
        stage.cloud.everywhere(|s| s.mood = Mood::NoList);
        stage.launch().await;
        stage.until("Lost", 30, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
        stage.pass(minutes * MINUTE).await;
        assert_eq!(failure(&stage.now().phase), Some(&Failure::Lost), "{}", stage.log());
        assert!(stage.cloud.pods().iter().all(|p| !p.deleting));
        stage.until("deleted", 5 * MINUTE, |_| stage.cloud.pods().is_empty()).await;
        // Without a list nobody can confirm it.
        stage.pass(30 * MINUTE).await;
        assert!(stage.now().phase.paying() && stage.store.files().running.is_some());
        stage.cloud.everywhere(|s| s.mood = Mood::Good);
        stage.ends(60).await;
        let last = newest(&stage);
        assert_eq!((last.reason, last.at_most), (Some(reason), true));
        assert!(last.seconds <= 62 * 60 && last.spent <= Usd::cents(52), "{last:?}");
    }
}

/// The program ends after it wrote the cost, and before it cleared the note about the GPU.
#[tokio::test(start_paused = true)]
async fn a_crash_between_the_two_files_does_not_count_a_session_twice() {
    let mut stage = off(limits(Some(500), None), vec![]).await;
    start(&stage).await;
    let note = stage.store.files().running;
    stage.pass(10 * MINUTE).await;
    stage.send(Command::Stop);
    stage.ends(20).await;
    let once = stage.store.files().history;
    assert_eq!((once.len(), &once[0].boot_id), (1, &note.as_ref().map(|r| r.boot_id.clone())));
    stage.crash().await;
    stage.store.edit(|f| f.running = note);
    stage.pass_dark(4 * HOUR as u64).await;
    stage.launch().await;
    let snapshot = stage.ends(20).await;
    assert_eq!((&stage.store.files().history, &*snapshot.history), (&once, &once));
    assert!(matches!(&snapshot.phase, Phase::Off { last: Some(l) } if *l == once[0]));

    // A file that has it twice already.
    stage.crash().await;
    stage.store.edit(|f| f.history.push(once[0].clone()));
    stage.launch().await;
    assert_eq!(*stage.now().history, once);
}
/// The user said that it is gone, so its cost was a guess. It was not gone.
#[tokio::test(start_paused = true)]
async fn an_end_that_somebody_saw_replaces_a_guess() {
    let mut stage = off(Settings::default(), vec![]).await;
    start(&stage).await;
    let rental = stage.store.files().running.unwrap();
    let guess = Closed {
        at_most: true,
        ..rental.closed(rental.since + TimeDelta::seconds(60), Default::default())
    };
    stage.crash().await;
    stage.store.edit(|f| f.history.push(guess));
    stage.launch().await;
    stage.until("Ready", 30, |s| is_ready(&s.phase)).await;
    stage.pass(10 * MINUTE).await;
    stage.send(Command::Stop);
    let snapshot = stage.ends(20).await;
    let last = newest(&stage);
    assert!(snapshot.history.len() == 1 && !last.at_most && last.seconds > 600, "{last:?}");
    stage.crash().await;
    stage.launch().await;
    assert_eq!(*stage.now().history, [last]);
}

#[tokio::test(start_paused = true)]
async fn a_session_is_in_the_history_with_all_that_is_known() {
    let mut stage = off(Settings::default().with_ai(Ai::Muse), vec![session(100, HOUR)]).await;
    assert_eq!(stage.now().history.len(), 1, "from the file");
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.launcher.work(true);
    stage.launcher.work(false);
    stage.pass(10).await;
    // The counters are on the machine, so they outlive this program.
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 30, |s| is_ready(&s.phase)).await;
    stage.launcher.work(false);
    stage.pass(10).await;
    stage.send(Command::Stop);
    // Together with the end: nobody has to start the program again for it.
    let snapshot = stage.until("Off", 20, |s| is_off(&s.phase)).await;
    assert_eq!(snapshot.history.len(), 2);
    let last = &snapshot.history[1];
    assert_eq!(
        (last.gpu.as_deref(), last.ai, last.place.as_deref()),
        (Some("RTX 5090"), Some(Ai::Muse), Some("Japan"))
    );
    assert_eq!((last.written, last.read, last.reason), (3_000, 0, Some(StopReason::Manual)));
    stage.ends(5).await;
    assert_eq!(stage.store.files().history, *snapshot.history);
    stage.crash().await;
    stage.launch().await;
    assert_eq!(stage.now().history, snapshot.history);
}
#[tokio::test(start_paused = true)]
async fn the_history_says_why_a_session_ended() {
    // Nobody asks the model.
    let stage = Stage::ready().await;
    stage.ends(31 * MINUTE).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::Idle));

    let stage = off(
        Settings {
            longest_hours: 1,
            ..Settings::default()
        },
        vec![],
    )
    .await;
    start(&stage).await;
    stage.launcher.work(true);
    stage.ends(60 * MINUTE).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::TimeLimit));

    let stage = Stage::ready().await;
    stage.launcher.break_model("the model ended");
    stage.until("Broke", 60, |s| failed_free(&s.phase)).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::Failed));

    // The provider takes it back.
    let stage = Stage::ready().await;
    stage.cloud.end_pods();
    stage.ends(120).await;
    assert_eq!(newest(&stage).reason, Some(StopReason::Failed));

    // It ended while nobody looked.
    let mut stage = Stage::ready().await;
    stage.crash().await;
    stage.cloud.end_pods();
    stage.pass_dark(600).await;
    stage.launch().await;
    stage.ends(20).await;
    let last = newest(&stage);
    assert_eq!((last.reason, last.at_most), (Some(StopReason::Recovered), true));
}
/// What it cost since the evening before does not use up the limit of the new day.
#[tokio::test(start_paused = true)]
async fn a_new_day_begins_with_the_whole_limit() {
    let mut stage = Stage::dark();
    // 23:32 in the evening.
    stage.clock.moves_to(FixedOffset::east_opt(9 * 3600).unwrap());
    stage.store.edit(|f| f.settings = limits(Some(30), None));
    stage.launch().await;
    stage
        .until("Off", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
        .await;
    start(&stage).await;
    stage.launcher.work(true);
    // 30 cents are enough for 40 minutes. 25 of them are before midnight, so it runs until 00:40.
    stage.pass(60 * MINUTE).await;
    assert!(is_ready(&stage.now().phase), "{}", stage.log());
    stage.ends(10 * MINUTE).await;
    let last = newest(&stage);
    assert_eq!(last.reason, Some(StopReason::DailyBudget));
    assert!((Usd::cents(48)..=Usd::cents(53)).contains(&last.spent), "{last:?}");
}
