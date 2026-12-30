//! While the GPU is on: the connection, the laptop, the limits, and the way out.
#![allow(clippy::unwrap_used)]
mod stage;
use icepick_fakes::cloud::{Delete, Mood};
use icepick_model::{Closed, Command, Failure, Phase, Provider, Ready, Settings, StopReason, StopStep, Usd};
use stage::*;
use std::time::Duration;

const MINUTE: u64 = 60;
fn the_ready(stage: &Stage) -> Ready {
    match &stage.now().phase {
        Phase::Ready(r) => r.clone(),
        other => panic!("{other:?}\n{}", stage.log()),
    }
}

#[tokio::test(start_paused = true)]
async fn lost_and_back() {
    let stage = Stage::ready().await;
    stage.pass(100).await;
    let before = the_ready(&stage).samples.len();
    stage.launcher.offline(true);
    stage.pass(100).await;
    assert!(is_ready(&stage.now().phase), "a short break is nothing");
    let snapshot = stage.until("Lost", 40, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    assert!(snapshot.phase.paying());
    stage.pass(200).await;
    stage.launcher.offline(false);
    stage.until("Ready", 40, |s| is_ready(&s.phase)).await;
    assert!(the_ready(&stage).samples.len() > before);
    assert_eq!((stage.cloud.pods().len(), stage.launcher.lines().0), (1, 1));
}

#[tokio::test(start_paused = true)]
async fn nobody_can_use_a_lost_gpu_so_it_stops_like_an_idle_one() {
    let stage = Stage::ready().await;
    stage.launcher.work(true);
    stage.pass(10).await;
    stage.launcher.offline(true);
    stage.pass(29 * MINUTE).await;
    assert_eq!(stage.cloud.pods().len(), 1);
    stage.ends(2 * MINUTE).await;
}

#[tokio::test(start_paused = true)]
async fn it_stops_after_the_idle_time_and_not_while_it_works() {
    let stage = Stage::ready().await;
    stage.launcher.work(true);
    stage.pass(45 * MINUTE).await;
    assert_eq!(the_ready(&stage).idle_since, None);
    stage.launcher.work(false);
    stage.pass(29 * MINUTE).await;
    let idle = stage.now().market.at.unwrap() - the_ready(&stage).idle_since.unwrap();
    assert!(idle.num_seconds() < 0, "the clock began when the work ended");
    // One short request, seen only in the counters.
    stage.launcher.work(false);
    stage.pass(29 * MINUTE).await;
    assert!(is_ready(&stage.now().phase));
    stage.ends(2 * MINUTE).await;
    assert!(stage.log().contains("No request for 30 minutes"));
}

#[tokio::test(start_paused = true)]
async fn an_old_agent_that_does_not_say_how_long_it_was_idle() {
    let stage = Stage::off().await;
    stage.launcher.old_agent();
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(20 * MINUTE).await;
    stage.launcher.work(false);
    stage.pass(29 * MINUTE).await;
    assert!(is_ready(&stage.now().phase));
    stage.ends(2 * MINUTE).await;
}

#[tokio::test(start_paused = true)]
async fn the_idle_clock_does_not_jump() {
    let stage = Stage::ready().await;
    stage.pass(20).await;
    let since = the_ready(&stage).idle_since;
    for _ in 0..100 {
        stage.pass(3).await;
        assert_eq!(the_ready(&stage).idle_since, since);
    }
}

#[tokio::test(start_paused = true)]
async fn the_hard_end_counts_also_while_it_works() {
    let mut stage = Stage::dark();
    stage.store.edit(|f| {
        f.settings = Settings {
            longest_hours: 1,
            ..Settings::default()
        }
    });
    stage.launch().await;
    stage
        .until("Off", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
        .await;
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.launcher.work(true);
    stage.pass(55 * MINUTE).await;
    assert!(is_ready(&stage.now().phase));
    stage.ends(4 * MINUTE).await;
    assert!(stage.log().contains("The longest time for a session is over"));
}

#[tokio::test(start_paused = true)]
async fn a_laptop_that_sleeps() {
    let stage = Stage::ready().await;
    stage.pass(30).await;
    // A short nap: no alarm, and the machine says how long it was idle.
    stage.clock.laptop_sleeps(Duration::from_secs(10 * MINUTE));
    for _ in 0..10 {
        stage.pass(1).await;
        assert!(is_ready(&stage.now().phase));
    }
    // The network needs a moment after the nap.
    stage.launcher.offline(true);
    stage.clock.laptop_sleeps(Duration::from_secs(5 * MINUTE));
    stage.pass(60).await;
    assert!(is_ready(&stage.now().phase));
    stage.launcher.offline(false);
    stage.pass(10).await;
    assert!(is_ready(&stage.now().phase));
    // A long night: the idle time is over. This GPU did not stop itself, so the whole night cost money.
    stage.clock.laptop_sleeps(Duration::from_secs(8 * 60 * MINUTE));
    let last = last_of(&stage.ends(30).await.phase);
    assert_eq!((last.at_most, last.reason), (false, Some(StopReason::Idle)));
    let since = the_minutes(&last);
    assert!((498..=503).contains(&since), "{last:?}");
    assert!((Usd::cents(373)..=Usd::cents(378)).contains(&last.spent), "{last:?}");
}
fn last_of(phase: &Phase) -> Closed {
    match phase {
        Phase::Off { last: Some(last) } => last.clone(),
        other => panic!("{other:?}"),
    }
}
fn the_minutes(closed: &Closed) -> i64 {
    closed.seconds / 60
}
/// Ready on the cheapest GPU of this provider since a minute.
async fn on(provider: Provider) -> Stage {
    let stage = Stage::off().await;
    stage.send(pick(&stage.cheapest(provider)));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(MINUTE).await;
    stage
}
const HOURS: u64 = 60 * MINUTE;

#[tokio::test(start_paused = true)]
async fn a_gpu_that_was_gone_when_the_laptop_woke_up_costs_only_what_it_can_have_run() {
    // On Vast and RunPod it stops itself after the idle time, on Lium at its hard end. It was ready after less than 3 minutes.
    for (provider, slept, minutes, reason) in [
        (Provider::Vast, 8, 34..=36, StopReason::Idle),
        (Provider::RunPod, 8, 34..=36, StopReason::Idle),
        (Provider::Vast, 20, 34..=36, StopReason::TimeLimit),
        (Provider::Lium, 8, 8 * 60 + 3..=8 * 60 + 5, StopReason::Idle),
        (Provider::Lium, 20, 12 * 60 - 1..=12 * 60, StopReason::TimeLimit),
    ] {
        // The network is there at once, or it needs a while.
        for silent in [false, true] {
            let stage = on(provider).await;
            stage.cloud.end_pods();
            stage.clock.laptop_sleeps(Duration::from_secs(slept * HOURS));
            if silent {
                stage.cloud.everywhere(|s| s.mood = Mood::Silent);
                stage.pass(20).await;
                stage.cloud.everywhere(|s| s.mood = Mood::Good);
            }
            let last = last_of(&stage.ends(60).await.phase);
            assert_eq!(
                (last.at_most, last.reason),
                (true, Some(reason)),
                "{provider} {slept} {silent}"
            );
            assert!(minutes.contains(&the_minutes(&last)), "{provider} {slept} {silent}: {last:?}");
        }
    }
}
#[tokio::test(start_paused = true)]
async fn a_gpu_that_is_still_on_after_the_night_stops_and_costs_all_of_it() {
    for (provider, slept) in [(Provider::Vast, 8), (Provider::Lium, 8), (Provider::Lium, 13)] {
        for mood in [Mood::Good, Mood::NoList] {
            let stage = on(provider).await;
            // Only the provider can say it: the machine does not answer.
            stage.launcher.offline(true);
            stage.clock.laptop_sleeps(Duration::from_secs(slept * HOURS));
            stage.cloud.everywhere(|s| s.mood = mood.clone());
            stage
                .until("deleted", 30, |_| stage.cloud.pods().iter().all(|p| p.deleting))
                .await;
            stage.cloud.everywhere(|s| s.mood = Mood::Good);
            let last = last_of(&stage.ends(60).await.phase);
            if let Mood::Good = mood {
                let slept = slept as i64 * 60;
                assert!(
                    !last.at_most && (slept + 3..=slept + 5).contains(&the_minutes(&last)),
                    "{last:?}"
                );
            }
        }
    }
}
/// Whatever ends the session after the night, the sum is the same.
#[tokio::test(start_paused = true)]
async fn a_stop_right_after_the_night_is_no_proof_that_the_gpu_was_on() {
    let stage = on(Provider::Vast).await;
    stage.cloud.end_pods();
    stage.clock.laptop_sleeps(Duration::from_secs(8 * HOURS));
    stage.send(Command::Stop);
    let last = last_of(&stage.ends(30).await.phase);
    assert_eq!((last.at_most, last.reason), (true, Some(StopReason::Manual)));
    assert!((34..=36).contains(&the_minutes(&last)), "{last:?}");
}
/// The user says stop and closes the laptop.
#[tokio::test(start_paused = true)]
async fn a_stop_that_was_accepted_before_the_laptop_slept_ends_the_cost() {
    for provider in Provider::ALL {
        let stage = on(provider).await;
        stage.send(Command::Stop);
        stage.pass(1).await;
        assert!(is_stopping(&stage.now().phase));
        stage.clock.laptop_sleeps(Duration::from_secs(8 * HOURS));
        let last = last_of(&stage.ends(20).await.phase);
        assert_eq!((last.at_most, last.reason), (true, Some(StopReason::Manual)));
        assert!((3..=4).contains(&the_minutes(&last)), "{last:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_laptop_that_sleeps_during_a_start() {
    let stage = Stage::off().await;
    stage.send(Command::Start(None));
    stage.pass(50).await;
    stage.clock.laptop_sleeps(Duration::from_secs(50 * MINUTE));
    stage.until("Ready", 10, |s| is_ready(&s.phase)).await;
}

#[tokio::test(start_paused = true)]
async fn the_machine_ends_by_itself() {
    let stage = Stage::ready().await;
    stage.pass(300).await;
    stage.cloud.end_pods();
    let Phase::Off { last: Some(last) } = stage.ends(120).await.phase.clone() else {
        panic!("last")
    };
    assert!(
        (460..480).contains(&last.seconds),
        "it costs nothing after the last answer: {last:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_model_that_breaks_later_did_not_fail_to_start() {
    for lost_before in [false, true] {
        let stage = Stage::ready().await;
        if lost_before {
            stage.launcher.offline(true);
            stage.until("Lost", 200, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
        }
        stage.launcher.break_model("the model ended");
        stage.launcher.offline(false);
        let snapshot = stage.until("Broke", 60, |s| failed_free(&s.phase)).await;
        assert_eq!(failure(&snapshot.phase), Some(&Failure::Broke("the model ended".into())));
        assert!(stage.cloud.pods().is_empty() && stage.store.files().running.is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn an_engine_that_starts_again_is_shown_and_keeps_the_gpu() {
    let stage = Stage::ready().await;
    stage.pass(100).await;
    let before = the_ready(&stage);
    assert!(!before.restarting);
    stage.launcher.restarting(true);
    let restarting = |s: &icepick_model::Snapshot| matches!(&s.phase, Phase::Ready(r) if r.restarting);
    stage.until("Restarting", 6, restarting).await;
    stage.pass(8).await;
    assert!(restarting(&stage.now()));
    stage.launcher.restarting(false);
    // It is looked at every second now.
    stage.until("Ready again", 2, |s| !restarting(s)).await;
    let after = the_ready(&stage);
    assert_eq!(after.idle_since, before.idle_since, "that was no request");
    assert!(after.samples.len() > before.samples.len());
    let log = stage.log();
    assert!(
        log.contains("The engine is restarting: llama-server exited: signal: 9\n"),
        "{log}"
    );
    assert!(log.contains("The engine is ready again\n"), "{log}");
    assert_eq!((stage.rented(), stage.launcher.lines().0), (1, 1));
}
#[tokio::test(start_paused = true)]
async fn every_end_counts_while_the_engine_starts_again() {
    let stage = Stage::ready().await;
    stage.launcher.restarting(true);
    stage.pass(10).await;
    stage.send(Command::Stop);
    stage.ends(20).await;
    // Even one that never comes back does not cost longer than the idle time.
    let stage = Stage::ready().await;
    stage.launcher.restarting(true);
    stage.pass(29 * MINUTE).await;
    assert!(is_ready(&stage.now().phase));
    stage.ends(2 * MINUTE).await;
    // And one that is given up is a model that broke.
    let stage = Stage::ready().await;
    stage.launcher.restarting(true);
    stage.pass(10).await;
    stage.launcher.break_model("the model ended");
    let snapshot = stage.until("Broke", 60, |s| failed_free(&s.phase)).await;
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Broke("the model ended".into())));
}

#[tokio::test(start_paused = true)]
async fn the_provider_moves_the_machine() {
    let stage = Stage::ready().await;
    stage.pass(20).await;
    stage.cloud.move_pods(23_000);
    stage.pass(60).await;
    assert!(is_ready(&stage.now().phase));
    let heard = the_ready(&stage).samples.last().unwrap().at;
    stage.pass(10).await;
    assert!(the_ready(&stage).samples.last().unwrap().at > heard);
}

#[tokio::test(start_paused = true)]
async fn a_delete_without_confirmation() {
    for delete in [Delete::Fails, Delete::Ignored] {
        let stage = Stage::ready().await;
        stage.cloud.everywhere(|s| s.delete = delete.clone());
        stage.send(Command::Stop);
        let snapshot = stage
            .until("unconfirmed", 130, |s| failure(&s.phase) == Some(&Failure::StopUnconfirmed))
            .await;
        assert!(snapshot.phase.paying() && stage.store.files().running.is_some());
        stage.pass(600).await;
        assert!(stage.now().phase.paying());
        // The user tries again, which does not help either.
        stage.send(Command::Stop);
        stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
        stage
            .until("unconfirmed", 130, |s| failure(&s.phase) == Some(&Failure::StopUnconfirmed))
            .await;
        // Icepick asks on, and in the end it works.
        stage.cloud.everywhere(|s| s.delete = Delete::Works);
        stage.ends(90).await;
        assert_eq!(stage.store.files().history.len(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn stop_without_a_provider_that_answers() {
    let stage = Stage::ready().await;
    stage.cloud.everywhere(|s| s.mood = Mood::Hangs);
    stage.send(Command::Stop);
    stage
        .until(
            "Delete",
            10,
            |s| matches!(&s.phase, Phase::Stopping(s) if s.step == StopStep::Delete),
        )
        .await;
    stage
        .until("unconfirmed", 130, |s| failure(&s.phase) == Some(&Failure::StopUnconfirmed))
        .await;
    stage.cloud.everywhere(|s| s.mood = Mood::Good);
    stage.ends(120).await;
}

#[tokio::test(start_paused = true)]
async fn stop_while_the_connection_is_lost() {
    let stage = Stage::ready().await;
    stage.launcher.offline(true);
    stage.until("Lost", 200, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    stage.send(Command::Stop);
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_machine_that_answers_is_there_whatever_the_list_says() {
    let stage = Stage::ready().await;
    let provider = stage.now().phase.rental().unwrap().offer.provider();
    stage.launcher.work(true);
    stage.cloud.at(provider, |s| s.hides = true);
    stage.pass(30 * MINUTE).await;
    assert!(
        is_ready(&stage.now().phase) && stage.cloud.pods().len() == 1,
        "{}",
        stage.log()
    );
}
