//! The program starts again: what is still on, and who knows about it?
#![allow(clippy::unwrap_used)]
mod stage;
use icepick_fakes::{
    cloud::{Mood, Rent},
    usual,
};
use icepick_model::{Command, Failure, Phase, Provider, Snapshot, Unsure};
use stage::*;
use std::time::Duration;

#[tokio::test(start_paused = true)]
async fn setup_without_a_provider() {
    let mut stage = Stage::with(&[]);
    stage.launch().await;
    stage.pass(1).await;
    assert_eq!(stage.now().phase, Phase::Setup);
    stage.send(Command::Start(None));
    stage.pass(1).await;
    assert_eq!(stage.now().phase, Phase::Setup);
}

#[tokio::test(start_paused = true)]
async fn checking_says_who_has_answered() {
    let mut stage = Stage::dark();
    stage.cloud.at(Provider::Vast, |s| s.mood = Mood::Silent);
    stage.launch().await;
    let asked = |vast, others| Phase::Checking {
        asked: vec![(Provider::RunPod, others), (Provider::Vast, vast), (Provider::Lium, others)],
        known: None,
    };
    assert_eq!(stage.now().phase, asked(false, false));
    stage.pass(2).await;
    assert_eq!(stage.now().phase, asked(false, true));
    // The market is there, but nobody says that nothing costs money.
    let snapshot = stage.until("Off", 10, |s| is_off(&s.phase)).await;
    let silent = |silent| Unsure {
        provider: Provider::Vast,
        silent,
    };
    assert!(snapshot.may_cost() && snapshot.unsure == [silent(true)]);
    // No note names a GPU there, so a start asks once more, and then goes on.
    stage.send(Command::Start(None));
    stage.until("asking again", 1, |s| s.unsure.contains(&silent(false))).await;
    let snapshot = stage.until("rented", 15, |s| is_rented(&s.phase)).await;
    assert!(snapshot.unsure.contains(&silent(true)) && stage.log().contains("Nobody knows whether a GPU is on at Vast"));
}

#[tokio::test(start_paused = true)]
async fn a_restart_in_every_phase_finds_the_gpu_again() {
    for seconds in (0..190).step_by(4) {
        let mut stage = Stage::off().await;
        stage.send(Command::Start(None));
        stage.pass(seconds).await;
        stage.crash().await;
        let rented = stage.cloud.pods();
        tokio::time::sleep(Duration::from_secs(5)).await;
        stage.launch().await;
        if rented.is_empty() {
            // The request may have left or not. Nothing is rented, and after a while that is certain.
            stage.ends(200).await;
            continue;
        }
        stage.until("Ready", 250, |s| is_ready(&s.phase)).await;
        assert_eq!(stage.cloud.pods()[0].pod.id, rented[0].pod.id, "{seconds}");
        stage.send(Command::Stop);
        stage.ends(30).await;
        assert_eq!(stage.store.files().history.len(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn a_restart_during_a_stop_or_a_lost_answer_loses_no_gpu() {
    for (rent, wait) in [
        (Rent::After(Duration::from_secs(60)), 5),
        (Rent::Lost(Duration::from_secs(50)), 30),
    ] {
        let mut stage = Stage::off().await;
        stage.cloud.at(Provider::Lium, |s| s.rents = [rent].into());
        stage.send(pick(&stage.cheapest(Provider::Lium)));
        stage.pass(wait).await;
        stage.send(Command::Stop);
        stage.crash().await;
        stage.launch().await;
        // The GPU is on and nobody stops it now: the user sees it and does.
        stage.until("found", 60, |s| s.phase.paying()).await;
        stage.send(Command::Stop);
        stage.ends(30).await;
    }
    let mut stage = Stage::ready().await;
    stage.send(Command::Stop);
    stage.pass(1).await;
    stage.crash().await;
    stage.pass_dark(10).await;
    stage.launch().await;
    stage.ends(200).await;
}

#[tokio::test(start_paused = true)]
async fn it_stopped_itself_while_the_program_was_closed() {
    let mut stage = Stage::ready().await;
    stage.pass(60).await;
    stage.crash().await;
    stage.cloud.end_pods();
    stage.pass_dark(3600).await;
    stage.launch().await;
    stage.ends(10).await;
    assert!(stage.log().contains("The GPU of the last session is off"));
}

#[tokio::test(start_paused = true)]
async fn a_silent_provider_that_has_our_gpu() {
    let mut stage = Stage::ready().await;
    stage.crash().await;
    for mood in [Mood::Silent, Mood::Hangs, Mood::KeyRefused] {
        stage.cloud.everywhere(|s| s.mood = mood.clone());
        stage.launch().await;
        // It may cost money, and the window says so.
        let snapshot = stage.until("Lost", 25, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
        assert!(snapshot.phase.paying());
        stage.pass(120).await;
        stage.send(Command::Start(None));
        stage.pass(1).await;
        assert!(stage.now().phase.paying() && stage.store.files().running.is_some());
        stage.cloud.everywhere(|s| s.mood = Mood::Good);
        stage.until("Ready", 60, |s| is_ready(&s.phase)).await;
        assert_eq!(stage.cloud.pods().len(), 1);
        stage.crash().await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_gpu_without_the_key_of_its_provider() {
    let mut stage = Stage::ready().await;
    let provider = stage.now().phase.rental().unwrap().offer.provider();
    stage.crash().await;
    stage.vault = icepick_fakes::MemoryVault::with(&[]);
    stage.launch().await;
    stage.until("Lost", 25, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    stage.send(Command::SaveProvider {
        provider,
        key: Some(icepick_model::Secret::new("the-key-is-back")),
        settings: Default::default(),
    });
    stage.until("Ready", 60, |s| is_ready(&s.phase)).await;
}

#[tokio::test(start_paused = true)]
async fn a_gpu_that_we_do_not_know_is_shown_and_never_deleted_silently() {
    let mut stage = Stage::dark();
    let offer = icepick_fakes::offers()[2].clone();
    stage.cloud.add_pod(&offer, "00000000000000aa");
    stage.launch().await;
    let snapshot = stage.until("shown", 10, |s| s.phase.paying()).await;
    let rental = snapshot.phase.rental().unwrap();
    assert_eq!(
        (rental.boot_id.as_str(), rental.offer.price),
        ("00000000000000aa", offer.price)
    );
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Leftover));
    stage.pass(600).await;
    assert_eq!(stage.cloud.pods().len(), 1);
    stage.send(Command::Start(None));
    stage.send(Command::Dismiss);
    stage.pass(1).await;
    assert!(stage.now().phase.paying());
    stage.send(Command::Stop);
    stage.ends(30).await;

    // It ends by itself: the window sees that too.
    stage.crash().await;
    stage.cloud.add_pod(&offer, "00000000000000bb");
    stage.launch().await;
    stage.until("shown", 10, |s| s.phase.paying()).await;
    stage.cloud.end_pods();
    stage.ends(70).await;
}

#[tokio::test(start_paused = true)]
async fn an_unknown_gpu_at_a_provider_that_answers_late() {
    let mut stage = Stage::dark();
    stage.cloud.add_pod(&icepick_fakes::offers()[2], "00000000000000aa");
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Silent);
    stage.launch().await;
    stage.pass_dark(12).await;
    assert!(is_off(&stage.now().phase), "nothing says that a GPU is on");
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.pass_dark(40).await;
    assert!(stage.now().phase.paying(), "{}", stage.log());
    stage.send(Command::Stop);
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_damaged_note_about_the_gpu_means_that_one_may_be_on() {
    let mut stage = Stage::dark();
    stage.store.edit(|f| f.broken = true);
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Silent);
    stage.cloud.at(Provider::RunPod, |s| s.mood = Mood::KeyRefused);
    stage.cloud.add_pod(&icepick_fakes::offers()[0], "00000000000000aa");
    stage.launch().await;
    // One provider has a GPU: the user can stop it while the others still have to answer.
    stage.until("shown", 10, |s| s.phase.paying()).await;
    stage.send(Command::Stop);
    let doubt = |s: &Snapshot| s.unsure.iter().map(|u| u.provider).collect::<Vec<_>>() == [Provider::RunPod, Provider::Lium];
    stage.until("Off with doubt", 20, |s| is_off(&s.phase) && doubt(s)).await;
    stage.pass(300).await;
    stage.send(Command::Start(None));
    stage.pass(10).await;
    assert!(is_off(&stage.now().phase) && doubt(&stage.now()) && stage.store.files().broken);
    assert!(
        stage.rented() == 0
            && stage
                .log()
                .contains("Nothing is started: the note about the last GPU cannot be read")
    );
    // Lium answers, and the user gives up the provider that refuses the key.
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.pass(40).await;
    assert!(stage.store.files().broken);
    stage.send(Command::RemoveProvider(Provider::RunPod));
    stage.ends(40).await;
    assert!(!stage.store.files().broken);
}

#[tokio::test(start_paused = true)]
async fn after_a_restart_trouble_on_this_computer_does_not_delete_the_gpu() {
    let mut stage = Stage::ready().await;
    stage.crash().await;
    stage.launcher.port_in_use(true);
    stage.launch().await;
    stage.until("Lost", 20, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    assert!(usual(&stage.log()).contains("port 8933 is used by another program"));
    stage.pass(300).await;
    assert_eq!(stage.cloud.pods().len(), 1);
    stage.launcher.port_in_use(false);
    stage.until("Ready", 30, |s| is_ready(&s.phase)).await;
}

/// Nobody knows whether the request has arrived, so the page does not say "nothing running" for this provider yet.
#[tokio::test(start_paused = true)]
async fn a_request_without_an_answer_is_looked_for_in_the_open() {
    let mut stage = Stage::off().await;
    let no_route = Rent::No(icepick_model::Error::Silent("no route".into()));
    stage.cloud.at(Provider::Lium, |s| s.rents = [no_route].into());
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("the request is out", 5, |s| s.phase.paying()).await;
    stage.crash().await;
    stage.launch().await;
    stage.pass(30).await;
    let asked = vec![(Provider::RunPod, true), (Provider::Vast, true), (Provider::Lium, false)];
    // The window names it, with its price, and it can be stopped.
    let known = stage.store.files().running;
    assert!(known.is_some() && stage.now().may_cost());
    assert_eq!(stage.now().phase, Phase::Checking { asked, known });
    stage.ends(170).await;
}
