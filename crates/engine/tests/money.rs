//! What an independent review found: ways to a GPU that costs money while the window says "off", and wrong sums.
#![allow(clippy::unwrap_used)]
mod stage;
use icepick_fakes::cloud::{Delete, Mood, Rent};
use icepick_model::{Command, Failure, Phase, Provider, Secret, Snapshot, Usd};
use stage::*;
use std::time::Duration;

const S: fn(u64) -> Duration = Duration::from_secs;
const HOUR: u64 = 3600;

fn save_key(key: &str) -> Command {
    Command::SaveProvider {
        provider: Provider::Lium,
        key: Some(Secret::new(key)),
        settings: Default::default(),
    }
}
fn price(s: &Snapshot) -> String {
    s.phase.rental().unwrap().offer.price.to_string()
}
fn is_strange(s: &Snapshot) -> bool {
    failure(&s.phase) == Some(&Failure::OtherAccount) && s.phase.paying()
}
/// The GPU at Lium that the user picked is on.
async fn on_lium() -> Stage {
    let stage = Stage::off().await;
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage
}

#[tokio::test(start_paused = true)]
async fn a_new_pod_is_not_gone_because_the_list_does_not_have_it_yet() {
    for (lag, usual) in [(0, 20), (5, 30), (15, 40), (60, 90), (170, 200)] {
        let stage = Stage::off().await;
        stage.cloud.at(Provider::Lium, |s| s.lag = S(lag));
        stage.send(pick(&stage.cheapest(Provider::Lium)));
        stage.until("rented", 10, |s| is_rented(&s.phase)).await;
        stage.send(Command::Stop);
        if lag > 5 {
            let snapshot = stage
                .until("a reason", 10, |s| matches!(&s.phase, Phase::Stopping(s) if s.note.is_some()))
                .await;
            let Phase::Stopping(stopping) = &snapshot.phase else {
                panic!("stopping")
            };
            let note = "Lium does not list the new GPU yet. Icepick checks until it is certain.";
            assert_eq!(stopping.note.as_deref(), Some(note));
            // It stands there until the pod is in the list, although the delete is repeated meanwhile.
            stage.pass(lag.saturating_sub(12).min(40)).await;
            assert!(
                matches!(&stage.now().phase, Phase::Stopping(s) if s.note.is_some()),
                "{}",
                stage.log()
            );
        }
        // The truths of the stage are checked all the time.
        stage.ends(usual).await;
        stage.pass(300).await;
        assert!(stage.cloud.pods().is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn a_pod_that_is_never_listed_is_certain_after_three_minutes() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Lium, |s| s.lag = S(HOUR));
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    stage.cloud.end_pods();
    stage.send(Command::Stop);
    stage.pass(170).await;
    assert!(is_stopping(&stage.now().phase));
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_key_of_another_account_does_not_turn_a_gpu_off() {
    let mut stage = on_lium().await;
    let other = "key-of-another-account-9z9z";
    stage.cloud.at(Provider::Lium, |s| s.other_account = Some(other.into()));
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::KeyRefused);
    stage.crash().await;
    stage.launch().await;
    stage.until("Lost", 10, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.send(save_key(other));
    stage.until("strange", 20, is_strange).await;
    assert!(stage.log().contains("It may belong to another account"));
    // The note on the disk remembers it: the next launch does not believe the other account either.
    stage.crash().await;
    stage.launch().await;
    stage.until("strange", 60, is_strange).await;
    stage.pass(600).await;
    stage.send(Command::Stop);
    stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
    stage.until("strange", 130, is_strange).await;
    assert!(stage.store.files().running.is_some() && stage.cloud.pods().len() == 1);
    // The right key goes on with the stop.
    stage.send(save_key("the-new-key-of-the-right-account"));
    stage.ends(60).await;
    assert!(!stage.store.files().history[0].at_most);
}

#[tokio::test(start_paused = true)]
async fn the_user_can_say_that_a_gpu_of_another_account_is_gone() {
    let mut stage = on_lium().await;
    // Nowhere else: a GPU that Icepick can see is stopped, not forgotten.
    stage.forget();
    stage.pass(1).await;
    assert!(is_ready(&stage.now().phase) && stage.log().contains("Nothing to forget"));
    let other = "key-of-another-account-9z9z";
    stage.cloud.at(Provider::Lium, |s| {
        (s.other_account, s.mood) = (Some(other.into()), Mood::KeyRefused)
    });
    stage.crash().await;
    stage.launch().await;
    stage.until("Lost", 10, |s| failure(&s.phase) == Some(&Failure::Lost)).await;
    stage.forget();
    stage.pass(1).await;
    assert_eq!(
        failure(&stage.now().phase),
        Some(&Failure::Lost),
        "the right key may come back"
    );
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.send(save_key(other));
    stage.until("strange", 20, is_strange).await;
    stage.forget();
    let snapshot = stage.until("Off", 5, |s| is_off(&s.phase) && !s.may_cost()).await;
    let Phase::Off { last: Some(last) } = &snapshot.phase else {
        panic!("last")
    };
    assert!(last.at_most && stage.store.files().running.is_none() && stage.launcher.folders().is_empty());
    stage.pass(60).await;
    // A start is possible again. If the first one was not gone after all, the right key shows it.
    stage.send(pick(&stage.cheapest(Provider::Vast)));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    stage.send(save_key("the-key-of-the-right-account-a1b2"));
    stage.until("the other one", 5, |s| s.others.len() == 1).await;
}

#[tokio::test(start_paused = true)]
async fn a_new_key_of_the_same_account_finds_the_gpu() {
    let mut stage = on_lium().await;
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::KeyRefused);
    stage.send(Command::Refresh(None));
    stage.pass(2).await;
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.send(save_key("the-new-key-of-the-right-account"));
    stage.pass(700).await;
    assert!(is_ready(&stage.now().phase));
    assert_eq!(stage.store.files().running.unwrap().key_tail, "ount");
    // From now on this key is the one that counts.
    stage.crash().await;
    stage.cloud.end_pods();
    stage.pass_dark(600).await;
    stage.launch().await;
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_gpu_of_another_account_is_off_after_its_hard_end() {
    let stage = on_lium().await;
    stage.cloud.at(Provider::Lium, |s| {
        (s.other_account, s.mood) = (Some("key-of-another-account-9z9z".into()), Mood::KeyRefused);
    });
    stage.send(Command::Refresh(None));
    stage.pass(2).await;
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.send(save_key("key-of-another-account-9z9z"));
    stage.send(Command::Stop);
    stage.until("strange", 130, is_strange).await;
    stage.clock.laptop_sleeps(S(12 * HOUR));
    stage.cloud.end_pods();
    stage.pass_dark(900).await;
    let closed = stage.ends(60).await;
    let Phase::Off { last: Some(last) } = &closed.phase else {
        panic!("last")
    };
    assert!(last.at_most && last.spent <= Usd::cents(50 * 12), "{last:?}");
}

#[tokio::test(start_paused = true)]
async fn a_stop_goes_on_at_the_next_launch() {
    for wait in [0, 5, 130] {
        let mut stage = on_lium().await;
        stage.cloud.at(Provider::Lium, |s| s.delete = Delete::Fails);
        stage.send(Command::Stop);
        stage.pass_dark(wait).await;
        stage.pass_moment().await;
        stage.crash().await;
        stage.pass_dark(60).await;
        stage.cloud.at(Provider::Lium, |s| s.delete = Delete::Works);
        stage.launch().await;
        // Nobody has to say it a second time.
        stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
        stage.ends(30).await;
        assert_eq!(stage.store.files().history.len(), 1, "{wait}");
    }
}

#[tokio::test(start_paused = true)]
async fn nobody_says_off_for_a_provider_whose_list_fails() {
    let mut stage = Stage::dark();
    stage.cloud.add_pod(&icepick_fakes::offers()[2], "00000000000000aa");
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::NoList);
    stage.launch().await;
    let in_doubt = |s: &Snapshot| s.unsure.iter().any(|u| u.provider == Provider::Lium && u.silent);
    let snapshot = stage
        .until("Off", 10, |s| is_off(&s.phase) && s.market.asking.is_empty())
        .await;
    assert!(snapshot.accounts[2].check.balance().is_some(), "the balance works");
    assert!(snapshot.may_cost() && in_doubt(&snapshot));
    // Nothing but the silent list speaks for a GPU there, so the user can start one elsewhere. The window goes on saying it.
    stage.send(pick(&stage.cheapest(Provider::Vast)));
    let snapshot = stage.until("rented", 15, |s| is_rented(&s.phase)).await;
    assert!(in_doubt(&snapshot) && stage.cloud.pods().len() == 2);
    stage.until("Ready", 200, |s| is_ready(&s.phase) && in_doubt(s)).await;
    // As soon as the list works, the other one is there.
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage
        .until("the other one", 40, |s| s.others.len() == 1 && s.unsure.is_empty())
        .await;
    stage.send(Command::Stop);
    stage
        .until("Leftover", 20, |s| failure(&s.phase) == Some(&Failure::Leftover))
        .await;
    stage.send(Command::Stop);
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_start_asks_every_provider_first() {
    let stage = Stage::off().await;
    // Another computer rents one in the meantime.
    stage.cloud.add_pod(&icepick_fakes::offers()[0], "00000000000000aa");
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage
        .until("Leftover", 5, |s| failure(&s.phase) == Some(&Failure::Leftover))
        .await;
    assert!(stage.rented() == 0 && stage.store.files().running.is_none());
    stage.send(Command::Stop);
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_silent_provider_costs_a_start_ten_seconds_at_most_and_only_once() {
    for (mood, most) in [(Mood::Hangs, 13), (Mood::Silent, 9), (Mood::NoList, 5), (Mood::KeyRefused, 5)] {
        let stage = Stage::off().await;
        stage.cloud.at(Provider::RunPod, |s| s.mood = mood.clone());
        // The first two are gone, one at each. The next ones do not wait for the silent one again.
        let gone = || Rent::No(icepick_model::Error::Gone);
        for provider in [Provider::Vast, Provider::Lium] {
            stage.cloud.at(provider, |s| s.rents = [gone()].into());
        }
        stage.send(Command::Start(None));
        stage.until("the first request", most, |_| stage.rented() == 1).await;
        stage.until("the third request", 7, |_| stage.rented() == 3).await;
        stage.until("rented", 5, |s| is_rented(&s.phase)).await;
        let runpod = |s: &Snapshot| s.unsure.iter().any(|u| u.provider == Provider::RunPod && u.silent);
        assert!(runpod(&stage.now()), "{mood:?}");
        // After the stop it is still said, because nobody knows.
        stage.send(Command::Stop);
        let snapshot = stage.until("Off", 30, |s| is_off(&s.phase) && runpod(s)).await;
        assert!(snapshot.may_cost());
    }
}

#[tokio::test(start_paused = true)]
async fn a_second_gpu_is_shown_while_the_first_one_is_on() {
    let stage = Stage::off().await;
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    let vast = icepick_fakes::offers()[0].clone();
    stage.cloud.add_pod(&vast, "00000000000000aa");
    let snapshot = stage.until("the other one", 40, |s| !s.others.is_empty()).await;
    assert_eq!(
        (snapshot.others[0].offer.provider(), snapshot.others[0].offer.price),
        (Provider::Vast, vast.price)
    );
    stage.until("Ready", 200, |s| is_ready(&s.phase) && s.others.len() == 1).await;
    // Stop ends the shown one. Then the other one comes up.
    stage.send(Command::Stop);
    let leftover = |s: &Snapshot| failure(&s.phase) == Some(&Failure::Leftover) && s.others.is_empty();
    stage.until("Leftover", 20, leftover).await;
    assert_eq!(stage.cloud.pods().len(), 1);
    stage.send(Command::Stop);
    stage.ends(20).await;
}

#[tokio::test(start_paused = true)]
async fn a_late_gpu_is_deleted_until_that_is_confirmed() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Lium, |s| {
        (s.rents, s.delete) = ([Rent::Late(S(700))].into(), Delete::Fails);
    });
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.pass(5).await;
    stage.send(Command::Stop);
    stage.ends(650).await;
    stage.send(pick(&stage.cheapest(Provider::Vast)));
    stage.pass_dark(300).await;
    // Both are on, and the window says so, although the user stopped the first one long ago.
    let snapshot = stage.now();
    assert!(is_ready(&snapshot.phase) && snapshot.others.len() == 1, "{}", stage.log());
    stage.cloud.at(Provider::Lium, |s| s.delete = Delete::Works);
    stage.pass_dark(70).await;
    assert!(is_ready(&stage.now().phase) && stage.now().others.is_empty() && stage.cloud.pods().len() == 1);
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert_eq!(stage.store.files().history.len(), 2, "both cost money");
}

#[tokio::test(start_paused = true)]
async fn a_gpu_that_is_dearer_than_its_offer_goes_back() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Vast, |s| s.bills = Some(Usd::cents(250)));
    // The user agreed to one price.
    stage.send(pick(&stage.cheapest(Provider::Vast)));
    let snapshot = stage.until("failed", 30, |s| failed_free(&s.phase)).await;
    let why = "Vast bills $2.50 an hour, but its offer said $0.45. Icepick gave the GPU back.";
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Start(why.into())));
    assert!(stage.cloud.pods().is_empty());
    // The best pick goes on until somebody bills what the offer said.
    stage.send(Command::Start(None));
    stage.until("Ready", 400, |s| is_ready(&s.phase)).await;
    assert_ne!(stage.now().phase.rental().unwrap().offer.provider(), Provider::Vast);
}

/// The answer to the rent request says nothing about the price. The list does, a moment later.
#[tokio::test(start_paused = true)]
async fn a_price_that_comes_later_is_compared_with_the_offer_too() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::RunPod, |s| s.bills = Some(Usd::ZERO));
    stage.send(pick(&stage.cheapest(Provider::RunPod)));
    let snapshot = stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    assert_eq!(price(&snapshot), "$1.39");
    stage.cloud.at(Provider::RunPod, |s| s.bills = Some(Usd::cents(250)));
    let snapshot = stage.until("failed", 30, |s| failed_free(&s.phase)).await;
    let why = "RunPod bills $2.50 an hour, but its offer said $1.39. Icepick gave the GPU back.";
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Start(why.into())));
    assert!(stage.cloud.pods().is_empty() && stage.store.files().running.is_none());

    // A price that fits is fine, and one that changes later is only shown.
    stage.cloud.at(Provider::RunPod, |s| s.bills = Some(Usd::ZERO));
    stage.send(pick(&stage.cheapest(Provider::RunPod)));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    stage.cloud.at(Provider::RunPod, |s| s.bills = Some(Usd::cents(140)));
    stage.until("Ready", 200, |s| is_ready(&s.phase) && price(s) == "$1.40").await;
    stage.cloud.at(Provider::RunPod, |s| s.bills = Some(Usd::cents(250)));
    stage.until("the new price", 700, |s| price(s) == "$2.50").await;
    assert!(is_ready(&stage.now().phase));
}
#[tokio::test(start_paused = true)]
async fn a_gpu_that_was_on_before_keeps_its_price() {
    let mut stage = on_lium().await;
    stage.crash().await;
    stage.cloud.at(Provider::Lium, |s| s.bills = Some(Usd::cents(90)));
    stage.launch().await;
    stage.until("Ready", 30, |s| is_ready(&s.phase) && price(s) == "$0.90").await;
}

fn is_unconfirmed(s: &Snapshot) -> bool {
    failure(&s.phase) == Some(&Failure::StopUnconfirmed) && s.phase.paying()
}
/// Somebody gave the pod another name on the website. The list does not show it as ours any more, and no delete may touch it.
#[tokio::test(start_paused = true)]
async fn a_gpu_with_another_name_is_not_off() {
    #[derive(Debug, PartialEq)]
    enum When {
        Stopped,
        Lost,
        Closed,
    }
    for when in [When::Stopped, When::Lost, When::Closed] {
        let mut stage = Stage::off().await;
        stage.send(Command::Start(None));
        stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
        stage.pass(300).await;
        stage.cloud.rename(&stage.now().phase.rental().unwrap().boot_id);
        match when {
            When::Stopped => stage.send(Command::Stop),
            When::Lost => stage.launcher.offline(true),
            When::Closed => {
                stage.crash().await;
                stage.launch().await;
            }
        }
        let snapshot = stage.until("unconfirmed", 60, is_unconfirmed).await;
        let pod = snapshot.phase.rental().unwrap().pod.clone();
        let said = format!("Pod {pod} at Vast does not have the name from Icepick any more");
        assert!(stage.log().contains(&said), "{when:?}\n{}", stage.log());
        // It stays like that, also if the user tries again, and no other GPU starts.
        stage.pass(600).await;
        stage.send(Command::Stop);
        stage.pass(60).await;
        stage.send(Command::Start(None));
        stage.pass(60).await;
        assert!(is_unconfirmed(&stage.now()), "{when:?}: {:?}", stage.now().phase);
        assert!(stage.store.files().running.is_some() && stage.store.files().history.is_empty());
        assert_eq!((stage.rented(), stage.cloud.pods().len()), (1, 1));
        // The user deletes it on the website.
        stage.cloud.end_pods();
        stage.ends(60).await;
        let history = stage.store.files().history;
        assert!(history.len() == 1 && history[0].seconds > 1_000, "{when:?}: {history:?}");
    }
}
#[tokio::test(start_paused = true)]
async fn the_user_can_keep_a_gpu_with_another_name() {
    let mut stage = on_lium().await;
    stage.cloud.at(Provider::Lium, |s| s.delete = Delete::Fails);
    stage.send(Command::Stop);
    stage.until("unconfirmed", 130, is_unconfirmed).await;
    stage.forget();
    stage.pass(1).await;
    assert!(is_unconfirmed(&stage.now()) && stage.log().contains("Nothing to forget"));
    stage.cloud.rename(&stage.now().phase.rental().unwrap().boot_id);
    stage.pass(60).await;
    stage.forget();
    stage.until("Off", 5, |s| is_off(&s.phase) && !s.may_cost()).await;
    let files = stage.store.files();
    assert!(files.running.is_none() && files.history.len() == 1 && files.history[0].at_most);
    assert_eq!(stage.cloud.pods().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn the_price_that_is_billed_is_the_price_that_is_shown() {
    let stage = Stage::off().await;
    // A cent is rounding, and zero means that the provider does not say.
    for (bills, shown) in [(51, "$0.51"), (0, "$0.50")] {
        stage.cloud.at(Provider::Lium, |s| s.bills = Some(Usd::cents(bills)));
        stage.send(pick(&stage.cheapest(Provider::Lium)));
        stage.until("rented", 10, |s| is_rented(&s.phase)).await;
        assert_eq!(price(&stage.now()), shown);
        stage.send(Command::Stop);
        stage.ends(20).await;
    }
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.cloud.at(Provider::Lium, |s| s.bills = Some(Usd::cents(90)));
    stage.until("the new price", 700, |s| price(s) == "$0.90").await;
    assert!(stage.log().contains("Lium bills $0.90 an hour now"));
    assert_eq!(stage.store.files().running.unwrap().offer.price, Usd::cents(90));
}

#[tokio::test(start_paused = true)]
async fn a_session_that_ended_while_the_program_was_closed_has_a_cost() {
    for (hours, most) in [(2, 2.1), (20, 12.0)] {
        let mut stage = on_lium().await;
        stage.crash().await;
        stage.pass_dark(HOUR).await;
        stage.cloud.end_pods();
        stage.pass_dark((hours - 1) * HOUR).await;
        stage.launch().await;
        let snapshot = stage.ends(20).await;
        let Phase::Off { last: Some(last) } = &snapshot.phase else {
            panic!("last")
        };
        assert!(
            last.at_most && (last.spent.dollars() - most * 0.5).abs() < 0.03,
            "{hours}: {last:?}"
        );
        assert_eq!(stage.store.files().history, std::slice::from_ref(last));
    }
}

#[tokio::test(start_paused = true)]
async fn a_pod_that_is_being_deleted_for_days_is_gone() {
    let mut stage = on_lium().await;
    stage.cloud.at(Provider::Lium, |s| s.delete = Delete::Lingers);
    stage.send(Command::Stop);
    stage.until("Off", 10, |s| is_off(&s.phase) && !s.may_cost()).await;
    assert!(stage.log().contains("Lium has deleted the GPU and is still cleaning up"));
    stage.crash().await;
    stage.launch().await;
    stage.until("Off", 10, |s| is_off(&s.phase) && !s.may_cost()).await;
    stage.send(Command::Start(None));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
}

#[tokio::test(start_paused = true)]
async fn what_a_start_left_behind_is_removed() {
    let mut stage = Stage::dark();
    stage.launcher.add_folder("00000000000000aa");
    stage.cloud.at(Provider::Lium, |s| s.litter = vec!["00000000000000aa".into()]);
    stage.launch().await;
    stage.pass(3).await;
    let litter = |stage: &Stage| stage.cloud.at(Provider::Lium, |s| s.litter.clone());
    assert!(stage.launcher.folders().is_empty() && litter(&stage).is_empty());

    // The keys and the template of the GPU that is on stay, also at the next launch.
    stage.until("offers", 10, |s| s.market.asking.is_empty()).await;
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 30, |s| is_ready(&s.phase)).await;
    assert_eq!((stage.launcher.folders().len(), litter(&stage).len()), (1, 1));

    // Stopped while there is no line, so nobody closes one.
    stage.launcher.offline(true);
    stage.pass(30).await;
    assert_eq!(stage.launcher.lines().0, 0);
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert!(stage.launcher.folders().is_empty() && litter(&stage).is_empty());

    // Cancelled while its keys are being made, and given up because nothing was rented.
    stage.launcher.offline(false);
    stage.send(Command::Start(None));
    stage.pass_moment().await;
    stage.send(Command::Stop);
    stage.pass(5).await;
    assert!(stage.launcher.folders().is_empty());
    stage.cloud.everywhere(|s| s.offers.truncate(1));
    stage
        .cloud
        .at(Provider::Lium, |s| s.rents = [Rent::No(icepick_model::Error::Gone)].into());
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("failed", 10, |s| failed_free(&s.phase)).await;
    stage.pass(1).await;
    assert!(stage.launcher.folders().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_gpu_can_cost_money_from_the_moment_the_request_leaves() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Lium, |s| s.rents = [Rent::After(S(20))].into());
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    let snapshot = stage.until("the request is out", 5, |s| s.phase.paying()).await;
    assert_eq!(stage.rented(), 1);
    assert!(
        snapshot.phase.rental().unwrap().pod.is_empty(),
        "nobody has named the pod yet"
    );
    stage.until("rented", 25, |s| is_rented(&s.phase)).await;
}
