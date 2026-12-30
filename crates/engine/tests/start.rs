//! From Start to Ready, and everything that can go wrong on the way.
#![allow(clippy::unwrap_used)]
mod stage;
use icepick_fakes::{
    cloud::{Health, Mood, Rent},
    usual,
};
use icepick_model::{
    Cloud, Command, Failure, Gpu, Offer, OfferId, Phase, Provider, Step, Usd, ports::Error, settings::ProviderSettings,
};
use stage::*;
use std::time::Duration;

#[tokio::test(start_paused = true)]
async fn a_whole_session() {
    let stage = Stage::off().await;
    stage.send(Command::Start(None));
    let mut steps = vec![];
    let ready = loop {
        stage.pass(1).await;
        match &stage.now().phase {
            Phase::Starting(s) if steps.last() != Some(&s.step) => steps.push(s.step),
            Phase::Starting(s) => assert_eq!((s.silent, s.attempt), (false, 1)),
            Phase::Ready(r) => break r.clone(),
            other => panic!("{other:?}"),
        }
    };
    assert!(
        steps.is_sorted() && steps.contains(&Step::Image) && steps.contains(&Step::Download),
        "{steps:?}"
    );
    assert_eq!(ready.rental.offer.price.to_string(), "$0.45");
    let hours = (ready.ends - ready.rental.since).num_seconds() as f64 / 3600.0;
    assert!((hours - 12.0).abs() < 0.01, "{hours}");
    assert_eq!(stage.store.files().running.unwrap().pod, ready.rental.pod);
    assert_eq!(stage.tools.written().len(), 1);
    // A report every five seconds, at most five minutes of them.
    stage.launcher.work(true);
    stage.pass(400).await;
    let Phase::Ready(ready) = stage.now().phase.clone() else {
        panic!("ready")
    };
    assert_eq!((ready.samples.len(), ready.idle_since), (60, None));
    let times: Vec<_> = ready.samples.iter().map(|s| s.at).collect();
    assert!(times.windows(2).all(|w| (4..=6).contains(&(w[1] - w[0]).num_seconds())));

    stage.send(Command::Stop);
    stage.send(Command::Stop);
    stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
    let Phase::Off { last: Some(last) } = stage.ends(20).await.phase.clone() else {
        panic!("a last session")
    };
    let history = stage.store.files().history;
    assert_eq!(history.as_slice(), std::slice::from_ref(&last));
    assert!((560..600).contains(&last.seconds), "{last:?}");
    assert_eq!(last.spent.to_string(), "$0.07");
}

#[tokio::test(start_paused = true)]
async fn exactly_the_picked_offer_or_nothing() {
    let stage = Stage::off().await;
    let mine = stage.cheapest(Provider::Lium);
    stage.send(pick(&mine));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    assert_eq!(stage.cloud.pods()[0].offer, mine);
    stage.send(Command::Stop);
    stage.ends(20).await;

    let not_now = Failure::Start("Lium cannot rent out this GPU now. The validator is not connected.".into());
    for (answer, why) in [
        (Error::Gone, Failure::Gone),
        (Error::NoMoney, Failure::NoMoney),
        (Error::Unavailable("The validator is not connected.".into()), not_now),
    ] {
        stage
            .cloud
            .at(Provider::Lium, |s| (s.rented, s.rents) = (0, [Rent::No(answer)].into()));
        stage.send(pick(&mine));
        let snapshot = stage.until("failed", 10, |s| failed_free(&s.phase)).await;
        assert_eq!(failure(&snapshot.phase), Some(&why));
        stage.pass(60).await;
        assert_eq!(
            (stage.cloud.at(Provider::Lium, |s| s.rented), stage.store.files().running),
            (1, None)
        );
        stage.send(Command::Dismiss);
        stage.ends(1).await;
    }
    stage.send(unknown(Provider::Vast));
    stage.pass(5).await;
    assert_eq!(failure(&stage.now().phase), Some(&Failure::Gone));
    stage.send(Command::Dismiss);
    stage.ends(1).await;
}

#[tokio::test(start_paused = true)]
async fn the_best_pick_goes_on_to_the_next() {
    let stage = Stage::off().await;
    // The best one at each of the two is gone. Then the account at Vast is empty, so the next one is at Lium.
    let no = |e| Rent::No(e);
    stage.cloud.at(Provider::Lium, |s| s.rents = [no(Error::Gone)].into());
    stage
        .cloud
        .at(Provider::Vast, |s| s.rents = [no(Error::Gone), no(Error::NoMoney)].into());
    stage.send(Command::Start(None));
    let snapshot = stage.until("rented", 30, |s| is_rented(&s.phase)).await;
    let Phase::Starting(s) = &snapshot.phase else {
        panic!("{:?}", snapshot.phase)
    };
    assert_eq!((s.attempt, s.offer.provider()), (4, Provider::Lium));
    assert_eq!(s.note.as_deref(), Some("Not enough money at Vast."));
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert_eq!(stage.cloud.at(Provider::Vast, |s| s.rented), 2);
}

/// The first GPU fails after minutes. What the user changed since then counts for the second one.
#[tokio::test(start_paused = true)]
async fn the_next_gpu_follows_the_settings_of_now() {
    let save = |provider, price_cap, cloud| Command::SaveProvider {
        provider,
        key: None,
        settings: ProviderSettings { price_cap, cloud },
    };
    let failing = || [Health::Fails("out of memory".into())].into();
    let usual = ProviderSettings::default().price_cap;
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Vast, |s| s.machines = failing());
    stage.send(Command::Start(None));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    stage.send(save(Provider::Vast, Usd::cents(40), Cloud::Secure));
    stage.send(save(Provider::Lium, Usd::cents(50), Cloud::Secure));
    let second = |p: &Phase| matches!(p, Phase::Starting(s) if s.attempt == 2);
    let snapshot = stage.until("the second", 250, |s| second(&s.phase)).await;
    let Phase::Starting(s) = &snapshot.phase else {
        panic!("starting")
    };
    assert_eq!((s.offer.provider(), s.offer.price), (Provider::Lium, Usd::cents(50)));
    stage.send(Command::Stop);
    stage.ends(20).await;

    // Nothing is left within the new limits.
    stage.send(save(Provider::Vast, usual, Cloud::Secure));
    stage.send(save(Provider::Lium, usual, Cloud::Secure));
    stage.cloud.everywhere(|s| s.machines = failing());
    stage.send(Command::Start(None));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    let before = stage.rented();
    for provider in [Provider::Vast, Provider::Lium] {
        stage.send(save(provider, Usd::cents(10), Cloud::Secure));
    }
    stage.cloud.at(Provider::RunPod, |s| s.offers.clear());
    let snapshot = stage
        .until("failed or RunPod", 250, |s| failed_free(&s.phase) || second(&s.phase))
        .await;
    match &snapshot.phase {
        Phase::Starting(s) => assert_eq!(s.offer.provider(), Provider::RunPod),
        _ => assert_eq!(stage.rented(), before),
    }
}
#[tokio::test(start_paused = true)]
async fn the_next_gpu_is_in_the_cloud_of_now() {
    let card = |cloud, id: &str, cents| Offer {
        id: OfferId::runpod(cloud, id),
        gpu: Gpu {
            name: "RTX 5090".into(),
            vram_gb: 32,
            vram_mib: None,
        },
        price: Usd::cents(cents),
        ..icepick_fakes::offers()
            .into_iter()
            .find(|o| o.provider() == Provider::RunPod)
            .unwrap()
    };
    for (cloud, seconds) in [(Cloud::Secure, 2), (Cloud::Community, 1)] {
        let mut stage = Stage::with(&[Provider::RunPod]);
        stage.cloud.at(Provider::RunPod, |s| {
            s.offers = vec![card(Cloud::Secure, "one", 80), card(Cloud::Secure, "two", 90)];
            s.machines = [Health::Fails("out of memory".into())].into();
        });
        stage.launch().await;
        stage
            .until("Off", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
            .await;
        stage.send(Command::Start(None));
        stage.until("rented", 10, |s| is_rented(&s.phase)).await;
        stage.send(Command::SaveProvider {
            provider: Provider::RunPod,
            key: None,
            settings: ProviderSettings {
                cloud,
                ..ProviderSettings::default()
            },
        });
        stage
            .until("the end", 400, |s| failed_free(&s.phase) || is_ready(&s.phase))
            .await;
        assert_eq!(stage.rented(), seconds, "{cloud:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_best_pick_gives_up_after_ten() {
    let stage = Stage::off().await;
    stage.cloud.everywhere(|s| s.rents = vec![Rent::No(Error::Gone); 20].into());
    stage.send(Command::Start(None));
    let snapshot = stage.until("failed", 60, |s| failed_free(&s.phase)).await;
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Gone));
    let mut rented = 0;
    stage.cloud.everywhere(|s| rented += s.rented);
    assert_eq!(rented, 10);
}

#[tokio::test(start_paused = true)]
async fn a_bad_machine_is_given_back_and_replaced() {
    for (health, seconds, note) in [
        (Health::Busy, 90, "The last one was busy with other work."),
        (
            Health::Fails("out of memory".into()),
            200,
            "The last one failed: out of memory",
        ),
        (Health::Pending, 250, "The last one was never started."),
        (Health::Dead, 730, "The last one did not answer."),
        (Health::StopsAnswering(60), 400, "The last one did not answer."),
    ] {
        let stage = Stage::off().await;
        stage.cloud.at(Provider::Vast, |s| s.machines = [health.clone()].into());
        stage.send(Command::Start(None));
        let second = |p: &Phase| matches!(p, Phase::Starting(s) if s.attempt == 2 && s.note.as_deref() == Some(note));
        stage.until(note, seconds, |s| second(&s.phase)).await;
        stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
        // Both cost money, so both are in the history.
        stage.send(Command::Stop);
        stage.ends(20).await;
        assert_eq!(stage.store.files().history.len(), 2);
    }
}

#[tokio::test(start_paused = true)]
async fn a_bad_machine_that_the_user_picked_is_given_back_and_not_replaced() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Lium, |s| {
        s.machines = [Health::Fails("out of memory".into())].into()
    });
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.until("Stopping", 200, |s| is_stopping(&s.phase)).await;
    let snapshot = stage.until("failed", 20, |s| failed_free(&s.phase)).await;
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Start("out of memory".into())));
    assert!(stage.log().contains("GPU: the model server ended"), "{}", stage.log());
    assert!(stage.cloud.pods().is_empty() && stage.store.files().running.is_none());
}

#[tokio::test(start_paused = true)]
async fn trouble_on_this_computer_does_not_rent_another_gpu() {
    let stage = Stage::off().await;
    stage.launcher.plan_error(Some(Error::Other("The port is taken.".into())));
    stage.send(Command::Start(None));
    let snapshot = stage.until("failed", 10, |s| failed_free(&s.phase)).await;
    assert_eq!(failure(&snapshot.phase), Some(&Failure::Start("The port is taken.".into())));
    stage.launcher.plan_error(None);

    stage.store.edit(|f| f.full = Some(Error::Other("the disk is full".into())));
    stage.send(Command::Start(None));
    stage
        .until(
            "failed",
            10,
            |s| matches!(failure(&s.phase), Some(Failure::Start(t)) if t.contains("disk is full")),
        )
        .await;
    stage.store.edit(|f| f.full = None);
    let mut rented = 0;
    stage.cloud.everywhere(|s| rented += s.rented);
    assert_eq!(rented, 0);

    // Another program takes the port while the machine loads the image.
    stage.send(Command::Start(None));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    stage.launcher.port_in_use(true);
    stage
        .until(
            "failed",
            60,
            |s| matches!(failure(&s.phase), Some(Failure::Start(t)) if usual(t).contains("port 8933")),
        )
        .await;
    stage.pass(60).await;
    stage.cloud.everywhere(|s| rented += s.rented);
    assert_eq!((rented, stage.cloud.pods().len()), (1, 0));
}

#[tokio::test(start_paused = true)]
async fn an_image_that_does_not_load_twice_is_not_the_fault_of_the_machine() {
    let stage = Stage::off().await;
    let rented = |stage: &Stage| {
        let mut all = 0;
        stage.cloud.everywhere(|s| all += s.rented);
        all
    };
    stage.cloud.everywhere(|s| s.machines = [Health::NoImage].into());
    stage.cloud.at(Provider::Lium, |s| s.machines.clear());
    stage.send(Command::Start(None));
    stage.until("Ready", 400, |s| is_ready(&s.phase)).await;
    stage.send(Command::Stop);
    stage.ends(20).await;
    let before = rented(&stage);
    stage.cloud.everywhere(|s| s.machines = vec![Health::NoImage; 10].into());
    stage.send(Command::Start(None));
    let snapshot = stage.until("failed", 100, |s| failed_free(&s.phase)).await;
    assert!(matches!(failure(&snapshot.phase), Some(Failure::Start(t)) if t.contains("could not load our program")));
    assert_eq!(rented(&stage), before + 2);
}

#[tokio::test(start_paused = true)]
async fn cancel_in_every_step() {
    for seconds in (0..175).step_by(3) {
        let stage = Stage::off().await;
        stage.send(Command::Start(None));
        stage.pass(seconds).await;
        stage.send(Command::Stop);
        stage.pass(1).await;
        assert!(
            matches!(stage.now().phase, Phase::Stopping(_) | Phase::Off { .. }),
            "{seconds}: {:?}",
            stage.now().phase
        );
        stage.send(Command::Stop);
        stage.ends(30).await;
        stage.pass(200).await;
        stage.ends(1).await;
    }
}

#[tokio::test(start_paused = true)]
async fn stop_while_the_rent_request_has_no_answer() {
    let s = Duration::from_secs;
    for (rent, seconds) in [
        (Rent::After(s(100)), 30),
        (Rent::Never, 30),
        (Rent::Lost(s(15)), 60),
        (Rent::Lost(s(90)), 120),
        (Rent::No(Error::Silent("no route".into())), 200),
        (Rent::No(Error::Other("bad request".into())), 30),
    ] {
        let stage = Stage::off().await;
        stage.cloud.at(Provider::Lium, |site| site.rents = [rent.clone()].into());
        stage.send(pick(&stage.cheapest(Provider::Lium)));
        stage.pass(2).await;
        stage.send(Command::Stop);
        let snapshot = stage.ends(seconds).await;
        assert!(is_off(&snapshot.phase));
        stage.pass(300).await;
        stage.ends(1).await;
    }
}

#[tokio::test(start_paused = true)]
async fn an_answer_that_comes_after_icepick_gave_up_on_it() {
    let stage = Stage::off().await;
    stage
        .cloud
        .at(Provider::Lium, |s| s.rents = [Rent::Late(Duration::from_secs(700))].into());
    stage.send(pick(&stage.cheapest(Provider::Lium)));
    stage.pass(5).await;
    stage.send(Command::Stop);
    // As long as the request may still rent something, the window says so.
    stage
        .until("unconfirmed", 200, |s| failure(&s.phase) == Some(&Failure::StopUnconfirmed))
        .await;
    stage.pass(300).await;
    assert!(stage.now().phase.paying());
    stage.ends(200).await;
    // It came after all: shown, deleted, gone.
    while stage.cloud.pods().is_empty() {
        stage.pass_dark(1).await;
    }
    assert!(stage.now().phase.paying(), "{}", stage.log());
    stage.until("Off", 60, |s| is_off(&s.phase)).await;
    assert!(stage.cloud.pods().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_lost_rent_answer_is_cleared_up_before_the_next_gpu() {
    let stage = Stage::off().await;
    stage
        .cloud
        .at(Provider::Vast, |s| s.rents = [Rent::Lost(Duration::from_secs(40))].into());
    stage.send(Command::Start(None));
    stage.until("Ready with the second", 400, |s| is_ready(&s.phase)).await;
    let snapshot = stage.now();
    assert_ne!(snapshot.phase.rental().unwrap().offer.price.to_string(), "$0.45");
    assert_eq!(stage.cloud.pods().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn start_before_the_offers_are_here() {
    let mut stage = Stage::dark();
    // Lium takes its time, so the launch is over but the market is not complete.
    stage.cloud.everywhere(|s| s.offers.clear());
    stage.launch().await;
    stage
        .until("Off", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
        .await;
    stage.pass(90).await;
    stage.cloud.at(Provider::Lium, |s| {
        s.offers = icepick_fakes::offers()
            .into_iter()
            .filter(|o| o.provider() == Provider::Lium)
            .collect()
    });
    stage.send(Command::Start(None));
    stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    stage.send(Command::Stop);
    stage.ends(20).await;
    stage.cloud.everywhere(|s| s.offers.clear());
    stage.send(Command::Refresh(None));
    stage.pass(120).await;
    stage.send(Command::Start(None));
    stage
        .until(
            "nothing free",
            10,
            |s| matches!(failure(&s.phase), Some(Failure::Start(t)) if t.contains("No supported GPU")),
        )
        .await;
}

#[tokio::test(start_paused = true)]
async fn a_refused_key_is_shown_and_the_others_go_on() {
    let mut stage = Stage::dark();
    stage.cloud.at(Provider::Vast, |s| s.mood = Mood::KeyRefused);
    stage.launch().await;
    let snapshot = stage
        .until("Off", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
        .await;
    assert_eq!(snapshot.accounts[1].check, icepick_model::Check::Refused);
    assert_eq!(snapshot.market.failed, [(Provider::Vast, "the key is refused".to_string())]);
    stage.send(Command::Start(None));
    let snapshot = stage.until("rented", 10, |s| is_rented(&s.phase)).await;
    assert_eq!(snapshot.phase.rental().unwrap().offer.provider(), Provider::Lium);
}
