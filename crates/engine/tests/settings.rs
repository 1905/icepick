//! Settings, providers, keys, the market, and what the readers of the snapshots get.
#![allow(clippy::unwrap_used)]
mod stage;
use futures::StreamExt;
use icepick_fakes::cloud::Mood;
use icepick_model::{
    Ai, Backend, Check, Command, Gpu, GpuPreference, KeyReport, Offer, OfferId, Phase, Place, Provider, Secret, Settings, Usd,
    Zone, settings::ProviderSettings,
};
use stage::*;
use std::time::Duration;

fn save(provider: Provider, key: Option<&str>, cap: i64) -> Command {
    Command::SaveProvider {
        provider,
        key: key.map(Secret::new),
        settings: ProviderSettings {
            price_cap: Usd::cents(cap),
            ..ProviderSettings::default()
        },
    }
}
fn balance(stage: &Stage, provider: Provider) -> Usd {
    let snapshot = stage.now();
    let account = snapshot.accounts.iter().find(|a| a.provider == provider).unwrap();
    account.check.balance().unwrap()
}

#[tokio::test(start_paused = true)]
async fn the_first_provider_and_the_last_one() {
    let mut stage = Stage::with(&[]);
    stage.launch().await;
    stage.send(save(Provider::Lium, None, 90));
    stage.pass(1).await;
    assert_eq!(stage.now().phase, Phase::Setup, "no key, no provider");
    stage.send(save(Provider::Lium, Some("a-good-key-of-lium-84dd"), 90));
    let snapshot = stage
        .until("Off with offers", 10, |s| is_off(&s.phase) && !s.market.offers.is_empty())
        .await;
    let account = &snapshot.accounts[0];
    assert_eq!(
        (account.key_tail.as_str(), account.price_cap, snapshot.accounts.len()),
        ("84dd", Usd::cents(90), 1)
    );
    assert_eq!(
        stage.store.files().settings.provider(Provider::Lium).price_cap,
        Usd::cents(90)
    );
    stage.crash().await;
    stage.launch().await;
    stage
        .until("still connected", 10, |s| is_off(&s.phase) && s.accounts.len() == 1)
        .await;
    stage.send(Command::RemoveProvider(Provider::Lium));
    let snapshot = stage.until("Setup", 1, |s| s.phase == Phase::Setup).await;
    assert!(snapshot.accounts.is_empty() && snapshot.market.offers.is_empty() && snapshot.market.asking.is_empty());
    stage.crash().await;
    stage.launch().await;
    stage.pass(1).await;
    assert_eq!(stage.now().phase, Phase::Setup);
}

#[tokio::test(start_paused = true)]
async fn the_provider_of_a_running_gpu_stays_with_its_key() {
    let stage = Stage::ready().await;
    let provider = stage.now().phase.rental().unwrap().offer.provider();
    stage.send(Command::RemoveProvider(provider));
    stage.send(save(provider, Some("a-key-of-another-account"), 90));
    stage.pass(1).await;
    let snapshot = stage.now();
    let account = snapshot.accounts.iter().find(|a| a.provider == provider).unwrap();
    assert_eq!((account.key_tail.as_str(), account.price_cap), ("a1b2", Usd::cents(120)));
    // The others can go, and its price cap can change.
    stage.send(Command::RemoveProvider(Provider::RunPod));
    stage.send(save(provider, None, 70));
    stage.pass(1).await;
    assert_eq!(
        (stage.now().accounts.len(), stage.now().settings.provider(provider).price_cap),
        (2, Usd::cents(70))
    );
    // A refused key can be replaced, or nobody could stop the GPU.
    stage.cloud.at(provider, |s| s.mood = Mood::KeyRefused);
    stage.send(Command::Refresh(Some(provider)));
    stage.pass(2).await;
    stage.send(save(provider, Some("the-new-key-of-the-account"), 70));
    stage.pass(1).await;
    assert!(stage.now().accounts.iter().any(|a| a.key_tail == "ount"), "{}", stage.log());
}

#[tokio::test(start_paused = true)]
async fn new_settings_with_a_gpu_that_is_on() {
    let mut stage = Stage::ready().await;
    let old = stage.now().settings.clone();
    stage.send(Command::SaveSettings(Settings {
        idle_minutes: 0,
        ..old.clone()
    }));
    stage.pass(1).await;
    assert_eq!(stage.now().settings, old);
    let new = Settings {
        port: 9000,
        idle_minutes: 5,
        context: 32_768,
        providers: Default::default(),
        ..old.clone()
    };
    stage.send(Command::SaveSettings(new.clone()));
    stage.pass(10).await;
    // The port counts at once, with a new line. The context counts from the next start.
    assert_eq!(stage.launcher.lines(), (1, 2));
    let written = stage.tools.written();
    assert_eq!(
        written.last().unwrap(),
        &(
            "http://127.0.0.1:9000/v1".to_string(),
            "0000".to_string(),
            65_536,
            old.opencode_default
        )
    );
    assert_eq!(stage.store.files().settings, new);
    assert_eq!(stage.engine().icepick_key().expose(), "sk-fake-icepick-0000");
    // The limits are those of the start, also after a restart of the program.
    let limits = |stage: &Stage| match &stage.now().phase {
        Phase::Ready(r) => (r.idle_minutes, r.ends),
        other => panic!("{other:?}"),
    };
    let fixed = limits(&stage);
    assert_eq!(fixed.0, 30);
    stage.send(Command::SaveSettings(Settings { longest_hours: 1, ..new }));
    stage.pass(400).await;
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 20, |s| is_ready(&s.phase)).await;
    assert_eq!(limits(&stage), fixed);
    // The next GPU has the new ones.
    stage.send(Command::Stop);
    stage.ends(20).await;
    stage.send(Command::Start(None));
    stage.until("Ready", 400, |s| is_ready(&s.phase)).await;
    assert_eq!(limits(&stage).0, 5);
    stage.ends(310).await;
}

#[tokio::test(start_paused = true)]
async fn a_new_key_and_context_count_from_the_next_start() {
    let mut stage = Stage::ready().await;
    let tools_get = |stage: &Stage| {
        let key = stage.engine().icepick_key();
        (key.tail(), stage.now().icepick_key_tail.clone(), stage.now().context())
    };
    let old = ("0000".to_string(), "0000".to_string(), 65_536);
    stage.send(Command::NewIcepickKey);
    stage.send(Command::SaveSettings(Settings {
        context: 32_768,
        opencode_default: false,
        ..Settings::default()
    }));
    stage.pass(1).await;
    // The GPU knows only the key and the context of its start, so all tools get these, also after a restart of the program.
    assert_eq!(tools_get(&stage), old);
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 20, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(tools_get(&stage), old);
    let written = stage.tools.written();
    let (_, key, context, default) = written.last().unwrap();
    assert_eq!((key.as_str(), *context, *default), ("0000", 65_536, false));
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert_eq!(tools_get(&stage), ("0001".to_string(), "0001".to_string(), 32_768));
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    let written = stage.tools.written();
    assert_eq!(
        (written.last().unwrap().1.as_str(), written.last().unwrap().2),
        ("0001", 32_768)
    );
}

#[tokio::test(start_paused = true)]
async fn providers_answer_one_by_one() {
    let stage = Stage::off().await;
    stage.cloud.at(Provider::Vast, |s| s.mood = Mood::Silent);
    stage.send(Command::Refresh(None));
    let snapshot = stage.until("asking", 1, |s| s.market.asking.len() == 3).await;
    assert!(snapshot.accounts.iter().all(|a| a.check == Check::Asking) && !snapshot.market.offers.is_empty());
    stage.pass(1).await;
    let snapshot = stage.now();
    assert_eq!(
        (&snapshot.market.asking[..], snapshot.accounts[1].check.clone()),
        (&[Provider::Vast][..], Check::Asking)
    );
    assert!(snapshot.accounts[2].check.balance().is_some());
    stage.pass(6).await;
    let snapshot = stage.now();
    assert_eq!(snapshot.market.failed[0].0, Provider::Vast);
    assert!(matches!(snapshot.accounts[1].check, Check::Silent(_)));
    assert!(snapshot.market.offers.iter().all(|o| o.provider() != Provider::Vast));
}

#[tokio::test(start_paused = true)]
async fn the_market_is_kept_fresh_only_while_somebody_looks() {
    let stage = Stage::off().await;
    let asked = |stage: &Stage| stage.cloud.at(Provider::Lium, |s| s.asked);
    assert_eq!(asked(&stage), 1);
    stage.pass(1800).await;
    assert_eq!(asked(&stage), 1);
    let updates = stage.engine().updates();
    stage.pass(1800).await;
    assert_eq!(asked(&stage), 7);
    drop(updates);
    stage.pass(600).await;
    assert_eq!(asked(&stage), 7);
    // Not while a GPU is on, but right after it.
    let _updates = stage.engine().updates();
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(1200).await;
    assert_eq!(asked(&stage), 7);
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert_eq!(asked(&stage), 8);
}

#[tokio::test(start_paused = true)]
async fn a_running_gpu_counts_against_the_balance() {
    let stage = Stage::ready().await;
    let rental = stage.now().phase.rental().unwrap().clone();
    let provider = rental.offer.provider();
    stage.pass(600).await;
    let spent = Usd::cents(2000) - balance(&stage, provider);
    let expected = rental.spent(icepick_model::ports::Clock::now(&*stage.clock));
    assert!((spent - expected).0.abs() < 2000, "{} {}", spent.0, expected.0);
}

#[tokio::test(start_paused = true)]
async fn updates_only_when_something_changed() {
    let stage = Stage::off().await;
    let mut updates = stage.engine().updates();
    assert!(is_off(&updates.next().await.unwrap().phase));
    let quiet = tokio::time::timeout(Duration::from_secs(280), updates.next()).await;
    assert!(quiet.is_err(), "nothing happens while it is off");
    stage.send(Command::Start(None));
    assert!(matches!(updates.next().await.unwrap().phase, Phase::Starting(_)));
    // A slow reader gets the newest, not everything in between.
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    assert!(is_ready(&updates.next().await.unwrap().phase));
}

#[test]
fn callers_need_no_runtime() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let mut stage = runtime.block_on(async { Stage::dark() });
    runtime.block_on(stage.launch());
    let engine = stage.engine();
    let mut updates = engine.updates();
    let (report, refused) = futures::executor::block_on(async {
        while !is_off(&updates.next().await.unwrap().phase) {}
        let report = engine.test_key(Provider::Lium, Secret::new("a-key")).await;
        stage.cloud.at(Provider::Lium, |s| s.mood = Mood::KeyRefused);
        (report, engine.test_key(Provider::Lium, Secret::new("a-key")).await)
    });
    assert_eq!(refused, KeyReport::Refused);
    let KeyReport::Works {
        balance,
        free_5090,
        cheapest,
    } = report
    else {
        panic!("{report:?}")
    };
    assert_eq!((balance, free_5090, cheapest), (Usd::cents(2000), 8, Some(Usd::cents(50))));
}

#[tokio::test(start_paused = true)]
async fn vpn_settings_validation_and_rental_lifecycle() {
    let mut stage = Stage::off().await;
    let base = stage.now().settings.clone();
    assert!(!base.vpn);

    // Invalid vpn_port == 0 and collision with port are rejected.
    stage.send(Command::SaveSettings(Settings {
        vpn_port: 0,
        ..base.clone()
    }));
    stage.send(Command::SaveSettings(Settings {
        vpn: true,
        vpn_port: base.port,
        ..base.clone()
    }));
    stage.pass(1).await;
    assert_eq!(stage.now().settings, base);

    // Start without VPN, then enable VPN in settings mid-session and restart:
    // the existing non-VPN rental must NEVER open a VPN tunnel on reconnect.
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    let first_boot = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(
        (
            stage.launcher.vpn(&first_boot),
            stage.launcher.connected_vpn(&first_boot),
            stage.now().phase.rental().unwrap().vpn_port(),
        ),
        (None, None, None)
    );
    let Phase::Ready(r) = &stage.now().phase else {
        panic!("ready")
    };
    assert!(!r.vpn);

    stage.send(Command::SaveSettings(Settings {
        vpn: true,
        vpn_port: 10_888,
        ..base.clone()
    }));
    stage.pass(1).await;
    assert!(stage.now().settings.vpn);

    stage.crash().await;
    stage.launch().await;
    stage.until("Ready after reconnect", 20, |s| is_ready(&s.phase)).await;
    assert_eq!(
        stage.launcher.connected_vpn(&first_boot),
        None,
        "non-VPN rental must never open -L on reconnect"
    );
    let Phase::Ready(r) = &stage.now().phase else {
        panic!("ready")
    };
    assert!(!r.vpn);

    // Stop and start next GPU: now VPN activates on 10888 and survives settings changes + restart.
    stage.send(Command::Stop);
    stage.ends(20).await;
    stage.send(Command::Start(None));
    stage.until("Ready with VPN", 400, |s| is_ready(&s.phase)).await;
    let vpn_boot = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.vpn(&vpn_boot), Some(10_888));
    assert_eq!(stage.launcher.connected_vpn(&vpn_boot), Some(10_888));
    let Phase::Ready(r) = &stage.now().phase else {
        panic!("ready")
    };
    assert!(r.vpn);
    assert_eq!(r.rental.vpn_port(), Some(10_888));

    // Disable VPN and change vpn_port mid-session, then crash & reconnect: original port stays.
    stage.send(Command::SaveSettings(Settings {
        vpn: false,
        vpn_port: 10_999,
        ..base.clone()
    }));
    stage.pass(1).await;
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready reconnect VPN", 20, |s| is_ready(&s.phase)).await;
    assert_eq!(
        stage.launcher.connected_vpn(&vpn_boot),
        Some(10_888),
        "existing VPN rental reconnects on its original vpn_port"
    );
    let Phase::Ready(r) = &stage.now().phase else {
        panic!("ready")
    };
    assert!(r.vpn);
    assert_eq!(r.rental.vpn_port(), Some(10_888));

    // Stop and start with one-off StartOptions vpn: Some(true) while saved settings.vpn is false.
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert!(!stage.now().settings.vpn);
    stage.send(Command::StartOptions {
        offer: None,
        ai: None,
        vpn: Some(true),
        gpu: None,
    });
    stage.until("Ready one-off VPN", 400, |s| is_ready(&s.phase)).await;
    let one_off = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.vpn(&one_off), Some(10_999));
    assert!(!stage.now().settings.vpn, "one-off override must not mutate saved settings");
    assert!(!stage.store.files().settings.vpn);
    let Phase::Ready(r) = &stage.now().phase else {
        panic!("ready")
    };
    assert!(r.vpn);

    // One-off vpn: Some(false) when saved settings.vpn is true.
    stage.send(Command::Stop);
    stage.ends(20).await;
    stage.send(Command::SaveSettings(Settings {
        vpn: true,
        vpn_port: 10_999,
        ..base
    }));
    stage.pass(1).await;
    stage.send(Command::StartOptions {
        offer: None,
        ai: None,
        vpn: Some(false),
        gpu: None,
    });
    stage.until("Ready one-off no-VPN", 400, |s| is_ready(&s.phase)).await;
    let no_vpn = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.vpn(&no_vpn), None);
    assert!(stage.now().settings.vpn, "one-off --no-vpn must keep saved setting");
    let Phase::Ready(r) = &stage.now().phase else {
        panic!("ready")
    };
    assert!(!r.vpn);
}

#[tokio::test(start_paused = true)]
async fn gpu_preference_clamps_24gb_context_and_carries_gpu_into_limits() {
    let stage = Stage::off().await;
    let pro4000 = Offer {
        id: OfferId {
            provider: Provider::Lium,
            reference: "pro-4000-node".into(),
        },
        gpu: Gpu {
            name: "RTX PRO 4000".into(),
            vram_gb: 24,
            vram_mib: None,
        },
        place: Place {
            label: "Texas, US".into(),
            zone: Some(Zone::America),
        },
        price: Usd::cents(35),
        traffic_per_gb: Usd::ZERO,
        net_mbps: Some(2400),
        reliability: Some(99.5),
        interruptible: false,
        host_ram_gb: Some(56),
    };
    stage.cloud.at(Provider::Lium, |s| s.offers.push(pro4000.clone()));
    stage.send(Command::Refresh(Some(Provider::Lium)));
    stage.pass(2).await;

    // Request 131k context for Qwen, then one-off start on RTX PRO 4000 -> context clamps to 65,536, saved gpu stays Any.
    stage.send(Command::SaveSettings(Settings {
        context: 131_072,
        ..stage.now().settings.clone()
    }));
    stage.pass(1).await;
    stage.send(Command::StartOptions {
        offer: None,
        ai: Some(Ai::Qwen),
        vpn: None,
        gpu: Some(GpuPreference::RtxPro4000),
    });
    stage.until("Ready PRO 4000", 400, |s| is_ready(&s.phase)).await;
    let snap = stage.now();
    let rental = snap.phase.rental().unwrap();
    assert_eq!(rental.gpu(), &pro4000.gpu);
    assert_eq!(rental.limits.as_ref().unwrap().gpu.as_ref(), Some(&pro4000.gpu));
    assert_eq!(snap.context(), 65_536);
    assert_eq!(stage.launcher.model(&rental.boot_id), Some((Ai::Qwen, 65_536)));
    assert_eq!(snap.settings.gpu, GpuPreference::Any);

    // Stop and verify 24 GB Ada card clamps Muse context from 262,144 down to 131,072.
    stage.send(Command::Stop);
    stage.ends(20).await;
    let rtx4090 = Offer {
        id: OfferId {
            provider: Provider::Lium,
            reference: "rtx-4090-node".into(),
        },
        gpu: Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: None,
        },
        place: Place {
            label: "Texas, US".into(),
            zone: Some(Zone::America),
        },
        price: Usd::cents(30),
        traffic_per_gb: Usd::ZERO,
        net_mbps: Some(2400),
        reliability: Some(99.5),
        interruptible: false,
        host_ram_gb: Some(64),
    };
    stage.cloud.at(Provider::Lium, |s| s.offers.push(rtx4090.clone()));
    stage.send(Command::Refresh(Some(Provider::Lium)));
    stage.pass(2).await;

    stage.send(Command::SaveSettings(Settings {
        ai: Ai::Muse,
        context: 262_144,
        ..stage.now().settings.clone()
    }));
    stage.pass(1).await;
    stage.send(Command::StartOptions {
        offer: None,
        ai: Some(Ai::Muse),
        vpn: None,
        gpu: Some(GpuPreference::Rtx4090),
    });
    stage.until("Ready 4090", 400, |s| is_ready(&s.phase)).await;
    let snap = stage.now();
    let rental = snap.phase.rental().unwrap();
    assert_eq!(rental.gpu(), &rtx4090.gpu);
    assert_eq!(snap.context(), 131_072);
    assert_eq!(stage.launcher.model(&rental.boot_id), Some((Ai::Muse, 131_072)));
    assert_eq!(snap.settings.gpu, GpuPreference::Any);
}
