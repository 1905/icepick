//! The choice of the model, from the settings to the machine and to the tools.
#![allow(clippy::unwrap_used)]
mod stage;

use icepick_fakes::cloud::Health;
use icepick_model::{Ai, Command, Effort, Phase, Provider, Settings, Snapshot};
use stage::*;

fn muse() -> Settings {
    Settings::default().with_ai(Ai::Muse)
}
/// What the machine was told to load, what the window says, and what OpenCode got.
fn everywhere(stage: &Stage) -> [(Ai, u32); 3] {
    let s = stage.now();
    let boot_id = &s.phase.rental().unwrap().boot_id;
    let told = stage.launcher.model(boot_id).unwrap();
    let written = (*stage.tools.models().last().unwrap(), stage.tools.written().last().unwrap().2);
    [told, (s.ai(), s.context()), written]
}
fn total(s: &Snapshot) -> Option<u64> {
    match &s.phase {
        Phase::Starting(x) => x.download.map(|d| d.total),
        _ => None,
    }
}

#[tokio::test(start_paused = true)]
async fn the_model_of_the_settings_runs_and_its_limits_stay() {
    let mut stage = Stage::off().await;
    stage.send(Command::SaveSettings(muse()));
    stage.pass(1).await;
    assert_eq!((stage.store.files().settings.ai, stage.now().ai()), (Ai::Muse, Ai::Muse));
    stage.send(Command::Start(None));
    let s = stage.until("downloading", 200, |s| total(s).is_some()).await;
    assert_eq!(total(&s), Some(Ai::Muse.download()));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    let on = [(Ai::Muse, 131_072); 3];
    assert_eq!(everywhere(&stage), on);
    assert_eq!(stage.store.files().running.unwrap().ai(), Ai::Muse);
    // Another model in the settings counts from the next start. It must not rename the one that is on, also after a restart.
    stage.send(Command::SaveSettings(muse().with_ai(Ai::Qwen)));
    stage.pass(10).await;
    assert_eq!((stage.now().settings.ai, everywhere(&stage)), (Ai::Qwen, on));
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 20, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!((stage.now().settings.ai, everywhere(&stage)), (Ai::Qwen, on));
    stage.send(Command::Stop);
    stage.ends(20).await;
    assert_eq!((stage.now().ai(), stage.now().context()), (Ai::Qwen, 65_536));
    stage.send(Command::Start(None));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(everywhere(&stage), [(Ai::Qwen, 65_536); 3]);
}

#[tokio::test(start_paused = true)]
async fn a_start_with_another_model_leaves_the_settings_alone() {
    let stage = Stage::off().await;
    let before = stage.now().settings.clone();
    // The first machine is of no use. The next one has to get the same model.
    let first = icepick_model::market::fallbacks(&stage.now().market.offers, &stage.now().accounts, Ai::Muse)[0].clone();
    let broken = Health::Fails("out of memory".into());
    stage.cloud.at(first.provider(), |s| s.machines = [broken].into());
    stage.send(Command::StartWith(Ai::Muse, None));
    stage.pass(2).await;
    assert_eq!(stage.now().ai(), Ai::Muse);
    let s = stage
        .until(
            "the next GPU",
            900,
            |s| matches!(&s.phase, Phase::Starting(x) if x.attempt == 2),
        )
        .await;
    assert_eq!(s.ai(), Ai::Muse);
    stage.until("Ready", 900, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(everywhere(&stage), [(Ai::Muse, 131_072); 3]);
    assert_eq!((&stage.now().settings, &stage.store.files().settings), (&before, &before));
    stage.send(Command::Stop);
    stage.ends(60).await;
    assert_eq!(stage.now().ai(), Ai::Qwen);
    // The same for a GPU that the user picked.
    let offer = stage.cheapest(Provider::Lium);
    stage.send(Command::StartWith(Ai::Muse, Some(offer.id)));
    stage.until("rented", 60, |s| is_rented(&s.phase)).await;
    assert_eq!(stage.now().ai(), Ai::Muse);
}

/// The oldest notes have no limits. The one of a version with one model is read as Qwen, see `icepick_model::phase`.
#[tokio::test(start_paused = true)]
async fn a_gpu_of_an_older_version_is_qwen_whatever_the_settings_say() {
    let mut stage = Stage::ready().await;
    stage.crash().await;
    stage.store.edit(|files| {
        files.settings = muse();
        files.running.as_mut().unwrap().limits = None;
    });
    stage.launch().await;
    stage.until("Ready", 20, |s| is_ready(&s.phase)).await;
    assert_eq!((stage.now().ai(), stage.now().context()), (Ai::Qwen, 65_536));
}

#[tokio::test(start_paused = true)]
async fn a_context_that_the_model_cannot_do_is_refused() {
    let mut stage = Stage::off().await;
    let wrong = Settings {
        context: 262_144,
        ..Settings::default()
    };
    stage.send(Command::SaveSettings(wrong.clone()));
    stage.pass(1).await;
    assert_eq!(stage.now().context(), 65_536);
    let said = "Qwen4-35B-A3B Heretic v3 works with at most 131,072 tokens of context";
    assert!(stage.log().contains(said), "{}", stage.log());
    // Somebody wrote it into the file.
    stage.crash().await;
    stage.store.edit(|files| files.settings = wrong);
    stage.launch().await;
    assert_eq!(stage.now().context(), 131_072);
}

/// OpenCode opens with our model only while it answers.
#[tokio::test(start_paused = true)]
async fn opencode_has_our_model_from_ready_until_stop() {
    let mut stage = Stage::off().await;
    let on = |stage: &Stage| stage.tools.defaults().last().copied();
    stage.pass(1).await;
    assert_eq!(stage.tools.defaults(), [false], "an older Icepick may have left ours there");
    // A change of the settings does not bring it either: there is no GPU.
    let mine = Settings {
        opencode_default: true,
        ..Settings::default()
    };
    stage.send(Command::SaveSettings(Settings {
        port: 9000,
        ..mine.clone()
    }));
    stage.pass(1).await;
    assert_eq!(on(&stage), Some(false));
    stage.send(Command::Start(None));
    stage.until("downloading", 200, |s| total(s).is_some()).await;
    assert_eq!(on(&stage), Some(false));
    stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(on(&stage), Some(true));
    let said = stage.tools.defaults().len();
    stage.pass(300).await;
    assert_eq!(stage.tools.defaults().len(), said, "said once");
    // Another launch finds the GPU again. While it looks, nobody knows, so nothing changes.
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 20, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert!(
        stage.tools.defaults()[said..].iter().all(|on| *on),
        "{:?}",
        stage.tools.defaults()
    );
    // Not only when the provider has confirmed the end: nothing answers from here on.
    stage.send(Command::Stop);
    stage.until("Stopping", 1, |s| is_stopping(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(on(&stage), Some(false));
    stage.ends(20).await;
    // The GPU ends by itself: nobody uses it.
    stage.send(Command::Start(None));
    stage.until("Ready", 400, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(on(&stage), Some(true));
    stage.ends(3600).await;
    stage.pass(1).await;
    assert_eq!(on(&stage), Some(false));
    // Not wanted: it never comes.
    stage.send(Command::SaveSettings(Settings {
        opencode_default: false,
        ..mine
    }));
    stage.send(Command::Start(None));
    stage.until("Ready", 400, |s| is_ready(&s.phase)).await;
    stage.pass(1).await;
    assert_eq!(on(&stage), Some(false));
}

#[tokio::test(start_paused = true)]
async fn setup_opencode_saves_name_and_creates_config_without_hijacking_default() {
    let stage = Stage::ready().await;
    stage.pass(1).await;
    assert_eq!(stage.tools.setups().last(), Some(&(String::new(), false)));
    assert_eq!(stage.tools.defaults().last(), Some(&false));

    stage.send(Command::SetupOpenCode {
        name: "  Private 5090  ".into(),
    });
    stage.pass(1).await;
    assert_eq!(stage.now().settings.opencode_name, "Private 5090");
    assert_eq!(stage.store.files().settings.opencode_name, "Private 5090");
    assert_eq!(stage.tools.setups().last(), Some(&("Private 5090".into(), true)));
    assert_eq!(stage.tools.defaults().last(), Some(&false));
}

#[tokio::test(start_paused = true)]
async fn reasoning_effort_updates_live_without_reconnecting_and_persists_per_model() {
    let mut stage = Stage::ready().await;
    let boot_id = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::High));
    assert_eq!(stage.launcher.lines(), (1, 1));

    // Switch live to Off on Qwen -> proxy updates immediately with zero reconnect.
    let updated = stage.now().settings.with_effort(Ai::Qwen, Effort::Off);
    stage.send(Command::SaveSettings(updated));
    stage.pass(1).await;
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Off));
    assert_eq!(stage.launcher.lines(), (1, 1), "no reconnect when effort changes");
    assert_eq!(stage.now().effort(), Effort::Off);

    // Changing Muse effort while Qwen is running does not affect Qwen's live proxy.
    let with_muse = stage.now().settings.with_effort(Ai::Muse, Effort::XHigh);
    stage.send(Command::SaveSettings(with_muse));
    stage.pass(1).await;
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Off));
    assert_eq!(stage.now().settings.effort(Ai::Muse), Effort::XHigh);

    // Survives an app restart and reconnects with saved effort.
    stage.crash().await;
    stage.launch().await;
    stage.until("Ready", 20, |s| is_ready(&s.phase)).await;
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Off));
    assert_eq!(stage.now().effort(), Effort::Off);
}
