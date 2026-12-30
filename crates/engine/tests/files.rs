//! The engine with the real files of `icepick-store`, across restarts of the program.
#![allow(clippy::unwrap_used)]
use icepick_engine::{Engine, Parts};
use icepick_fakes::{FakeClock, FakeCloud, FakeLauncher, FakeProviders};
use icepick_model::{Backend, Command, Phase, Provider, Secret, Settings, Snapshot};
use icepick_store::Dirs;
use std::{path::Path, sync::Arc, time::Duration};

struct World {
    clock: Arc<FakeClock>,
    cloud: Arc<FakeCloud>,
    launcher: Arc<FakeLauncher>,
}
impl World {
    /// A new process: it opens the files again and takes their lock.
    async fn launch(&self, folder: &Path) -> Arc<Engine> {
        let opened = icepick_store::open(Dirs {
            config: folder.join("config"),
            state: folder.join("state"),
            opencode: None,
            opencode_state: None,
        })
        .unwrap();
        if opened.vault.provider_key(Provider::Lium).await.unwrap().is_none() {
            let key = Secret::new("a-made-up-key-of-lium");
            opened.vault.set_provider_key(Provider::Lium, Some(key)).await.unwrap();
        }
        let parts = Parts {
            providers: Arc::new(FakeProviders(self.cloud.clone())),
            launcher: self.launcher.clone(),
            vault: opened.vault,
            store: opened.store,
            tools: opened.tools,
            clock: self.clock.clone(),
        };
        Engine::start(parts).await.unwrap()
    }
}
async fn until(engine: &Engine, what: &str, test: impl Fn(&Snapshot) -> bool) -> Arc<Snapshot> {
    for _ in 0..2000 {
        let snapshot = engine.snapshot();
        if test(&snapshot) {
            return snapshot;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    panic!("never {what}: {:?}\n{:#?}", engine.snapshot().phase, engine.snapshot().log);
}
/// The files are locked as long as an engine lives, so this also proves that nothing of it stays behind.
async fn crash(engine: Arc<Engine>) {
    drop(engine);
    tokio::time::sleep(Duration::from_millis(100)).await;
}

#[tokio::test(start_paused = true)]
async fn a_session_across_restarts_with_real_files() {
    let folder = tempfile::tempdir().unwrap();
    let clock = FakeClock::new();
    let cloud = FakeCloud::new(clock.clone());
    let launcher = FakeLauncher::new(cloud.clone(), clock.clone());
    let world = World { clock, cloud, launcher };
    let ready = |s: &Snapshot| matches!(s.phase, Phase::Ready(_));

    let engine = world.launch(folder.path()).await;
    until(&engine, "Off with offers", |s| {
        matches!(s.phase, Phase::Off { .. }) && !s.market.offers.is_empty()
    })
    .await;
    engine.send(Command::SaveSettings(Settings {
        idle_minutes: 20,
        ..Settings::default()
    }));
    engine.send(Command::Start(None));
    // The program ends while the GPU loads the image, and again when it is on.
    until(&engine, "rented", |s| s.phase.paying()).await;
    let key = engine.icepick_key();
    crash(engine).await;
    let engine = world.launch(folder.path()).await;
    until(&engine, "Ready", ready).await;
    engine.send(Command::SaveSettings(Settings {
        idle_minutes: 90,
        ..Settings::default()
    }));
    tokio::time::sleep(Duration::from_secs(30)).await;
    crash(engine).await;
    let engine = world.launch(folder.path()).await;
    let snapshot = until(&engine, "Ready again", ready).await;
    let Phase::Ready(on) = &snapshot.phase else { panic!("ready") };
    assert_eq!(
        (on.idle_minutes, snapshot.settings.idle_minutes, world.cloud.pods().len()),
        (20, 90, 1)
    );
    assert_eq!(engine.icepick_key(), key);

    engine.send(Command::Stop);
    let last = |s: &Snapshot| match &s.phase {
        Phase::Off { last } => last.clone(),
        _ => None,
    };
    let off = until(&engine, "Off", |s| last(s).is_some()).await;
    let closed = last(&off);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(world.cloud.pods().is_empty());
    crash(engine).await;
    let engine = world.launch(folder.path()).await;
    let snapshot = until(&engine, "Off after a restart", |s| matches!(s.phase, Phase::Off { .. })).await;
    assert_eq!(last(&snapshot), closed);
}
