//! `--demo`: the real engine and the real window over stand-ins. There is no way from here to a provider or to the network, and
//! none to the files of the user: a session knows only `icepick-fakes`.
use crate::{
    session::{Session, Side},
    world::World,
};
use futures::channel::oneshot;
use icepick_engine::{Engine, Parts};
use icepick_fakes::{
    FakeBackend, FakeClock, FakeCloud, FakeLauncher, FakeProviders, MemoryStore, MemoryTools, MemoryVault, scenes,
};
use icepick_model::{Backend, Phase, Provider, ports::Clock};
use icepick_store::Dirs;
use std::{path::PathBuf, sync::Arc, time::Duration};

/// A start of three minutes takes less than half a minute.
const SPEED: u32 = 8;

/// One state of the window, standing still. The error names the states that there are.
pub fn scene(name: &str) -> Result<World, String> {
    let Some(snapshot) = scenes::get(name) else {
        let names: Vec<_> = scenes::all().iter().map(|s| s.name).collect();
        return Err(format!("There is no state \"{name}\". These are there: {}", names.join(", ")));
    };
    Ok(World {
        session: Session::new(Side::guest(FakeBackend::new(snapshot))),
        now: Arc::new(icepick_fakes::now),
        files: None,
        news: None,
    })
}

/// A whole session that costs nothing.
pub async fn session() -> Result<World, String> {
    let (tell, told) = oneshot::channel();
    // Only a runtime with one thread can have a clock of its own.
    let thread = std::thread::Builder::new().name("demo".into()).spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build();
        let run = async {
            // Fails only if the program ends already.
            let _ = tell.send(play().await);
            pace().await
        };
        match runtime {
            Ok(runtime) => runtime.block_on(run),
            Err(e) => tracing::error!("The demo cannot start: {e}"),
        }
    });
    thread.map_err(|e| e.to_string())?;
    told.await.map_err(|_| "The demo ended by itself.".to_owned())?
}
async fn play() -> Result<World, String> {
    let clock = FakeClock::new();
    let cloud = FakeCloud::new(clock.clone());
    let launcher = FakeLauncher::new(cloud.clone(), clock.clone());
    let engine = Engine::start(Parts {
        providers: Arc::new(FakeProviders(cloud)),
        launcher: launcher.clone(),
        vault: MemoryVault::with(&Provider::ALL),
        store: Arc::new(MemoryStore::default()),
        tools: Arc::new(MemoryTools::default()),
        clock: clock.clone(),
    });
    let engine = engine.await.map_err(|e| e.to_string())?;
    tokio::spawn(work(engine.clone(), launcher, clock.clone()));
    let runtime = tokio::runtime::Handle::current();
    Ok(World {
        session: Session::new(Side::guest(engine)),
        now: Arc::new(move || {
            // The clock belongs to the runtime of the demo, and the window asks from outside.
            let _inside = runtime.enter();
            clock.now()
        }),
        files: None,
        news: None,
    })
}
/// `icepick serve`, but over stand-ins: it has the lock and the socket in this folder and nothing else. Ends when it is killed.
pub fn owner(state: PathBuf) -> Result<(), String> {
    let world = futures::executor::block_on(session())?;
    let dirs = Dirs {
        config: state.join("stand-ins"),
        state: state.clone(),
        opencode: None,
        opencode_state: None,
    };
    let _lock = icepick_store::open(dirs).map_err(|e| e.to_string())?;
    let runtime = crate::world::runtime().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        let server = icepick_control::serve(world.session, &icepick_control::socket(&state));
        let _server = server.map_err(|e| e.to_string())?;
        std::future::pending().await
    })
}
/// A tool that asks the model something now and then.
async fn work(engine: Arc<Engine>, launcher: Arc<FakeLauncher>, clock: Arc<FakeClock>) {
    loop {
        clock.sleep(Duration::from_secs(20)).await;
        if matches!(engine.snapshot().phase, Phase::Ready(_)) {
            launcher.work(true);
            clock.sleep(Duration::from_secs(45)).await;
            launcher.work(false);
        }
    }
}
/// Pushes the clock on, faster than the one on the wall. Tokio jumps ahead by itself only when nothing runs, and here always
/// something does: the sleep beside the runtime.
async fn pace() {
    loop {
        let start = std::time::Instant::now();
        let step = tokio::task::spawn_blocking(|| std::thread::sleep(Duration::from_millis(50)));
        if step.await.is_err() {
            return;
        }
        tokio::time::advance(start.elapsed() * SPEED).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icepick_model::Command;

    #[test]
    fn every_state_has_a_still_picture() {
        for s in scenes::all() {
            let world = scene(s.name).unwrap();
            assert_eq!(*world.session.snapshot(), s.snapshot);
            assert!(world.files.is_none());
        }
        let Err(text) = scene("redy") else { panic!("no error") };
        assert!(text.contains("\"redy\"") && text.contains("starting-download"), "{text}");
    }
    #[test]
    fn a_demo_rents_only_made_up_machines_in_fast_time() {
        let world = futures::executor::block_on(session()).unwrap();
        assert!(world.files.is_none());
        let (start, begin) = (std::time::Instant::now(), (world.now)());
        let mut sent = false;
        loop {
            match &world.session.snapshot().phase {
                Phase::Starting(s) if s.rental.as_ref().is_some_and(|r| !r.pod.is_empty()) => {
                    assert_eq!(s.rental.as_ref().unwrap().pod, format!("{}-pod-1", s.offer.provider().key()));
                    break;
                }
                Phase::Off { .. } if !sent && !world.session.snapshot().market.offers.is_empty() => {
                    world.session.send(Command::Start(None));
                    sent = true;
                }
                _ => {}
            }
            assert!(start.elapsed() < Duration::from_secs(20), "the demo does not start");
            std::thread::sleep(Duration::from_millis(20));
        }
        let (real, demo) = (start.elapsed().as_secs_f64(), ((world.now)() - begin).as_seconds_f64());
        assert!((5.0..11.0).contains(&(demo / real)), "{demo} s in {real} s");
    }
}
