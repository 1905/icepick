//! One session over the stand-ins, in fast time: `cargo run -p icepick-engine --example session`.
//! The first GPU is busy with the work of somebody else, so the best pick takes a second one.
use futures::StreamExt;
use icepick_engine::{Engine, Parts};
use icepick_fakes::{FakeClock, FakeCloud, FakeLauncher, FakeProviders, MemoryStore, MemoryTools, MemoryVault, cloud::Health};
use icepick_model::{Backend, Command, Phase, Provider, Snapshot, Time, ports::Clock};
use std::{sync::Arc, time::Duration};

#[tokio::main(flavor = "current_thread", start_paused = true)]
async fn main() -> icepick_model::Result<()> {
    let clock = FakeClock::new();
    let cloud = FakeCloud::new(clock.clone());
    cloud.everywhere(|site| site.machines = [Health::Busy].into());
    let launcher = FakeLauncher::new(cloud.clone(), clock.clone());
    let engine = Engine::start(Parts {
        providers: Arc::new(FakeProviders(cloud.clone())),
        launcher: launcher.clone(),
        vault: MemoryVault::with(&Provider::ALL),
        store: Arc::new(MemoryStore::default()),
        tools: Arc::new(MemoryTools::default()),
        clock: clock.clone(),
    })
    .await?;

    let (user, tool) = (engine.clone(), launcher.clone());
    tokio::spawn(async move {
        clock.sleep(Duration::from_secs(3)).await;
        user.send(Command::Start(None));
        clock.sleep(Duration::from_secs(420)).await;
        tool.work(true);
        clock.sleep(Duration::from_secs(60)).await;
        tool.work(false);
        clock.sleep(Duration::from_secs(20)).await;
        user.send(Command::Stop);
    });

    let (mut updates, mut last, start) = (engine.updates(), String::new(), icepick_fakes::now());
    while let Some(snapshot) = updates.next().await {
        let words = words(&snapshot);
        if words != last {
            println!("{:>4} s  {words}", seconds(start, &snapshot));
            last = words;
        }
        if matches!(snapshot.phase, Phase::Off { last: Some(_) }) && snapshot.market.asking.is_empty() {
            break;
        }
    }
    println!("\nLog");
    let snapshot = engine.snapshot();
    snapshot
        .log
        .iter()
        .for_each(|l| println!("{:>4} s  {}", (l.at - start).num_seconds(), l.text));
    println!("\nGPUs left at the providers: {}", cloud.pods().len());
    Ok(())
}
/// The newest moment that the snapshot knows.
fn seconds(start: Time, s: &Snapshot) -> i64 {
    let shown = match &s.phase {
        Phase::Starting(s) => Some(s.heard),
        Phase::Ready(r) => r.samples.last().map(|s| s.at),
        Phase::Stopping(s) => Some(s.since),
        Phase::Off { last } => last.as_ref().map(|l| l.ended),
        _ => None,
    };
    shown.map_or(0, |at| (at - start).num_seconds())
}
fn words(s: &Snapshot) -> String {
    match &s.phase {
        Phase::Checking { asked, .. } => format!(
            "Checking, {} of {} answered",
            asked.iter().filter(|a| a.1).count(),
            asked.len()
        ),
        Phase::Setup => "Setup".into(),
        Phase::Off { last: None } => format!("Off, {} offers", s.market.offers.len()),
        Phase::Off { last: Some(l) } => format!("Off, {} spent in {} s", l.spent, l.seconds),
        Phase::Starting(s) => {
            let cost = if s.rental.is_some() { "costs money" } else { "free" };
            format!(
                "Starting, GPU {}, {}, {cost}. {}",
                s.attempt,
                s.step.label(),
                s.note.as_deref().unwrap_or_default()
            )
        }
        Phase::Ready(r) => format!("Ready, {}", if r.idle_since.is_some() { "idle" } else { "writing" }),
        Phase::Stopping(s) => format!("Stopping, {:?}", s.step),
        Phase::Failed(f) => format!("Failed, {:?}", f.why),
    }
}
