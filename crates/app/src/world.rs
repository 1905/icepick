//! What the window works with: the real session, or stand-ins.
use crate::{
    args, first, log,
    session::{Session, enter},
    update::{Started, Updating},
};
use futures::channel::mpsc;
use icepick_model::{Closed, Time, ports::Store};
use icepick_store::Dirs;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokio::runtime::Runtime;

pub struct World {
    pub session: Arc<Session>,
    pub now: Arc<dyn Fn() -> Time + Send + Sync>,
    /// `None` in a demo: it reads and writes nothing on this computer.
    pub files: Option<Files>,
    /// For the user, once.
    pub news: Option<String>,
}
/// What only the real program has.
pub struct Files {
    pub state: PathBuf,
    /// Somebody started Icepick once more.
    pub rings: mpsc::UnboundedReceiver<()>,
    pub updating: Updating,
}

/// `started` stays there after an error, for the next try.
pub async fn real(dirs: Dirs, started: Arc<Mutex<Option<Started>>>) -> Result<World, String> {
    let state = dirs.state.clone();
    // Before anything that takes time: a second start in between must find this one.
    let rings = first::listen(&state);
    let (side, news) = enter(&dirs).await.map_err(|refused| refused.why)?;
    log::keep_in(&state);
    tracing::info!("{} starts", args::version());
    let rings = rings.unwrap_or_else(|e| {
        tracing::warn!("A second start cannot show this window: {e}");
        mpsc::unbounded().1
    });
    news.iter().for_each(|news| tracing::info!("{news}"));
    let session = Session::new(side);
    if session.store().is_none() {
        tracing::info!("Another program has the session, for example `icepick serve`. This window shows it.");
    }
    tokio::spawn(session.clone().keep(dirs));
    let started = started.lock().unwrap_or_else(PoisonError::into_inner).take();
    let updating = Updating::new(started.unwrap_or_default(), &session);
    Ok(World {
        session,
        now: Arc::new(chrono::Utc::now),
        files: Some(Files { state, rings, updating }),
        news,
    })
}
pub fn runtime() -> std::io::Result<Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
}

/// The engine writes its notes a moment after it says that the GPU is gone. Ending the program earlier would lose what the
/// session cost, so this waits until both notes are there. Not for ever: the money has stopped already.
pub async fn notes_written(store: Arc<dyn Store>, last: Option<Closed>) {
    let written = async {
        while store.running().await != Ok(None) || (last.is_some() && store.last().await.ok() != Some(last.clone())) {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    };
    if tokio::time::timeout(Duration::from_secs(3), written).await.is_err() {
        tracing::warn!("The notes about the last session are not complete");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icepick_fakes::{MemoryStore, now, scenes};
    use icepick_model::{Provider, Usd};

    fn closed() -> Closed {
        Closed {
            provider: Provider::Lium,
            spent: Usd::cents(146),
            seconds: 8342,
            ended: now(),
            at_most: false,
            gpu: Some("RTX 5090".into()),
            ai: None,
            place: None,
            written: 0,
            read: 0,
            reason: None,
            boot_id: None,
        }
    }
    #[tokio::test(start_paused = true)]
    async fn the_program_waits_until_the_cost_of_the_session_is_saved() {
        let store = Arc::new(MemoryStore::default());
        store.edit(|f| f.running = Some(scenes::rental(8342)));
        let waiting = tokio::spawn(notes_written(store.clone(), Some(closed())));
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!waiting.is_finished());
        store.edit(|f| f.running = None);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!waiting.is_finished(), "the history is not written yet");
        store.edit(|f| f.history.push(closed()));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(waiting.is_finished());
    }
    #[tokio::test(start_paused = true)]
    async fn a_full_disk_does_not_keep_the_program_open() {
        let store = Arc::new(MemoryStore::default());
        store.edit(|f| f.running = Some(scenes::rental(8342)));
        let start = tokio::time::Instant::now();
        notes_written(store, Some(closed())).await;
        assert!(start.elapsed() <= Duration::from_secs(4));
    }
    #[tokio::test]
    async fn a_folder_that_cannot_be_used_gives_a_text() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("file"), "").unwrap();
        let dirs = Dirs {
            config: dir.path().join("file/config"),
            state: dir.path().join("file/state"),
            opencode: None,
            opencode_state: None,
        };
        let Err(text) = real(dirs, Arc::default()).await else {
            panic!("no error")
        };
        assert!(text.contains("cannot use the folder"), "{text}");
    }
}
