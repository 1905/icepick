//! Runs a session: asks providers, rents one GPU, follows it, and gives it back.
//!
//! [`Engine`] is the door. Behind it one task owns the state. The state is a plain value that takes events and returns effects,
//! so it never waits: a stop counts at once, in every phase. What an effect needs from the world comes through `icepick_model::ports`.

mod clock;
mod follow;
mod give_back;
mod limits;
mod market;
mod message;
mod others;
mod rent;
mod run;
mod seen;
mod state;
mod words;
mod worker;

pub use clock::SystemClock;

use async_trait::async_trait;
use futures::{StreamExt, stream::BoxStream};
use icepick_model::{
    Backend, Command, KeyReport, Provider, Secret, Snapshot,
    ports::{Clock, Error, Launcher, Providers, Result, Store, Tools, Vault},
};
use state::Saved;
use std::{collections::BTreeMap, sync::Arc};
use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
};
use worker::{Worker, within};

/// The world that the engine works with.
pub struct Parts {
    pub providers: Arc<dyn Providers>,
    pub launcher: Arc<dyn Launcher>,
    pub vault: Arc<dyn Vault>,
    pub store: Arc<dyn Store>,
    pub tools: Arc<dyn Tools>,
    pub clock: Arc<dyn Clock>,
}

/// Dropping it closes the connection and stops the work here. A GPU that is on stays on, and the next start finds it.
pub struct Engine {
    commands: mpsc::UnboundedSender<Command>,
    shown: watch::Receiver<Arc<Snapshot>>,
    key: watch::Receiver<Secret>,
    parts: Arc<Parts>,
    runtime: Handle,
}

impl Engine {
    /// Reads settings and keys, then works on the Tokio runtime of the caller. Fails only if these cannot be read.
    pub async fn start(parts: Parts) -> Result<Arc<Self>> {
        let parts = Arc::new(parts);
        let (mut keys, mut apis) = (vec![], BTreeMap::new());
        for provider in Provider::ALL {
            if let Some(key) = parts.vault.provider_key(provider).await? {
                keys.push((provider, key.tail()));
                apis.insert(provider, parts.providers.open(provider, &key));
            }
        }
        // Not readable is not the same as nothing: the state asks the providers in both cases and says so.
        let running = parts.store.running().await;
        let running_key = match &running {
            Ok(Some(rental)) => parts.launcher.icepick_key(&rental.boot_id).await,
            _ => None,
        };
        let saved = Saved {
            settings: parts.store.settings().await?,
            running,
            running_key,
            last: parts.store.last().await.unwrap_or_default(),
            history: parts.store.history().await,
            keys,
            icepick_key: parts.vault.icepick_key().await?,
        };
        let worker = Worker::new(parts.clone(), saved, apis);
        let (shown, key) = worker.watch();
        let (commands, inbox) = mpsc::unbounded_channel();
        tokio::spawn(worker.run(inbox));
        Ok(Arc::new(Self {
            commands,
            shown,
            key,
            parts,
            runtime: Handle::current(),
        }))
    }
}

#[async_trait]
impl Backend for Engine {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.shown.borrow().clone()
    }
    fn updates(&self) -> BoxStream<'static, Arc<Snapshot>> {
        let mut shown = self.shown.clone();
        shown.mark_changed();
        let next = |mut shown: watch::Receiver<Arc<Snapshot>>| async move {
            shown.changed().await.ok()?;
            let snapshot = shown.borrow_and_update().clone();
            Some((snapshot, shown))
        };
        futures::stream::unfold(shown, next).boxed()
    }
    fn send(&self, command: Command) {
        // Fails only while the program ends.
        let _ = self.commands.send(command);
    }
    async fn test_key(&self, provider: Provider, key: Secret) -> KeyReport {
        let api = self.parts.providers.open(provider, &key);
        // The caller may live in another runtime, where our timers and sockets do not work.
        let work = self
            .runtime
            .spawn(async move { tokio::try_join!(within(limits::ASK, api.balance()), within(limits::ASK, api.offers())) });
        match work.await {
            Ok(Ok((balance, offers))) => {
                let usable = offers.iter().filter(|o| o.gpu.runs() && !o.interruptible);
                let prices: Vec<_> = usable.map(|o| o.price).collect();
                KeyReport::Works {
                    balance,
                    free_5090: prices.len() as u32,
                    cheapest: prices.into_iter().min(),
                }
            }
            Ok(Err(Error::Refused)) => KeyReport::Refused,
            Ok(Err(e)) => KeyReport::Silent(e.to_string()),
            Err(_) => KeyReport::Silent("the test was interrupted".into()),
        }
    }
    fn icepick_key(&self) -> Secret {
        self.key.borrow().clone()
    }
}
