use async_trait::async_trait;
use futures::{StreamExt, stream::BoxStream};
use icepick_model::{Backend, Command, KeyReport, Provider, Secret, Snapshot, Usd};
use std::sync::{Arc, Mutex};
use tokio::sync::watch;

/// Shows a snapshot, writes down commands, does nothing else.
pub struct FakeBackend {
    now: watch::Sender<Arc<Snapshot>>,
    sent: Mutex<Vec<Command>>,
}
impl FakeBackend {
    pub fn new(snapshot: Snapshot) -> Arc<Self> {
        Arc::new(Self {
            now: watch::Sender::new(Arc::new(snapshot)),
            sent: Mutex::default(),
        })
    }
    pub fn set(&self, snapshot: Snapshot) {
        self.now.send_replace(Arc::new(snapshot));
    }
    /// The commands since the last call.
    pub fn sent(&self) -> Vec<Command> {
        std::mem::take(&mut self.sent.lock().unwrap())
    }
}
#[async_trait]
impl Backend for FakeBackend {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.now.borrow().clone()
    }
    fn updates(&self) -> BoxStream<'static, Arc<Snapshot>> {
        let start = (self.now.subscribe(), true);
        futures::stream::unfold(start, |(mut from, first)| async move {
            if !first && from.changed().await.is_err() {
                return None;
            }
            let item = from.borrow_and_update().clone();
            Some((item, (from, false)))
        })
        .boxed()
    }
    fn send(&self, command: Command) {
        self.sent.lock().unwrap().push(command);
    }
    /// `bad` in the key: refused. `slow`: no answer. Anything else works.
    async fn test_key(&self, provider: Provider, key: Secret) -> KeyReport {
        let key = key.expose();
        if key.contains("slow") {
            KeyReport::Silent("no answer after 10 s".into())
        } else if key.contains("bad") || key.len() < 8 {
            KeyReport::Refused
        } else {
            let mine = super::offers()
                .into_iter()
                .filter(|o| o.provider() == provider && o.gpu.runs() && !o.interruptible);
            let prices: Vec<Usd> = mine.map(|o| o.price).collect();
            KeyReport::Works {
                balance: Usd::cents(1922),
                free_5090: prices.len() as u32,
                cheapest: prices.into_iter().min(),
            }
        }
    }
    fn icepick_key(&self) -> Secret {
        Secret::new("sk-demo-icepick_7e4d")
    }
}
