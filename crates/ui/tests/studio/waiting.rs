use async_trait::async_trait;
use futures::{channel::oneshot, stream::BoxStream};
use icepick_fakes::FakeBackend;
use icepick_model::{Backend, Command, KeyReport, Provider, Secret, Snapshot};
use std::sync::{Arc, Mutex};

/// A [`FakeBackend`] that answers the test of a key only when it is told to.
pub struct Waiting {
    pub fake: Arc<FakeBackend>,
    asked: Mutex<Vec<(Provider, Secret, oneshot::Sender<()>)>>,
}
impl Waiting {
    pub fn new(snapshot: Snapshot) -> Arc<Self> {
        Arc::new(Self {
            fake: FakeBackend::new(snapshot),
            asked: Mutex::default(),
        })
    }
    /// The keys that wait for an answer.
    pub fn asked(&self) -> Vec<(Provider, String)> {
        let asked = self.asked.lock().unwrap();
        asked.iter().map(|(p, key, _)| (*p, key.expose().to_owned())).collect()
    }
    /// Answers the oldest one, as the fake would.
    pub fn answer(&self) {
        let (_, _, waiting) = self.asked.lock().unwrap().remove(0);
        // Nobody may be there any more.
        waiting.send(()).ok();
    }
}
#[async_trait]
impl Backend for Waiting {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.fake.snapshot()
    }
    fn updates(&self) -> BoxStream<'static, Arc<Snapshot>> {
        self.fake.updates()
    }
    fn send(&self, command: Command) {
        self.fake.send(command);
    }
    async fn test_key(&self, provider: Provider, key: Secret) -> KeyReport {
        let (answer, wait) = oneshot::channel();
        self.asked.lock().unwrap().push((provider, key.clone(), answer));
        wait.await.unwrap();
        self.fake.test_key(provider, key).await
    }
    fn icepick_key(&self) -> Secret {
        self.fake.icepick_key()
    }
}
