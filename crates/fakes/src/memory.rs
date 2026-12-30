//! Keys, files and other programs, kept in memory. They outlive an engine, so a test can start a second one on the same files.
use async_trait::async_trait;
use icepick_model::{
    Ai, Closed, Provider, Rental, Secret, Settings,
    ports::{Error, Result, Store, Tools, Vault},
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
};

/// Keys of made-up accounts.
#[derive(Default)]
pub struct MemoryVault {
    keys: Mutex<BTreeMap<Provider, Secret>>,
    made: Mutex<u32>,
}
impl MemoryVault {
    pub fn with(providers: &[Provider]) -> Arc<Self> {
        let key = |p: &Provider| (*p, Secret::new(format!("key-of-{}-a1b2", p.key())));
        Arc::new(Self {
            keys: Mutex::new(providers.iter().map(key).collect()),
            made: Mutex::default(),
        })
    }
}
#[async_trait]
impl Vault for MemoryVault {
    async fn provider_key(&self, provider: Provider) -> Result<Option<Secret>> {
        Ok(self.keys.lock().unwrap().get(&provider).cloned())
    }
    async fn set_provider_key(&self, provider: Provider, key: Option<Secret>) -> Result<()> {
        let mut keys = self.keys.lock().unwrap();
        match key {
            Some(key) => keys.insert(provider, key),
            None => keys.remove(&provider),
        };
        Ok(())
    }
    async fn icepick_key(&self) -> Result<Secret> {
        Ok(Secret::new(format!("sk-fake-icepick-{:04}", *self.made.lock().unwrap())))
    }
    async fn new_icepick_key(&self) -> Result<Secret> {
        *self.made.lock().unwrap() += 1;
        self.icepick_key().await
    }
}

/// The files of the user.
#[derive(Default)]
pub struct MemoryStore(Mutex<Files>);
#[derive(Clone, Default)]
pub struct Files {
    pub settings: Settings,
    pub running: Option<Rental>,
    pub history: Vec<Closed>,
    /// Every write fails with this.
    pub full: Option<Error>,
    /// `running` cannot be read, until it is written again.
    pub broken: bool,
}
impl MemoryStore {
    pub fn files(&self) -> Files {
        self.0.lock().unwrap().clone()
    }
    pub fn edit(&self, change: impl FnOnce(&mut Files)) {
        change(&mut self.0.lock().unwrap());
    }
    fn write(&self, change: impl FnOnce(&mut Files)) -> Result<()> {
        let mut files = self.0.lock().unwrap();
        if let Some(e) = &files.full {
            return Err(e.clone());
        }
        change(&mut files);
        Ok(())
    }
}
#[async_trait]
impl Store for MemoryStore {
    async fn settings(&self) -> Result<Settings> {
        Ok(self.files().settings)
    }
    async fn save_settings(&self, settings: &Settings) -> Result<()> {
        self.write(|f| f.settings = settings.clone())
    }
    async fn running(&self) -> Result<Option<Rental>> {
        let files = self.files();
        if files.broken {
            Err(Error::Other("running.json is damaged".into()))
        } else {
            Ok(files.running)
        }
    }
    async fn set_running(&self, rental: Option<&Rental>) -> Result<()> {
        self.write(|f| (f.running, f.broken) = (rental.cloned(), false))
    }
    async fn last(&self) -> Result<Option<Closed>> {
        Ok(self.files().history.last().cloned())
    }
    async fn history(&self) -> Result<Vec<Closed>> {
        let mut all = self.files().history;
        Ok(all.split_off(all.len().saturating_sub(Closed::KEPT)))
    }
    async fn add_closed(&self, closed: &Closed) -> Result<()> {
        self.write(|f| f.history.push(closed.clone()))
    }
}

/// Writes down what OpenCode would get: address, end of the key, context, default or not. And for which model, and if it opens with ours.
#[derive(Default)]
pub struct MemoryTools {
    written: Mutex<Vec<(String, String, u32, bool)>>,
    models: Mutex<Vec<Ai>>,
    defaults: Mutex<Vec<bool>>,
    setups: Mutex<Vec<(String, bool)>>,
}
impl MemoryTools {
    pub fn written(&self) -> Vec<(String, String, u32, bool)> {
        self.written.lock().unwrap().clone()
    }
    pub fn models(&self) -> Vec<Ai> {
        self.models.lock().unwrap().clone()
    }
    /// Each time that somebody said it: `true` for our model, `false` for that of the user.
    pub fn defaults(&self) -> Vec<bool> {
        self.defaults.lock().unwrap().clone()
    }
    /// `(opencode_name, create_dir)` recorded on each `opencode` call.
    pub fn setups(&self) -> Vec<(String, bool)> {
        self.setups.lock().unwrap().clone()
    }
}
#[async_trait]
impl Tools for MemoryTools {
    async fn opencode(
        &self,
        address: &str,
        key: &Secret,
        (ai, context): (Ai, u32),
        as_default: bool,
        name: &str,
        create_dir: bool,
    ) -> Result<Option<PathBuf>> {
        self.models.lock().unwrap().push(ai);
        self.written
            .lock()
            .unwrap()
            .push((address.into(), key.tail(), context, as_default));
        self.defaults.lock().unwrap().push(as_default);
        self.setups.lock().unwrap().push((name.into(), create_dir));
        Ok(Some("opencode.json".into()))
    }
    async fn opencode_back(&self) -> Result<()> {
        self.defaults.lock().unwrap().push(false);
        Ok(())
    }
}
