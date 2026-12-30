//! The whole program over the real engine and a real socket. Only the world is a stand-in: providers, machines, files, keyboard.
//! Time is paused, so a start of three minutes takes a moment.
#![allow(dead_code, clippy::unwrap_used)]
use async_trait::async_trait;
use chrono::FixedOffset;
use clap::Parser;
use icepick_cli::{Args, Code, Owner, Terminal, World, run};
use icepick_control::Server;
use icepick_engine::{Engine, Parts};
use icepick_fakes::{FakeClock, FakeCloud, FakeLauncher, FakeProviders, MemoryStore, MemoryTools, MemoryVault};
use icepick_model::{Backend, Phase, Provider, Secret, Snapshot, Time};
use icepick_store::Dirs;
use std::{
    collections::VecDeque,
    io,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tempfile::TempDir;
use tokio::sync::Notify;

/// The program that owns the session. A command starts it when it needs one.
pub struct House {
    folder: TempDir,
    pub clock: Arc<FakeClock>,
    pub cloud: Arc<FakeCloud>,
    pub launcher: Arc<FakeLauncher>,
    pub vault: Arc<MemoryVault>,
    pub store: Arc<MemoryStore>,
    pub news: Mutex<Option<String>>,
    pub refuses: Mutex<Option<String>>,
    pub starts: Mutex<u32>,
    on: Mutex<Option<(Arc<Engine>, Server)>>,
}
#[async_trait]
impl Owner for House {
    async fn start(&self) -> Result<Option<String>, String> {
        if let Some(why) = self.refuses.lock().unwrap().clone() {
            return Err(why);
        }
        // Like the lock of the session.
        if self.is_on() {
            return Err("Icepick is already running: icepick, process 1.".into());
        }
        let parts = Parts {
            providers: Arc::new(FakeProviders(self.cloud.clone())),
            launcher: self.launcher.clone(),
            vault: self.vault.clone(),
            store: self.store.clone(),
            tools: Arc::new(MemoryTools::default()),
            clock: self.clock.clone(),
        };
        let engine = Engine::start(parts).await.unwrap();
        let server = icepick_control::serve(engine.clone(), &self.socket()).unwrap();
        *self.on.lock().unwrap() = Some((engine, server));
        *self.starts.lock().unwrap() += 1;
        Ok(self.news.lock().unwrap().take())
    }
}
impl House {
    fn socket(&self) -> PathBuf {
        icepick_control::socket(self.folder.path())
    }
    fn is_on(&self) -> bool {
        self.on.lock().unwrap().is_some()
    }
}

pub struct Stage(pub Arc<House>);
impl std::ops::Deref for Stage {
    type Target = House;
    fn deref(&self) -> &House {
        &self.0
    }
}
impl Stage {
    pub fn new() -> Self {
        Self::with(&Provider::ALL)
    }
    pub fn with(providers: &[Provider]) -> Self {
        let clock = FakeClock::new();
        clock.moves_to(makassar());
        let cloud = FakeCloud::new(clock.clone());
        Self(Arc::new(House {
            folder: tempfile::tempdir().unwrap(),
            launcher: FakeLauncher::new(cloud.clone(), clock.clone()),
            vault: MemoryVault::with(providers),
            store: Arc::default(),
            news: Mutex::default(),
            refuses: Mutex::default(),
            starts: Mutex::default(),
            on: Mutex::default(),
            clock,
            cloud,
        }))
    }
    pub fn dirs(&self) -> Dirs {
        Dirs {
            config: self.folder.path().join("config"),
            state: self.folder.path().join("state"),
            opencode: Some(self.folder.path().join("opencode")),
            opencode_state: Some(self.folder.path().join("opencode-state")),
        }
    }
    pub fn world(&self, desk: &Arc<Desk>, json: bool) -> World {
        World {
            socket: self.socket(),
            dirs: self.dirs(),
            clock: self.clock.clone(),
            zone: |_: Time| makassar(),
            terminal: desk.clone(),
            owner: self.0.clone(),
            json,
        }
    }
    /// A script or an agent: nobody can answer.
    pub async fn run(&self, line: &str) -> Ran {
        self.run_at(&Desk::script(), line).await
    }
    /// `line` is what stands after `icepick`. A word may have no spaces.
    pub async fn run_at(&self, desk: &Arc<Desk>, line: &str) -> Ran {
        let words: Vec<&str> = line.split_whitespace().collect();
        self.run_args_at(desk, &words).await
    }
    /// Like [`Stage::run`], preserving arguments that contain spaces or are empty.
    pub async fn run_args(&self, args: &[&str]) -> Ran {
        self.run_args_at(&Desk::script(), args).await
    }
    pub async fn run_args_at(&self, desk: &Arc<Desk>, words: &[&str]) -> Ran {
        let args = match Args::try_parse_from(["icepick"].into_iter().chain(words.iter().copied())) {
            Ok(args) => args,
            Err(e) => panic!("icepick {}: {e}", words.join(" ")),
        };
        let code = run(args, &self.world(desk, words.contains(&"--json"))).await;
        Ran {
            code,
            out: std::mem::take(&mut desk.out.lock().unwrap()),
            err: std::mem::take(&mut desk.err.lock().unwrap()),
        }
    }
    /// The program ends without a word, as after a crash.
    pub async fn crash(&self) {
        drop(self.on.lock().unwrap().take());
        self.pass(Duration::from_millis(10)).await;
    }
    pub async fn pass(&self, time: Duration) {
        tokio::time::sleep(time).await;
    }
    pub fn now(&self) -> Arc<Snapshot> {
        self.on.lock().unwrap().as_ref().expect("a running session").0.snapshot()
    }
    pub async fn until(&self, what: &str, test: impl Fn(&Phase) -> bool) {
        for _ in 0..6000 {
            if self.is_on() && test(&self.now().phase) {
                return;
            }
            self.pass(Duration::from_millis(100)).await;
        }
        panic!("never {what}: {:?}", self.now().phase);
    }
    /// The engine and its socket, for tests of the owner itself.
    pub fn owner(&self) -> (Arc<Engine>, Server) {
        self.on.lock().unwrap().take().unwrap()
    }
    pub fn rented(&self) -> u32 {
        Provider::ALL.iter().map(|p| self.cloud.at(*p, |s| s.rented)).sum()
    }
    /// Machines that cost money and are not being deleted.
    pub fn paid(&self) -> usize {
        self.cloud.pods().iter().filter(|p| !p.deleting).count()
    }
}

fn makassar() -> FixedOffset {
    FixedOffset::east_opt(8 * 3600).unwrap()
}

#[derive(Debug)]
pub struct Ran {
    pub code: Code,
    pub out: String,
    pub err: String,
}
impl Ran {
    #[track_caller]
    pub fn ends(self, code: Code) -> Self {
        assert_eq!(self.code, code, "{self:#?}");
        self
    }
    pub fn json(&self) -> serde_json::Value {
        assert_eq!(self.out.trim().lines().count(), 1, "one line: {}", self.out);
        serde_json::from_str(&self.out).unwrap()
    }
}

/// The keyboard and the screen.
#[derive(Default)]
pub struct Desk {
    live: bool,
    pub out: Mutex<String>,
    pub err: Mutex<String>,
    /// For the next questions. `None`: the user does not answer.
    pub answers: Mutex<VecDeque<Option<bool>>>,
    /// How long the user thinks about each one.
    pub thinks: Duration,
    pub typed: Mutex<String>,
    pub asked: Notify,
    pub ctrl_c: Notify,
}
impl Desk {
    pub fn script() -> Arc<Self> {
        Arc::default()
    }
    pub fn user(answers: &[Option<bool>]) -> Arc<Self> {
        Self::slow_user(Duration::ZERO, answers)
    }
    pub fn slow_user(thinks: Duration, answers: &[Option<bool>]) -> Arc<Self> {
        Arc::new(Self {
            live: true,
            thinks,
            answers: Mutex::new(answers.iter().copied().collect()),
            ..Self::default()
        })
    }
    pub fn typing(key: &str) -> Arc<Self> {
        Arc::new(Self {
            typed: Mutex::new(key.into()),
            ..Self::default()
        })
    }
}
#[async_trait]
impl Terminal for Desk {
    fn live(&self) -> bool {
        self.live
    }
    fn result(&self, text: &str) {
        *self.out.lock().unwrap() += &format!("{text}\n");
    }
    fn news(&self, text: &str) {
        *self.err.lock().unwrap() += &format!("{text}\n");
    }
    fn step(&self, line: &str) {
        assert!(self.live && !line.contains('\n'));
        *self.err.lock().unwrap() += &format!("\r{line}");
    }
    async fn yes(&self, question: &str) -> bool {
        assert!(self.live, "nobody can answer: {question}");
        self.news(&format!("? {question}"));
        self.asked.notify_one();
        tokio::time::sleep(self.thinks).await;
        let answer = self.answers.lock().unwrap().pop_front().expect(question);
        match answer {
            Some(answer) => answer,
            None => std::future::pending().await,
        }
    }
    async fn secret(&self, _: &str) -> io::Result<Secret> {
        Ok(Secret::new(self.typed.lock().unwrap().clone()))
    }
    async fn interrupted(&self) {
        self.ctrl_c.notified().await;
    }
}
