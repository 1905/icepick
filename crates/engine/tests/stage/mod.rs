//! An engine on stand-ins, with paused time. Every wait checks the truths about money.
#![allow(dead_code, clippy::unwrap_used)]
use icepick_engine::{Engine, Parts};
use icepick_fakes::{FakeClock, FakeCloud, FakeLauncher, FakeProviders, MemoryStore, MemoryTools, MemoryVault, cloud::FakePod};
use icepick_model::{Backend, Command, Failed, Failure, Offer, OfferId, Phase, Provider, Snapshot, ports::Clock};
use std::{collections::BTreeSet, sync::Arc, time::Duration};

pub struct Stage {
    pub clock: Arc<FakeClock>,
    pub cloud: Arc<FakeCloud>,
    pub launcher: Arc<FakeLauncher>,
    pub vault: Arc<MemoryVault>,
    pub store: Arc<MemoryStore>,
    pub tools: Arc<MemoryTools>,
    /// The user said that these are gone.
    pub forgotten: BTreeSet<String>,
    engine: Option<Arc<Engine>>,
}
impl Stage {
    /// All three providers are connected, the engine does not run yet.
    pub fn dark() -> Self {
        Self::with(&Provider::ALL)
    }
    pub fn with(providers: &[Provider]) -> Self {
        let clock = FakeClock::new();
        let cloud = FakeCloud::new(clock.clone());
        Self {
            launcher: FakeLauncher::new(cloud.clone(), clock.clone()),
            vault: MemoryVault::with(providers),
            store: Arc::default(),
            tools: Arc::default(),
            forgotten: BTreeSet::new(),
            engine: None,
            clock,
            cloud,
        }
    }
    /// The engine is Off and knows the market.
    pub async fn off() -> Self {
        let mut stage = Self::dark();
        stage.launch().await;
        stage
            .until("Off with offers", 30, |s| is_off(&s.phase) && s.market.asking.is_empty())
            .await;
        stage
    }
    /// The best pick is Ready.
    pub async fn ready() -> Self {
        let stage = Self::off().await;
        stage.send(Command::Start(None));
        stage.until("Ready", 200, |s| is_ready(&s.phase)).await;
        stage
    }
    pub async fn launch(&mut self) {
        let parts = Parts {
            providers: Arc::new(FakeProviders(self.cloud.clone())),
            launcher: self.launcher.clone(),
            vault: self.vault.clone(),
            store: self.store.clone(),
            tools: self.tools.clone(),
            clock: self.clock.clone(),
        };
        self.engine = Some(Engine::start(parts).await.unwrap());
    }
    /// The program ends without a word, as after a crash.
    pub async fn crash(&mut self) {
        self.engine = None;
        tokio::time::sleep(Duration::from_millis(1)).await;
        self.cloud.new_program();
    }
    pub fn engine(&self) -> Arc<Engine> {
        self.engine.clone().unwrap()
    }
    pub fn send(&self, command: Command) {
        self.engine().send(command);
    }
    pub fn now(&self) -> Arc<Snapshot> {
        self.engine().snapshot()
    }
    pub fn log(&self) -> String {
        self.now()
            .log
            .iter()
            .map(|l| format!("{} {}\n", l.at.format("%H:%M:%S"), l.text))
            .collect()
    }
    pub fn cheapest(&self, provider: Provider) -> Offer {
        let offers = self.now().market.offers.clone();
        let usable = |o: &&Offer| o.provider() == provider && o.gpu.name == "RTX 5090" && !o.interruptible;
        offers.iter().filter(usable).min_by_key(|o| o.price).unwrap().clone()
    }

    /// Waits at most this long. Between two looks a fifth of a second passes.
    pub async fn until(&self, what: &str, seconds: u64, test: impl Fn(&Snapshot) -> bool) -> Arc<Snapshot> {
        for _ in 0..seconds * 5 {
            let snapshot = self.now();
            if test(&snapshot) {
                return snapshot;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
            self.check();
        }
        panic!(
            "not in {seconds} s: {what}\nphase: {:?}\npods: {:#?}\n{}",
            self.now().phase,
            self.cloud.pods(),
            self.log()
        );
    }
    pub async fn pass(&self, seconds: u64) {
        for _ in 0..seconds * 5 {
            tokio::time::sleep(Duration::from_millis(200)).await;
            self.check();
        }
    }
    /// The same with fewer looks.
    pub async fn pass_fast(&self, seconds: u64) {
        for _ in 0..seconds {
            tokio::time::sleep(Duration::from_secs(1)).await;
            self.check();
        }
    }
    pub async fn pass_moment(&self) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    pub fn rented(&self) -> u32 {
        Provider::ALL.iter().map(|p| self.cloud.at(*p, |s| s.rented)).sum()
    }
    /// Time without an engine.
    pub async fn pass_dark(&self, seconds: u64) {
        tokio::time::sleep(Duration::from_secs(seconds)).await;
    }
    /// The user says that this GPU is gone. Nobody can check it.
    pub fn forget(&mut self) {
        if let Phase::Failed(Failed {
            why,
            rental: Some(rental),
            ..
        }) = &self.now().phase
            && (*why == Failure::OtherAccount || self.cloud.pods().iter().any(|p| p.renamed && p.pod.id == rental.pod))
        {
            self.forgotten.insert(rental.boot_id.clone());
        }
        self.send(Command::Forget);
    }
    /// All GPUs that cost money, except those that the user has given up on.
    fn paid(&self) -> Vec<FakePod> {
        let paid = |p: &FakePod| !p.deleting && !self.forgotten.contains(&p.pod.boot_id);
        self.cloud.pods().into_iter().filter(paid).collect()
    }
    pub fn check(&self) {
        self.check_ours();
        self.check_others();
    }
    /// At most one GPU of ours costs money without being deleted. Nobody is told that nothing costs money while one does, and
    /// before every connected provider has said so after the last rent request.
    fn check_ours(&self) {
        let (mut paid, snapshot) = (self.paid(), self.now());
        paid.retain(|p| !p.foreign);
        assert!(paid.len() <= 1, "{} GPUs\n{paid:#?}\n{}", paid.len(), self.log());
        if snapshot.may_cost() {
            return;
        }
        let phase = &snapshot.phase;
        assert!(paid.is_empty(), "nobody knows about {paid:?} in {phase:?}\n{}", self.log());
        for account in &snapshot.accounts {
            let said = self.cloud.at(account.provider, |s| s.said_none);
            let last = self.cloud.last_rent();
            assert!(
                said.is_some() && said >= last,
                "{phase:?} is a guess: {} said so at {said:?}, the last rent request was at {last:?}\n{}",
                account.provider,
                self.log()
            );
        }
    }
    /// A second GPU is only possible at a provider that did not tell this program about it. The window shows each one that it was
    /// told about, and names every provider that did not answer.
    fn check_others(&self) {
        let snapshot = self.now();
        let wrong: Vec<_> = self
            .cloud
            .wrong_rents()
            .into_iter()
            .filter(|id| !self.forgotten.contains(id))
            .collect();
        assert!(wrong.is_empty(), "rented although these were on: {wrong:?}\n{}", self.log());
        let shown = |id: &str| {
            snapshot
                .phase
                .rental()
                .into_iter()
                .chain(&snapshot.others)
                .any(|r| r.boot_id == id)
        };
        // The answer needs a moment to the window.
        let now = self.clock.now() - chrono::TimeDelta::milliseconds(20);
        for pod in self.paid().iter().filter(|p| !shown(&p.pod.boot_id)) {
            let provider = pod.offer.provider();
            let answered = self.cloud.at(provider, |s| s.answered[usize::from(pod.other)]);
            let told = answered.is_some_and(|at| pod.listed_from <= at && at < now);
            let in_doubt = snapshot.unsure.iter().any(|u| u.provider == provider);
            assert!(
                !told || in_doubt,
                "the window hides {pod:?}: {:?}\n{}",
                snapshot.phase,
                self.log()
            );
        }
    }
    /// Off, nothing rented, nothing written down, no line open.
    pub async fn ends(&self, seconds: u64) -> Arc<Snapshot> {
        let snapshot = self.until("Off", seconds, |s| is_off(&s.phase) && !s.may_cost()).await;
        self.pass(1).await;
        // What another computer rents after the last question, nobody here can know.
        let paid: Vec<_> = self.paid().into_iter().filter(|p| !p.foreign).collect();
        assert!(paid.is_empty(), "{paid:?}\n{}", self.log());
        assert_eq!(self.store.files().running, None);
        assert_eq!(self.launcher.lines().0, 0, "{}", self.log());
        snapshot
    }
}

pub fn is_off(p: &Phase) -> bool {
    matches!(p, Phase::Off { .. })
}
pub fn is_ready(p: &Phase) -> bool {
    matches!(p, Phase::Ready(_))
}
/// The provider has named the pod.
pub fn is_rented(p: &Phase) -> bool {
    matches!(p, Phase::Starting(s) if s.rental.as_ref().is_some_and(|r| !r.pod.is_empty()))
}
pub fn is_stopping(p: &Phase) -> bool {
    matches!(p, Phase::Stopping(_))
}
pub fn failure(p: &Phase) -> Option<&Failure> {
    match p {
        Phase::Failed(f) => Some(&f.why),
        _ => None,
    }
}
/// Failed, and nothing is rented.
pub fn failed_free(p: &Phase) -> bool {
    matches!(p, Phase::Failed(Failed { rental: None, .. }))
}
pub fn pick(offer: &Offer) -> Command {
    Command::Start(Some(offer.id.clone()))
}
pub fn unknown(provider: Provider) -> Command {
    Command::Start(Some(OfferId {
        provider,
        reference: "unknown".into(),
    }))
}
