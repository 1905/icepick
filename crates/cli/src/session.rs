//! The way of every command to the running session.
use crate::{Code, Fail, World, outcome::at_work};
use chrono::TimeDelta;
use futures::StreamExt;
use icepick_control::{Remote, Trouble, connect};
use icepick_model::{Backend, Check, Command, EDITION, Phase, Provider, Secret, Snapshot};
use icepick_view::{Doubt, Now, QuestionView, format::names};
use std::{sync::Arc, time::Duration};
use tokio::time::{sleep, timeout};

/// A launch asks every provider for up to 20 seconds whether a GPU is on, and asks again after 30 if one is silent.
const CHECK: Duration = Duration::from_secs(60);
/// All providers together: each one has 20 seconds.
const MARKET: Duration = Duration::from_secs(30);
/// The owner takes a command at once.
pub(crate) const TAKEN: Duration = Duration::from_secs(5);

pub(crate) struct Session {
    pub remote: Arc<Remote>,
    pub world: World,
}
/// Why a state did not come.
pub(crate) enum Miss {
    Late,
    /// The program that owns the session is gone.
    Ended,
}

/// What to do when a provider does not answer.
const TRY: &str = "Try again in a minute, or check the provider's website.";
/// Off is a fact only when every provider was asked whether a GPU is on.
fn known(s: &Snapshot) -> bool {
    match s.phase {
        Phase::Checking { .. } => false,
        _ => at_work(&s.phase) || s.unsure.iter().all(|u| u.silent),
    }
}

impl Session {
    /// The running Icepick. If there is none, one starts in the background.
    pub async fn open(world: &World) -> Result<Self, Fail> {
        let trouble = |e: Trouble| Fail::new(Code::Failed, e.to_string());
        match connect(&world.socket).await {
            Err(Trouble::NotRunning) => {}
            other => return other.map(|remote| Self::with(remote, world)).map_err(trouble),
        }
        let started = world.owner.start().await;
        if let Ok(Some(news)) = &started {
            world.terminal.news(news);
        }
        // It cannot start twice. If another command was faster, that one listens in a moment.
        let mut tries = if started.is_err() { 30 } else { 1 };
        loop {
            tries -= 1;
            match (connect(&world.socket).await, &started) {
                (Ok(remote), _) => return Ok(Self::with(remote, world)),
                (Err(Trouble::NotRunning), _) if tries > 0 => sleep(Duration::from_millis(100)).await,
                (Err(Trouble::NotRunning), Err(why)) => return Err(Fail::new(Code::Failed, why)),
                (Err(e), _) => return Err(trouble(e)),
            }
        }
    }
    fn with(remote: Remote, world: &World) -> Self {
        Self {
            remote: Arc::new(remote),
            world: world.clone(),
        }
    }
    pub fn now(&self) -> Now {
        Now {
            at: self.world.clock.now(),
            zone: self.world.zone,
        }
    }
    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.remote.snapshot()
    }
    pub async fn until(&self, limit: Duration, test: impl Fn(&Snapshot) -> bool) -> Result<Arc<Snapshot>, Miss> {
        let mut updates = self.remote.updates();
        let found = async {
            while let Some(snapshot) = updates.next().await {
                if test(&snapshot) {
                    return Ok(snapshot);
                }
            }
            Err(Miss::Ended)
        };
        timeout(limit, found).await.unwrap_or(Err(Miss::Late))
    }
    /// After a launch Icepick first looks for a GPU of an earlier session.
    pub async fn checked(&self) -> Result<Arc<Snapshot>, Fail> {
        self.until(CHECK, known).await.map_err(|miss| match miss {
            Miss::Ended => self.lost(),
            Miss::Late => {
                let open: Vec<Provider> = self.snapshot().unsure.iter().map(|u| u.provider).collect();
                let text = format!(
                    "No reply from {} yet, so an earlier GPU may still be on. Try again in a minute.",
                    names(&open)
                );
                Fail::new(Code::MayCost, text)
            }
        })
    }
    /// Like [`Session::checked`], but whoever did not answer is asked once more. Fails if a GPU may be on that nobody knows about.
    pub async fn certain(&self) -> Result<Arc<Snapshot>, Fail> {
        let s = self.checked().await?;
        if at_work(&s.phase) || s.unsure.is_empty() {
            return Ok(s);
        }
        self.remote.send(Command::Refresh(None));
        let _ = self.until(TAKEN, |s| s.unsure.iter().any(|u| !u.silent)).await;
        let _ = self.until(MARKET, known).await;
        let s = self.snapshot();
        match Doubt::of(&s) {
            Some(doubt) if !at_work(&s.phase) => Err(Fail::new(
                Code::MayCost,
                format!("No known GPU is on, but {}. {TRY}", doubt.sentence()),
            )),
            _ => Ok(s),
        }
    }
    /// The question that the window asks too. `yes`: the user has answered it already.
    pub async fn confirm(&self, ask: &QuestionView, yes: bool) -> Result<(), Fail> {
        let (terminal, words) = (&self.world.terminal, format!("{} {}", ask.title, ask.text));
        if yes {
            Ok(())
        } else if !terminal.live() {
            let text = format!("{words} Non-interactive terminal; pass --yes to confirm.");
            Err(Fail::new(Code::WrongUse, text))
        } else if terminal.yes(&words).await {
            Ok(())
        } else {
            Err(Fail::at(&self.snapshot(), "Nothing changed."))
        }
    }
    /// The offers of now. Providers that do not answer are missing in them.
    pub async fn market(&self) -> Arc<Snapshot> {
        let market = &self.snapshot().market;
        let old = market.at.is_none_or(|at| self.now().at - at > TimeDelta::seconds(60));
        if old && market.asking.is_empty() {
            self.remote.send(Command::Refresh(None));
            let _ = self.until(TAKEN, |s| !s.market.asking.is_empty()).await;
        }
        let _ = self.until(MARKET, |s| s.market.asking.is_empty()).await;
        self.snapshot()
    }
    /// The program that owns the session ended before the command was done.
    pub fn lost(&self) -> Fail {
        let s = self.snapshot();
        let text = if s.may_cost() {
            format!(
                "Background session exited. A GPU may still be on and cost money. Run \"{} status\".",
                EDITION.id
            )
        } else {
            "Background session exited. Try again.".into()
        };
        Fail::at(&s, text)
    }
    /// Connected accounts with balances resolved where providers answered.
    pub async fn accounts(&self) -> Arc<Snapshot> {
        let _ = self
            .until(MARKET, |s| {
                s.accounts.iter().all(|a| !matches!(a.check, Check::Never | Check::Asking))
            })
            .await;
        self.snapshot()
    }
    /// The key that tools use for the model.
    pub async fn key(&self) -> Result<Secret, Fail> {
        let remote = self.remote.clone();
        let key = tokio::task::spawn_blocking(move || remote.icepick_key())
            .await
            .unwrap_or_default();
        if key.is_empty() { Err(self.lost()) } else { Ok(key) }
    }
    pub fn last_log_line(&self) -> String {
        self.snapshot().log.last().map(|line| line.text.clone()).unwrap_or_default()
    }
}
