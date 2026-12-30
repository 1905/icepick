//! The session as the window sees it. Its owner is this program or `icepick serve`, and can change while the window is open.
use async_trait::async_trait;
use futures::{StreamExt, stream::BoxStream};
use icepick_control::{Server, Trouble, connect};
use icepick_engine::SystemClock;
use icepick_model::{Backend, Command, Error, KeyReport, Phase, Provider, Secret, Snapshot, ports::Store};
use icepick_store::Dirs;
use icepick_view::Lost;
use std::{
    pin::pin,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::Duration,
};
use tokio::{
    sync::{Notify, watch},
    time::{sleep, timeout},
};

pub struct Session {
    side: watch::Sender<Side>,
    /// Nobody has the session, and so far this program could not take it.
    lost: watch::Sender<Option<Lost>>,
    /// The user wants another try.
    again: Notify,
    /// The user wants this GPU off. If the owner ends before it is, the next one has to hear it.
    stop: Mutex<Option<Gpu>>,
}
/// Who has the session now.
#[derive(Clone)]
pub struct Side {
    backend: Arc<dyn Backend>,
    /// `None`: another program has the files, or this is a demo.
    own: Option<Arc<Own>>,
}
struct Own {
    store: Arc<dyn Store>,
    /// `icepick` in the terminal talks to it.
    _server: Server,
}
/// The mark of a rented GPU. `None`: it was still being rented.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Gpu(Option<String>);
impl Gpu {
    /// The one that is on, or could be.
    fn of(s: &Snapshot) -> Option<Self> {
        let rental = s.phase.rental().map(|r| r.boot_id.clone());
        (rental.is_some() || matches!(s.phase, Phase::Starting(_))).then_some(Self(rental))
    }
    fn is(&self, other: &Self) -> bool {
        self.0.is_none() || self == other
    }
}

/// Why this program did not get the session.
#[derive(Debug)]
pub struct Refused {
    pub why: String,
    /// Another program has it and does not answer. It can end or answer later, so it makes sense to try again. After any other
    /// reason only the user can change something, and a keychain that asks again and again is no help.
    pub taken: bool,
}

/// Owns the session, or becomes a guest of the program that does. With news for the user.
pub async fn enter(dirs: &Dirs) -> Result<(Side, Option<String>), Refused> {
    let mut why = String::new();
    for _ in 0..12 {
        match icepick_owner::own(dirs.clone(), Arc::new(SystemClock)).await {
            Ok(owned) => {
                let own = Own {
                    store: owned.store,
                    _server: owned.server,
                };
                let side = Side {
                    backend: owned.engine,
                    own: Some(own.into()),
                };
                return Ok((side, owned.news));
            }
            Err(e) => {
                why = e.to_string();
                if !matches!(e, Error::AlreadyRunning(_)) {
                    return Err(Refused { why, taken: false });
                }
            }
        }
        match connect(&icepick_control::socket(&dirs.state)).await {
            Ok(owner) => return Ok((Side::guest(Arc::new(owner)), None)),
            // The owner is on its way, or it has just ended.
            Err(Trouble::NotRunning) => sleep(Duration::from_millis(200)).await,
            Err(e @ Trouble::OtherVersion(_)) => {
                let why = e.to_string();
                return Err(Refused { why, taken: true });
            }
            // Then the lock says more: it names the program.
            Err(Trouble::Silent(_)) => break,
        }
    }
    Err(Refused { why, taken: true })
}
impl Side {
    pub fn guest(backend: Arc<dyn Backend>) -> Self {
        Self { backend, own: None }
    }
}

impl Session {
    pub fn new(side: Side) -> Arc<Self> {
        Arc::new(Self {
            side: watch::Sender::new(side),
            lost: watch::Sender::new(None),
            again: Notify::new(),
            stop: Mutex::default(),
        })
    }
    fn backend(&self) -> Arc<dyn Backend> {
        self.side.borrow().backend.clone()
    }
    fn wish(&self) -> MutexGuard<'_, Option<Gpu>> {
        self.stop.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// The files of the session, if they are ours.
    pub fn store(&self) -> Option<Arc<dyn Store>> {
        self.side.borrow().own.as_ref().map(|own| own.store.clone())
    }
    /// Changes each time when the session gets another owner.
    pub fn owners(&self) -> watch::Receiver<Side> {
        self.side.subscribe()
    }
    /// Changes each time when the session gets lost, or when more is known about it.
    pub fn losses(&self) -> watch::Receiver<Option<Lost>> {
        self.lost.subscribe()
    }
    pub fn lost(&self) -> Option<Lost> {
        self.lost.borrow().clone()
    }
    #[cfg(test)]
    pub fn lose(&self, why: &str) {
        self.lost.send_replace(Some(Lost {
            since: icepick_fakes::now(),
            why: why.into(),
            trying: false,
            stop_waits: false,
        }));
    }
    /// The user wants another try. Without effect while the session has an owner.
    pub fn try_again(&self) {
        self.again.notify_waiters();
    }
    /// The last thing before the program ends: closes the door for the other programs.
    pub fn close(&self) {
        self.side.send_if_modified(|side| {
            side.own = None;
            false
        });
    }
    pub fn change(&self, side: Side) {
        self.side.send_replace(side);
        self.lost.send_replace(None);
    }
    /// A guest waits until the owner ends, and then this program takes its place. The window stays as it is.
    pub async fn keep(self: Arc<Self>, dirs: Dirs) {
        while self.store().is_none() {
            let mut owner = self.backend().updates();
            while owner.next().await.is_some() {}
            tracing::info!("The program that had the session has ended");
            let side = self.next_owner(&dirs).await;
            if let Some(gpu) = self.waiting_stop() {
                tokio::spawn(pass_on_the_stop(side.backend.clone(), gpu));
            }
            self.change(side);
            let role = if self.store().is_some() { "the owner" } else { "a guest" };
            tracing::info!("This window goes on, as {role}");
        }
    }
    async fn next_owner(&self, dirs: &Dirs) -> Side {
        /// So long nobody notices that there was a change.
        const UNSEEN: Duration = Duration::from_secs(2);
        const EVERY: Duration = Duration::from_secs(5);
        let mut lost = Lost {
            since: chrono::Utc::now(),
            why: "Icepick is taking over. If your computer asks for a key, allow it.".into(),
            trying: true,
            stop_waits: false,
        };
        loop {
            let mut entering = pin!(enter(dirs));
            let entered = match timeout(UNSEEN, &mut entering).await {
                Ok(entered) => entered,
                Err(_) => {
                    self.say_lost(&mut lost, true);
                    entering.await
                }
            };
            let refused = match entered {
                Ok((side, _)) => return side,
                Err(refused) => refused,
            };
            if lost.why != refused.why {
                tracing::error!("Nobody has the session: {}", refused.why);
                lost.why = refused.why;
            }
            let again = self.again.notified();
            self.say_lost(&mut lost, false);
            if refused.taken {
                // Nobody has to say anything if the other program ends or answers after all.
                let _ = timeout(EVERY, again).await;
            } else {
                again.await;
            }
        }
    }
    fn say_lost(&self, lost: &mut Lost, trying: bool) {
        lost.trying = trying;
        lost.stop_waits = self.waiting_stop().is_some();
        self.lost.send_replace(Some(lost.clone()));
    }
    /// The GPU that the user wants off, if it could still be on at the last news.
    fn waiting_stop(&self) -> Option<Gpu> {
        let on = Gpu::of(&self.snapshot())?;
        self.wish().as_ref().is_some_and(|wish| wish.is(&on)).then_some(on)
    }
}
/// Until the new owner stops this GPU, or knows that it is off.
async fn pass_on_the_stop(owner: Arc<dyn Backend>, gpu: Gpu) {
    let mut news = owner.updates();
    while let Some(s) = news.next().await {
        match &s.phase {
            Phase::Stopping(_) => return,
            // It looks for the GPU of its note already, and takes the stop for that one.
            Phase::Checking { .. } => owner.send(Command::Stop),
            _ if Gpu::of(&s).is_some_and(|on| gpu.is(&on)) => owner.send(Command::Stop),
            _ => return,
        }
    }
}
#[async_trait]
impl Backend for Session {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.backend().snapshot()
    }
    /// Goes on with the next owner.
    fn updates(&self) -> BoxStream<'static, Arc<Snapshot>> {
        let mut sides = self.side.subscribe();
        let first = sides.borrow_and_update().backend.updates();
        let next = |(mut updates, mut sides): (BoxStream<'static, Arc<Snapshot>>, watch::Receiver<Side>)| async move {
            loop {
                let news = tokio::select! {
                    changed = sides.changed() => {
                        changed.ok()?;
                        None
                    }
                    news = updates.next() => match news {
                        None => {
                            sides.changed().await.ok()?;
                            None
                        }
                        news => news,
                    },
                };
                match news {
                    Some(snapshot) => return Some((snapshot, (updates, sides))),
                    None => updates = sides.borrow_and_update().backend.updates(),
                }
            }
        };
        futures::stream::unfold((first, sides), next).boxed()
    }
    fn send(&self, command: Command) {
        match command {
            Command::Stop => *self.wish() = Gpu::of(&self.snapshot()),
            Command::Start(_) | Command::StartWith(..) | Command::StartOptions { .. } => *self.wish() = None,
            _ => {}
        }
        if self.lost().is_none() {
            return self.backend().send(command);
        }
        if command == Command::Stop {
            // "Stop and quit" says it every second, and only the first time is news.
            self.lost.send_if_modified(|lost| {
                lost.as_mut()
                    .is_some_and(|lost| !std::mem::replace(&mut lost.stop_waits, true))
            });
        } else {
            tracing::warn!("Nobody has the session, so a change was not made");
        }
    }
    async fn test_key(&self, provider: Provider, key: Secret) -> KeyReport {
        self.backend().test_key(provider, key).await
    }
    fn icepick_key(&self) -> Secret {
        self.backend().icepick_key()
    }
}

#[cfg(test)]
mod tests;
