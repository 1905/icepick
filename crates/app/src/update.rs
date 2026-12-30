//! A newer Icepick, from the side of the window. `icepick_update` does the work.
use crate::{args, first, session::Session};
use icepick_engine::SystemClock;
use icepick_model::{Backend, Update};
use icepick_store::Dirs;
use icepick_update::{Ask, Begin, Me, Opened, Source, Trial, Updates};
use icepick_view::update::went_back;
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::watch;

static ON_TRIAL: AtomicBool = AtomicBool::new(false);
/// This version starts for the first time, and the one before waits to see it.
pub fn on_trial() -> bool {
    ON_TRIAL.load(Ordering::Relaxed)
}

/// What this start knows. A package knows itself, everything else does not.
#[derive(Default)]
pub struct Started {
    me: Option<Me>,
    opened: Box<Opened>,
}
/// The window is in another process. `false`: it did not get that far.
pub struct Elsewhere(pub bool);

/// Before everything else: shows the window that is there, or installs a new version that is ready.
pub fn begin(program: Option<PathBuf>, dirs: &Dirs) -> Result<Started, Elsewhere> {
    let me = Me::new(&args::build(), program, &dirs.state);
    let ask = Ask {
        wake: &|| first::wake(&dirs.state),
        auto: &|| icepick_store::settings_now(dirs).auto_update,
        at_rest: &|| icepick_store::at_rest(dirs),
    };
    match icepick_update::begin(me.as_ref(), &dirs.state, &ask) {
        Begin::Open(opened) => {
            ON_TRIAL.store(opened.trial.is_some(), Ordering::Relaxed);
            Ok(Started { me, opened })
        }
        Begin::Leave(fine) => Err(Elsewhere(fine)),
    }
}

/// What the running window has to do with it.
#[derive(Default)]
pub struct Updating {
    updates: Option<Arc<Updates>>,
    news: Option<watch::Receiver<Option<Update>>>,
    trial: Option<Trial>,
    went_back_from: Option<String>,
    /// Others see by this that the window runs, if nobody looks for updates here.
    _here: Option<icepick_update::Here>,
}
impl Updating {
    /// Works on the Tokio runtime of the caller, and looks for a new version at once.
    pub fn new(Started { me, opened }: Started, session: &Arc<Session>) -> Self {
        let Opened {
            here,
            trial,
            went_back_from,
        } = *opened;
        if let Some(from) = &went_back_from {
            tracing::warn!(
                "Version {from} did not start on this computer, so {} is back",
                args::build().version
            );
        }
        let mut updating = Self {
            trial,
            went_back_from,
            ..Self::default()
        };
        match me {
            Some(me) => {
                let source = Source::usual();
                let session = session.clone();
                let auto = move || session.snapshot().settings.auto_update;
                let updates = Updates::new(me, source, Arc::new(SystemClock), auto, here);
                updating.news = Some(updates.news());
                tokio::spawn(updates.clone().run());
                updating.updates = Some(updates);
            }
            None => updating._here = here,
        }
        updating
    }
    pub fn updates(&self) -> Option<Arc<Updates>> {
        self.updates.clone()
    }
    /// The window is there.
    pub fn works(&mut self) {
        if let Some(trial) = self.trial.take() {
            ON_TRIAL.store(false, Ordering::Relaxed);
            trial.works();
        }
    }
    /// Since the last question.
    pub fn has_changed(&mut self) -> bool {
        self.news.as_mut().is_some_and(|news| {
            let changed = news.has_changed().unwrap_or(false);
            news.mark_unchanged();
            changed
        })
    }
    /// For the user, once: the new version did not start.
    pub fn went_back(&mut self) -> Option<(String, String)> {
        let from = self.went_back_from.take()?;
        Some(went_back(&from, args::build().version))
    }
    pub fn can_restart(&self) -> bool {
        self.updates.as_ref().is_some_and(|updates| updates.can_restart())
    }
    /// The last thing that this program does.
    pub fn restart(&self) {
        if let Some(updates) = &self.updates {
            updates.restart();
        }
    }
}
