//! While the window is open: looks for a new version at once and then again and again, and loads it.
use crate::{Me, list::List, note::Note, place::Place, running::Here, source::Source};
use icepick_model::{Stage, Stuck, Time, Update, ports::Clock};
use std::{
    fs, io,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokio::sync::{Notify, watch};

/// So soon the window knows that another program of Icepick has ended, or that a setting is another one.
const LOOK: Duration = Duration::from_secs(5);
/// A download that broke off gets a second try at once, and then one with each look for a new version.
const TRIES: u32 = 2;

pub struct Updates {
    me: Me,
    source: Source,
    clock: Arc<dyn Clock>,
    /// The user wants new versions without a question.
    auto: Box<dyn Fn() -> bool + Send + Sync>,
    here: Option<Here>,
    shown: watch::Sender<Option<Update>>,
    /// The user pressed a button.
    pressed: Notify,
    known: Mutex<Option<Known>>,
}
/// The newest version, if it is newer than this one and can be of use here.
#[derive(Clone)]
struct Known {
    list: List,
    /// The file with the list, as it came. `None`: found on the disk, from an earlier look.
    latest: Option<Arc<Vec<u8>>>,
    whole: bool,
    /// Downloads that broke off since the last look.
    broken: u32,
    stuck: Option<Stuck>,
}

impl Updates {
    pub fn new(
        me: Me,
        source: Source,
        clock: Arc<dyn Clock>,
        auto: impl Fn() -> bool + Send + Sync + 'static,
        here: Option<Here>,
    ) -> Arc<Self> {
        Arc::new(Self {
            me,
            source,
            clock,
            auto: Box::new(auto),
            here,
            shown: watch::Sender::new(None),
            pressed: Notify::new(),
            known: Mutex::default(),
        })
    }
    /// What the window shows.
    pub fn news(&self) -> watch::Receiver<Option<Update>> {
        self.shown.subscribe()
    }
    /// The user wants this version, also without automatic updates.
    pub fn install(&self) {
        self.answer(|note, version| note.wanted = Some(version));
        if let Some(known) = &mut *self.lock() {
            known.broken = 0;
        }
        self.pressed.notify_one();
    }
    /// The user has read that Icepick cannot install this version by itself.
    pub fn told(&self) {
        self.answer(|note, version| note.told = Some(version));
        self.pressed.notify_one();
    }
    fn answer(&self, change: impl FnOnce(&mut Note, String)) {
        let Some(update) = self.shown.borrow().clone() else { return };
        let folder = self.me.folder();
        let done = icepick_system::private_folder(&folder);
        if let Err(e) = done.and_then(|()| Note::change(&folder, |note| change(note, update.version))) {
            tracing::warn!("The answer about the new version is not written: {e}");
        }
    }
    /// The version can be installed now, so the window may end for it.
    pub fn can_restart(&self) -> bool {
        self.others().is_empty() && matches!(self.stage(), Some(Stage::Ready { .. }))
    }
    /// The last thing that the window does.
    pub fn restart(&self) {
        self.me.restart();
    }
    fn others(&self) -> Vec<String> {
        self.here.as_ref().map(Here::others).unwrap_or_default()
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Known>> {
        self.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs as long as the window. Trouble is one line in the log.
    pub async fn run(self: Arc<Self>) {
        let me = self.me.clone();
        let stored = tokio::task::spawn_blocking(move || me.ready(&Note::read(&me.folder()))).await;
        if let Ok(Some((list, _))) = stored {
            self.know(list, None);
        }
        let mut last: Option<Time> = None;
        loop {
            let now = self.clock.now();
            // A clock that was set back does not stop this.
            if last.is_none_or(|last| !(0..self.me.edition.looks_every).contains(&(now - last).num_seconds())) {
                last = Some(now);
                self.look().await;
            }
            self.show();
            self.load().await;
            self.show();
            tokio::select! {
                () = self.clock.sleep(LOOK) => {}
                () = self.pressed.notified() => {}
            }
        }
    }
    async fn look(&self) {
        let latest = match self.source.latest().await {
            Ok(latest) => latest,
            Err(why) => return tracing::info!("No news about a new version: {why}"),
        };
        match List::read(&latest, self.me.edition, &self.me.key) {
            Err(e) => tracing::warn!("A new version does not count: {e}"),
            Ok(list) if !self.me.is_newer(&list, &Note::read(&self.me.folder())) => {}
            Ok(list) if list.package(self.me.system).is_none() => {
                tracing::info!("Version {} is not for this system", list.version);
            }
            Ok(list) => self.know(list, Some(latest)),
        }
    }
    fn know(&self, list: List, latest: Option<Vec<u8>>) {
        let mut known = self.lock();
        let same = known.as_ref().filter(|known| known.list == list);
        if same.is_none() {
            tracing::info!("Version {} is out", list.version);
        }
        *known = Some(Known {
            whole: latest.is_none() || same.is_some_and(|known| known.whole),
            list,
            latest: latest.map(Arc::new),
            broken: 0,
            stuck: match Place::of(&self.me.program) {
                Some(place) => place.stuck(),
                None => Some(Stuck::Closed),
            },
        });
    }
    /// The user or the setting wants this version here.
    fn is_wanted(&self, known: &Known, note: &Note) -> bool {
        (self.auto)() || note.wanted == Some(known.list.version.to_string())
    }
    fn stage(&self) -> Option<Stage> {
        let known = self.lock().clone()?;
        let note = Note::read(&self.me.folder());
        let by_hand = !(self.auto)();
        Some(match known.stuck {
            Some(_) if note.told == Some(known.list.version.to_string()) => return None,
            Some(stuck) => Stage::Stuck(stuck),
            None if !self.is_wanted(&known, &note) => Stage::Found { failed: false },
            None if known.whole => Stage::Ready {
                after: self.others().into_iter().next(),
            },
            // Without a question nobody has to know about the download.
            None if !by_hand => return None,
            None if known.broken >= TRIES || known.latest.is_none() => Stage::Found { failed: true },
            None => Stage::Loading,
        })
    }
    fn show(&self) {
        let stage = self.stage();
        let update = self.lock().as_ref().zip(stage).map(|(known, stage)| Update {
            version: known.list.version.to_string(),
            notes: known.list.notes.clone(),
            page: known
                .list
                .package(self.me.system)
                .map(|p| self.source.page(p))
                .unwrap_or_default(),
            stage,
        });
        self.shown.send_if_modified(|shown| {
            let new = *shown != update;
            *shown = update;
            new
        });
    }
    async fn load(&self) {
        loop {
            let Some(known) = self.lock().clone() else { return };
            let wanted = known.stuck.is_none() && self.is_wanted(&known, &Note::read(&self.me.folder()));
            let Some(latest) = known.latest.filter(|_| wanted && !known.whole && known.broken < TRIES) else {
                return;
            };
            let loaded = self.load_now(&known.list, &latest).await;
            // A newer one cannot come in between: `look` and this take turns.
            if let Some(known) = &mut *self.lock() {
                match loaded {
                    Ok(()) => {
                        tracing::info!("Version {} is here. The next start installs it", known.list.version);
                        known.whole = true;
                    }
                    Err(why) => {
                        tracing::info!("Version {} did not arrive: {why}", known.list.version);
                        known.broken += 1;
                    }
                }
            }
        }
    }
    /// First the package and then the list: only both together count at the next start.
    async fn load_now(&self, list: &List, latest: &[u8]) -> Result<(), String> {
        let package = list.package(self.me.system).ok_or("it is not for this system")?;
        let folder = self.me.folder();
        let on_disk = |e: io::Error| format!("the files cannot be written: {e}");
        icepick_system::private_folder(&folder).map_err(on_disk)?;
        self.me.forget_files();
        let part = folder.join("part");
        let done = self.source.load(package, &part).await;
        let keep = |()| {
            icepick_system::rename(&part, &folder.join(&package.name))?;
            fs::write(folder.join("latest.json"), latest)
        };
        done.and_then(|()| keep(()).map_err(on_disk))
            .inspect_err(|_| self.me.forget_files())
    }
}

#[cfg(test)]
mod tests;
