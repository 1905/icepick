//! Before the window opens: installs a version that is ready, tries it, and puts the old one back if it does not start.
//!
//! The old program changes the files, starts the new one and waits until that one says in the [`Note`] that its window is there. If the new
//! one ends before, the old files come back and the old program goes on. So it never matters what is wrong with the new one.
use crate::{
    Me,
    list::{List, Package, is_newer},
    note::{Change, Note, Step},
    place::{self, Place},
    running::{Gate, Here, enter},
    source::hex,
};
use ring::digest::{Context, SHA256};
use std::{
    fs::{self, File},
    io::{self, ErrorKind, Read},
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

/// Says to the program that starts what it is for. A promise between versions, like the [`Note`].
const WORD: &str = "ICEPICK_UPDATE";
/// The window of before ends now, and wanted this.
const RESTART: &str = "restart";
/// A new version, and somebody watches whether it starts.
const TRIAL: &str = "trial";

const WINDOW: &str = "icepick-app";
const INSTALLS: &str = "icepick-app that installs a new version";
/// So often a version may break off in the middle, for example without space on the disk.
const TRIES: u32 = 3;
const LONGEST_START: Duration = Duration::from_secs(120);

/// What the start wants to know.
pub struct Ask<'a> {
    /// Shows the window of an Icepick that runs already. `false`: there is none.
    pub wake: &'a dyn Fn() -> bool,
    /// The user wants new versions without a question.
    pub auto: &'a dyn Fn() -> bool,
    /// No GPU is on that this computer knows of, and nobody has the session.
    pub at_rest: &'a dyn Fn() -> bool,
}
pub enum Begin {
    /// The window opens now.
    Open(Box<Opened>),
    /// Another process has the window. `false`: there is none, and the terminal knows why.
    Leave(bool),
}
#[derive(Default)]
pub struct Opened {
    /// Others see by this that the window runs. `None`: the state folder cannot be used.
    pub here: Option<Here>,
    /// Only for a new version that starts for the first time.
    pub trial: Option<Trial>,
    /// The version that did not start.
    pub went_back_from: Option<String>,
}

pub fn begin(me: Option<&Me>, state: &Path, ask: &Ask) -> Begin {
    let role = std::env::var(WORD).unwrap_or_default();
    begin_as(&role, me, state, ask)
}
fn begin_as(role: &str, me: Option<&Me>, state: &Path, ask: &Ask) -> Begin {
    const SOON: Duration = Duration::from_secs(1);
    const AFTER_THE_OLD_WINDOW: Duration = Duration::from_secs(20);
    if role == TRIAL {
        return Begin::Open(Box::new(Opened {
            here: just_enter(state),
            trial: me.map(|me| Trial(me.clone())),
            ..Opened::default()
        }));
    }
    let restarts = role == RESTART;
    if !restarts && (ask.wake)() {
        return Begin::Leave(true);
    }
    let patience = if restarts { AFTER_THE_OLD_WINDOW } else { SOON };
    let gate = match Gate::close(state, patience) {
        Ok(gate) => gate,
        // Somebody installs a new version at this moment, and its window will be there soon.
        Err(e) if e.kind() == ErrorKind::TimedOut => return after_another(me, state, ask),
        Err(_) => return Begin::Open(Box::default()),
    };
    let begun = Instant::now();
    let mut others = gate.others();
    // The window of before needs a moment to end.
    while restarts && !(others.is_empty() && (ask.at_rest)()) && begun.elapsed() < patience {
        thread::sleep(Duration::from_millis(50));
        others = gate.others();
    }
    let mut opened = Box::<Opened>::default();
    if others.iter().any(|name| name == INSTALLS) {
        drop(gate);
        return after_another(me, state, ask);
    }
    if let Some(me) = me.filter(|_| others.is_empty()) {
        let clean = match me.clean_up() {
            Found::Nothing => true,
            Found::Rest => false,
            Found::WentBackFrom(version) => {
                opened.went_back_from = Some(version);
                true
            }
            Found::OnTrial(change) => return me.watch(change, gate),
        };
        let note = Note::read(&me.folder());
        if clean
            && let Some((list, package)) = me.ready(&note)
            && (restarts || note.wanted == Some(list.version.to_string()) || (ask.auto)())
            && (ask.at_rest)()
            && let Some(change) = me.install(note, &list, &package)
        {
            return me.watch(change, gate);
        }
    }
    opened.here = gate.enter(WINDOW).ok();
    Begin::Open(opened)
}
fn just_enter(state: &Path) -> Option<Here> {
    enter(state, WINDOW, Duration::from_secs(60)).ok().map(|(here, _)| here)
}
/// Another process installs a new version. Its window counts as this one.
fn after_another(me: Option<&Me>, state: &Path, ask: &Ask) -> Begin {
    let begun = Instant::now();
    while begun.elapsed() < Duration::from_secs(20) {
        if (ask.wake)() {
            return Begin::Leave(true);
        }
        thread::sleep(Duration::from_millis(100));
    }
    // The files can be new ones now, so this process is too old for them.
    if let Some(me) = me
        && enter(state, WINDOW, Duration::from_secs(60)).is_ok()
        && Command::new(&me.program).spawn().is_ok()
    {
        return Begin::Leave(true);
    }
    Begin::Open(Box::new(Opened {
        here: just_enter(state),
        ..Opened::default()
    }))
}

/// What an earlier start has left behind.
enum Found {
    Nothing,
    /// Old files that cannot be moved or deleted now. Another version has to wait until that works.
    Rest,
    WentBackFrom(String),
    OnTrial(Change),
}
impl Me {
    pub(crate) fn folder(&self) -> PathBuf {
        self.state.join("update")
    }
    /// Only while no other Icepick runs.
    fn clean_up(&self) -> Found {
        let folder = self.folder();
        let mut note = Note::read(&folder);
        let own = self.version.to_string();
        let found = match std::mem::take(&mut note.step) {
            Step::Rest => return Found::Nothing,
            Step::Works(change) => {
                if !place::drop_old(&change.pieces) {
                    return Found::Rest;
                }
                Found::Nothing
            }
            Step::Back(change) => Found::WentBackFrom(change.to),
            // The computer went off in the middle, or somebody ended the program that watched.
            Step::Moving(change) | Step::Trying(change) if change.to == own => {
                place::after_a_crash(&change.pieces, true);
                note.step = Step::Trying(change.clone());
                Found::OnTrial(change)
            }
            step @ (Step::Moving(_) | Step::Trying(_)) => {
                let tried = matches!(step, Step::Trying(_));
                let (Step::Moving(change) | Step::Trying(change)) = step else {
                    return Found::Nothing;
                };
                place::after_a_crash(&change.pieces, false);
                if change.from == own {
                    if let Err(e) = place::put_back(&change.pieces) {
                        tracing::error!("The files of version {own} are not all back: {e}");
                        return Found::Rest;
                    }
                } else {
                    // Somebody has put another version there by hand.
                    place::drop_new(&change.pieces);
                    place::drop_old(&change.pieces);
                }
                if tried && change.from == own {
                    note.failed = Some(change.to.clone());
                    Found::WentBackFrom(change.to)
                } else {
                    Found::Nothing
                }
            }
        };
        if let Err(e) = note.write(&folder) {
            tracing::warn!("The note about a new version is not written: {e}");
        }
        found
    }
    /// The version that waits for this start, if everything about it is right: signature, version, system, size and checksum. All of it is
    /// looked at again, because days can lie between the download and this.
    pub(crate) fn ready(&self, note: &Note) -> Option<(List, PathBuf)> {
        let folder = self.folder();
        let file = fs::read(folder.join("latest.json")).ok()?;
        let list = List::read(&file, self.edition, &self.key)
            .inspect_err(|e| tracing::warn!("{e}"))
            .ok();
        let good = list.filter(|list| self.is_newer(list, note));
        let found = good.and_then(|list| {
            let package = list.package(self.system)?;
            let path = folder.join(&package.name);
            is_whole(&path, package).then_some((list, path))
        });
        if found.is_none() {
            // Installed already, or of no use.
            self.forget_files();
        }
        found
    }
    pub(crate) fn is_newer(&self, list: &List, note: &Note) -> bool {
        is_newer(self.edition, &list.version, &self.version) && note.failed != Some(list.version.to_string())
    }
    /// Everything but the note.
    pub(crate) fn forget_files(&self) {
        for entry in fs::read_dir(self.folder()).into_iter().flatten().flatten() {
            if entry.file_name() != "note.json" {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
    /// The new files are in their place. `None`: nothing has changed, and the log says why.
    fn install(&self, mut note: Note, list: &List, package: &Path) -> Option<Change> {
        let (folder, version) = (self.folder(), list.version.to_string());
        let place = Place::of(&self.program).filter(|place| place.stuck().is_none())?;
        note.begun += 1;
        if note.begun > TRIES {
            tracing::warn!("Version {version} could not be installed {TRIES} times. Icepick waits for the next one");
            (note.begun, note.failed) = (0, Some(version));
            let _ = note.write(&folder);
            return None;
        }
        self.change_files(&mut note, &place, package, version.clone())
            .inspect_err(|e| tracing::warn!("Version {version} is not installed: {e}"))
            .ok()
    }
    /// After an error everything is as before.
    fn change_files(&self, note: &mut Note, place: &Place, package: &Path, to: String) -> io::Result<Change> {
        let folder = self.folder();
        note.write(&folder)?;
        let change = Change {
            from: self.version.to_string(),
            to,
            pieces: place.unpack(package)?,
        };
        let mut step = |step: Step| {
            note.step = step;
            note.write(&folder)
        };
        let moved = step(Step::Moving(change.clone()))
            .and_then(|()| place::swap(&change.pieces))
            .and_then(|()| step(Step::Trying(change.clone())));
        if let Err(e) = moved {
            if let Err(e) = place::put_back(&change.pieces).and_then(|()| step(Step::Rest)) {
                // The note still says that files moved. The next start puts them back.
                tracing::error!("The files of version {} are not all back: {e}", change.from);
            }
            return Err(e);
        }
        Ok(change)
    }

    /// Starts the new version and waits until it has a window, or has ended.
    fn watch(&self, change: Change, gate: Gate) -> Begin {
        let Some(place) = Place::of(&self.program) else {
            return Begin::Open(Box::default());
        };
        tracing::info!("Version {} starts for the first time", change.to);
        // The new one and whoever else starts now see that somebody is at work here.
        let here = gate.enter(INSTALLS);
        drop(gate);
        if self.starts(&place.window()) {
            return Begin::Leave(true);
        }
        tracing::warn!("Version {} did not start", change.to);
        drop(here);
        self.go_back(change)
    }
    fn starts(&self, window: &Path) -> bool {
        // Only what the new version has written is a yes.
        let works = || Note::look(&self.folder()).is_some_and(|note| matches!(note.step, Step::Works(_) | Step::Rest));
        let begun = Instant::now();
        // A virus scanner can hold a new file for a moment.
        let mut new = loop {
            match Command::new(window).env(WORD, TRIAL).spawn() {
                Ok(new) => break new,
                Err(_) if begun.elapsed() < Duration::from_secs(2) => thread::sleep(Duration::from_millis(100)),
                Err(e) => {
                    tracing::warn!("It cannot be started: {e}");
                    return false;
                }
            }
        };
        loop {
            let ended = !matches!(new.try_wait(), Ok(None));
            if works() {
                return true;
            }
            if ended {
                return false;
            }
            if begun.elapsed() > LONGEST_START {
                let _ = new.kill();
                let _ = new.wait();
                return false;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }
    fn go_back(&self, change: Change) -> Begin {
        let wait = Duration::from_secs(20);
        let begun = Instant::now();
        let gate = Gate::close(&self.state, wait).ok().filter(|gate| {
            while !gate.others().is_empty() {
                if begun.elapsed() > wait {
                    return false;
                }
                thread::sleep(Duration::from_millis(50));
            }
            true
        });
        let mut opened = Box::new(Opened {
            went_back_from: Some(change.to.clone()),
            ..Opened::default()
        });
        let Some(gate) = gate else {
            // Somebody works with the new files. The next start tries once more, and goes back then.
            opened.here = just_enter(&self.state);
            return Begin::Open(opened);
        };
        let old_runs = change.from == self.version.to_string();
        let done = place::put_back(&change.pieces).and_then(|()| {
            Note::change(&self.folder(), |note| {
                (note.failed, note.wanted, note.begun) = (Some(change.to.clone()), None, 0);
                note.step = if old_runs { Step::Rest } else { Step::Back(change.clone()) };
            })
        });
        if let Err(e) = done {
            tracing::error!("The files of version {} are not all back: {e}", change.from);
        }
        self.forget_files();
        if !old_runs {
            drop(gate);
            return Begin::Leave(Command::new(&self.program).env_remove(WORD).spawn().is_ok());
        }
        opened.here = gate.enter(WINDOW).ok();
        Begin::Open(opened)
    }

    /// The last thing that the window does: the program starts again and installs what is ready.
    pub fn restart(&self) {
        if let Err(e) = Command::new(&self.program).env(WORD, RESTART).spawn() {
            tracing::error!("Icepick cannot start again: {e}");
        }
    }
}
fn is_whole(path: &Path, package: &Package) -> bool {
    let sum = || -> io::Result<String> {
        let (mut file, mut sum) = (File::open(path)?, Context::new(&SHA256));
        if file.metadata()?.len() != package.size {
            return Err(ErrorKind::InvalidData.into());
        }
        let mut part = vec![0; 1 << 16];
        loop {
            match file.read(&mut part)? {
                0 => return Ok(hex(sum)),
                n => sum.update(&part[..n]),
            }
        }
    };
    sum().is_ok_and(|sum| sum == package.sha256)
}

/// This is a new version, and somebody waits for a sign that it works.
pub struct Trial(Me);
impl Trial {
    /// The window is there. From now on there is no way back, and the old files go.
    pub fn works(self) {
        let folder = self.0.folder();
        let mut note = Note::read(&folder);
        let Step::Trying(change) = note.step else { return };
        tracing::info!("Icepick {} has taken the place of {}", change.to, change.from);
        note = Note {
            told: note.told,
            step: Step::Works(change.clone()),
            ..Note::default()
        };
        if let Err(e) = note.write(&folder) {
            tracing::error!("The new version cannot say that it works: {e}");
            return;
        }
        self.0.forget_files();
        // On Windows the old program can only go when it has ended. If it takes longer, the next start does it.
        thread::spawn(move || {
            for _ in 0..20 {
                thread::sleep(Duration::from_millis(500));
                if place::drop_old(&change.pieces) {
                    let _ = Note::change(&folder, |note| note.step = Step::Rest);
                    return;
                }
            }
        });
    }
}

// With shell scripts.
#[cfg(all(test, unix))]
mod tests;
