//! Which programs of Icepick run now. Each one has a file in the state folder, and holds it as long as it lives: also after a crash
//! the system lets it go. Files of Icepick change only while nobody else has one.
use icepick_system::{private, private_folder};
use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, ErrorKind},
    path::{Path, PathBuf},
    thread::sleep,
    time::{Duration, Instant},
};

const FOLDER: &str = "programs";
const GATE: &str = "gate";

/// This program runs, until this is dropped.
pub struct Here {
    folder: PathBuf,
    /// `4242 icepick mcp`
    name: String,
    _file: File,
}
/// While somebody has it, no program of Icepick starts.
#[cfg(any(test, feature = "updater"))]
pub struct Gate {
    folder: PathBuf,
    _file: File,
}

fn gate(state: &Path) -> io::Result<(PathBuf, File)> {
    private_folder(state)?;
    let folder = state.join(FOLDER);
    private_folder(&folder)?;
    let file = private(OpenOptions::new().write(true).create(true).truncate(false)).open(folder.join(GATE))?;
    Ok((folder, file))
}
/// Tries until it works or the time is over.
fn patiently(patience: Duration, mut lock: impl FnMut() -> Result<(), TryLockError>) -> io::Result<()> {
    let begun = Instant::now();
    loop {
        match lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::Error(e)) => return Err(e),
            Err(TryLockError::WouldBlock) if begun.elapsed() < patience => sleep(Duration::from_millis(20)),
            Err(TryLockError::WouldBlock) => return Err(ErrorKind::TimedOut.into()),
        }
    }
}

/// Every program of Icepick begins with this. `true`: it had to wait, so its own file may be another one now, and it has to start again.
pub fn enter(state: &Path, name: &str, patience: Duration) -> io::Result<(Here, bool)> {
    let (folder, file) = gate(state)?;
    let waited = matches!(file.try_lock_shared(), Err(TryLockError::WouldBlock));
    if waited {
        patiently(patience, || file.try_lock_shared())?;
    }
    Here::new(folder, name).map(|here| (here, waited))
}
impl Here {
    fn new(folder: PathBuf, name: &str) -> io::Result<Self> {
        let name = format!("{} {name}", std::process::id());
        let file = private(OpenOptions::new().write(true).create(true).truncate(true)).open(folder.join(&name))?;
        file.lock()?;
        Ok(Self {
            folder,
            name,
            _file: file,
        })
    }
    /// The names of the other programs of Icepick that run now.
    #[cfg(any(test, feature = "updater"))]
    pub fn others(&self) -> Vec<String> {
        alive(&self.folder, Some(&self.name), false)
    }
}
impl Drop for Here {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.folder.join(&self.name));
    }
}
#[cfg(any(test, feature = "updater"))]
impl Gate {
    pub fn close(state: &Path, patience: Duration) -> io::Result<Self> {
        let (folder, file) = gate(state)?;
        patiently(patience, || file.try_lock())?;
        Ok(Self { folder, _file: file })
    }
    /// The names of the programs that run, but for this one. What a crash has left behind is swept away.
    pub fn others(&self) -> Vec<String> {
        let own = format!("{} ", std::process::id());
        alive(&self.folder, Some(&own), true)
    }
    /// This program counts from now on, although nobody may start.
    pub fn enter(&self, name: &str) -> io::Result<Here> {
        Here::new(self.folder.clone(), name)
    }
}
/// `own` is the beginning of the names that do not count. Only behind a closed gate nobody is about to lock a new file.
#[cfg(any(test, feature = "updater"))]
fn alive(folder: &Path, own: Option<&str>, sweep: bool) -> Vec<String> {
    let mut found = vec![];
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some((_, program)) = name.split_once(' ') else { continue };
        if own.is_some_and(|own| name.starts_with(own)) {
            continue;
        }
        // Shared, so that two who look at the same moment do not take each other for a program.
        let held = File::open(entry.path()).is_ok_and(|file| matches!(file.try_lock_shared(), Err(TryLockError::WouldBlock)));
        if held {
            found.push(program.to_owned());
        } else if sweep {
            let _ = fs::remove_file(entry.path());
        }
    }
    found.sort();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: Duration = Duration::ZERO;
    /// Another process with this number, as far as the files say.
    fn another(state: &Path, name: &str) -> File {
        let path = state.join(FOLDER).join(name);
        let file = File::create(path).unwrap();
        file.lock().unwrap();
        file
    }
    #[test]
    fn everybody_who_runs_is_seen() {
        let dir = tempfile::tempdir().unwrap();
        let (here, waited) = enter(dir.path(), "icepick-app", NOW).unwrap();
        assert!(!waited && here.others().is_empty());
        let mcp = another(dir.path(), "1 icepick mcp");
        let serve = another(dir.path(), "2 icepick serve");
        assert_eq!(here.others(), ["icepick mcp", "icepick serve"]);
        // The window can look while others start: it sweeps nothing away.
        drop(mcp);
        assert_eq!(here.others(), ["icepick serve"]);
        assert!(dir.path().join(FOLDER).join("1 icepick mcp").exists());
        let gate = Gate::close(dir.path(), NOW).unwrap();
        assert_eq!(gate.others(), ["icepick serve"]);
        assert!(!dir.path().join(FOLDER).join("1 icepick mcp").exists());
        drop(serve);
        assert!(gate.others().is_empty());
        let own = here.name.clone();
        drop(here);
        assert!(!dir.path().join(FOLDER).join(own).exists());
    }
    #[test]
    fn nobody_starts_behind_a_closed_gate() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Gate::close(dir.path(), NOW).unwrap();
        let late = |patience| enter(dir.path(), "icepick", patience);
        assert_eq!(late(Duration::from_millis(50)).err().unwrap().kind(), ErrorKind::TimedOut);
        assert!(Gate::close(dir.path(), NOW).is_err());
        std::thread::scope(|scope| {
            let (say, comes) = std::sync::mpsc::channel();
            let waits = scope.spawn(move || {
                say.send(()).unwrap();
                late(Duration::from_secs(20)).unwrap().1
            });
            comes.recv().unwrap();
            sleep(Duration::from_millis(300));
            drop(gate);
            assert!(waits.join().unwrap(), "it has to know that it waited");
        });
        assert!(!late(NOW).unwrap().1);
    }
}
