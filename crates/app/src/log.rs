//! The log file. It has no secrets: keys are never written on purpose, and everything that looks like one is cut on its way.
use std::{
    fmt,
    fs::{self, OpenOptions},
    io::{self, Write},
    panic::PanicHookInfo,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, PoisonError, TryLockError},
};
use tracing::Level;
use tracing_subscriber::{filter::Targets, fmt::format::Writer, fmt::time::FormatTime, prelude::*};

/// Then the file becomes `icepick.log.old`, and a new one begins.
const FULL: u64 = 1 << 20;

/// `None`: there is no file yet, or this is a demo. Then the log goes to the terminal.
static FILE: Mutex<Option<Rotating>> = Mutex::new(None);

/// From now on the log is in this folder. Only for the program that has its lock: two of them would turn the file over
/// under each other. A log that cannot be written is no reason not to start.
pub fn keep_in(folder: &Path) {
    match Rotating::open(folder.join("icepick.log"), FULL) {
        Ok(file) => *file_lock() = Some(file),
        Err(e) => tracing::warn!("Icepick has no log file: {e}"),
    }
}
/// Call it once, first of all.
pub fn start() {
    std::panic::set_hook(Box::new(note_panic));
    let lines = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_timer(LocalTime)
        .with_writer(|| Line);
    let icepick = [
        "icepick",
        "icepick_app",
        "icepick_engine",
        "icepick_link",
        "icepick_providers",
        "icepick_store",
        "icepick_ui",
        "icepick_update",
    ];
    let wanted = Targets::new()
        .with_default(Level::WARN)
        .with_targets(icepick.map(|name| (name, Level::INFO)));
    // Fails only if there is a log already, as in tests.
    let _ = tracing_subscriber::registry().with(lines.with_filter(wanted)).try_init();
}

fn file_lock() -> MutexGuard<'static, Option<Rotating>> {
    FILE.lock().unwrap_or_else(PoisonError::into_inner)
}
fn write_to(file: &mut Option<Rotating>, text: &str) -> io::Result<()> {
    let text = clean(text);
    match file {
        Some(file) => file.write(&text),
        None => io::stderr().write_all(text.as_bytes()),
    }
}

/// The program may be half broken here, so this waits for nothing.
fn note_panic(info: &PanicHookInfo) {
    let text = info.payload_as_str().unwrap_or("no words");
    let place = info.location().map(ToString::to_string).unwrap_or_default();
    let thread = std::thread::current();
    let line = format!(
        "{} PANIC in {} at {place}: {text}\n",
        now(),
        thread.name().unwrap_or("a thread")
    );
    let file = match FILE.try_lock() {
        Ok(file) => Some(file),
        Err(TryLockError::Poisoned(file)) => Some(file.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    };
    if let Some(mut file) = file.filter(|f| f.is_some()) {
        let _ = write_to(&mut file, &line);
    }
    eprint!("{}", clean(&line));
}

struct LocalTime;
impl FormatTime for LocalTime {
    fn format_time(&self, w: &mut Writer<'_>) -> fmt::Result {
        write!(w, "{}", now())
    }
}
fn now() -> impl fmt::Display {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S %:z")
}

/// One event. `tracing` writes it in one piece.
struct Line;
impl Write for Line {
    fn write(&mut self, text: &[u8]) -> io::Result<usize> {
        write_to(&mut file_lock(), &String::from_utf8_lossy(text))?;
        Ok(text.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Rotating {
    path: PathBuf,
    file: fs::File,
    size: u64,
    full: u64,
}
impl Rotating {
    fn open(path: PathBuf, full: u64) -> io::Result<Self> {
        let file = icepick_system::private(OpenOptions::new().create(true).append(true)).open(&path)?;
        let size = file.metadata()?.len();
        Ok(Self { path, file, size, full })
    }
    fn write(&mut self, text: &str) -> io::Result<()> {
        if self.size > 0 && self.size + text.len() as u64 > self.full {
            fs::rename(&self.path, self.path.with_extension("log.old"))?;
            *self = Self::open(self.path.clone(), self.full)?;
        }
        self.size += text.len() as u64;
        self.file.write_all(text.as_bytes())
    }
}

/// Cuts everything that looks like a key down to its last four characters, like the window shows it.
/// Our own ids have 16 characters and stay readable.
pub fn clean(text: &str) -> String {
    const SHORTEST_KEY: usize = 20;
    let in_key = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '+');
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(in_key) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let (word, after) = rest.split_at(rest.find(|c| !in_key(c)).unwrap_or(rest.len()));
        if word.len() >= SHORTEST_KEY && word.contains(|c: char| c.is_ascii_digit()) {
            out.push('…');
            out.push_str(&word[word.len() - 4..]);
        } else {
            out.push_str(word);
        }
        rest = after;
    }
    out + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_cut_wherever_they_stand() {
        for key in [
            "rpa_1A2B3C4D5E6F7G8H9I0JWXYZ",
            "sk-lium-0123456789abcdefWXYZ",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abWXYZ",
        ] {
            for text in [
                key.to_owned(),
                format!("Authorization: Bearer {key}\n"),
                format!("https://host/v1?api_key={key}&x=1"),
                format!("Err(\"{key}\")"),
            ] {
                let cut = clean(&text);
                assert!(cut.contains("…WXYZ") && !cut.contains(&key[..12]), "{cut}");
            }
        }
    }
    #[test]
    fn everything_else_stays() {
        let text =
            "Rented on Lium, pod lm-04169, mark 0123456789abcdef, 14:32:10 → http://127.0.0.1:8933/v1 icepick_engine::give_back";
        assert_eq!(clean(text), text);
        assert_eq!(clean(""), "");
    }
    #[test]
    fn the_file_is_private_and_one_old_one_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("icepick.log");
        let mut log = Rotating::open(path.clone(), 30).unwrap();
        for i in 0..5 {
            log.write(&format!("line number {i}\n")).unwrap();
        }
        assert_eq!(fs::read_to_string(&path).unwrap(), "line number 4\n");
        let old = dir.path().join("icepick.log.old");
        assert_eq!(fs::read_to_string(old).unwrap(), "line number 2\nline number 3\n");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
        assert_eq!(icepick_system::mode_of(&path).unwrap(), 0o600);
        // The next start goes on where this one ended.
        drop(log);
        let mut log = Rotating::open(path.clone(), 30).unwrap();
        log.write("next\n").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "line number 4\nnext\n");
    }
}
