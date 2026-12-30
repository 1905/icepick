//! Private folders, files that are complete or not there, and the lock.
use icepick_model::{EDITION, Error, Result};
pub use icepick_system::PRIVATE;
use icepick_system::{private, rename, set_mode, settled};
use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, ErrorKind, Write},
    path::{Path, PathBuf},
};

pub fn failed(what: &str, path: &Path, why: &io::Error) -> Error {
    Error::Other(format!("Icepick cannot {what} {}: {why}", path.display()))
}
/// `name` + `ending`, in the same folder.
pub fn beside(path: &Path, ending: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(ending);
    path.with_file_name(name)
}

/// Makes the folder if needed, and closes it for other users.
pub fn private_folder(path: &Path) -> Result<()> {
    icepick_system::private_folder(path).map_err(|e| failed("use the folder", path, &e))
}

/// `None`: there is no such file.
pub fn read(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(content) => Ok(Some(content)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(failed("read", path, &e)),
    }
}

/// After a crash at any moment the file has the old content or the new one, never a part of it.
pub fn write(path: &Path, content: &[u8], mode: u32) -> Result<()> {
    let new = beside(path, ".icepick-new");
    let steps = || {
        remove_if_there(&new)?; // from a crash
        let mut file = private(OpenOptions::new().write(true).create_new(true)).open(&new)?;
        file.write_all(content)?;
        set_mode(&file, mode)?;
        file.sync_all()?;
        rename(&new, path)?;
        settled(path)
    };
    steps().map_err(|e| {
        let _ = fs::remove_file(&new);
        failed("write", path, &e)
    })
}
pub fn remove(path: &Path) -> Result<()> {
    remove_if_there(path)
        .and_then(|()| settled(path))
        .map_err(|e| failed("delete", path, &e))
}
/// Keeps a file that we cannot read before something new takes its place.
pub fn keep_aside(path: &Path, content: &[u8]) -> Result<PathBuf> {
    let aside = beside(path, &format!(".broken-{}", chrono::Utc::now().format("%Y-%m-%d-%H%M%S")));
    write(&aside, content, PRIVATE)?;
    Ok(aside)
}

fn remove_if_there(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Where the name of the owner of a lock stands. Windows lets nobody read a file that is locked.
fn owner_of(lock: &Path) -> PathBuf {
    if cfg!(windows) { beside(lock, ".owner") } else { lock.into() }
}

/// Only one program at a time has it. The system frees it when the program ends, also after a crash.
pub struct Lock(#[expect(dead_code, reason = "an open file is a held lock")] File);
impl Lock {
    pub fn take(path: &Path) -> Result<Self> {
        let open = private(OpenOptions::new().read(true).write(true).create(true).truncate(false)).open(path);
        let file = open.map_err(|e| failed("open", path, &e))?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                let owner = fs::read_to_string(owner_of(path)).unwrap_or_default();
                let owner = if owner.is_empty() { "another program" } else { &owner };
                return Err(Error::AlreadyRunning(format!(
                    "{} is already running: {owner}. Use that one, or quit it first.",
                    EDITION.name
                )));
            }
            Err(TryLockError::Error(e)) => return Err(failed("lock", path, &e)),
        }
        let program = std::env::current_exe().ok();
        let program = program.as_deref().and_then(Path::file_name).unwrap_or("icepick".as_ref());
        let owner = format!("{}, process {}", program.to_string_lossy(), std::process::id());
        fs::write(owner_of(path), owner).map_err(|e| failed("write", path, &e))?;
        Ok(Self(file))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    #[cfg(unix)]
    use std::{fs::Permissions, os::unix::fs::PermissionsExt};

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }
    #[test]
    fn leftovers_of_a_crash_do_no_harm() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.json");
        write(&path, b"old", PRIVATE).unwrap();
        // The program died after half of the new file.
        let half = beside(&path, ".icepick-new");
        fs::write(&half, "ne").unwrap();
        assert_eq!(read(&path).unwrap().unwrap(), b"old");
        write(&path, b"new", PRIVATE).unwrap();
        assert_eq!(read(&path).unwrap().unwrap(), b"new");
        assert!(!half.exists());
    }
    #[test]
    fn a_failed_write_keeps_the_old_file_and_leaves_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        // A folder is in the way, so the last step, the rename, fails.
        let path = dir.path().join("a.json");
        fs::create_dir(&path).unwrap();
        fs::write(path.join("inside"), "old").unwrap();
        let error = write(&path, b"new", PRIVATE).unwrap_err().to_string();
        assert!(error.contains("cannot write") && error.contains("a.json"), "{error}");
        assert_eq!(fs::read_to_string(path.join("inside")).unwrap(), "old");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
    #[cfg(unix)]
    #[test]
    fn a_planted_link_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let (path, other) = (dir.path().join("a.json"), dir.path().join("other"));
        fs::write(&other, "other").unwrap();
        std::os::unix::fs::symlink(&other, beside(&path, ".icepick-new")).unwrap();
        write(&path, b"new", PRIVATE).unwrap();
        assert_eq!(fs::read_to_string(&other).unwrap(), "other");
        assert!(fs::symlink_metadata(&path).unwrap().is_file());
    }
    #[cfg(unix)]
    #[test]
    fn files_and_folders_are_private() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("deep/config");
        fs::create_dir_all(&folder).unwrap();
        fs::set_permissions(&folder, Permissions::from_mode(0o755)).unwrap();
        private_folder(&folder).unwrap();
        let path = folder.join("a.json");
        fs::write(&path, "open for all").unwrap();
        fs::set_permissions(&path, Permissions::from_mode(0o644)).unwrap();
        write(&path, b"{}", PRIVATE).unwrap();
        assert_eq!((mode(&folder), mode(&path)), (0o700, 0o600));
        let aside = keep_aside(&path, b"{").unwrap();
        assert_eq!(mode(&aside), 0o600);
        assert!(aside.file_name().unwrap().to_str().unwrap().starts_with("a.json.broken-20"));
    }
    #[test]
    fn removing_twice_is_fine() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.json");
        write(&path, b"{}", PRIVATE).unwrap();
        remove(&path).unwrap();
        remove(&path).unwrap();
        assert_eq!(read(&path).unwrap(), None);
    }
}
