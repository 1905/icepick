//! The keys of one start, in a folder of its own that only this user can read.
use crate::programs;
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use icepick_model::{Error, Result, Secret, ports::is_boot_id};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::process::Command;

/// Names in the folder. `ssh` runs there, so that no path needs quotes.
pub const CLIENT: &str = "client";
pub const KNOWN_HOSTS: &str = "known_hosts";
const HOST: &str = "host";
/// The machine keeps the Icepick key of its start, also when the user makes a new one meanwhile.
const ICEPICK: &str = "icepick-key";
/// No rental is that long. A start that rented nothing leaves its folder behind.
const USELESS_AFTER: Duration = Duration::from_secs(7 * 24 * 3600);

pub struct Keys {
    pub dir: PathBuf,
    pub icepick: Secret,
}
/// What the machine gets.
pub struct Made {
    pub public: String,
    /// The private host key as base64: the machine must show it, so that nobody else can take its place.
    pub host: Secret,
}
impl Keys {
    pub async fn make(root: &Path, boot_id: &str, icepick: &Secret) -> Result<Made> {
        let dir = folder(root, boot_id)?;
        sweep(root);
        let made = fill(&dir, boot_id, icepick).await;
        if made.is_err() {
            let _ = fs::remove_dir_all(&dir);
        }
        made
    }
    /// The keys of a start, also of an earlier run of the program.
    pub fn open(root: &Path, boot_id: &str) -> Result<Self> {
        let dir = folder(root, boot_id)?;
        let icepick = fs::read_to_string(dir.join(ICEPICK)).map(Secret::new);
        let there = dir.join(CLIENT).is_file() && dir.join(KNOWN_HOSTS).is_file();
        match icepick {
            Ok(icepick) if there => Ok(Self { dir, icepick }),
            _ => Err(Error::Other(
                "The keys for this GPU are not on this computer any more, so Icepick cannot connect to it. Stop it and start a new one.".into(),
            )),
        }
    }
    pub fn forget(&self) {
        remove(&self.dir);
    }
}
/// The keys of a start that has no line, or never had one.
pub fn forget(root: &Path, boot_id: &str) {
    if let Ok(dir) = folder(root, boot_id) {
        remove(&dir);
    }
}
fn remove(dir: &Path) {
    if let Err(e) = fs::remove_dir_all(dir)
        && e.kind() != io::ErrorKind::NotFound
    {
        tracing::warn!("the keys of an ended start stay on the disk: {}", e.kind());
    }
}
/// The marks of all starts in the folder.
pub fn all(root: &Path) -> Vec<String> {
    let names = fs::read_dir(root).into_iter().flatten().flatten();
    let names = names.filter_map(|entry| entry.file_name().into_string().ok());
    names.filter(|name| is_boot_id(name)).collect()
}
fn folder(root: &Path, boot_id: &str) -> Result<PathBuf> {
    if is_boot_id(boot_id) {
        Ok(root.join(boot_id))
    } else {
        Err(Error::Other("this GPU has no valid mark".into()))
    }
}
async fn fill(dir: &Path, boot_id: &str, icepick: &Secret) -> Result<Made> {
    let _ = fs::remove_dir_all(dir);
    dir.parent()
        .map_or(Ok(()), icepick_system::private_folder)
        .and_then(|()| icepick_system::new_private_folder(dir))
        .map_err(|e| unsaved(&e))?;
    generate(dir, CLIENT).await?;
    generate(dir, HOST).await?;
    let read = |name: &str| fs::read_to_string(dir.join(name));
    let store = || -> io::Result<Made> {
        write(&dir.join(KNOWN_HOSTS), &format!("{} {}", alias(boot_id), read("host.pub")?))?;
        write(&dir.join(ICEPICK), icepick.expose())?;
        let made = Made {
            public: read("client.pub")?.trim().into(),
            host: Secret::new(BASE64.encode(read(HOST)?)),
        };
        // Here only the public part is needed.
        fs::remove_file(dir.join(HOST))?;
        Ok(made)
    };
    store().map_err(|e| unsaved(&e))
}
/// The name of the machine in `known_hosts`, whatever address it has.
pub fn alias(boot_id: &str) -> String {
    format!("icepick-{boot_id}")
}
async fn generate(dir: &Path, name: &str) -> Result<()> {
    let mut keygen = Command::new(programs::ssh("ssh-keygen"));
    icepick_system::hide(&mut keygen)
        .current_dir(dir)
        .args(["-q", "-t", "ed25519", "-N", "", "-C", "icepick", "-f", name]);
    match keygen.stdin(Stdio::null()).kill_on_drop(true).output().await {
        Ok(output) if output.status.success() => Ok(()),
        Ok(_) => Err(Error::Other("The keys for the connection could not be made.".into())),
        Err(_) => Err(Error::Other(format!(
            "Icepick needs OpenSSH on this computer (ssh and ssh-keygen).{}",
            programs::GET_SSH
        ))),
    }
}
fn write(path: &Path, text: &str) -> io::Result<()> {
    icepick_system::private(fs::OpenOptions::new().write(true).create_new(true))
        .open(path)?
        .write_all(text.as_bytes())
}
fn unsaved(e: &io::Error) -> Error {
    Error::Other(format!("The keys for the connection could not be saved: {}.", e.kind()))
}
fn sweep(root: &Path) {
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let age = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok());
        if entry.file_name().to_str().is_some_and(is_boot_id) && age.is_some_and(|age| age > USELESS_AFTER) {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOOT: &str = "0123456789abcdef";

    #[tokio::test]
    async fn a_start_has_its_own_private_folder_until_it_is_forgotten() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path().join("with a space");
        let first = Keys::make(&root, BOOT, &Secret::new("sk-one")).await.unwrap();
        // The same start again, for example after a lost answer of the provider: new keys.
        let made = Keys::make(&root, BOOT, &Secret::new("sk-two")).await.unwrap();
        assert!(first.public != made.public && first.host != made.host);
        let keys = Keys::open(&root, BOOT).unwrap();
        assert_eq!(keys.icepick.expose(), "sk-two");
        for entry in fs::read_dir(&keys.dir).unwrap() {
            let entry = entry.unwrap();
            let mode = icepick_system::mode_of(&entry.path()).unwrap();
            assert!(
                mode == 0o600 || entry.path().extension().is_some_and(|e| e == "pub"),
                "{entry:?} {mode:o}"
            );
        }
        #[cfg(unix)]
        assert_eq!(icepick_system::mode_of(&keys.dir).unwrap(), 0o700);
        // The private key of the machine is not kept, and what the machine gets is complete.
        assert!(!keys.dir.join(HOST).exists());
        assert!(
            BASE64
                .decode(made.host.expose())
                .unwrap()
                .ends_with(b"-----END OPENSSH PRIVATE KEY-----\n")
        );
        keys.forget();
        keys.forget();
        assert!(!keys.dir.exists());
        let error = Keys::open(&root, BOOT).err().unwrap().to_string();
        assert!(error.contains("Stop it and start a new one"), "{error}");
    }
    #[tokio::test]
    async fn a_start_without_a_line_is_forgotten_too() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(all(&root.path().join("missing")), [""; 0]);
        const OTHER: &str = "00000000000000bb";
        for boot in [BOOT, OTHER] {
            Keys::make(root.path(), boot, &Secret::new("sk-one")).await.unwrap();
        }
        fs::create_dir(root.path().join("something else")).unwrap();
        let mut starts = all(root.path());
        starts.sort();
        assert_eq!(starts, [OTHER, BOOT]);
        // Not a mark, so nothing outside of the folder either.
        for bad in ["..", "", "something else"] {
            forget(root.path(), bad);
        }
        forget(root.path(), BOOT);
        forget(root.path(), BOOT);
        assert_eq!(all(root.path()), [OTHER]);
        assert!(root.path().join("something else").exists());
    }
    #[tokio::test]
    async fn only_old_folders_of_starts_are_swept() {
        #[cfg(windows)]
        use std::os::windows::fs::OpenOptionsExt;
        let root = tempfile::tempdir().unwrap();
        let old = std::time::SystemTime::now() - USELESS_AFTER - Duration::from_secs(60);
        for (name, age) in [
            ("00000000000000aa", Some(old)),
            ("00000000000000bb", None),
            ("photos", Some(old)),
        ] {
            fs::create_dir(root.path().join(name)).unwrap();
            if let Some(age) = age {
                let mut folder = fs::OpenOptions::new();
                #[cfg(unix)]
                folder.read(true);
                // The right to change the time, and the word that a folder is meant.
                #[cfg(windows)]
                folder.access_mode(0x100).custom_flags(0x0200_0000);
                folder.open(root.path().join(name)).unwrap().set_modified(age).unwrap();
            }
        }
        Keys::make(root.path(), BOOT, &Secret::new("sk-one")).await.unwrap();
        let mut left: Vec<_> = fs::read_dir(root.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        left.sort();
        assert_eq!(left, ["00000000000000bb", BOOT, "photos"]);
    }
    #[tokio::test]
    async fn a_mark_is_never_a_path() {
        let root = tempfile::tempdir().unwrap();
        for bad in ["", "../../etc", "0123456789ABCDEF", "0123456789abcde/"] {
            assert!(Keys::make(root.path(), bad, &Secret::new("sk")).await.is_err(), "{bad}");
            assert!(Keys::open(root.path(), bad).is_err(), "{bad}");
        }
    }
}
