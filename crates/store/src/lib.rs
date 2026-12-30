//! What stays on this computer: settings, the note about a rented GPU, history, keys, and the settings of OpenCode.
//!
//! [`open`] makes the three parts behind the traits of [`icepick_model::ports`]. Only one program at a time can have them.

mod disk;
mod files;
mod keys;
pub mod opencode;
mod vault;

pub use files::Files;
pub use keys::Keys;
pub use opencode::{OpenCode, OpenCodeStatus};

use icepick_model::{
    EDITION, Edition, Error, Result, Settings,
    ports::{Store, Tools, Vault},
};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::Mutex;

/// Where everything is. Tests pass temporary folders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dirs {
    pub config: PathBuf,
    pub state: PathBuf,
    /// The settings folder of OpenCode. OpenCode makes it at its first start, so without it OpenCode is not installed.
    pub opencode: Option<PathBuf>,
    /// Where OpenCode keeps what it remembers by itself.
    pub opencode_state: Option<PathBuf>,
}
impl Dirs {
    pub fn of_user() -> Result<Self> {
        let home = std::env::home_dir().filter(|h| h.is_absolute());
        let home = home.ok_or_else(|| Error::Other("Icepick cannot find your home folder.".into()))?;
        Ok(Self::of(EDITION, &home, std::env::consts::OS, |name| {
            std::env::var_os(name).map(PathBuf::from)
        }))
    }
    fn of(edition: &Edition, home: &Path, os: &str, var: impl Fn(&str) -> Option<PathBuf>) -> Self {
        // The rules of XDG: a relative path does not count. OpenCode follows them on every system.
        let folder = |name, usual| var(name).filter(|p| p.is_absolute()).unwrap_or_else(|| home.join(usual));
        let config = folder("XDG_CONFIG_HOME", ".config");
        let (own, state) = match os {
            "macos" => {
                let own = home.join("Library/Application Support").join(edition.name);
                (own.clone(), own)
            }
            // In a company the first one follows the user to other computers, the second one never does.
            "windows" => (
                folder("APPDATA", "AppData/Roaming").join(edition.name),
                folder("LOCALAPPDATA", "AppData/Local").join(edition.name),
            ),
            _ => (
                config.join(edition.id),
                folder("XDG_STATE_HOME", ".local/state").join(edition.id),
            ),
        };
        Self {
            config: own,
            state,
            opencode: Some(config.join("opencode")),
            opencode_state: Some(folder("XDG_STATE_HOME", ".local/state").join("opencode")),
        }
    }
}

impl Dirs {
    /// For keys. A company can carry the settings of Windows to other computers, and keys must not leave this one.
    pub(crate) fn at_home(&self) -> &Path {
        if cfg!(windows) { &self.state } else { &self.config }
    }
}

/// The settings before anybody has the session. They can change at any moment.
pub fn settings_now(dirs: &Dirs) -> Settings {
    files::settings_now(&dirs.config)
}
/// No GPU is on that this computer knows of, and no program has the session, whatever its version is.
pub fn at_rest(dirs: &Dirs) -> bool {
    files::at_rest(&dirs.config, &dirs.state)
}

/// The program owns the session as long as `store` lives. After that another one can open the same folders.
pub struct Opened {
    pub vault: Arc<dyn Vault>,
    pub store: Arc<dyn Store>,
    pub tools: Arc<dyn Tools>,
}

/// Fails if another Icepick is running.
pub fn open(dirs: Dirs) -> Result<Opened> {
    let chest = keys::chest_of_this_system(EDITION, dirs.at_home());
    open_with(dirs, chest)
}
fn open_with(dirs: Dirs, chest: Box<dyn keys::Chest>) -> Result<Opened> {
    disk::private_folder(&dirs.config)?;
    disk::private_folder(&dirs.state)?;
    let files = files::Folder::open(&dirs.config, &dirs.state)?;
    Ok(Opened {
        vault: Arc::new(Keys::new(chest)),
        store: Arc::new(Files::new(files)),
        tools: Arc::new(OpenCode::new(
            EDITION,
            dirs.opencode.clone(),
            dirs.opencode_state.as_ref().map(|state| state.join("model.json")),
            dirs.at_home(),
        )),
    })
}

/// Runs `work` beside the async runtime, one after the other in the order of the calls.
/// What has begun is finished, even if the caller does not wait for it.
async fn run<S: Send + 'static, T: Send + 'static>(
    state: &Arc<Mutex<S>>,
    work: impl FnOnce(&S) -> Result<T> + Send + 'static,
) -> Result<T> {
    let state = state.clone().lock_owned().await;
    let done = tokio::task::spawn_blocking(move || work(&state)).await;
    done.unwrap_or_else(|_| Err(Error::Other("Icepick could not finish its work on your files.".into())))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use icepick_model::edition::{DEV, ICEPICK};

    #[test]
    fn folders_of_each_system() {
        let home = Path::new(if cfg!(windows) { "C:/Users/me" } else { "/home/me" });
        let linux = Dirs::of(&ICEPICK, home, "linux", |_| None);
        assert_eq!(linux.config, home.join(".config/icepick"));
        assert_eq!(linux.state, home.join(".local/state/icepick"));
        assert_eq!(linux.opencode, Some(home.join(".config/opencode")));

        let elsewhere = |name: &str| Some(home.join("xdg").join(name));
        let own = Dirs::of(&ICEPICK, home, "linux", elsewhere);
        assert_eq!(own.config, home.join("xdg/XDG_CONFIG_HOME/icepick"));
        assert_eq!(own.state, home.join("xdg/XDG_STATE_HOME/icepick"));
        assert_eq!(Dirs::of(&ICEPICK, home, "linux", |_| Some("relative".into())), linux);

        let windows = Dirs::of(&ICEPICK, home, "windows", |_| None);
        assert_eq!(windows.config, home.join("AppData/Roaming/Icepick"));
        assert_eq!(windows.state, home.join("AppData/Local/Icepick"));
        assert_eq!(&windows.opencode, &linux.opencode);
        let own = Dirs::of(&ICEPICK, home, "windows", elsewhere);
        assert_eq!(
            (own.config, own.state),
            (home.join("xdg/APPDATA/Icepick"), home.join("xdg/LOCALAPPDATA/Icepick"))
        );

        let mac = Dirs::of(&ICEPICK, home, "macos", |_| None);
        assert_eq!(mac.config, home.join("Library/Application Support/Icepick"));
        assert_eq!((mac.state, mac.opencode), (mac.config, linux.opencode));
    }
    #[test]
    fn icepick_dev_has_folders_of_its_own() {
        let home = Path::new(if cfg!(windows) { "C:/Users/me" } else { "/home/me" });
        for (os, config, state) in [
            ("linux", ".config/icepick-dev", ".local/state/icepick-dev"),
            (
                "macos",
                "Library/Application Support/Icepick Dev",
                "Library/Application Support/Icepick Dev",
            ),
            ("windows", "AppData/Roaming/Icepick Dev", "AppData/Local/Icepick Dev"),
        ] {
            let dev = Dirs::of(&DEV, home, os, |_| None);
            assert_eq!((dev.config, dev.state), (home.join(config), home.join(state)));
            // OpenCode is the same one, and nothing comes from an older program.
            assert_eq!(dev.opencode, Some(home.join(".config/opencode")));
        }
    }
    /// The Icepick Dev of 25 December 2026 had chats, and a free hour with a note of its own in the vault. Nobody loses a key or a GPU, and what
    /// the user has written stays.
    #[tokio::test]
    async fn the_folders_of_a_version_with_chats_and_licences_go_on() {
        use icepick_model::{Provider, Secret};
        let home = tempfile::tempdir().unwrap();
        let dirs = Dirs {
            config: home.path().join("config"),
            state: home.path().join("state"),
            opencode: None,
            opencode_state: None,
        };
        let vast = Secret::new("made-up-vast");
        let mine = {
            let old = open(dirs.clone()).unwrap();
            old.vault.set_provider_key(Provider::Vast, Some(vast.clone())).await.unwrap();
            old.vault.icepick_key().await.unwrap()
        };
        let chest = || keys::chest_of_this_system(EDITION, dirs.at_home());
        let note = Secret::new(r#"{"key":"ICE-KMXR-QWPT-VBHJ-NZDF","unsent":12}"#);
        chest().set("licence", Some(&note)).unwrap();
        std::fs::write(
            dirs.config.join("settings.json"),
            r#"{"port":9000,"chat":{"web":true},"licence":"x"}"#,
        )
        .unwrap();
        let running = r#"{"pod":"pod-1","boot_id":"0123456789abcdef","since":"2026-12-25T14:00:00Z","offer":{"id":{"provider":"vast","reference":"42"},
            "gpu":{"name":"RTX 5090","vram_gb":32},"place":{"label":"Japan","zone":"Asia"},"price":630000,"traffic_per_gb":0,"net_mbps":null,
            "reliability":99.6,"interruptible":false},"limits":{"idle_minutes":30,"ends":"2026-12-26T02:00:00Z","context":65536,"model":"muse-q4"},
            "stopping":false,"key_tail":"vast"}"#;
        std::fs::write(dirs.state.join("running.json"), running).unwrap();
        let chat = dirs.state.join("chats/2026-12-25-091200-3fa9/chat.jsonl");
        std::fs::create_dir_all(chat.parent().unwrap()).unwrap();
        std::fs::write(&chat, "what the user wrote").unwrap();

        for _ in 0..2 {
            let new = open(dirs.clone()).unwrap();
            assert_eq!(new.vault.provider_key(Provider::Vast).await.unwrap(), Some(vast.clone()));
            assert_eq!(new.vault.icepick_key().await.unwrap(), mine);
            assert_eq!(new.store.settings().await.unwrap().port, 9000);
            let gpu = new.store.running().await.unwrap().expect("the GPU that is on");
            assert_eq!((gpu.pod.as_str(), gpu.ai()), ("pod-1", icepick_model::Ai::Muse));
            // Writing into the vault leaves the note there: an older Icepick Dev can come back.
            new.vault
                .set_provider_key(Provider::Lium, Some(Secret::new("made-up-lium")))
                .await
                .unwrap();
            assert_eq!(chest().get("licence").unwrap(), Some(note.clone()));
            assert_eq!(std::fs::read_to_string(&chat).unwrap(), "what the user wrote");
        }
    }
}
