use crate::{
    run,
    vault::{Before, Vault as Sealed},
};
use async_trait::async_trait;
use icepick_model::{Edition, Error, Provider, Result, Secret, ports::Vault};
use std::{collections::BTreeMap, path::Path, sync::Arc};
use tokio::sync::Mutex;

pub(crate) const ICEPICK: &str = "icepick";

/// A place for secret texts with a name.
pub(crate) trait Chest: Send {
    fn get(&self, name: &str) -> Result<Option<Secret>>;
    /// `None` deletes it. Deleting what is not there is fine.
    fn set(&self, name: &str, value: Option<&Secret>) -> Result<()>;
}
/// The vault of Icepick, on every system. Only the place of the keys before it differs. `folder` must stay on this computer.
/// An edition that takes nothing over does not even ask for that place: the keys in it belong to the other one.
pub(crate) fn chest_of_this_system(edition: &Edition, folder: &Path) -> Box<dyn Chest> {
    let before = if edition.takes_over {
        keys_before(folder)
    } else {
        Box::new(Nowhere)
    };
    Box::new(Sealed::new(folder, before))
}
/// An empty vault begins.
struct Nowhere;
impl Before for Nowhere {
    fn keys(&self) -> Result<BTreeMap<String, String>> {
        Ok(BTreeMap::new())
    }
    fn forget(&self) -> Result<()> {
        Ok(())
    }
}
#[cfg_attr(
    any(target_os = "macos", all(windows, not(test))),
    expect(unused_variables, reason = "the stores of these systems have no folder")
)]
fn keys_before(folder: &Path) -> Box<dyn Before> {
    #[cfg(target_os = "macos")]
    let before = keychain::Keychain;
    #[cfg(all(windows, not(test)))]
    let before = manager::Manager;
    // Also in the tests on Windows: they must not touch the real store.
    #[cfg(not(any(target_os = "macos", all(windows, not(test)))))]
    let before = file::KeyFile::new(folder);
    Box::new(before)
}
/// The names of everything that can be in a chest.
#[cfg(any(target_os = "macos", windows))]
fn names() -> impl Iterator<Item = &'static str> {
    Provider::ALL.map(Provider::key).into_iter().chain([ICEPICK])
}

/// The keys of the user.
pub struct Keys(Arc<Mutex<Box<dyn Chest>>>);
impl Keys {
    pub(crate) fn new(chest: Box<dyn Chest>) -> Self {
        Self(Arc::new(Mutex::new(chest)))
    }
}
#[async_trait]
impl Vault for Keys {
    async fn provider_key(&self, provider: Provider) -> Result<Option<Secret>> {
        run(&self.0, move |c| c.get(provider.key())).await
    }
    async fn set_provider_key(&self, provider: Provider, key: Option<Secret>) -> Result<()> {
        run(&self.0, move |c| c.set(provider.key(), key.as_ref())).await
    }
    async fn icepick_key(&self) -> Result<Secret> {
        run(&self.0, |c| match c.get(ICEPICK)? {
            Some(key) => Ok(key),
            None => make_icepick_key(&**c),
        })
        .await
    }
    async fn new_icepick_key(&self) -> Result<Secret> {
        run(&self.0, |c| make_icepick_key(&**c)).await
    }
}

fn make_icepick_key(chest: &dyn Chest) -> Result<Secret> {
    // 32 letters, so that every byte gives one without a preference. Without l, o, 0 and 1, which look alike.
    const LETTERS: &[u8; 32] = b"abcdefghijkmnpqrstuvwxyz23456789";
    let mut random = [0_u8; 32];
    getrandom::fill(&mut random).map_err(|e| Error::Other(format!("This computer gives no random numbers: {e}")))?;
    let text: String = random.iter().map(|b| char::from(LETTERS[usize::from(b % 32)])).collect();
    let key = Secret::new(format!("sk-ip-{text}"));
    chest.set(ICEPICK, Some(&key))?;
    Ok(key)
}

/// Until 0.3.3 the keys of a Mac were in the login keychain. It knows a program without a certificate of Apple only by its exact file, so
/// it asked for the password of the user after every update. Now it is only looked at once, for keys of that time.
#[cfg(target_os = "macos")]
mod keychain {
    use super::{Error, Result, names};
    use crate::vault::Before;
    use security_framework::passwords::{PasswordOptions, delete_generic_password, generic_password};
    use std::collections::BTreeMap;

    const SERVICE: &str = "icepick";
    const NOT_FOUND: i32 = -25300; // errSecItemNotFound
    /// "Deny", and a wrong password: errSecUserCanceled, errSecAuthFailed.
    const NO: [i32; 2] = [-128, -25293];

    pub struct Keychain;
    impl Before for Keychain {
        fn asks(&self) -> bool {
            true
        }
        fn keys(&self) -> Result<BTreeMap<String, String>> {
            let mut all = BTreeMap::new();
            for name in names() {
                match generic_password(PasswordOptions::new_generic_password(SERVICE, name)) {
                    Ok(value) => {
                        if let Ok(value) = String::from_utf8(value) {
                            all.insert(name.into(), value);
                        }
                    }
                    Err(e) if e.code() == NOT_FOUND => {}
                    // One no counts for all of them. The user can connect the providers again.
                    Err(e) if NO.contains(&e.code()) => {
                        tracing::warn!("The keychain gave no old keys: {e}");
                        break;
                    }
                    Err(e) => return Err(Error::Other(format!("The keychain refused: {e}"))),
                }
            }
            Ok(all)
        }
        fn forget(&self) -> Result<()> {
            for name in names() {
                match delete_generic_password(SERVICE, name) {
                    Err(e) if e.code() != NOT_FOUND => return Err(Error::Other(format!("The keychain refused: {e}"))),
                    _ => {}
                }
            }
            Ok(())
        }
    }
}

/// Until 0.3.4 the keys of Windows were in its Credential Manager.
#[cfg(windows)]
mod manager {
    use super::{Error, Result, names};
    use crate::vault::Before;
    use keyring_core::{Entry, Error as Trouble, api::CredentialStoreApi};
    use std::collections::{BTreeMap, HashMap};
    use windows_native_keyring_store::Store;

    pub struct Manager;
    impl Manager {
        pub(super) fn entry(name: &str) -> std::result::Result<Entry, Trouble> {
            let ours = HashMap::from([("persistence", "Local")]);
            Store::new()?.build("icepick", name, Some(&ours))
        }
    }
    impl Before for Manager {
        fn keys(&self) -> Result<BTreeMap<String, String>> {
            let mut all = BTreeMap::new();
            for name in names() {
                let key = found(Self::entry(name).and_then(|entry| entry.get_secret()))?;
                if let Some(key) = key.and_then(|key| String::from_utf8(key).ok()) {
                    all.insert(name.into(), key);
                }
            }
            Ok(all)
        }
        fn forget(&self) -> Result<()> {
            for name in names() {
                found(Self::entry(name).and_then(|entry| entry.delete_credential()))?;
            }
            Ok(())
        }
    }
    fn found<T>(answer: std::result::Result<T, Trouble>) -> Result<Option<T>> {
        match answer {
            Ok(value) => Ok(Some(value)),
            Err(Trouble::NoEntry) => Ok(None),
            // The other errors can carry the key.
            Err(Trouble::PlatformFailure(why) | Trouble::NoStorageAccess(why)) => Err(refused(&why.to_string())),
            Err(_) => Err(refused("it gave an answer that Icepick does not understand")),
        }
    }
    fn refused(why: &str) -> Error {
        let what_to_do = if why.contains("NO_SUCH_LOGON_SESSION") {
            " Icepick looks there once for keys of an earlier version, and Windows allows that only at the computer itself. Open Icepick \
             there once, then it works over SSH too"
        } else {
            ""
        };
        Error::Other(format!("The Credential Manager of Windows refused: {why}.{what_to_do}"))
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used)]
    mod tests {
        use super::*;
        use crate::{keys::Chest, vault::Vault};

        /// Touches the real one: on the test machine it has made-up keys at most. Somebody has to be logged in at the computer.
        #[test]
        #[ignore = "Windows integration tests runs it on the desktop of the test machine"]
        fn keys_of_the_real_one_move_into_the_vault() {
            Manager.forget().unwrap();
            assert_eq!(Manager.keys().unwrap(), BTreeMap::new());
            Manager::entry("vast").unwrap().set_secret("made-up-ü".as_bytes()).unwrap();
            let dir = tempfile::tempdir().unwrap();
            for left in [1, 0] {
                let vault = Vault::new(dir.path(), Box::new(Manager));
                assert_eq!(vault.get("vast").unwrap().unwrap().expose(), "made-up-ü");
                assert_eq!(Manager.keys().unwrap().len(), left);
            }
        }
    }
}

/// Until 0.3.3 the keys of Linux were in `keys.json`, which only the user can read.
#[cfg(any(test, not(any(target_os = "macos", windows))))]
mod file {
    use super::{Error, Result};
    use crate::{disk, vault::Before};
    use std::{
        collections::BTreeMap,
        path::{Path, PathBuf},
    };

    pub struct KeyFile(PathBuf);
    impl KeyFile {
        pub fn new(config: &Path) -> Self {
            Self(config.join("keys.json"))
        }
    }
    impl Before for KeyFile {
        fn keys(&self) -> Result<BTreeMap<String, String>> {
            let Some(content) = disk::read(&self.0)? else {
                return Ok(BTreeMap::new());
            };
            // The reason would quote the file.
            serde_json::from_slice(&content).map_err(|_| {
                Error::Other(format!(
                    "The file with your keys is broken: {}. Repair it, or delete it and connect your providers again.",
                    self.0.display()
                ))
            })
        }
        fn forget(&self) -> Result<()> {
            disk::remove(&self.0)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use icepick_model::edition::{DEV, ICEPICK};
    use std::{fs, sync::Mutex as StdMutex};

    /// Stands in for a store of the system.
    #[derive(Clone, Default)]
    pub struct Memory {
        pub all: Arc<StdMutex<BTreeMap<String, Secret>>>,
        pub refuses: bool,
    }
    impl Chest for Memory {
        fn get(&self, name: &str) -> Result<Option<Secret>> {
            if self.refuses {
                return Err(Error::Other("The store refused: denied".into()));
            }
            Ok(self.all.lock().unwrap().get(name).cloned())
        }
        fn set(&self, name: &str, value: Option<&Secret>) -> Result<()> {
            if self.refuses {
                return Err(Error::Other("The store refused: denied".into()));
            }
            let mut all = self.all.lock().unwrap();
            match value {
                Some(value) => all.insert(name.into(), value.clone()),
                None => all.remove(name),
            };
            Ok(())
        }
    }
    /// The same rules for the vault and for the stand-in.
    async fn keeps_keys(chest: impl Fn() -> Box<dyn Chest>) {
        let keys = Keys::new(chest());
        assert_eq!(keys.provider_key(Provider::Vast).await.unwrap(), None);
        keys.set_provider_key(Provider::Vast, None).await.unwrap();
        keys.set_provider_key(Provider::Vast, Some(Secret::new("made-up-vast")))
            .await
            .unwrap();
        keys.set_provider_key(Provider::Lium, Some(Secret::new("made-up-lium")))
            .await
            .unwrap();
        keys.set_provider_key(Provider::Vast, None).await.unwrap();

        let (one, two) = tokio::join!(keys.icepick_key(), keys.icepick_key());
        let first = one.unwrap();
        assert_eq!(two.unwrap(), first, "only one is made");
        let text = first.expose().strip_prefix("sk-ip-").unwrap();
        assert!(text.len() == 32 && text.bytes().all(|b| b.is_ascii_alphanumeric()));
        let second = keys.new_icepick_key().await.unwrap();
        assert_ne!(second, first);

        let keys = Keys::new(chest());
        assert_eq!(keys.icepick_key().await.unwrap(), second);
        assert_eq!(keys.provider_key(Provider::Vast).await.unwrap(), None);
        assert_eq!(
            keys.provider_key(Provider::Lium).await.unwrap().unwrap().expose(),
            "made-up-lium"
        );
    }
    #[tokio::test]
    async fn the_vault_keeps_keys() {
        let dir = tempfile::tempdir().unwrap();
        keeps_keys(|| chest_of_this_system(&ICEPICK, dir.path())).await;
    }
    /// They belong to the other Icepick, which still needs them.
    #[tokio::test]
    async fn icepick_dev_begins_with_an_empty_vault_and_leaves_old_keys_alone() {
        let dir = tempfile::tempdir().unwrap();
        let old = dir.path().join("keys.json");
        fs::write(&old, r#"{"vast": "made-up-vast"}"#).unwrap();
        for _ in 0..3 {
            let keys = Keys::new(chest_of_this_system(&DEV, dir.path()));
            assert_eq!(keys.provider_key(Provider::Vast).await.unwrap(), None);
            keys.icepick_key().await.unwrap();
        }
        assert_eq!(fs::read_to_string(&old).unwrap(), r#"{"vast": "made-up-vast"}"#);
    }
    #[tokio::test]
    async fn a_store_of_the_system_keeps_keys() {
        let chest = Memory::default();
        keeps_keys(|| Box::new(chest.clone())).await;
    }
    #[tokio::test]
    async fn a_store_that_refuses_is_an_error_and_not_an_empty_one() {
        let keys = Keys::new(Box::new(Memory {
            refuses: true,
            ..Memory::default()
        }));
        keys.provider_key(Provider::Vast).await.unwrap_err();
        keys.icepick_key().await.unwrap_err();
        keys.new_icepick_key().await.unwrap_err();
    }
    #[tokio::test]
    async fn a_broken_file_stays_and_its_content_is_not_shown() {
        for broken in [
            r#"{"vast": "made-up-vast""#,
            r#"{"vast": 5, "lium": "made-up-lium"}"#,
            r#"["made-up-vast"]"#,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("keys.json");
            fs::write(&path, broken).unwrap();
            let keys = Keys::new(chest_of_this_system(&ICEPICK, dir.path()));
            let get = keys.provider_key(Provider::Vast).await.unwrap_err();
            let set = keys
                .set_provider_key(Provider::Vast, Some(Secret::new("made-up-new")))
                .await
                .unwrap_err();
            for error in [get, set, keys.icepick_key().await.unwrap_err()] {
                let text = format!("{error} {error:?}");
                assert!(text.contains("keys.json") && !text.contains("made-up"), "{text}");
            }
            assert_eq!(fs::read_to_string(&path).unwrap(), broken);
        }
    }
}
