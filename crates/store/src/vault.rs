//! The keys of the user in one encrypted file of Icepick, `keys.vault`. Its own key is random, made on this computer at the first start, and
//! lies beside it in `vault.key`. Both files are only for the user.
//!
//! It is the same on every system, and no system asks a question about it, on no update. What it protects from: a copy of the vault alone, and everybody who only looks into
//! files. A program that runs as the user can read both files, as with the keys of `ssh`.
use crate::{
    disk::{self, PRIVATE},
    keys::Chest,
};
use icepick_model::{Error, Result, Secret};
use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, NONCE_LEN, Nonce, UnboundKey};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// The first line, also part of what is protected.
const HEAD: &str = "icepick vault 1\n";
const KEY_LEN: usize = 32;

/// Where the keys were before there was a vault.
pub(crate) trait Before: Send {
    fn keys(&self) -> Result<BTreeMap<String, String>>;
    fn forget(&self) -> Result<()>;
    /// The system may ask the user a question about it. Then nothing is tried a second time.
    fn asks(&self) -> bool {
        false
    }
}
pub(crate) struct Vault {
    file: PathBuf,
    key: PathBuf,
    /// It is there while the old place still has the keys: until the next start, so that the version before can come back.
    moved: PathBuf,
    before: Box<dyn Before>,
}
impl Vault {
    pub fn new(config: &Path, before: Box<dyn Before>) -> Self {
        let vault = Self {
            file: config.join("keys.vault"),
            key: config.join("vault.key"),
            moved: config.join("keys.moved"),
            before,
        };
        vault.forget_the_old_place();
        vault
    }
    /// Where the system asks no question it is tried at each start until it works: Windows refuses it over SSH.
    fn forget_the_old_place(&self) {
        if !self.file.exists() || !self.moved.exists() {
            return;
        }
        let gone = if self.before.asks() {
            disk::remove(&self.moved).and_then(|()| self.before.forget())
        } else {
            self.before.forget().and_then(|()| disk::remove(&self.moved))
        };
        if let Err(e) = gone {
            tracing::warn!("Old copies of the keys may be left: {e}");
        }
    }
    fn all(&self) -> Result<BTreeMap<String, String>> {
        let Some(content) = disk::read(&self.file)? else {
            let all = self.before.keys()?;
            if !all.is_empty() {
                disk::write(&self.moved, b"", PRIVATE)?;
            }
            self.write(&all)?;
            return Ok(all);
        };
        if let Some(all) = self.cipher()?.and_then(|cipher| open(&cipher, &content)) {
            return Ok(all);
        }
        // Nobody can repair it. The user connects the providers again.
        let aside = disk::keep_aside(&self.file, &content)?;
        tracing::error!(
            "The vault with the keys cannot be opened, so a new one begins. The old one is {}",
            aside.display()
        );
        self.write(&BTreeMap::new())?;
        Ok(BTreeMap::new())
    }
    fn write(&self, all: &BTreeMap<String, String>) -> Result<()> {
        let cipher = match self.cipher()? {
            Some(cipher) => cipher,
            None => {
                let key: [u8; KEY_LEN] = random()?;
                disk::write(&self.key, format!("{}\n", hex(&key)).as_bytes(), PRIVATE)?;
                cipher_of(&key).ok_or_else(|| Error::Other("Icepick cannot make a key for its vault.".into()))?
            }
        };
        let nonce: [u8; NONCE_LEN] = random()?;
        let mut data = serde_json::json!(all).to_string().into_bytes();
        cipher
            .seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce), Aad::from(HEAD), &mut data)
            .map_err(|_| Error::Other("Icepick cannot close its vault.".into()))?;
        let text = format!("{HEAD}{}\n{}\n", hex(&nonce), hex(&data));
        disk::write(&self.file, text.as_bytes(), PRIVATE)
    }
    /// `None`: there is no key, or it is broken.
    fn cipher(&self) -> Result<Option<LessSafeKey>> {
        let Some(text) = disk::read(&self.key)? else {
            return Ok(None);
        };
        Ok(std::str::from_utf8(&text)
            .ok()
            .and_then(|text| unhex(text.trim()))
            .and_then(|key| cipher_of(&key)))
    }
}
impl Chest for Vault {
    fn get(&self, name: &str) -> Result<Option<Secret>> {
        Ok(self.all()?.remove(name).map(Secret::new))
    }
    fn set(&self, name: &str, value: Option<&Secret>) -> Result<()> {
        let mut all = self.all()?;
        let old = match value {
            Some(value) => all.insert(name.into(), value.expose().into()),
            None => all.remove(name),
        };
        if old.as_deref() == value.map(Secret::expose) {
            return Ok(());
        }
        self.write(&all)
    }
}
fn cipher_of(key: &[u8]) -> Option<LessSafeKey> {
    Some(LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, key).ok()?))
}
/// `None`: another key, or somebody changed the file.
fn open(cipher: &LessSafeKey, content: &[u8]) -> Option<BTreeMap<String, String>> {
    let mut lines = std::str::from_utf8(content).ok()?.strip_prefix(HEAD)?.lines();
    let (nonce, mut data) = (unhex(lines.next()?)?, unhex(lines.next()?)?);
    let nonce = Nonce::try_assume_unique_for_key(&nonce).ok()?;
    let plain = cipher.open_in_place(nonce, Aad::from(HEAD), &mut data).ok()?;
    serde_json::from_slice(plain).ok()
}
fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|e| Error::Other(format!("This computer gives no random numbers: {e}")))?;
    Ok(bytes)
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn unhex(text: &str) -> Option<Vec<u8>> {
    let pair = |two: &[u8]| u8::from_str_radix(std::str::from_utf8(two).ok()?, 16).ok();
    text.len()
        .is_multiple_of(2)
        .then(|| text.as_bytes().chunks(2).map(pair).collect())?
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::{
        fs,
        sync::{Arc, Mutex},
    };

    /// The old place, and how often it was asked and cleaned.
    #[derive(Clone, Default)]
    struct Old {
        keys: Arc<Mutex<BTreeMap<String, String>>>,
        asked: Arc<Mutex<(u32, u32)>>,
        refuses: bool,
        asks: bool,
    }
    impl Before for Old {
        fn asks(&self) -> bool {
            self.asks
        }
        fn keys(&self) -> Result<BTreeMap<String, String>> {
            self.asked.lock().unwrap().0 += 1;
            if self.refuses {
                return Err(Error::Other("no".into()));
            }
            Ok(self.keys.lock().unwrap().clone())
        }
        fn forget(&self) -> Result<()> {
            self.asked.lock().unwrap().1 += 1;
            if self.refuses {
                return Err(Error::Other("no".into()));
            }
            self.keys.lock().unwrap().clear();
            Ok(())
        }
    }
    fn old(keys: &[(&str, &str)]) -> Old {
        let keys = keys.iter().map(|(name, key)| ((*name).into(), (*key).into())).collect();
        Old {
            keys: Arc::new(Mutex::new(keys)),
            ..Old::default()
        }
    }
    fn vault(dir: &Path, old: &Old) -> Vault {
        Vault::new(dir, Box::new(old.clone()))
    }
    fn get(vault: &Vault, name: &str) -> Option<String> {
        vault.get(name).unwrap().map(|key| key.expose().to_owned())
    }
    fn names(dir: &Path) -> Vec<String> {
        let mut all: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|f| f.unwrap().file_name().into_string().unwrap())
            .collect();
        all.sort();
        all
    }

    #[test]
    fn no_file_shows_a_key_and_both_are_only_for_the_user() {
        let dir = tempfile::tempdir().unwrap();
        let vault = vault(dir.path(), &Old::default());
        vault.set("vast", Some(&Secret::new("made-up-vast"))).unwrap();
        assert_eq!(names(dir.path()), ["keys.vault", "vault.key"]);
        for name in names(dir.path()) {
            let path = dir.path().join(name);
            let text = fs::read_to_string(&path).unwrap();
            assert!(
                !text.contains("made-up") && !text.contains("vast") && !text.contains(&hex(b"made-up")),
                "{text}"
            );
            assert_eq!(icepick_system::mode_of(&path).unwrap(), PRIVATE);
        }
    }
    #[test]
    fn every_computer_has_another_key_and_no_two_vaults_are_the_same() {
        let dirs = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
        let read = |dir: &tempfile::TempDir, name| fs::read(dir.path().join(name)).unwrap();
        for dir in &dirs {
            vault(dir.path(), &Old::default())
                .set("vast", Some(&Secret::new("a")))
                .unwrap();
        }
        assert_ne!(read(&dirs[0], "vault.key"), read(&dirs[1], "vault.key"));
        let first = read(&dirs[0], "keys.vault");
        let same = vault(dirs[0].path(), &Old::default());
        same.set("vast", Some(&Secret::new("a"))).unwrap();
        assert_eq!(read(&dirs[0], "keys.vault"), first, "nothing new, nothing written");
        same.set("vast", Some(&Secret::new("b"))).unwrap();
        same.set("vast", Some(&Secret::new("a"))).unwrap();
        assert_ne!(read(&dirs[0], "keys.vault"), first, "a number is never used twice");
    }
    #[test]
    fn old_keys_move_once_and_leave_the_old_place_at_the_next_start() {
        let dir = tempfile::tempdir().unwrap();
        let old = old(&[("vast", "made-up-vast"), ("icepick", "sk-ip-made-up")]);
        let first = vault(dir.path(), &old);
        assert_eq!(get(&first, "vast").as_deref(), Some("made-up-vast"));
        assert_eq!(get(&first, "icepick").as_deref(), Some("sk-ip-made-up"));
        assert_eq!(
            (*old.asked.lock().unwrap(), old.keys.lock().unwrap().len()),
            ((1, 0), 2),
            "the version before can come back"
        );
        for _ in 0..2 {
            let next = vault(dir.path(), &old);
            assert_eq!(get(&next, "vast").as_deref(), Some("made-up-vast"));
            assert_eq!((*old.asked.lock().unwrap(), old.keys.lock().unwrap().len()), ((1, 1), 0));
        }
        assert_eq!(names(dir.path()), ["keys.vault", "vault.key"]);
    }
    #[test]
    fn without_old_keys_nothing_is_ever_asked_again() {
        let dir = tempfile::tempdir().unwrap();
        let old = Old::default();
        assert_eq!(get(&vault(dir.path(), &old), "vast"), None);
        vault(dir.path(), &old).set("vast", None).unwrap();
        assert_eq!(*old.asked.lock().unwrap(), (1, 0));
    }
    #[test]
    fn an_old_place_that_fails_is_an_error_and_makes_no_empty_vault() {
        let dir = tempfile::tempdir().unwrap();
        let refuses = Old {
            refuses: true,
            ..Old::default()
        };
        vault(dir.path(), &refuses).get("vast").unwrap_err();
        assert_eq!(names(dir.path()), [""; 0]);
    }
    #[test]
    fn old_copies_go_later_if_the_system_refuses_but_no_question_comes_twice() {
        for (asks, times) in [(true, 1), (false, 2)] {
            let dir = tempfile::tempdir().unwrap();
            let some = Old {
                asks,
                ..old(&[("vast", "a")])
            };
            assert_eq!(get(&vault(dir.path(), &some), "vast").as_deref(), Some("a"));
            let refuses = Old {
                refuses: true,
                ..some.clone()
            };
            for _ in 0..2 {
                assert_eq!(get(&vault(dir.path(), &refuses), "vast").as_deref(), Some("a"));
            }
            assert_eq!(some.asked.lock().unwrap().1, times);
            // Now it is possible.
            assert_eq!(get(&vault(dir.path(), &some), "vast").as_deref(), Some("a"));
            assert_eq!(some.keys.lock().unwrap().is_empty(), !asks);
            assert_eq!(names(dir.path()), ["keys.vault", "vault.key"]);
        }
    }
    #[test]
    fn a_vault_that_cannot_be_opened_is_kept_and_a_new_one_begins() {
        let changed = |text: &str| text.replacen('0', "1", 1);
        for (name, change) in [
            ("vault.key", (&|_: &str| String::new()) as &dyn Fn(&str) -> String),
            ("vault.key", &|_| hex(&[7; KEY_LEN])),
            ("keys.vault", &changed),
            ("keys.vault", &|text| text.replace("vault 1", "vault 2")),
            ("keys.vault", &|_| String::new()),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let vault = vault(dir.path(), &Old::default());
            vault.set("vast", Some(&Secret::new("made-up-vast"))).unwrap();
            let path = dir.path().join(name);
            let text = fs::read_to_string(&path).unwrap();
            assert_ne!(change(&text), text);
            fs::write(&path, change(&text)).unwrap();
            assert_eq!(get(&vault, "vast"), None, "{name}");
            assert_eq!(
                names(dir.path())
                    .iter()
                    .filter(|n| n.starts_with("keys.vault.broken-"))
                    .count(),
                1
            );
            vault.set("vast", Some(&Secret::new("new"))).unwrap();
            assert_eq!(get(&vault, "vast").as_deref(), Some("new"));
        }
    }
}
