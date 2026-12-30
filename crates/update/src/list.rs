//! The signed list of one release: `latest.json`. `packaging/latest.py` makes it.
use base64::{Engine, prelude::BASE64_STANDARD};
use icepick_model::{Edition, Time};
use ring::signature::{ED25519, UnparsedPublicKey};
use semver::Version;
use serde::Deserialize;
use std::collections::BTreeMap;

/// No package is larger. It is 13 MB now.
const LARGEST: u64 = 200 << 20;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct List {
    pub version: Version,
    pub tag: String,
    #[serde(with = "chrono::serde::ts_seconds")]
    pub built: Time,
    /// Plain lines.
    pub notes: String,
    /// For each system.
    packages: BTreeMap<String, Package>,
}
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Package {
    /// The name of the file, beside the list.
    pub name: String,
    pub size: u64,
    pub sha256: String,
}
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Bad {
    #[error("the list of the new version is not signed by us")]
    NotSigned,
    #[error("the list of the new version cannot be understood: {0}")]
    Broken(&'static str),
}

/// The file. The list is a text in it, so that what is signed and what is read are the same bytes.
#[derive(Deserialize)]
struct Signed {
    list: String,
    signature: String,
}
impl List {
    /// Looks at the signature first. Nothing else in the file counts before that. The signed text begins with the line of the edition, so a
    /// signature for something else is never one for its list.
    pub fn read(file: &[u8], edition: &Edition, key: &[u8]) -> Result<Self, Bad> {
        let signed: Signed = serde_json::from_slice(file).map_err(|_| Bad::Broken("it is no list"))?;
        let signature = BASE64_STANDARD.decode(&signed.signature).map_err(|_| Bad::NotSigned)?;
        let message = [edition.list, &signed.list].concat();
        UnparsedPublicKey::new(&ED25519, key)
            .verify(message.as_bytes(), &signature)
            .map_err(|_| Bad::NotSigned)?;
        let list: Self = serde_json::from_str(&signed.list).map_err(|_| Bad::Broken("a part is missing"))?;
        list.good(edition)
    }
    /// A mistake at the packaging must not get into anybody's folder either.
    fn good(self, edition: &Edition) -> Result<Self, Bad> {
        let full = self.version.pre.is_empty() && self.version.build.is_empty() && self.tag == format!("v{}", self.version);
        match edition.release {
            None if !full => return Err(Bad::Broken("it is not for a full release")),
            Some(tag) if number(&self.version).is_none() || self.tag != tag => return Err(Bad::Broken("it is not for a try")),
            _ => {}
        }
        let plain = |b: u8| b.is_ascii_alphanumeric() || b"._-".contains(&b);
        for package in self.packages.values() {
            let name = &package.name;
            if name.starts_with('.') || name.is_empty() || !name.bytes().all(plain) {
                return Err(Bad::Broken("a file has an odd name"));
            }
            if package.size == 0 || package.size > LARGEST {
                return Err(Bad::Broken("a file has an odd size"));
            }
            if package.sha256.len() != 64 || !package.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(Bad::Broken("a file has no checksum"));
            }
        }
        Ok(self)
    }
    pub fn package(&self, system: &str) -> Option<&Package> {
        self.packages.get(system)
    }
}

/// The 12 in `0.3.5-dev.12`. `None`: this is no try.
fn number(version: &Version) -> Option<u64> {
    version
        .pre
        .strip_prefix("dev.")?
        .parse()
        .ok()
        .filter(|_| version.build.is_empty())
}
/// The number of a try only grows. The version before it can be lower, so that also an older branch can be tried.
pub fn is_newer(edition: &Edition, new: &Version, old: &Version) -> bool {
    match edition.release {
        None => new > old,
        Some(_) => number(new) > number(old),
    }
}

pub fn key(edition: &Edition) -> Vec<u8> {
    #[cfg(feature = "try")]
    if let Ok(other) = std::env::var("ICEPICK_UPDATE_TEST_KEY") {
        return decoded(&other);
    }
    decoded(edition.list_key)
}
/// Empty if it is no key. Then no signature is right.
fn decoded(key: &str) -> Vec<u8> {
    BASE64_STANDARD.decode(key.trim()).unwrap_or_default()
}

/// Lists and packages for tests, signed with a key of their own.
#[cfg(test)]
pub mod testing {
    use super::*;
    use icepick_model::edition::{DEV, ICEPICK};
    use ring::{
        digest,
        signature::{Ed25519KeyPair, KeyPair},
    };
    use serde_json::{Value, json};

    fn pair(seed: u8) -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap()
    }
    pub fn test_key() -> Vec<u8> {
        pair(7).public_key().as_ref().to_vec()
    }
    pub fn sum(content: &[u8]) -> String {
        let sum = digest::digest(&digest::SHA256, content);
        sum.as_ref().iter().map(|b| format!("{b:02x}")).collect()
    }
    pub fn value(version: &str, system: &str, name: &str, content: &[u8]) -> Value {
        json!({
            "version": version, "tag": format!("v{version}"), "built": 1_798_107_600, "notes": "Better.",
            "packages": { system: { "name": name, "size": content.len(), "sha256": sum(content) } }
        })
    }
    pub fn signed_by(seed: u8, list: &Value) -> Vec<u8> {
        signed_for(&ICEPICK, seed, list)
    }
    pub fn signed_for(edition: &Edition, seed: u8, list: &Value) -> Vec<u8> {
        let list = list.to_string();
        let signature = pair(seed).sign([edition.list, &list].concat().as_bytes());
        let signature = BASE64_STANDARD.encode(signature.as_ref());
        json!({ "list": list, "signature": signature }).to_string().into_bytes()
    }
    pub fn signed(list: &Value) -> Vec<u8> {
        signed_by(7, list)
    }
    /// Like [`value`] and [`signed`], for the other edition.
    pub fn dev_list(version: &str, system: &str, name: &str, content: &[u8]) -> Vec<u8> {
        let mut list = value(version, system, name, content);
        list["tag"] = "icepick-dev".into();
        signed_for(&DEV, 7, &list)
    }
}

#[cfg(test)]
mod tests {
    use super::{testing::*, *};
    use icepick_model::edition::{DEV, ICEPICK};
    use serde_json::{Value, json};

    fn list() -> Value {
        value("0.3.1", "linux-x86_64", "icepick-0.3.1-linux-x86_64.tar.gz", b"package")
    }
    fn read(file: &[u8]) -> Result<List, Bad> {
        List::read(file, &ICEPICK, &test_key())
    }
    fn why(list: Value) -> Bad {
        read(&signed(&list)).unwrap_err()
    }
    #[test]
    fn a_signed_list_says_what_is_new() {
        let read = read(&signed(&list())).unwrap();
        assert_eq!((read.version.to_string(), read.notes.as_str()), ("0.3.1".into(), "Better."));
        assert_eq!(read.package("linux-x86_64").unwrap().size, 7);
        assert_eq!(read.package("windows-x86_64"), None);
    }
    #[test]
    fn nothing_counts_without_our_signature() {
        let file = signed(&list());
        let refused = |file: &[u8]| assert_eq!(read(file), Err(Bad::NotSigned));
        refused(&signed_by(8, &list()));
        // The version is another one, and the signature is still the old one.
        let text = String::from_utf8(file.clone()).unwrap();
        assert!(text.contains("0.3.1"));
        refused(text.replace("0.3.1", "9.3.1").as_bytes());
        // As packaging/all.sh leaves it without the key.
        let mut without: Value = serde_json::from_slice(&file).unwrap();
        for signature in ["", "AAAA", "no base64"] {
            without["signature"] = signature.into();
            refused(without.to_string().as_bytes());
        }
        // The signature is for the text of a list, not for any text.
        let bare = list().to_string();
        let signature = ring::signature::Ed25519KeyPair::from_seed_unchecked(&[7; 32])
            .unwrap()
            .sign(bare.as_bytes());
        let signature = BASE64_STANDARD.encode(signature.as_ref());
        refused(json!({ "list": bare, "signature": signature }).to_string().as_bytes());
        assert_eq!(List::read(&file, &ICEPICK, &[]), Err(Bad::NotSigned));
        assert_eq!(read(b"<html>"), Err(Bad::Broken("it is no list")));
    }
    #[test]
    fn a_mistake_at_the_packaging_is_no_update() {
        let with = |path: &[&str], new: Value| {
            let mut list = list();
            let mut at = &mut list;
            for name in path {
                at = &mut at[name];
            }
            *at = new;
            why(list)
        };
        let package = |name| ["packages", "linux-x86_64", name];
        for name in [
            "../icepick.tar.gz",
            "a/b.tar.gz",
            r"a\b.zip",
            ".hidden",
            "",
            "https://elsewhere",
        ] {
            assert_eq!(
                with(&package("name"), name.into()),
                Bad::Broken("a file has an odd name"),
                "{name}"
            );
        }
        for size in [0, u64::MAX] {
            assert_eq!(with(&package("size"), size.into()), Bad::Broken("a file has an odd size"));
        }
        assert_eq!(with(&package("sha256"), "abc".into()), Bad::Broken("a file has no checksum"));
        assert_eq!(with(&["tag"], "v0.3.2".into()), Bad::Broken("it is not for a full release"));
        assert_eq!(with(&["version"], "new".into()), Bad::Broken("a part is missing"));
        let early = value("0.4.0-rc.1", "linux-x86_64", "a.tar.gz", b"package");
        assert_eq!(why(early), Bad::Broken("it is not for a full release"));
    }
    /// Not even with the same key, and they have two.
    #[test]
    fn no_edition_takes_a_list_of_the_other_one() {
        let usual = signed(&list());
        let dev = dev_list(
            "0.3.5-dev.12",
            "mac-x86_64",
            "Icepick-Dev-0.3.5-dev.12-mac-x86_64.zip",
            b"package",
        );
        let read_dev = |file: &[u8]| List::read(file, &DEV, &test_key());
        assert_eq!(
            (read(&usual).unwrap().tag, read_dev(&dev).unwrap().tag),
            ("v0.3.1".into(), "icepick-dev".into())
        );
        assert_eq!((read(&dev), read_dev(&usual)), (Err(Bad::NotSigned), Err(Bad::NotSigned)));
        // Signed with the right line, but for something else.
        let odd = |list: Value| read_dev(&signed_for(&DEV, 7, &list)).unwrap_err();
        assert_eq!(odd(list()), Bad::Broken("it is not for a try"));
        for version in [
            "0.3.5",
            "0.3.5-rc.1",
            "0.3.5-dev",
            "0.3.5-dev.new",
            "0.3.5-dev.1.2",
            "0.3.5-dev.12+x",
        ] {
            let mut list = value(version, "mac-x86_64", "a.zip", b"package");
            list["tag"] = "icepick-dev".into();
            assert_eq!(odd(list), Bad::Broken("it is not for a try"), "{version}");
        }
        let mut try_as_release = value("0.3.6-dev.12", "linux-x86_64", "a.tar.gz", b"package");
        assert_eq!(why(try_as_release.clone()), Bad::Broken("it is not for a full release"));
        try_as_release["tag"] = "icepick-dev".into();
        assert_eq!(why(try_as_release), Bad::Broken("it is not for a full release"));
    }
    #[test]
    fn only_the_number_of_a_try_counts() {
        let version = |text: &str| Version::parse(text).unwrap();
        let dev = |new, old| is_newer(&DEV, &version(new), &version(old));
        assert!(dev("0.3.5-dev.13", "0.3.5-dev.12") && dev("0.3.5-dev.100", "0.3.5-dev.99"));
        assert!(dev("0.3.4-dev.13", "0.4.0-dev.12"), "a branch from an older version");
        assert!(!dev("0.3.5-dev.12", "0.3.5-dev.12") && !dev("0.4.0-dev.11", "0.3.5-dev.12"));
        let usual = |new, old| is_newer(&ICEPICK, &version(new), &version(old));
        assert!(usual("0.3.6", "0.3.5") && !usual("0.3.5", "0.3.5") && !usual("0.3.4", "0.3.5"));
    }
    #[test]
    fn our_own_keys_are_two_keys() {
        let [usual, dev] = [&ICEPICK, &DEV].map(|edition| decoded(edition.list_key));
        assert_eq!((usual.len(), dev.len()), (32, 32));
        assert_ne!(usual, dev);
    }
}
