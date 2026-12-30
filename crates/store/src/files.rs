use crate::{
    disk::{self, Lock, PRIVATE},
    run,
};
use async_trait::async_trait;
use icepick_model::{Closed, Error, Rental, Result, Settings, ports::Store};
use serde_json::{Map, Value, json};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::Mutex;

/// `settings.json`, `running.json` and `history.jsonl`.
pub struct Files(Arc<Mutex<Folder>>);
impl Files {
    pub(crate) fn new(folder: Folder) -> Self {
        Self(Arc::new(Mutex::new(folder)))
    }
}
#[async_trait]
impl Store for Files {
    async fn settings(&self) -> Result<Settings> {
        run(&self.0, Folder::settings).await
    }
    async fn save_settings(&self, settings: &Settings) -> Result<()> {
        let settings = settings.clone();
        run(&self.0, move |f| f.save_settings(&settings)).await
    }
    async fn running(&self) -> Result<Option<Rental>> {
        run(&self.0, Folder::running).await
    }
    async fn set_running(&self, rental: Option<&Rental>) -> Result<()> {
        let rental = rental.cloned();
        run(&self.0, move |f| f.set_running(rental.as_ref())).await
    }
    async fn last(&self) -> Result<Option<Closed>> {
        run(&self.0, Folder::last).await
    }
    async fn history(&self) -> Result<Vec<Closed>> {
        run(&self.0, Folder::history).await
    }
    async fn add_closed(&self, closed: &Closed) -> Result<()> {
        let closed = closed.clone();
        run(&self.0, move |f| f.add_closed(&closed)).await
    }
}

pub(crate) struct Folder {
    settings: PathBuf,
    running: PathBuf,
    history: PathBuf,
    /// One in each folder: two programs with other settings for one of them would rent two GPUs with the same keys.
    _locks: [Lock; 2],
}
/// The settings without the lock, for the moment before anybody has the session. What cannot be read has its usual value.
pub(crate) fn settings_now(config: &Path) -> Settings {
    let content = std::fs::read(config.join("settings.json")).unwrap_or_default();
    understood(&serde_json::from_slice(&content).unwrap_or_default())
}
/// There is no note about a GPU, and nobody has the session.
pub(crate) fn at_rest(config: &Path, state: &Path) -> bool {
    let noted = state.join("running.json").try_exists().unwrap_or(true);
    !noted && Folder::open(config, state).is_ok()
}
impl Folder {
    pub fn open(config: &Path, state: &Path) -> Result<Self> {
        Ok(Self {
            settings: config.join("settings.json"),
            running: state.join("running.json"),
            history: state.join("history.jsonl"),
            _locks: [Lock::take(&state.join("lock"))?, Lock::take(&config.join("owner.lock"))?],
        })
    }

    fn settings(&self) -> Result<Settings> {
        Ok(understood(&self.raw_settings()?))
    }
    pub fn save_settings(&self, settings: &Settings) -> Result<()> {
        let old = self.raw_settings()?;
        let mut new = json!(settings);
        keep_unknown(&mut new, &old, &json!(understood(&old)));
        disk::write(&self.settings, format!("{new:#}\n").as_bytes(), PRIVATE)
    }
    fn raw_settings(&self) -> Result<Value> {
        let Some(content) = disk::read(&self.settings)? else {
            return Ok(json!({}));
        };
        if let Ok(raw @ Value::Object(_)) = serde_json::from_slice(&content) {
            return Ok(raw);
        }
        let aside = disk::keep_aside(&self.settings, &content)?;
        // Not deleted: without this file the next launch would take over the old program once more.
        disk::write(&self.settings, b"{}\n", PRIVATE)?;
        tracing::warn!(
            "The settings were broken and are back to normal. The broken file is {}",
            aside.display()
        );
        Ok(json!({}))
    }

    fn running(&self) -> Result<Option<Rental>> {
        let Some(content) = disk::read(&self.running)? else {
            return Ok(None);
        };
        serde_json::from_slice(&content).map(Some).map_err(|_| {
            Error::Other(format!(
                "The note about a rented GPU is broken: {}. A GPU may still cost money. Look at the website of your provider.",
                self.running.display()
            ))
        })
    }
    /// A broken note stays where it is until here, so that nobody reads "nothing runs" before.
    fn set_running(&self, rental: Option<&Rental>) -> Result<()> {
        if let Some(content) = disk::read(&self.running)?
            && serde_json::from_slice::<Rental>(&content).is_err()
        {
            disk::keep_aside(&self.running, &content)?;
        }
        match rental {
            Some(rental) => disk::write(&self.running, format!("{:#}\n", json!(rental)).as_bytes(), PRIVATE),
            None => disk::remove(&self.running),
        }
    }

    /// The newest line that can be read.
    fn last(&self) -> Result<Option<Closed>> {
        Ok(self.newest(1)?.pop())
    }
    fn history(&self) -> Result<Vec<Closed>> {
        self.newest(Closed::KEPT)
    }
    /// So many of the lines that can be read, in the order of the file.
    fn newest(&self, most: usize) -> Result<Vec<Closed>> {
        let content = disk::read(&self.history)?.unwrap_or_default();
        let lines = content.rsplit(|b| *b == b'\n');
        let mut sessions: Vec<Closed> = lines
            .filter_map(|line| serde_json::from_slice(line).ok())
            .take(most)
            .collect();
        sessions.reverse();
        Ok(sessions)
    }
    fn add_closed(&self, closed: &Closed) -> Result<()> {
        let mut content = disk::read(&self.history)?.unwrap_or_default();
        if content.last().is_some_and(|b| *b != b'\n') {
            content.push(b'\n');
        }
        content.extend(format!("{}\n", json!(closed)).into_bytes());
        disk::write(&self.history, &content, PRIVATE)
    }
}

/// The settings that this version can read. Every other value counts as not set, the rest stays valid.
fn understood(raw: &Value) -> Settings {
    let fits = |v: &Value| serde_json::from_value::<Settings>(v.clone()).is_ok();
    let good = readable(raw, &fits).unwrap_or_default();
    serde_json::from_value(good).unwrap_or_default()
}
fn readable(raw: &Value, fits: &dyn Fn(&Value) -> bool) -> Option<Value> {
    if fits(raw) {
        return Some(raw.clone());
    }
    let mut good = Map::new();
    for (name, value) in raw.as_object()? {
        if let Some(value) = readable(value, &|v| fits(&json!({ name: v }))) {
            good.insert(name.clone(), value);
        }
    }
    Some(Value::Object(good)).filter(|v| fits(v))
}
/// Puts back the fields of `old` that this version does not know. `known` is what it understood of `old`:
/// a field that is there but not in `new` was removed by the user.
fn keep_unknown(new: &mut Value, old: &Value, known: &Value) {
    let (Some(new), Some(old)) = (new.as_object_mut(), old.as_object()) else {
        return;
    };
    for (name, value) in old {
        match (known.get(name), new.get_mut(name)) {
            (None, None) => {
                new.insert(name.clone(), value.clone());
            }
            (Some(known), Some(new)) => keep_unknown(new, value, known),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use chrono::{TimeZone, Utc};
    use icepick_model::{Ai, Cloud, Gpu, Offer, OfferId, Place, Provider, StopReason, Usd, settings::ProviderSettings};
    use std::fs;

    fn folder(dir: &Path) -> Folder {
        Folder::open(dir, dir).unwrap()
    }
    #[test]
    fn the_start_knows_if_a_gpu_is_on_and_what_the_user_wants() {
        let dir = tempfile::tempdir().unwrap();
        assert!(at_rest(dir.path(), dir.path()) && settings_now(dir.path()).auto_update);
        let own = folder(dir.path());
        assert!(!at_rest(dir.path(), dir.path()), "somebody has the session");
        let by_hand = Settings {
            auto_update: false,
            ..Settings::default()
        };
        own.save_settings(&by_hand).unwrap();
        own.set_running(Some(&rental())).unwrap();
        drop(own);
        assert!(!at_rest(dir.path(), dir.path()), "a GPU is on");
        assert!(!settings_now(dir.path()).auto_update);
        folder(dir.path()).set_running(None).unwrap();
        assert!(at_rest(dir.path(), dir.path()));
        // A file of a version without updates, and one that somebody wrote by hand.
        for text in [r#"{"port":9000}"#, r#"{"auto_update":"maybe","port":9000}"#] {
            fs::write(dir.path().join("settings.json"), text).unwrap();
            let settings = settings_now(dir.path());
            assert_eq!((settings.auto_update, settings.port), (true, 9000));
        }
        fs::write(dir.path().join("settings.json"), "{").unwrap();
        assert_eq!(settings_now(dir.path()), Settings::default());
    }
    fn rental() -> Rental {
        Rental {
            pod: "pod-1".into(),
            boot_id: "0123456789abcdef".into(),
            offer: Offer {
                id: OfferId {
                    provider: Provider::Vast,
                    reference: "42".into(),
                },
                gpu: Gpu {
                    name: "RTX 5090".into(),
                    vram_gb: 32,
                    vram_mib: None,
                },
                place: Place::default(),
                price: Usd::cents(63),
                traffic_per_gb: Usd::ZERO,
                net_mbps: None,
                reliability: Some(99.6),
                interruptible: false,
                host_ram_gb: None,
            },
            since: Utc.with_ymd_and_hms(2026, 12, 23, 14, 0, 0).unwrap(),
            limits: None,
            stopping: false,
            key_tail: String::new(),
        }
    }
    fn closed(seconds: i64) -> Closed {
        Closed {
            provider: Provider::Lium,
            spent: Usd::cents(146),
            seconds,
            ended: Utc.with_ymd_and_hms(2026, 12, 23, 14, 0, 0).unwrap(),
            at_most: false,
            gpu: Some("RTX 5090".into()),
            ai: Some(Ai::Muse),
            place: Some("Spain".into()),
            written: 1_000,
            read: 20_000,
            reason: Some(StopReason::Idle),
            boot_id: Some("0123456789abcdef".into()),
        }
    }
    fn asides(dir: &Path) -> Vec<PathBuf> {
        let all = fs::read_dir(dir).unwrap().map(|f| f.unwrap().path());
        all.filter(|p| p.to_str().unwrap().contains(".broken-")).collect()
    }

    #[test]
    fn settings_come_back_as_they_were_saved() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        assert_eq!(files.settings().unwrap(), Settings::default());
        assert!(!files.settings.exists());
        let mut settings = Settings {
            port: 9000,
            image: Some("sha256:ab".into()),
            ..Settings::default()
        };
        settings.providers.insert(Provider::Lium, ProviderSettings::default());
        files.save_settings(&settings).unwrap();
        assert_eq!(files.settings().unwrap(), settings);
        assert!(files.settings.exists());
    }
    #[test]
    fn fields_of_a_newer_version_survive_a_save() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        let newer = json!({
            "port": 9000, "theme": {"dark": true},
            "providers": {
                "vast": {"price_cap": 900_000, "cloud": "secure", "regions": ["eu"]},
                "lium": {"price_cap": 500_000, "cloud": "of the next version"},
                "hyperstack": {"price_cap": 1}
            }
        });
        fs::write(&files.settings, newer.to_string()).unwrap();

        let mut settings = files.settings().unwrap();
        assert_eq!((settings.port, settings.providers.len()), (9000, 2));
        // The price limit counts although the value beside it is unknown.
        let lium = settings.provider(Provider::Lium);
        assert_eq!((lium.price_cap, lium.cloud), (Usd::cents(50), Cloud::Secure));

        settings.port = 9001;
        settings.providers.remove(&Provider::Lium);
        files.save_settings(&settings).unwrap();
        assert_eq!(files.settings().unwrap(), settings);
        let saved: Value = serde_json::from_slice(&fs::read(&files.settings).unwrap()).unwrap();
        assert_eq!(saved["port"], 9001);
        assert_eq!(saved["theme"], newer["theme"]);
        assert_eq!(saved["providers"]["vast"], newer["providers"]["vast"]);
        assert_eq!(saved["providers"]["hyperstack"], newer["providers"]["hyperstack"]);
        assert_eq!(saved["providers"].get("lium"), None, "the user removed it");
    }
    #[test]
    fn one_wrong_value_does_not_reset_the_others() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        fs::write(
            &files.settings,
            r#"{"port": "abc", "context": {}, "model": "of-a-later-version", "idle_minutes": 10}"#,
        )
        .unwrap();
        let expected = Settings {
            idle_minutes: 10,
            ..Settings::default()
        };
        assert_eq!(files.settings().unwrap(), expected);
        assert!(asides(dir.path()).is_empty());
    }
    #[test]
    fn broken_settings_are_kept_aside() {
        for broken in ["", "{\"port\": 90", "[]", "null"] {
            let dir = tempfile::tempdir().unwrap();
            let files = folder(dir.path());
            fs::write(&files.settings, broken).unwrap();
            assert_eq!(files.settings().unwrap(), Settings::default());
            let aside = asides(dir.path());
            assert_eq!(aside.len(), 1);
            assert_eq!(fs::read_to_string(&aside[0]).unwrap(), broken);
            assert!(files.settings.exists());
            files.save_settings(&Settings::default()).unwrap();
            assert_eq!(asides(dir.path()).len(), 1);
        }
    }
    /// With another state folder but the same settings and keys, two programs would rent two GPUs.
    #[test]
    fn two_programs_with_one_common_folder_exclude_each_other() {
        let [config, state, other] = [(); 3].map(|()| tempfile::tempdir().unwrap());
        let first = Folder::open(config.path(), state.path()).unwrap();
        for (config, state) in [(config.path(), other.path()), (other.path(), state.path())] {
            let error = Folder::open(config, state).err().unwrap();
            assert!(matches!(error, Error::AlreadyRunning(_)), "{error}");
        }
        drop(first);
        Folder::open(config.path(), other.path()).unwrap();
    }
    #[test]
    fn settings_that_cannot_be_read_are_an_error_and_stay() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        fs::create_dir(&files.settings).unwrap();
        assert!(files.settings().unwrap_err().to_string().contains("settings.json"));
        files.save_settings(&Settings::default()).unwrap_err();
        assert!(files.settings.is_dir());
    }

    #[test]
    fn running_is_there_until_it_is_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        assert_eq!(files.running().unwrap(), None);
        files.set_running(None).unwrap();
        files.set_running(Some(&rental())).unwrap();
        drop(files);
        let files = folder(dir.path());
        assert_eq!(files.running().unwrap(), Some(rental()));
        files.set_running(None).unwrap();
        assert_eq!(files.running().unwrap(), None);
    }
    #[test]
    fn a_broken_note_never_reads_as_nothing_runs() {
        for (broken, next) in [("", None), ("null", Some(rental())), ("{\"pod\": \"pod-1\"", None)] {
            let dir = tempfile::tempdir().unwrap();
            let files = folder(dir.path());
            fs::write(&files.running, broken).unwrap();
            for _ in 0..2 {
                let error = files.running().unwrap_err().to_string();
                assert!(
                    error.contains("may still cost money") && error.contains("running.json"),
                    "{error}"
                );
            }
            files.set_running(next.as_ref()).unwrap();
            assert_eq!(files.running().unwrap(), next);
            assert_eq!(fs::read_to_string(&asides(dir.path())[0]).unwrap(), broken);
        }
    }

    #[test]
    fn history_grows_and_a_broken_line_hides_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        assert_eq!(files.last().unwrap(), None);
        files.add_closed(&closed(1)).unwrap();
        files.add_closed(&closed(2)).unwrap();
        assert_eq!(files.last().unwrap(), Some(closed(2)));
        let mut text = fs::read_to_string(&files.history).unwrap();
        text.push_str("{\"provider\": \"li");
        fs::write(&files.history, &text).unwrap();
        assert_eq!(files.last().unwrap(), Some(closed(2)));
        files.add_closed(&closed(3)).unwrap();
        assert_eq!(files.last().unwrap(), Some(closed(3)));
        let lines = fs::read_to_string(&files.history).unwrap();
        assert!(lines.starts_with(&text) && lines.lines().count() == 4, "{lines}");
        assert_eq!(files.history().unwrap(), [closed(1), closed(2), closed(3)]);
    }
    /// The first lines are as versions without statistics wrote them.
    #[test]
    fn the_history_of_older_versions_is_read_too() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        assert_eq!(files.history().unwrap(), []);
        let old = [
            r#"{"provider":"vast","spent":500000,"seconds":3600,"ended":"2026-12-20T10:00:00Z"}"#,
            "not a line of ours",
            r#"{"provider":"lium","spent":1460000,"seconds":8342,"ended":"2026-12-21T10:00:00Z","at_most":true}"#,
            r#"{"provider":"of a later version","spent":1}"#,
            "",
        ];
        fs::write(&files.history, old.join("\n")).unwrap();
        files.add_closed(&closed(3)).unwrap();
        let history = files.history().unwrap();
        let read: Vec<_> = history.iter().map(|c| (c.spent, c.at_most, c.gpu.is_some())).collect();
        let cents = Usd::cents;
        assert_eq!(
            read,
            [
                (cents(50), false, false),
                (cents(146), true, false),
                (cents(146), false, true)
            ]
        );
        assert_eq!(files.last().unwrap(), Some(closed(3)));
    }
    #[test]
    fn only_the_newest_sessions_of_a_long_history_are_read() {
        let dir = tempfile::tempdir().unwrap();
        let files = folder(dir.path());
        let line = |i| format!("{}\n", json!(closed(i)));
        let all = Closed::KEPT as i64 + 5;
        fs::write(&files.history, (0..all).map(line).collect::<String>()).unwrap();
        let history = files.history().unwrap();
        assert_eq!((history.len(), history[0].seconds), (Closed::KEPT, 5));
        assert_eq!(history.last().unwrap().seconds, all - 1);
    }
}
