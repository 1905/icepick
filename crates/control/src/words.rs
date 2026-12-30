//! The messages: one JSON object per line, each with the version. The types of `model` without `Serialize` get their form here.
use icepick_model::{
    Ai, Command, GpuPreference, KeyReport, OfferId, Provider, Secret, Settings, Snapshot, Usd, settings::ProviderSettings,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::sync::Arc;

/// Goes up with every change of a message, and of a type of `model` in it.
pub const VERSION: u32 = 13;
/// A question is short. The longest one has all settings in it.
pub const LONGEST_ASK: usize = 64 * 1024;
/// A snapshot has every offer and the log.
pub const LONGEST_ANSWER: usize = 16 * 1024 * 1024;

/// The first line of a connection says what it is for.
#[derive(Serialize, Deserialize)]
pub enum Ask {
    /// Snapshots until one side ends. Only here [`Ask::Send`] may follow.
    Watch,
    Send(#[serde(with = "CommandForm")] Command),
    TestKey {
        provider: Provider,
        #[serde(with = "secret")]
        key: Secret,
    },
    IcepickKey,
}
#[derive(Serialize, Deserialize)]
pub enum Answer {
    Snapshot(Arc<Snapshot>),
    Key(#[serde(with = "KeyReportForm")] KeyReport),
    Secret(#[serde(with = "secret")] Secret),
    /// The question comes from another version.
    NotUnderstood,
}

#[derive(Serialize, Deserialize)]
struct Line<T> {
    icepick: u32,
    message: T,
}
pub fn write<T: Serialize>(message: T) -> serde_json::Result<String> {
    serde_json::to_string(&Line {
        icepick: VERSION,
        message,
    })
}
/// `None`: from another version. The error of the parser can quote the line, and a line can hold a key, so it is dropped here.
pub fn read<T: DeserializeOwned>(line: &str) -> Option<T> {
    let line = serde_json::from_str::<Line<T>>(line).ok()?;
    (line.icepick == VERSION).then_some(line.message)
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Command")]
enum CommandForm {
    Start(Option<OfferId>),
    StartWith(Ai, Option<OfferId>),
    StartOptions {
        offer: Option<OfferId>,
        ai: Option<Ai>,
        vpn: Option<bool>,
        gpu: Option<GpuPreference>,
    },
    Stop,
    Dismiss,
    Forget,
    Refresh(Option<Provider>),
    SaveProvider {
        provider: Provider,
        #[serde(with = "maybe_secret")]
        key: Option<Secret>,
        settings: ProviderSettings,
    },
    RemoveProvider(Provider),
    SaveSettings(Settings),
    SetupOpenCode {
        name: String,
    },
    NewIcepickKey,
}
#[derive(Serialize, Deserialize)]
#[serde(remote = "KeyReport")]
enum KeyReportForm {
    Works {
        balance: Usd,
        free_5090: u32,
        cheapest: Option<Usd>,
    },
    Refused,
    Silent(String),
}

/// The one place where a key becomes text: it goes to a program of the same user, over a private socket.
mod secret {
    use icepick_model::Secret;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(key: &Secret, s: S) -> Result<S::Ok, S::Error> {
        key.expose().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Secret, D::Error> {
        String::deserialize(d).map(Secret::new)
    }
}
mod maybe_secret {
    use icepick_model::Secret;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(key: &Option<Secret>, s: S) -> Result<S::Ok, S::Error> {
        key.as_ref().map(Secret::expose).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Secret>, D::Error> {
        Ok(Option::<String>::deserialize(d)?.map(Secret::new))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn over_the_wire(command: Command) -> Command {
        let line = write(Ask::Send(command)).unwrap();
        assert!(!line.contains('\n'));
        let Some(Ask::Send(command)) = read(&line) else {
            panic!("a command")
        };
        command
    }
    #[test]
    fn every_command_arrives_as_it_was() {
        let settings = ProviderSettings {
            price_cap: Usd::cents(75),
            ..ProviderSettings::default()
        };
        let save = |key| Command::SaveProvider {
            provider: Provider::Vast,
            key,
            settings: settings.clone(),
        };
        let offer = icepick_fakes::offers().remove(0).id;
        for command in [
            Command::Start(None),
            Command::Start(Some(offer.clone())),
            Command::StartWith(Ai::Muse, Some(offer.clone())),
            Command::StartOptions {
                offer: Some(offer),
                ai: Some(Ai::Muse),
                vpn: Some(true),
                gpu: Some(GpuPreference::RtxPro4500),
            },
            Command::StartOptions {
                offer: None,
                ai: Some(Ai::Qwen),
                vpn: None,
                gpu: Some(GpuPreference::Rtx3090),
            },
            Command::StartOptions {
                offer: None,
                ai: None,
                vpn: Some(false),
                gpu: Some(GpuPreference::Gb24),
            },
            Command::Stop,
            Command::Dismiss,
            Command::Forget,
            Command::Refresh(None),
            Command::Refresh(Some(Provider::Lium)),
            save(None),
            save(Some(Secret::new("a \"key\"\\ with odd letters"))),
            Command::RemoveProvider(Provider::RunPod),
            Command::SaveSettings(Settings {
                gpu: GpuPreference::Rtx4090,
                daily_budget: Some(Usd::cents(500)),
                monthly_budget: Some(Usd::cents(10_000)),
                stop_at_budget: false,
                image: Some("one\nline".into()),
                opencode_name: "Private 5090".into(),
                ..Settings::default()
                    .with_effort(Ai::Qwen, icepick_model::Effort::Low)
                    .with_effort(Ai::Muse, icepick_model::Effort::XHigh)
            }),
            Command::SetupOpenCode {
                name: "Private 5090".into(),
            },
            Command::NewIcepickKey,
        ] {
            assert_eq!(over_the_wire(command.clone()), command);
        }
    }
    #[test]
    fn every_state_arrives_as_it_was() {
        for scene in icepick_fakes::scenes::all() {
            let line = write(Answer::Snapshot(scene.snapshot.clone().into())).unwrap();
            assert!(line.len() < LONGEST_ANSWER / 100);
            let Some(Answer::Snapshot(there)) = read(&line) else {
                panic!("a snapshot")
            };
            assert_eq!(*there, scene.snapshot, "{}", scene.name);
        }
    }
    /// It goes over the wire with every snapshot, so even the longest one has to fit.
    #[test]
    fn a_full_history_fits() {
        let mut s = icepick_fakes::scenes::get("ready").unwrap();
        let long = icepick_fakes::scenes::history()
            .into_iter()
            .cycle()
            .take(icepick_model::Closed::KEPT)
            .map(|closed| icepick_model::Closed {
                boot_id: Some("0123456789abcdef".into()),
                ..closed
            });
        s.history = Arc::new(long.collect());
        s.settings.daily_budget = Some(Usd::cents(250));
        let line = write(Answer::Snapshot(s.clone().into())).unwrap();
        assert!(line.len() < LONGEST_ANSWER / 10, "{}", line.len());
        let Some(Answer::Snapshot(there)) = read(&line) else {
            panic!("a snapshot")
        };
        assert_eq!(*there, s);
    }
    #[test]
    fn another_version_is_not_guessed_at() {
        for line in [
            "",
            "GET / HTTP/1.1",
            r#"{"icepick":12,"message":"Watch"}"#,
            r#"{"icepick":13}"#,
            r#"{"icepick":13,"message":"New"}"#,
        ] {
            assert!(read::<Ask>(line).is_none(), "{line}");
        }
        assert!(matches!(read(r#"{"icepick":13,"message":"Watch"}"#), Some(Ask::Watch)));
    }
}
