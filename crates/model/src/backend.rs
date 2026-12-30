use crate::{
    Account, Ai, Closed, Effort, GpuPreference, Offer, OfferId, Phase, Provider, Rental, Secret, Settings, Time, Usd,
    settings::ProviderSettings,
};
use async_trait::async_trait;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Everything the UI and the CLI can show. Cheap to clone as `Arc`, compared to draw only what changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub phase: Phase,
    /// In the order of [`Provider::ALL`]. Only connected providers.
    pub accounts: Vec<Account>,
    pub market: Market,
    pub settings: Settings,
    /// The last four characters of the key that tools use. While a GPU is on, it is the key of its start.
    pub icepick_key_tail: String,
    /// Connected providers that did not say yet which GPUs with our mark are on.
    #[serde(default)]
    pub unsure: Vec<Unsure>,
    /// GPUs with our mark beside the one in `phase`. They cost money too.
    #[serde(default)]
    pub others: Vec<Rental>,
    /// Of this session, oldest first, never with a secret in it.
    pub log: Arc<Vec<LogLine>>,
    /// The sessions that are over, oldest first, at most [`Closed::KEPT`].
    #[serde(default)]
    pub history: Arc<Vec<Closed>>,
}
impl Snapshot {
    /// A provider bills us now, or we cannot rule it out. "Off" and "nothing costs money" may only be said when this is false.
    pub fn may_cost(&self) -> bool {
        !self.phase_is_free() || !self.unsure.is_empty() || !self.others.is_empty()
    }
    /// Icepick has something to watch or to wait for, so the computer should stay awake. A provider that did not answer is no
    /// reason: nobody knows when it will.
    pub fn has_work(&self) -> bool {
        self.may_cost() && !(self.phase_is_free() && self.others.is_empty() && self.unsure.iter().all(|u| u.silent))
    }
    fn phase_is_free(&self) -> bool {
        !self.phase.paying() && !matches!(self.phase, Phase::Checking { .. } | Phase::Starting(_))
    }
    /// The model of the GPU that is on or starts. Without one, that of the next start.
    pub fn ai(&self) -> Ai {
        match (&self.phase, self.phase.rental()) {
            (Phase::Starting(s), _) => s.ai,
            (_, Some(rental)) => rental.ai(),
            _ => self.settings.ai,
        }
    }
    /// The context of the GPU that is on. Without one, that of the next start.
    pub fn context(&self) -> u32 {
        let limits = self.phase.rental().and_then(|r| r.limits.as_ref());
        limits.map_or_else(|| self.settings.with_ai(self.ai()).context, |l| l.context)
    }
    /// The default reasoning effort for the active model.
    pub fn effort(&self) -> Effort {
        self.settings.effort(self.ai())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unsure {
    pub provider: Provider,
    /// It was asked and gave no answer. `false`: the question is on its way.
    pub silent: bool,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Market {
    pub offers: Arc<Vec<Offer>>,
    /// Providers that still have to answer.
    pub asking: Vec<Provider>,
    pub failed: Vec<(Provider, String)>,
    pub at: Option<Time>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogLine {
    pub at: Time,
    pub text: String,
}

/// What a person can ask for. Questions like "Stop the GPU?" belong to the UI: a command is already confirmed.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// `None`: the best pick, and the next best if it is gone.
    Start(Option<OfferId>),
    /// The same with this model, for one start: the settings stay as they are.
    StartWith(Ai, Option<OfferId>),
    /// Like [`Command::Start`], with optional one-off model, VPN, and GPU overrides that do not change saved settings.
    StartOptions {
        offer: Option<OfferId>,
        ai: Option<Ai>,
        vpn: Option<bool>,
        gpu: Option<GpuPreference>,
    },
    /// Also cancels a start and repeats an unconfirmed stop.
    Stop,
    /// Leave a failed start behind that rented nothing.
    Dismiss,
    /// The user has looked at the website of the provider: the GPU that the new key does not show is gone.
    /// Only for [`crate::Failure::OtherAccount`].
    Forget,
    /// Ask providers for balance and offers. `None`: all.
    Refresh(Option<Provider>),
    /// Only after [`Backend::test_key`] said yes, or without a key to change only the settings.
    SaveProvider {
        provider: Provider,
        key: Option<Secret>,
        settings: ProviderSettings,
    },
    RemoveProvider(Provider),
    SaveSettings(Settings),
    /// Saves the chosen OpenCode display name and writes `opencode.jsonc` (creating its folder if missing).
    SetupOpenCode {
        name: String,
    },
    /// A new key for tools. Counts from the next start.
    NewIcepickKey,
}
#[derive(Clone, Debug, PartialEq)]
pub enum KeyReport {
    Works {
        balance: Usd,
        free_5090: u32,
        cheapest: Option<Usd>,
    },
    Refused,
    Silent(String),
}

/// The one door between the program and its surfaces (window, menu bar, CLI). Implemented by the engine and by a fake.
/// Every method may be called from any thread and any async runtime: the engine does its work on its own runtime.
#[async_trait]
pub trait Backend: Send + Sync {
    fn snapshot(&self) -> Arc<Snapshot>;
    /// Starts with the present snapshot, then one item per change. A slow reader skips to the newest.
    fn updates(&self) -> BoxStream<'static, Arc<Snapshot>>;
    /// Never blocks. A command that does not fit the phase is ignored and logged.
    fn send(&self, command: Command);
    async fn test_key(&self, provider: Provider, key: Secret) -> KeyReport;
    /// For "Copy": the key that tools use. While a GPU is on, it is the key of its start.
    fn icepick_key(&self) -> Secret;
}
