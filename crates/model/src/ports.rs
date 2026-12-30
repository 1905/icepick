//! What the engine needs from the world. Each trait has one real implementation and one fake (`icepick-fakes`).
use crate::{
    Ai, Closed, Download, Effort, Machine, Offer, Provider, Rental, Sample, Secret, Settings, Step, Time, Usd,
    settings::ProviderSettings,
};
use async_trait::async_trait;
use chrono::FixedOffset;
use std::time::Duration;

/// The kinds that the engine treats differently. The text never contains a key, a link or a full request.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("the key is refused")]
    Refused,
    #[error("this GPU is gone")]
    Gone,
    /// The provider cannot rent this one now, for a reason of its own. Nothing is rented.
    #[error("{0}")]
    Unavailable(String),
    #[error("not enough money in the account")]
    NoMoney,
    #[error("no answer: {0}")]
    Silent(String),
    /// Only from [`ProviderApi::rent`]: no clear answer, and no pod with our mark so far. It can still appear and cost money,
    /// so the caller keeps looking for its `boot_id` before it rents again.
    #[error("the GPU may be rented: {0}")]
    MaybeRented(String),
    /// Only from [`ProviderApi::delete`]: the pod is there, but it does not have the name with our mark any more. It still costs money.
    #[error("this pod does not belong to this session, so it was not deleted")]
    NotOurs,
    /// Only from the store: another Icepick has the session. The text names it.
    #[error("{0}")]
    AlreadyRunning(String),
    #[error("{0}")]
    Other(String),
}
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// What to start on the machine. Made by [`Launcher::plan`], passed to [`ProviderApi::rent`] unchanged.
#[derive(Clone, PartialEq)]
pub struct Plan {
    pub image: String,
    pub entrypoint: Vec<String>,
    pub command: Vec<String>,
    /// Contains secrets: links, keys. No `Debug`.
    pub env: Vec<(String, String)>,
    pub ports: Vec<u16>,
    pub disk_gb: u32,
}
impl Plan {
    /// Room for the image and the model. Offers are chosen and priced with it, so every plan asks for the same.
    pub const DISK_GB: u32 = 80;
}
#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    pub offer: Offer,
    pub ai: Ai,
    pub boot_id: String,
    pub settings: ProviderSettings,
    /// The hard end. Lium deletes the pod then, RunPod at least stops it. Vast has no time limit of its own: there only our program
    /// on the machine ends it.
    pub ends: Time,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Pod {
    pub id: String,
    pub boot_id: String,
    pub running: bool,
    /// Host and port of the SSH server, once it is known.
    pub ssh: Option<(String, u16)>,
    /// What the provider bills by the hour. Zero: it does not say.
    pub price: Usd,
    pub created: Time,
    /// Only for pods that an earlier run rented and whose offer is not known any more.
    pub gpu_name: String,
    /// A delete was accepted. The provider is still cleaning up, which can take days, and does not bill it any more.
    pub deleting: bool,
}

/// One provider with one key.
#[async_trait]
pub trait ProviderApi: Send + Sync {
    fn provider(&self) -> Provider;
    async fn balance(&self) -> Result<Usd>;
    /// All single-GPU offers of the RTX 5090, also the interruptible ones. Other cards may be among them.
    async fn offers(&self) -> Result<Vec<Offer>>;
    /// Rents exactly this offer or answers [`Error::Gone`] or [`Error::Unavailable`]. If the outcome is unknown it looks for `boot_id` before it gives up
    /// with [`Error::MaybeRented`]. Do not drop the call: only its end says what is rented.
    async fn rent(&self, order: &Order, plan: &Plan) -> Result<Pod>;
    /// Only pods with our mark.
    async fn pods(&self) -> Result<Vec<Pod>>;
    /// Deletes the pod if it carries this `boot_id`, or answers [`Error::NotOurs`]. A pod that the provider does not know (yet) is a success too, so for a new one
    /// this proves nothing.
    async fn delete(&self, pod: &str, boot_id: &str) -> Result<()>;
    /// Removes what starts have left behind at the provider, except for the pods that are there and for these `boot_id`s.
    async fn tidy(&self, _keep: &[String]) -> Result<()> {
        Ok(())
    }
}
pub trait Providers: Send + Sync {
    fn open(&self, provider: Provider, key: &Secret) -> std::sync::Arc<dyn ProviderApi>;
}

/// Gets our program onto the machine and a private line to it.
#[async_trait]
pub trait Launcher: Send + Sync {
    /// Fresh links and keys for one start. Fails before anything is rented if the image cannot be read.
    async fn plan(&self, order: &Order, settings: &Settings, icepick_key: &Secret) -> Result<Plan>;
    /// Connects over SSH. The model answers on `settings.port` of this computer as long as the line lives.
    async fn connect(&self, pod: &Pod, settings: &Settings) -> Result<Box<dyn Line>>;
    /// The Icepick key that the machine of this start knows.
    async fn icepick_key(&self, _boot_id: &str) -> Option<Secret> {
        None
    }
    /// Every start whose keys are still on this computer.
    async fn starts(&self) -> Vec<String> {
        vec![]
    }
    /// This GPU is gone for good: its keys go too.
    async fn forget(&self, _boot_id: &str) {}
}
/// The private line to one machine. Dropping it closes it.
#[async_trait]
pub trait Line: Send + Sync {
    async fn report(&self) -> Result<Report>;
    async fn log_tail(&self, lines: usize) -> Result<Vec<String>>;
    async fn alive(&self) -> bool;
    async fn close(&self);
    /// Updates the default reasoning effort applied by the local proxy, without restarting the GPU.
    fn set_effort(&self, _effort: Effort) {}
}
/// What the agent on the machine says.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub boot_id: String,
    pub step: Step,
    pub detail: String,
    pub download: Option<Download>,
    pub failure: Option<String>,
    pub machine: Machine,
    pub sample: Sample,
    pub idle_seconds: Option<u64>,
    /// True only when `icepick-agent` on the pod has bound its VPN exit proxy on `127.0.0.1:8082`.
    pub vpn: bool,
}

/// Keys, in an encrypted file of Icepick.
#[async_trait]
pub trait Vault: Send + Sync {
    async fn provider_key(&self, provider: Provider) -> Result<Option<Secret>>;
    async fn set_provider_key(&self, provider: Provider, key: Option<Secret>) -> Result<()>;
    /// Makes one if there is none yet.
    async fn icepick_key(&self) -> Result<Secret>;
    async fn new_icepick_key(&self) -> Result<Secret>;
}
/// Files of the user. `running` is written before a pod can cost money, and cleared only after the provider confirmed the delete.
#[async_trait]
pub trait Store: Send + Sync {
    async fn settings(&self) -> Result<Settings>;
    async fn save_settings(&self, settings: &Settings) -> Result<()>;
    async fn running(&self) -> Result<Option<Rental>>;
    async fn set_running(&self, rental: Option<&Rental>) -> Result<()>;
    async fn last(&self) -> Result<Option<Closed>>;
    /// The newest [`Closed::KEPT`] sessions, oldest first. A line that cannot be read hides no other.
    async fn history(&self) -> Result<Vec<Closed>>;
    async fn add_closed(&self, closed: &Closed) -> Result<()>;
}
/// Other programs on this computer that should use the GPU.
#[async_trait]
pub trait Tools: Send + Sync {
    /// Writes address, key and model, with its context, into the settings of OpenCode. `as_default`: OpenCode opens with this model.
    /// `name`: custom display name for the provider and model (empty keeps defaults and user edits).
    /// `create_dir`: creates the OpenCode settings folder if it does not exist yet.
    /// Returns the file, or `None` if OpenCode is not installed and `create_dir` is false.
    async fn opencode(
        &self,
        address: &str,
        key: &Secret,
        model: (Ai, u32),
        as_default: bool,
        name: &str,
        create_dir: bool,
    ) -> Result<Option<std::path::PathBuf>>;
    /// The GPU does not answer any more: OpenCode opens with the model again that it had before ours. If the user chose another one since
    /// then, that one stays.
    async fn opencode_back(&self) -> Result<()>;
    /// What an agent types to run the terminal program, ready for a shell.
    fn icepick(&self) -> String {
        "icepick".into()
    }
}
#[async_trait]
pub trait Clock: Send + Sync {
    fn now(&self) -> Time;
    /// The time zone of the user at this moment. A day of a spending limit begins at local midnight.
    fn offset(&self, at: Time) -> FixedOffset;
    async fn sleep(&self, time: Duration);
}
/// A unique mark for the name of a pod.
pub fn is_boot_id(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
