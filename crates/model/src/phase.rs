use crate::{Ai, Gpu, Machine, Offer, Provider, Samples, Settings, Time, Totals, Usd};
use serde::{Deserialize, Deserializer, Serialize, de::IgnoredAny};

/// Where the session is. The user sees exactly one of these, and money can run only in the ones with a [`Rental`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Phase {
    /// After the launch: is a GPU of an earlier session still on? The list says who has answered.
    Checking {
        asked: Vec<(Provider, bool)>,
        /// The one that was on when the program ended. Until its provider answers, it may cost money.
        #[serde(default)]
        known: Option<Rental>,
    },
    /// No provider is connected.
    Setup,
    Off {
        last: Option<Closed>,
    },
    Starting(Starting),
    Ready(Ready),
    Stopping(Stopping),
    Failed(Failed),
}
impl Phase {
    pub fn rental(&self) -> Option<&Rental> {
        match self {
            Phase::Checking { known, .. } => known.as_ref(),
            Phase::Setup | Phase::Off { .. } => None,
            Phase::Starting(s) => s.rental.as_ref(),
            Phase::Ready(r) => Some(&r.rental),
            Phase::Stopping(s) => Some(&s.rental),
            Phase::Failed(f) => f.rental.as_ref(),
        }
    }
    /// A provider bills us now, or we cannot rule it out.
    pub fn paying(&self) -> bool {
        self.rental().is_some()
    }
    /// In between two states: the UI must move.
    pub fn moving(&self) -> bool {
        match self {
            Phase::Checking { .. } | Phase::Stopping(_) => true,
            Phase::Starting(s) => !s.silent,
            _ => false,
        }
    }
}

/// A machine that costs money.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rental {
    /// The id at the provider.
    pub pod: String,
    /// Our own mark in the name of the pod. Only pods with it are ever deleted.
    pub boot_id: String,
    /// With the price that the provider bills, as soon as it says so.
    pub offer: Offer,
    pub since: Time,
    /// `None`: a GPU that was not started here, or a file of an older version.
    #[serde(default)]
    pub limits: Option<Limits>,
    /// It is being given back. The next run of the program goes on with that.
    #[serde(default)]
    pub stopping: bool,
    /// The end of the provider key that has rented or seen this pod. Another key can belong to an account that does not list it.
    #[serde(default)]
    pub key_tail: String,
}
/// Fixed at the start of a rental, also if the settings change or the program starts again.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub idle_minutes: u32,
    /// The hard end of the rental.
    pub ends: Time,
    /// The model was loaded with it.
    #[serde(default = "usual_context")]
    pub context: u32,
    /// A file of a version with one model does not have it.
    #[serde(default, rename = "model")]
    pub ai: Ai,
    /// Local port of the GPU VPN exit proxy for this rental. Fixed at start; `None` if started without VPN.
    #[serde(default)]
    pub vpn_port: Option<u16>,
    /// The GPU of this rental, fixed at start. `None` in files of older versions.
    #[serde(default)]
    pub gpu: Option<Gpu>,
}
fn usual_context() -> u32 {
    Settings::default().context
}
impl Rental {
    pub fn seconds(&self, now: Time) -> i64 {
        (now - self.since).num_seconds().max(0)
    }
    /// With the traffic of the start from the first second: better too much for two minutes than too little.
    pub fn spent(&self, now: Time) -> Usd {
        self.offer.price.for_seconds(self.seconds(now)) + self.offer.download_cost(self.ai())
    }
    /// The model that runs there. Without limits it was started by a version that had only one.
    pub fn ai(&self) -> Ai {
        self.limits.as_ref().map(|l| l.ai).unwrap_or_default()
    }
    /// Local port of the GPU VPN proxy fixed at rental start, if started with VPN enabled.
    pub fn vpn_port(&self) -> Option<u16> {
        self.limits.as_ref().and_then(|l| l.vpn_port)
    }
    /// The GPU of this rental, preferring the value fixed in `limits` and falling back to `offer.gpu`.
    pub fn gpu(&self) -> &Gpu {
        self.limits.as_ref().and_then(|l| l.gpu.as_ref()).unwrap_or(&self.offer.gpu)
    }
    /// The context length of this rental, preferring `limits` and falling back to the card's default.
    pub fn context(&self) -> u32 {
        self.limits
            .as_ref()
            .map_or_else(|| self.ai().default_context_for_gpu(self.gpu()), |l| l.context)
    }
    /// The session as it is if this rental ends then. Who ends it adds the reason, and whether anybody saw the end.
    pub fn closed(&self, ended: Time, used: Totals) -> Closed {
        let known = |text: &str| Some(text.to_owned()).filter(|t| !t.is_empty());
        Closed {
            provider: self.offer.provider(),
            spent: self.spent(ended),
            seconds: self.seconds(ended),
            ended,
            at_most: false,
            gpu: known(&self.gpu().name),
            ai: Some(self.ai()),
            place: known(&self.offer.place.label),
            written: used.written,
            read: used.read,
            reason: None,
            boot_id: known(&self.boot_id),
        }
    }
}

/// Why a session ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The user said stop.
    Manual,
    /// Nobody asked the model for the idle time.
    Idle,
    /// The longest time for a session was over.
    TimeLimit,
    DailyBudget,
    MonthlyBudget,
    /// The start or the model failed, or the provider ended the GPU.
    Failed,
    /// It was left over from before: found off, given back late, or given up by the user.
    Recovered,
}
impl StopReason {
    pub const fn label(self) -> &'static str {
        match self {
            StopReason::Manual => "Stopped by you",
            StopReason::Idle => "Idle",
            StopReason::TimeLimit => "Time limit",
            StopReason::DailyBudget => "Daily spending limit",
            StopReason::MonthlyBudget => "Monthly spending limit",
            StopReason::Failed => "Failed",
            StopReason::Recovered => "Recovered",
        }
    }
}

/// A session that is over. One line of the history: older versions wrote only the first five fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Closed {
    pub provider: Provider,
    pub spent: Usd,
    pub seconds: i64,
    pub ended: Time,
    /// It ended while nobody looked, so `spent` and `seconds` are the most that is possible.
    #[serde(default)]
    pub at_most: bool,
    /// The short name of the card, for example `RTX 5090`. `None`: a line of an older version, which did not count tokens either.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "if_known")]
    pub ai: Option<Ai>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<String>,
    /// Tokens that the model wrote.
    #[serde(default)]
    pub written: u64,
    /// Tokens of the prompts.
    #[serde(default)]
    pub read: u64,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "if_known")]
    pub reason: Option<StopReason>,
    /// The mark of the GPU, so that each one counts once. `None`: a line of an older version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot_id: Option<String>,
}
impl Closed {
    /// So many of the newest sessions are read and kept in memory. The file has all of them.
    pub const KEPT: usize = 2_000;

    /// Two lines about one GPU. A program that crashes between two files can write it twice.
    pub fn same_gpu(&self, other: &Closed) -> bool {
        self.boot_id.as_ref().is_some_and(|id| !id.is_empty()) && self.boot_id == other.boot_id
    }
    /// Of two such lines the first one counts, except that an end that somebody saw is better than a guess.
    pub fn corrects(&self, old: &Closed) -> bool {
        old.at_most && !self.at_most
    }
}
/// A model or a reason that this version does not know must not hide what the session cost.
fn if_known<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Known<T> {
        Yes(Option<T>),
        No(IgnoredAny),
    }
    Ok(match Known::deserialize(d)? {
        Known::Yes(value) => value,
        Known::No(_) => None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Step {
    Rent,
    Image,
    Connect,
    CheckGpu,
    Download,
    Load,
    Ready,
}
impl Step {
    pub const ALL: [Step; 7] = [
        Step::Rent,
        Step::Image,
        Step::Connect,
        Step::CheckGpu,
        Step::Download,
        Step::Load,
        Step::Ready,
    ];
    pub const fn label(self) -> &'static str {
        match self {
            Step::Rent => "Rent GPU",
            Step::Image => "Boot container",
            Step::Connect => "Connect",
            Step::CheckGpu => "Verify GPU",
            Step::Download => "Download model",
            Step::Load => "Load into GPU",
            Step::Ready => "Ready",
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Download {
    pub done: u64,
    pub total: u64,
    pub bytes_per_s: u64,
    /// Everything is here, the files are being compared with their checksums.
    pub checking: bool,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Starting {
    pub offer: Offer,
    #[serde(default, rename = "model")]
    pub ai: Ai,
    /// Set as soon as the provider may bill us: when the rent request leaves. Until its answer the id of the pod is empty.
    pub rental: Option<Rental>,
    pub since: Time,
    pub step: Step,
    pub step_since: Time,
    /// How long the finished steps took, in seconds.
    pub took: Vec<(Step, i64)>,
    pub download: Option<Download>,
    /// The last news from the pod or the provider.
    pub heard: Time,
    /// No news for a long time. The UI stops moving.
    pub silent: bool,
    /// 1 for the first GPU. Only "take the best one" tries another.
    pub attempt: u32,
    pub note: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ready {
    pub rental: Rental,
    pub machine: Machine,
    pub samples: Samples,
    /// `None` while a request runs.
    pub idle_since: Option<Time>,
    /// The limit of this rental. A change in the settings counts from the next start.
    pub idle_minutes: u32,
    /// The hard end of the rental.
    pub ends: Time,
    /// The engine ended and is being started again on the same GPU. That takes seconds, and until then nobody can ask the model.
    #[serde(default)]
    pub restarting: bool,
    /// Live truth from the pod `/api/status`: true only when the pod actually bound its VPN exit proxy.
    #[serde(default)]
    pub vpn: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StopStep {
    Disconnect,
    Delete,
    Confirm,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Stopping {
    pub rental: Rental,
    pub since: Time,
    pub step: StopStep,
    /// Why it takes longer than usual.
    #[serde(default)]
    pub note: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Failure {
    /// Somebody else was faster. Nothing is rented.
    Gone,
    /// The provider refused for lack of money. Nothing is rented.
    NoMoney,
    /// The start did not reach Ready. The pod may still be rented.
    Start(String),
    /// The provider did not confirm that the pod is gone.
    StopUnconfirmed,
    /// The connection to a running GPU is lost.
    Lost,
    /// The model failed after it was ready. The engine gives the GPU back.
    Broke(String),
    /// A GPU with our mark that this program did not start, or does not remember.
    Leftover,
    /// The provider has a new key, and with it the GPU is not in the list. It may belong to another account.
    OtherAccount,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failed {
    pub why: Failure,
    pub offer: Option<Offer>,
    pub rental: Option<Rental>,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The note about a running GPU that a version with one model wrote.
    #[test]
    fn a_note_without_a_model_is_about_qwen() {
        let old = r#"{"idle_minutes":30,"ends":"2026-12-24T02:32:10Z","context":65536}"#;
        let old: Limits = serde_json::from_str(old).unwrap();
        assert_eq!((old.ai, old.context, old.vpn_port, &old.gpu), (Ai::Qwen, 65_536, None, &None));
        let muse = Limits {
            ai: Ai::Muse,
            vpn_port: Some(10_808),
            gpu: Some(Gpu {
                name: "RTX PRO 4500".into(),
                vram_gb: 32,
                vram_mib: None,
            }),
            ..old
        };
        let text = serde_json::to_string(&muse).unwrap();
        assert!(text.contains(r#""model":"muse-q4""#), "{text}");
        assert!(text.contains(r#""vpn_port":10808"#), "{text}");
        assert!(text.contains(r#""RTX PRO 4500""#), "{text}");
        assert_eq!(serde_json::from_str::<Limits>(&text).unwrap(), muse);
    }
    /// What versions without statistics wrote into the history, and what a later version may write.
    #[test]
    fn a_line_of_another_version_keeps_its_cost() {
        let old = r#"{"provider":"lium","spent":1460000,"seconds":8342,"ended":"2026-12-23T11:32:10Z","at_most":true}"#;
        let closed: Closed = serde_json::from_str(old).unwrap();
        assert_eq!((closed.spent, closed.seconds, closed.at_most), (Usd::cents(146), 8342, true));
        assert_eq!(
            (&closed.gpu, closed.ai, &closed.place, closed.reason, &closed.boot_id),
            (&None, None, &None, None, &None)
        );
        assert_eq!((closed.written, closed.read), (0, 0));
        let text = serde_json::to_string(&closed).unwrap();
        assert!(
            !text.contains("null") && !text.contains("gpu") && !text.contains("boot_id"),
            "{text}"
        );
        // The oldest lines have no `at_most` either.
        assert!(serde_json::from_str::<Closed>(&old.replace(r#","at_most":true"#, "")).is_ok());

        let full = Closed {
            gpu: Some("RTX 3090".into()),
            ai: Some(Ai::Muse),
            place: Some("Spain".into()),
            written: 1_234,
            read: 56_789,
            reason: Some(StopReason::DailyBudget),
            boot_id: Some("0123456789abcdef".into()),
            ..closed
        };
        let text = serde_json::to_string(&full).unwrap();
        assert!(
            text.contains(r#""ai":"muse-q4""#) && text.contains(r#""reason":"daily_budget""#),
            "{text}"
        );
        assert_eq!(serde_json::from_str::<Closed>(&text).unwrap(), full);
        let later = text
            .replace("muse-q4", "a-later-model")
            .replace("daily_budget", "a_later_reason");
        let later: Closed = serde_json::from_str(&later).unwrap();
        assert_eq!(
            (later.ai, later.reason, later.spent, later.written),
            (None, None, full.spent, 1_234)
        );
    }
}
