use crate::{Provider, Time, Usd};
use serde::{Deserialize, Serialize};

/// A connected provider, without its key.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Account {
    pub provider: Provider,
    pub key_tail: String,
    /// Icepick never rents above this price by itself. RunPod has fixed prices and ignores it.
    pub price_cap: Usd,
    /// Only for RunPod.
    pub cloud: Cloud,
    pub check: Check,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Cloud {
    #[default]
    Secure,
    Community,
}
/// The answer to "does this key work, and how much money is there?"
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Check {
    #[default]
    Never,
    Asking,
    Works {
        balance: Usd,
        at: Time,
    },
    Refused,
    /// No answer, or one that we do not understand. The text is for the log.
    Silent(String),
}
impl Check {
    pub fn balance(&self) -> Option<Usd> {
        match self {
            Check::Works { balance, .. } => Some(*balance),
            _ => None,
        }
    }
}
