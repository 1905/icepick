//! What Icepick knows, without any input or output.
//!
//! Every other crate depends on this one and on nothing of each other:
//! `providers`, `link` and `store` implement the traits in [`ports`], `engine` runs a session through these traits,
//! `ui` draws a [`Snapshot`] and sends a [`Command`]. The `app` and `cli` crates put the parts together.

pub mod account;
pub mod ai;
pub mod backend;
pub mod build;
pub mod edition;
pub mod machine;
pub mod market;
pub mod money;
pub mod offer;
pub mod phase;
pub mod ports;
pub mod secret;
pub mod settings;
pub mod stats;
pub mod update;

pub use account::{Account, Check, Cloud};
pub use ai::{API_MODEL, Ai, Effort, ModelRuntime};
pub use backend::{Backend, Command, KeyReport, LogLine, Market, Snapshot, Unsure};
pub use build::{Build, Made};
pub use edition::{EDITION, Edition};
pub use machine::{Machine, Sample, Samples, Totals};
pub use market::{Filter, Order};
pub use money::Usd;
pub use offer::{Gpu, GpuArch, GpuPreference, GpuProfile, Offer, OfferId, Place, Provider, Support, VramTier, Zone};
pub use phase::{
    Closed, Download, Failed, Failure, Limits, Phase, Ready, Rental, Starting, Step, StopReason, StopStep, Stopping,
};
pub use ports::{Error, Result};
pub use secret::Secret;
pub use settings::Settings;
pub use stats::{BudgetHit, Period, UsageStats};
pub use update::{Stage, Stuck, Update};

pub type Time = chrono::DateTime<chrono::Utc>;
