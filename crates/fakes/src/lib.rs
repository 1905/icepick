//! Stand-ins for tests, for pictures and for `icepick-app --demo`. Never part of a normal start.
//!
//! [`scenes`] has one [`Snapshot`](icepick_model::Snapshot) for each state that the window can show.
//! [`FakeBackend`] shows a snapshot and writes down the commands.
//! [`FakeCloud`], [`FakeLauncher`], [`MemoryVault`], [`MemoryStore`], [`MemoryTools`] and [`FakeClock`] stand in for the world of the engine.
#![allow(clippy::unwrap_used)]

mod backend;
mod clock;
pub mod cloud;
mod launcher;
mod memory;
mod offers;
pub mod scenes;

pub use backend::FakeBackend;
pub use clock::FakeClock;
pub use cloud::{FakeCloud, FakeProviders};
pub use launcher::FakeLauncher;
pub use memory::{Files, MemoryStore, MemoryTools, MemoryVault};
pub use offers::offers;
pub use scenes::{Scene, now};

use icepick_model::{EDITION, edition::ICEPICK};

/// The tests have the words of Icepick. When they run for another edition, its name, its id and its port are turned back here first. For
/// Icepick itself this changes nothing.
pub fn usual(text: &str) -> String {
    text.replace(EDITION.name, ICEPICK.name)
        .replace(EDITION.id, ICEPICK.id)
        .replace(&EDITION.port.to_string(), &ICEPICK.port.to_string())
        .replace(&EDITION.vpn_port.to_string(), &ICEPICK.vpn_port.to_string())
}
