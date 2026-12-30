//! A newer Icepick: finds it, loads it, checks it, and puts it in the place of this one at the next start.
//!
//! - [`list`]: the signed list of a release. Nothing counts that it does not say.
//! - [`source`]: where the list and the packages come from.
//! - [`updates`]: looks every hour while the window is open, and loads.
//! - [`start`]: before the window opens: installs, tries, and goes back if the new version does not start.
//! - [`place`]: the files of this Icepick, and how others take their place.
//! - [`running`]: which programs of Icepick run now. Their files do not change.
//! - [`note`]: what the versions tell each other.
//!
//! What it must never do: change a file while a GPU is on or another program of Icepick runs, or take a file that is not in a list with our
//! signature. docs/updates.md says it for people.
#![cfg_attr(test, allow(clippy::unwrap_used))]

#[cfg(feature = "updater")]
mod list;
#[cfg(feature = "updater")]
mod note;
#[cfg(feature = "updater")]
mod place;
mod running;
#[cfg(feature = "updater")]
mod source;
#[cfg(feature = "updater")]
mod start;
#[cfg(feature = "updater")]
mod updates;

pub use running::{Here, enter};
#[cfg(feature = "updater")]
pub use source::Source;
#[cfg(feature = "updater")]
pub use start::{Ask, Begin, Opened, Trial, begin};
#[cfg(feature = "updater")]
pub use updates::Updates;

#[cfg(feature = "updater")]
use icepick_model::{Build, EDITION, Edition};
#[cfg(feature = "updater")]
use semver::Version;
#[cfg(feature = "updater")]
use std::path::{Path, PathBuf};

/// The Icepick that runs now.
#[cfg(feature = "updater")]
#[derive(Clone)]
pub struct Me {
    version: Version,
    program: PathBuf,
    state: PathBuf,
    system: &'static str,
    /// Only its own lists count.
    edition: &'static Edition,
    key: Vec<u8>,
}
#[cfg(feature = "updater")]
impl Me {
    /// `None`: no package, so nobody can say which version comes after it. `program`: the file of this process, asked at its very
    /// beginning, because later it can have another name.
    pub fn new(build: &Build, program: Option<PathBuf>, state: &Path) -> Option<Self> {
        build.made.as_ref()?;
        let program = program?;
        Some(Self {
            version: Version::parse(build.version).ok()?,
            // Behind a link in a folder of the PATH. On Windows this gives a path that other programs do not take.
            program: if cfg!(windows) {
                program
            } else {
                program.canonicalize().ok()?
            },
            state: state.into(),
            system: system()?,
            edition: EDITION,
            key: list::key(EDITION),
        })
    }
}
/// As the packages call it.
#[cfg(feature = "updater")]
fn system() -> Option<&'static str> {
    Some(match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => "linux-x86_64",
        ("macos", "aarch64") => "mac-arm64",
        ("macos", "x86_64") => "mac-x86_64",
        ("windows", "x86_64") => "windows-x86_64",
        _ => return None,
    })
}
