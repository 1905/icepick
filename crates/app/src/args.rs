//! What stands behind the name of the program.
use icepick_model::{Build, EDITION, this_build};
use icepick_view::{Now, version_line};
use std::ffi::OsString;

#[derive(Debug, PartialEq, Eq)]
pub enum Start {
    Real,
    /// The whole program over stand-ins, or one still picture of a state.
    Demo(Option<String>),
    /// Plays `icepick serve` over stand-ins in this state folder, to try the window on the session of another program.
    #[cfg(any(test, feature = "demo"))]
    Owner(std::path::PathBuf),
    /// Only this text.
    Say(String),
}

const DEMO: bool = cfg!(any(test, feature = "demo"));

/// The error says what was wrong, for the terminal.
pub fn read(args: impl IntoIterator<Item = OsString>) -> Result<Start, String> {
    let mut start = Start::Real;
    for arg in args {
        let arg = arg.to_string_lossy();
        start = match arg.split_once('=').unwrap_or((&arg, "")) {
            ("--version" | "-V", "") => return Ok(Start::Say(version())),
            ("--help" | "-h", "") => return Ok(Start::Say(help())),
            ("--demo", scene) if DEMO => Start::Demo(Some(scene.to_owned()).filter(|s| !s.is_empty())),
            #[cfg(any(test, feature = "demo"))]
            ("--demo-owner", state) if !state.is_empty() => Start::Owner(state.into()),
            // The Finder of older systems adds it.
            (serial, "") if serial.starts_with("-psn_") => start,
            _ => return Err(format!("Icepick does not know \"{arg}\".\n\n{}", help())),
        };
    }
    Ok(start)
}
/// Which Icepick this is.
pub fn build() -> Build {
    this_build!()
}
pub fn version() -> String {
    version_line(&build(), Now::here())
}
fn help() -> String {
    let demo = if DEMO {
        "\n  icepick-app --demo           try it: nothing is rented, nothing is saved\n  icepick-app --demo=<state>   one state, standing still"
    } else {
        ""
    };
    format!(
        "  icepick-app                  open {}{demo}\n  icepick-app --version",
        EDITION.name
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(args: &[&str]) -> Result<Start, String> {
        read(args.iter().map(OsString::from))
    }
    #[test]
    fn without_a_word_it_is_the_real_program() {
        assert_eq!(of(&[]), Ok(Start::Real));
        assert_eq!(of(&["-psn_0_12345"]), Ok(Start::Real));
    }
    #[test]
    fn a_demo_never_turns_into_the_real_program() {
        assert_eq!(of(&["--demo"]), Ok(Start::Demo(None)));
        assert_eq!(of(&["--demo=ready", "-psn_0_1"]), Ok(Start::Demo(Some("ready".into()))));
        for typo in ["--demo ready", "--Demo", "demo", "--demo-ready"] {
            assert!(of(&[typo]).is_err(), "{typo}");
        }
    }
    #[test]
    fn says_its_version() {
        assert_eq!(
            of(&["--version"]),
            Ok(Start::Say(format!(
                "{} {} (development)",
                EDITION.name,
                env!("CARGO_PKG_VERSION")
            )))
        );
    }
}
