//! Which Icepick this is: in the settings, after `--version` and in the log.
use crate::Now;
use icepick_model::{Build, EDITION, build::Made};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct About {
    pub title: &'static str,
    /// `Version 0.3.0, built 24 December 2026, 18:20`
    pub name: String,
    /// `v0.3.0 and 4 changes, commit 2b06b1e3a`, or nothing if this is exactly the version of the name.
    pub source: String,
    /// All of it for a question to the people who make Icepick. The time is the one of Greenwich, because they live somewhere else.
    pub copy: String,
    pub parts: &'static str,
    /// The button that opens the file with the licenses.
    pub licenses: &'static str,
}
impl About {
    pub fn of(build: &Build, now: Now) -> Self {
        let version = build.version;
        let source = source(build);
        let system = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
        Self {
            title: "About",
            name: match &build.made {
                Some(made) => format!("Version {version}, built {}", now.date(made.at)),
                None => format!("Version {version}, development"),
            },
            source: match &build.made {
                Some(made) if made.changes == 0 && made.tag == format!("v{version}") => String::new(),
                _ => source.clone(),
            },
            copy: match &build.made {
                Some(made) => format!(
                    "{} {version}, {source}, built {}, {system}",
                    EDITION.name,
                    made.at.format("%Y-%m-%d %H:%M UTC")
                ),
                None => format!("{} {version}, development, {system}", EDITION.name),
            },
            parts: "Open-source licenses",
            licenses: "Open",
        }
    }
}
/// `Icepick 0.3.0 (v0.3.0, commit 2b06b1e3a, built 24 December 2026, 18:20)`
pub fn version_line(build: &Build, now: Now) -> String {
    let made = match &build.made {
        Some(made) => format!("{}, built {}", source(build), now.date(made.at)),
        None => "development".into(),
    };
    format!("{} {} ({made})", EDITION.name, build.version)
}
fn source(build: &Build) -> String {
    let Some(Made {
        tag, changes, commit, ..
    }) = &build.made
    else {
        return "Development build, not a release".into();
    };
    match (tag.as_str(), changes) {
        ("", _) => format!("development, commit {commit}"),
        (tag, 0) => format!("{tag}, commit {commit}"),
        (tag, 1) => format!("{tag} and 1 change, commit {commit}"),
        (tag, n) => format!("{tag} and {n} changes, commit {commit}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::FixedOffset;
    use icepick_fakes::usual;

    fn all(made: Option<&str>) -> (About, String) {
        let now = Now {
            zone: |_| FixedOffset::east_opt(8 * 3600).expect("Makassar"),
            ..crate::testing::now()
        };
        let build = Build::read("0.3.0", made);
        (About::of(&build, now), usual(&version_line(&build, now)))
    }
    #[test]
    fn the_time_is_the_one_of_this_computer() {
        // 24 December, 16:20 in Greenwich.
        let (about, line) = all(Some("v0.3.0-0-g2b06b1e3a 1798129200"));
        assert_eq!(about.name, "Version 0.3.0, built 25 December 2026, 00:20");
        // It says no more than the name, so it is only in what is copied.
        assert_eq!(about.source, "");
        assert!(
            usual(&about.copy).starts_with("Icepick 0.3.0, v0.3.0, commit 2b06b1e3a, built 2026-12-24 16:20 UTC, "),
            "{}",
            about.copy
        );
        assert_eq!(
            line,
            "Icepick 0.3.0 (v0.3.0, commit 2b06b1e3a, built 25 December 2026, 00:20)"
        );
    }
    #[test]
    fn no_build_has_a_tag_that_it_does_not_have() {
        let source = |made| all(made).0.source;
        assert_eq!(
            source(Some("v0.3.0-4-g2b06b1e3a 1")),
            "v0.3.0 and 4 changes, commit 2b06b1e3a"
        );
        assert_eq!(source(Some("v0.3.0-1-g2b06b1e3a 1")), "v0.3.0 and 1 change, commit 2b06b1e3a");
        assert_eq!(source(Some("2b06b1e3a 1")), "development, commit 2b06b1e3a");
        let (about, line) = all(None);
        assert_eq!(
            (about.name.as_str(), line.as_str()),
            ("Version 0.3.0, development", "Icepick 0.3.0 (development)")
        );
    }
}
