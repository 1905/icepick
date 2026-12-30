use crate::Time;

/// Which Icepick this is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Build {
    pub version: &'static str,
    /// `None`: made for work on Icepick and not for users.
    pub made: Option<Made>,
}
/// Where the program of a package comes from. `packaging/version.sh` finds it out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Made {
    /// The newest Git tag before it. Empty: there is none.
    pub tag: String,
    /// So many commits came after the tag. With 0 this is the release itself.
    pub changes: u32,
    pub commit: String,
    pub at: Time,
}
/// Of the program that calls it. A macro, so that a new commit or a new time compiles only the two programs again and nothing below them.
/// `ICEPICK_VERSION` is for tries: many of them come from one version in `Cargo.toml`, and each has a number of its own.
#[macro_export]
macro_rules! this_build {
    () => {
        $crate::Build::read(
            option_env!("ICEPICK_VERSION").unwrap_or(env!("CARGO_PKG_VERSION")),
            option_env!("ICEPICK_BUILD"),
        )
    };
}
impl Build {
    /// `made` is `v0.3.0-4-g2b06b1e3a 1766571600`: tag, changes and commit as `git describe --long` says them, or only the commit, and
    /// the seconds since 1970. What nobody can read is no package.
    pub fn read(version: &'static str, made: Option<&str>) -> Self {
        Self {
            version,
            made: made.and_then(Made::read),
        }
    }
    /// The tag, if this is exactly the release with that tag.
    pub fn release(&self) -> Option<&str> {
        let made = self.made.as_ref()?;
        (made.changes == 0 && !made.tag.is_empty()).then_some(made.tag.as_str())
    }
}
impl Made {
    fn read(text: &str) -> Option<Self> {
        let (source, at) = text.split_once(' ')?;
        let (tag, changes, commit) = match source.rsplit_once("-g") {
            Some((rest, commit)) => {
                let (tag, changes) = rest.rsplit_once('-')?;
                (tag, changes.parse().ok()?, commit)
            }
            None => ("", 0, source),
        };
        let good = commit.len() >= 7 && commit.bytes().all(|b| b.is_ascii_hexdigit());
        good.then_some(Self {
            tag: tag.into(),
            changes,
            commit: commit.into(),
            at: Time::from_timestamp_secs(at.parse().ok()?)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_package_knows_its_tag_only_if_it_has_one() {
        let read = |made: &str| Build::read("0.3.0", Some(made));
        let release = read("v0.3.0-0-g2b06b1e3a 1766571600");
        assert_eq!(release.release(), Some("v0.3.0"));
        let made = release.made.expect("a package");
        assert_eq!((made.commit.as_str(), made.at.timestamp()), ("2b06b1e3a", 1_766_571_600));
        // A tag can have the same signs in it.
        let later = read("v0.3.0-rc.1-4-g2b06b1e3a 1766571600");
        let made = later.made.as_ref().expect("a package");
        assert_eq!((made.tag.as_str(), made.changes, later.release()), ("v0.3.0-rc.1", 4, None));
        let without = read("2b06b1e3a 1766571600");
        assert!(without.made.is_some() && without.release().is_none());
    }
    #[test]
    fn everything_else_is_development() {
        for text in [
            "",
            "v0.3.0",
            "v0.3.0-0-g2b06b1e3a",
            "v0.3.0-x-g2b06b1e3a 1",
            "v0.3.0-0-gnothing00 1",
            "2b06b1e3a today",
        ] {
            assert_eq!(Build::read("0.3.0", Some(text)).made, None, "{text}");
        }
        assert_eq!(crate::this_build!().version, env!("CARGO_PKG_VERSION"));
    }
}
