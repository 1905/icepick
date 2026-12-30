//! What the window says about a newer Icepick, in one calm line that is on every page.
use icepick_model::{EDITION, Snapshot, Stage, Stuck, Update};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateView {
    /// `Version 0.3.1 is ready`
    pub title: String,
    pub line: String,
    /// Opens [`NewsView`].
    pub news: &'static str,
    pub button: Option<(&'static str, Do)>,
    /// Then it does not come again for this version.
    pub close: Option<&'static str>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Do {
    /// Loads it, for the next start.
    Install,
    Restart,
    /// Opens the page where a person can load it.
    Download,
}
impl UpdateView {
    pub fn of(update: &Update, s: &Snapshot) -> Self {
        let version = &update.version;
        let title = |is: &str| format!("Version {version} is {is}");
        let (title, line, button) = match &update.stage {
            Stage::Found { failed: false } => (title("available"), String::new(), Some(("Install", Do::Install))),
            Stage::Found { failed: true } => (
                title("available"),
                "Download failed.".into(),
                Some(("Try again", Do::Install)),
            ),
            Stage::Loading => (format!("Downloading version {version}…"), String::new(), None),
            // Money and work come first. The window cannot end for this now.
            Stage::Ready { .. } if s.may_cost() => {
                (title("ready"), "Installs on next launch once no GPU is running.".into(), None)
            }
            Stage::Ready { after: Some(program) } => (
                title("ready"),
                format!("Installs on next launch after “{program}” exits."),
                None,
            ),
            Stage::Ready { after: None } => (
                title("ready"),
                format!("Installs next time you open {}.", EDITION.name),
                Some(("Restart now", Do::Restart)),
            ),
            Stage::Stuck(why) => {
                let line = match why {
                    Stuck::Hidden => format!(
                        "Move {} to Applications and reopen it to enable automatic updates.",
                        EDITION.name
                    ),
                    Stuck::Closed => format!("{} doesn't have permission to update its app folder.", EDITION.name),
                };
                (title("available"), line, Some(("Download", Do::Download)))
            }
        };
        Self {
            title,
            line,
            news: "What's new",
            button,
            close: matches!(update.stage, Stage::Stuck(_)).then_some("Close"),
        }
    }
}
/// What is new in a version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewsView {
    pub title: String,
    pub lines: Vec<String>,
    pub close: &'static str,
}
impl NewsView {
    pub fn of(update: &Update) -> Self {
        Self {
            title: format!("What's new in {}", update.version),
            lines: update
                .notes
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(Into::into)
                .collect(),
            close: "Close",
        }
    }
}
/// After a new version did not start: a title, and what it means.
pub fn went_back(from: &str, to: &str) -> (String, String) {
    (
        format!("Version {from} failed to start"),
        format!(
            "Restored {} {to}. Your settings and keys are intact. Version {from} will be skipped until the next release.",
            EDITION.name
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use icepick_fakes::scenes;

    #[test]
    fn no_restart_while_a_gpu_can_cost_money() {
        let update = Update {
            version: "0.3.1".into(),
            notes: String::new(),
            page: String::new(),
            stage: Stage::Ready { after: None },
        };
        for scene in scenes::all() {
            let restart = UpdateView::of(&update, &scene.snapshot).button.is_some();
            assert_eq!(restart, !scene.snapshot.may_cost(), "{}", scene.name);
        }
    }
}
