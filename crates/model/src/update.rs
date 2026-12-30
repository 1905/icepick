/// A newer Icepick, as the window shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Update {
    pub version: String,
    /// What is new in it, in plain lines.
    pub notes: String,
    /// Where a person can load it by hand.
    pub page: String,
    pub stage: Stage,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The user installs new versions by hand. `failed`: the user wanted this one, and the download did not work.
    Found { failed: bool },
    /// The user wants it, and it is on its way.
    Loading,
    /// It is here and checked. The next start installs it, unless this other program of Icepick still runs then.
    Ready { after: Option<String> },
    /// Icepick cannot replace its own files.
    Stuck(Stuck),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stuck {
    /// macOS runs a downloaded app from a hidden place that cannot be changed, until somebody moves the app.
    Hidden,
    /// This user may not write there.
    Closed,
}
