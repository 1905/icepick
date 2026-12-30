//! How a command ends.
use icepick_model::{EDITION, Failed, Failure, Phase, Snapshot};
use icepick_view::{FailedView, Now};
use serde_json::{Value, json};

/// For scripts and agents. The numbers stand in `--help`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Code {
    Done = 0,
    Failed = 1,
    WrongUse = 2,
    /// A GPU is on, or nobody can rule it out.
    MayCost = 3,
}

/// The result of a command, for people and for programs.
#[derive(Clone, Debug, PartialEq)]
pub struct Said {
    pub text: String,
    pub json: Value,
}
impl Said {
    /// Other words for the same facts, also in the `message` of the JSON.
    pub fn in_words(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self.json["message"] = self.text.as_str().into();
        self
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Fail {
    pub code: Code,
    pub text: String,
}
impl Fail {
    pub fn new(code: Code, text: impl Into<String>) -> Self {
        Self { code, text: text.into() }
    }
    /// The state decides whether money can still run.
    pub fn at(s: &Snapshot, text: impl Into<String>) -> Self {
        Self::new(if s.may_cost() { Code::MayCost } else { Code::Failed }, text)
    }
    /// The same words as in the window.
    pub fn of(failed: &Failed, s: &Snapshot, now: Now) -> Self {
        let view = FailedView::of(failed, s, now);
        let how = match failed.why {
            Failure::OtherAccount => format!(" Run: {} down --forget", EDITION.id),
            _ => String::new(),
        };
        Self::at(s, format!("{}. {}{how}", view.title, view.text))
    }
    pub fn json(&self) -> Value {
        json!({ "error": self.text, "may_cost_money": self.code == Code::MayCost })
    }
}

/// This session has a GPU, or cannot rule it out yet. For all others see [`Snapshot::may_cost`].
pub fn at_work(phase: &Phase) -> bool {
    phase.paying() || matches!(phase, Phase::Checking { .. } | Phase::Starting(_))
}
