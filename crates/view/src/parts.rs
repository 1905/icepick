//! The small pieces that all views are made of.
use crate::Ask;
use icepick_model::{Command, Provider};
use std::fmt;

/// The meaning of a color. Provider colors are a [`Mark`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tone {
    #[default]
    Plain,
    /// On, and money that is running.
    Ice,
    /// Enough money, or a key that works.
    Mint,
    /// Look here soon.
    Amber,
    /// Trouble.
    Red,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Start,
    Stop,
    /// Turns, as long as something is under way.
    Ring,
    Check,
    Reconnect,
}

/// A line of words in which some parts look different.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Text(pub Vec<Part>);
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub text: String,
    pub mark: Mark,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Plain,
    Strong,
    /// The name of a provider, in its color.
    Provider(Provider),
    /// An id: fixed width, can be selected.
    Id,
    Warning,
}
impl Text {
    fn add(mut self, text: impl Into<String>, mark: Mark) -> Self {
        self.0.push(Part { text: text.into(), mark });
        self
    }
    pub fn plain(self, text: impl Into<String>) -> Self {
        self.add(text, Mark::Plain)
    }
    pub fn strong(self, text: impl Into<String>) -> Self {
        self.add(text, Mark::Strong)
    }
    pub fn provider(self, p: Provider) -> Self {
        self.add(p.name(), Mark::Provider(p))
    }
    pub fn id(self, text: impl Into<String>) -> Self {
        self.add(text, Mark::Id)
    }
    pub fn warning(self, text: impl Into<String>) -> Self {
        self.add(text, Mark::Warning)
    }
}
impl<T: Into<String>> From<T> for Text {
    fn from(text: T) -> Self {
        Text::default().plain(text)
    }
}
/// Without the marks: for accessible names.
impl fmt::Display for Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|p| f.write_str(&p.text))
    }
}

/// What a button does.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    Send(Command),
    Ask(Ask),
    /// Send `Stop`, and quit when the GPU is gone.
    StopAndQuit,
    Quit,
    /// Nobody has the session: this program tries to get it.
    TakeOver,
}
/// How something is, in one line.
#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub text: Text,
    pub tone: Tone,
    pub icon: Option<Icon>,
}
impl Status {
    pub(crate) fn new(text: impl Into<Text>, tone: Tone, icon: Option<Icon>) -> Self {
        Self {
            text: text.into(),
            tone,
            icon,
        }
    }
}
/// A value between a minus and a plus button. Each button has the value that it sets, or `None` at the end of the range.
#[derive(Clone, Debug, PartialEq)]
pub struct Stepper<T> {
    pub label: &'static str,
    pub value: String,
    pub unit: &'static str,
    pub less: Option<T>,
    pub more: Option<T>,
}
/// A list to choose from. Each option has the value that it sets.
#[derive(Clone, Debug, PartialEq)]
pub struct Selector<T> {
    pub label: &'static str,
    pub options: Vec<(String, T)>,
    pub selected: usize,
}
impl<T> Selector<T> {
    /// `now` is one of the values. Unknown values select the first option.
    pub(crate) fn new<V: PartialEq>(label: &'static str, now: &V, all: Vec<(String, V)>, set: impl Fn(V) -> T) -> Self {
        Self {
            label,
            selected: all.iter().position(|(_, v)| v == now).unwrap_or(0),
            options: all.into_iter().map(|(name, v)| (name, set(v))).collect(),
        }
    }
}
/// A switch, with the value that it sets when it is pressed.
#[derive(Clone, Debug, PartialEq)]
pub struct Toggle<T> {
    pub label: &'static str,
    pub line: &'static str,
    pub on: bool,
    pub next: T,
}
