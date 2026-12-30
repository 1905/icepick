//! What goes into the state and what comes out of it.
use chrono::FixedOffset;
use icepick_model::{
    Closed, Command, Effort, Offer, Provider, Rental, Secret, Settings, Time, Usd,
    ports::{Order, Plan, Pod, Report, Result},
};
use std::time::Duration;

/// Two clocks. A laptop that sleeps does not get older in `awake`: patience is counted there, money and facts on the wall.
/// `offset`: the time zone of the user, where the days of a spending limit begin.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Now {
    pub wall: Time,
    pub awake: Duration,
    pub offset: FixedOffset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Question {
    Pods,
    Balance,
    Offers,
}
pub(crate) enum Answer {
    Pods(Result<Vec<Pod>>),
    Balance(Result<Usd>),
    Offers(Result<Vec<Offer>>),
}
impl Answer {
    pub fn question(&self) -> Question {
        match self {
            Answer::Pods(_) => Question::Pods,
            Answer::Balance(_) => Question::Balance,
            Answer::Offers(_) => Question::Offers,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Timer {
    /// Keeps the GPU with this mark going.
    Beat(String),
    /// Time for fresh offers and balances.
    Market,
    /// Time to ask the providers that did not say yet whether a GPU of ours is on.
    Recheck,
}

pub(crate) enum Event {
    Command(Command),
    Timer(Timer),
    /// Somebody reads the snapshots or not: only then the market is kept fresh.
    Watched(bool),
    Answer {
        provider: Provider,
        number: u64,
        answer: Answer,
    },
    Planned {
        boot_id: String,
        plan: Result<Plan>,
    },
    /// `running` is on the disk, or not.
    Written {
        boot_id: Option<String>,
        result: Result<()>,
    },
    Rented {
        order: Order,
        pod: Result<Pod>,
    },
    Deleted {
        boot_id: String,
        result: Result<()>,
    },
    Connected {
        line: u64,
        result: Result<()>,
    },
    Reported {
        line: u64,
        report: Result<Report>,
        alive: bool,
    },
    /// With the last lines of the machine, if they were asked for.
    Closed {
        line: u64,
        tail: Vec<String>,
    },
    NewKey(Result<Secret>),
    /// The starts whose keys are still on this computer.
    Starts(Vec<String>),
    /// Something for the log.
    Note(String),
}

pub(crate) enum Effect {
    Ask {
        provider: Provider,
        question: Question,
        number: u64,
    },
    Plan {
        order: Order,
        settings: Settings,
        key: Secret,
    },
    Rent {
        order: Order,
        plan: Plan,
    },
    Delete {
        provider: Provider,
        pod: String,
        boot_id: String,
    },
    Connect {
        line: u64,
        pod: Pod,
        settings: Settings,
    },
    Report(u64),
    /// Ends the line for good. `tail`: fetch the last words of the machine first.
    Close {
        line: u64,
        tail: bool,
    },
    /// Lets the line go to make a new one to the same machine.
    Drop(u64),
    /// Updates the live default reasoning effort on the open line, without reconnecting.
    Effort(u64, Effort),
    /// This GPU is gone for good, so its keys go too.
    Forget(String),
    /// Which starts still have keys on this computer?
    Starts,
    /// Remove what starts have left behind at the provider, except for these.
    Tidy(Provider, Vec<String>),
    Running(Option<Rental>),
    History(Closed),
    Settings(Settings),
    /// `None`: forget the key.
    Key(Provider, Option<Secret>),
    NewKey,
    OpenCode {
        settings: Settings,
        key: Secret,
        create_dir: bool,
    },
    /// OpenCode opens with the user's own model again.
    OpenCodeBack,
    After(Duration, Timer),
}
