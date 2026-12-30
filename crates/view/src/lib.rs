//! Every word, number, rule and color of the app. Pure functions from a [`Snapshot`] to plain structs, without GPUI.
//!
//! The left column and the menu bar are always there: [`RailView`], [`MenuBarView`], and on a Mac its [`MenuView`]. The right side is a [`Main`],
//! or one of the settings pages in [`settings`]. The window keeps only a [`Choice`] and the typed text of the connect sheet.
//! The redesigned window has a [`SidebarView`] instead of the left column, and beside it a [`DashboardView`], a [`MarketView`] or a [`ConnectView`].
//! `tests/words.txt` shows all words of all states.

pub mod about;
pub mod connect;
pub mod dashboard;
pub mod doubt;
pub mod failed;
pub mod format;
pub mod lost;
pub mod machine;
pub mod market;
pub mod menu;
pub mod opencode;
pub mod parts;
pub mod question;
pub mod rail;
pub mod settings;
pub mod sidebar;
pub mod speed;
pub mod stats;
pub mod steps;
pub mod update;
pub mod vpn;

pub use about::{About, version_line};
pub use connect::{CircuitNode, CircuitState, ConnectView};
pub use dashboard::{
    DashboardBody, DashboardOff, DashboardReady, DashboardView, GpuOptionView, GpuPickerView, ModelOptionView, ModelSelectorView,
    TodayBudgetView,
};
pub use doubt::{Doubt, other_gpus};
pub use failed::FailedView;
pub use format::Now;
pub use lost::{Lost, LostView};
pub use machine::{MachineView, VpnView};
pub use market::{Choice, MarketView};
pub use menu::MenuView;
pub use opencode::OpenCodeView;
pub use parts::{Act, Icon, Mark, Part, Selector, Status, Stepper, Text, Toggle, Tone};
pub use question::{Ask, QuestionView, question};
pub use rail::{MenuBarView, RailView};
pub use settings::{GeneralView, LogView, ProvidersView, SetupView, SheetView};
pub use sidebar::SidebarView;
pub use speed::SpeedView;
pub use stats::{BudgetKind, BudgetNotice, Group, StatsView};
pub use steps::{CheckingView, StepsView, StoppingView};
pub use update::UpdateView;
pub use vpn::{VpnCopyRow, VpnSheetView};

use icepick_model::{Phase, Snapshot};

/// The right side of the window: what the state needs.
#[derive(Clone, Debug, PartialEq)]
pub enum Main {
    Checking(CheckingView),
    Setup(SetupView),
    Market(Box<MarketView>),
    Starting(StepsView),
    /// The speed, and below it the machine.
    Ready(Box<SpeedView>, Box<MachineView>),
    Stopping(StoppingView),
    Failed(FailedView),
}
impl Main {
    pub fn of(s: &Snapshot, choice: &Choice, now: Now) -> Self {
        match &s.phase {
            Phase::Checking { asked, .. } => Main::Checking(CheckingView::of(asked, &s.unsure)),
            Phase::Setup => Main::Setup(SetupView::of(s, now)),
            Phase::Off { .. } => Main::Market(MarketView::of(s, choice).into()),
            Phase::Starting(x) => Main::Starting(StepsView::of(x, now)),
            Phase::Ready(r) => Main::Ready(SpeedView::of(r, s, now).into(), MachineView::of(r, now).into()),
            Phase::Stopping(x) => Main::Stopping(StoppingView::of(x, now)),
            Phase::Failed(f) => Main::Failed(FailedView::with_actions(f, s, now)),
        }
    }
    /// The heading beside the Settings button. The other pages bring their own.
    pub fn title(&self) -> &'static str {
        match self {
            Main::Market(m) => m.title,
            Main::Ready(speed, _) => speed.ai.short(),
            _ => "",
        }
    }
}

/// The fixed moment and the states that all tests use.
#[cfg(test)]
pub(crate) mod testing {
    use crate::Now;
    use chrono::FixedOffset;
    use icepick_fakes::scenes;
    use icepick_model::Snapshot;

    /// 14:32:10 in UTC.
    pub fn now() -> Now {
        Now {
            at: scenes::now(),
            zone: |_| FixedOffset::east_opt(0).expect("UTC"),
        }
    }
    pub fn scene(name: &str) -> Snapshot {
        scenes::get(name).expect(name)
    }
}
