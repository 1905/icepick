//! What the sidebar of the redesigned window says about the GPU on every page: state, money, time, and the button that ends it.
use crate::{
    BudgetNotice, Now, Tone,
    doubt::also_running,
    format::{clock, money, percent},
    market::Target,
    rail::{self, MainButton},
    speed::silent_for,
    stats, steps,
};
use icepick_model::{OfferId, Phase, Snapshot, Time};

pub const LOST: (&str, Tone) = ("Not monitored", Tone::Red);

#[derive(Clone, Debug, PartialEq)]
pub struct SidebarView {
    pub dot_tone: Tone,
    /// `Off`, `Starting 68%`, `Live`
    pub status_label: String,
    /// `$0.20 · 29:31`, only while a GPU can cost money.
    pub spend_time: Option<String>,
    /// Additional paid GPU(s) running outside the main slot (`Also running: Vast, $0.45/hr`).
    pub others: Option<String>,
    pub other_count: usize,
    pub budget: Option<BudgetNotice>,
    /// Ends what runs. Always `None` on the dashboard, which has this button itself.
    pub action: Option<MainButton>,
}
impl SidebarView {
    pub fn of(s: &Snapshot, pick: Option<&OfferId>, on_dashboard: bool, now: Now) -> Self {
        let (word, dot_tone) = state(s, now);
        Self {
            dot_tone,
            status_label: match &s.phase {
                Phase::Starting(x) if !x.silent => format!("{word} {}", percent(steps::progress(x))),
                _ => word.into(),
            },
            spend_time: spend_time(s, now.at),
            others: also_running(s),
            other_count: s.others.len(),
            budget: stats::rail_budget_notice(s, now),
            action: if on_dashboard { None } else { end_button(s, pick, now) },
        }
    }
}
/// One status for the active GPU across Dashboard, Connect and the sidebar.
/// Extra rentals and spending limits have independent warnings.
pub fn state(s: &Snapshot, now: Now) -> (&'static str, Tone) {
    match &s.phase {
        Phase::Checking { .. } => ("Checking", Tone::Amber),
        Phase::Setup => ("Setup", Tone::Plain),
        Phase::Off { .. } if !s.unsure.is_empty() => ("Unknown", Tone::Amber),
        Phase::Off { .. } => ("Off", Tone::Plain),
        Phase::Starting(x) if x.silent => ("No response", Tone::Amber),
        Phase::Starting(_) => ("Starting", Tone::Ice),
        Phase::Ready(r) if r.restarting => ("Restarting", Tone::Amber),
        Phase::Ready(r) if silent_for(r, now).is_some() => ("No response", Tone::Amber),
        Phase::Ready(r) if r.idle_since.is_some() => ("Idle", Tone::Amber),
        Phase::Ready(_) => ("Live", Tone::Mint),
        Phase::Stopping(_) => ("Stopping", Tone::Amber),
        Phase::Failed(_) if s.may_cost() => ("Action needed", Tone::Red),
        Phase::Failed(_) => ("Failed", Tone::Amber),
    }
}
pub(crate) fn spend_time(s: &Snapshot, at: Time) -> Option<String> {
    let r = s.phase.rental()?;
    let time = if let Phase::Starting(x) = &s.phase {
        clock((at - x.since).num_seconds().max(0))
    } else {
        clock(r.seconds(at))
    };
    Some(format!("{} · {time}", money(r.spent(at))))
}
/// Stops the GPU or cancels its start. `None`: there is nothing to end, or it ends already.
pub(crate) fn end_button(s: &Snapshot, pick: Option<&OfferId>, now: Now) -> Option<MainButton> {
    let runs = s.phase.paying() || matches!(s.phase, Phase::Starting(_));
    let ends = matches!(s.phase, Phase::Stopping(_));
    (runs && !ends).then(|| rail::button(s, &Target::of(s, pick), now))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Act, Ask,
        testing::{now, scene},
    };
    use icepick_fakes::scenes;
    use icepick_model::{Command, Usd};

    fn side(s: &Snapshot, on_dashboard: bool) -> SidebarView {
        SidebarView::of(s, None, on_dashboard, now())
    }
    #[test]
    fn the_state_has_one_word() {
        for (name, word, tone) in [
            ("checking", "Checking", Tone::Amber),
            ("checking-known", "Checking", Tone::Amber),
            ("setup", "Setup", Tone::Plain),
            ("off", "Off", Tone::Plain),
            ("off-unsure", "Unknown", Tone::Amber),
            ("starting-rent", "Starting 0%", Tone::Ice),
            ("starting-download", "Starting 65%", Tone::Ice),
            ("starting-silent", "No response", Tone::Amber),
            ("ready", "Live", Tone::Mint),
            ("ready-silent", "No response", Tone::Amber),
            ("ready-restarting", "Restarting", Tone::Amber),
            ("stopping", "Stopping", Tone::Amber),
            ("ready-quiet", "Idle", Tone::Amber),
            ("failed-money", "Failed", Tone::Amber),
            ("failed-stop", "Action needed", Tone::Red),
            ("failed-gone", "Failed", Tone::Amber),
            ("failed-leftover", "Action needed", Tone::Red),
            ("failed-lost", "Action needed", Tone::Red),
            ("failed-start", "Action needed", Tone::Red),
        ] {
            let s = scene(name);
            let v = side(&s, false);
            let dashboard = crate::DashboardView::of(&s, None, now());
            let connect = crate::ConnectView::of(&s, None, now());
            assert_eq!(dashboard.status, (connect.badge, connect.badge_tone));
            let label = if matches!(&s.phase, Phase::Starting(x) if !x.silent) {
                "Starting"
            } else {
                word
            };
            assert_eq!(dashboard.status, (label, tone), "{name}");
            assert_eq!((v.status_label.as_str(), v.dot_tone), (word, tone), "{name}");
        }
    }
    #[test]
    fn a_taken_offer_is_red_only_if_billing_is_possible() {
        let mut s = scene("failed-gone");
        assert!(!s.may_cost());
        assert_eq!(state(&s, now()), ("Failed", Tone::Amber));
        s.unsure = scene("off-unsure").unsure;
        assert_eq!(state(&s, now()), ("Action needed", Tone::Red));
    }
    #[test]
    fn money_and_time_stand_there_only_while_money_can_run() {
        assert_eq!(side(&scene("ready"), false).spend_time.as_deref(), Some("$1.46 · 2:19:02"));
        for scene in scenes::all() {
            let v = side(&scene.snapshot, true);
            assert_eq!(v.spend_time.is_some(), scene.snapshot.phase.paying(), "{}", scene.name);
        }
    }
    #[test]
    fn the_dashboard_never_has_the_button_twice_and_every_other_page_can_stop() {
        for scene in scenes::all() {
            let (s, name) = (&scene.snapshot, scene.name);
            assert_eq!(side(s, true).action, None, "{name}");
            let action = side(s, false).action;
            let stops = matches!(
                action.as_ref().and_then(|b| b.act.as_ref()),
                Some(Act::Ask(Ask::Stop) | Act::Send(Command::Stop))
            );
            let deleting = matches!(s.phase, Phase::Stopping(_));
            assert_eq!(stops, action.is_some(), "{name}: it does nothing else");
            assert!(!s.phase.paying() || stops || deleting, "{name}: whoever pays can stop");
        }
        let label = |name: &str| side(&scene(name), false).action.map(|b| (b.label, b.act));
        let ask = Some(Act::Ask(Ask::Stop));
        assert_eq!(label("ready"), Some(("Stop GPU", ask.clone())), "a paid session asks first");
        assert_eq!(label("starting-rent"), Some(("Cancel start", ask.clone())));
        assert_eq!(label("failed-lost"), Some(("Stop GPU", ask)));
        for name in ["checking", "setup", "off", "stopping", "failed-gone"] {
            assert_eq!(label(name), None, "{name}");
        }
    }
    #[test]
    fn a_spending_limit_is_shown_on_every_page() {
        let mut s = scene("ready");
        assert_eq!(side(&s, true).budget, None);
        s.settings.daily_budget = Some(Usd::cents(320));
        let budget = side(&s, true).budget.expect("91 %");
        assert_eq!((budget.text.as_str(), budget.tone), ("91% of daily limit used", Tone::Amber));
    }
    #[test]
    fn other_rentals_are_separate_from_active_gpu_health() {
        let v = side(&scene("ready-another"), false);
        assert_eq!(v.others.as_deref(), Some("Also running: Vast, $0.45/hr"));
        assert_eq!(v.other_count, 1);
        assert_eq!(v.action.expect("stop").label, "Stop Lium GPU");
        assert_eq!(v.dot_tone, Tone::Mint);
        let mut failed = scene("failed-lost");
        failed.others = scene("ready-another").others;
        let vf = side(&failed, false);
        assert_eq!(vf.others.as_deref(), Some("Also running: Vast, $0.45/hr"));
        assert_eq!(vf.dot_tone, Tone::Red, "red trouble is never downgraded to amber");
    }
}
