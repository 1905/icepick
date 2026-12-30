//! The program that had the session is gone, and nobody has taken its place yet. What the window knows is old, nobody stops an
//! idle GPU, and a wish to stop has to wait. So the words of the last state would lie, and these come instead.
use crate::{
    Act, Ask, Icon, Now, QuestionView, RailView, SidebarView, Text, Tone,
    doubt::{also_running, other_place},
    failed::ProviderHelp,
    format::{hourly, money},
    question::{QUIT_MAY_BILL, ends_alone},
    rail::{End, Lit, Look, MainButton, MenuBarView, Money, Mood, Mountain},
    sidebar::{LOST, spend_time},
};
use icepick_model::{Command, Phase, Snapshot, Time, Usd};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lost {
    /// The last news is from here.
    pub since: Time,
    /// Why this window cannot go on by itself, as one or more sentences.
    pub why: String,
    /// It tries at this moment.
    pub trying: bool,
    /// The user wants the GPU off. The next program with the session hears it.
    pub stop_waits: bool,
}
/// Instead of the page of the last state.
#[derive(Clone, Debug, PartialEq)]
pub struct LostView {
    pub title: &'static str,
    pub text: Text,
    pub warning: Option<Text>,
    /// `None`: it tries already.
    pub again: Option<(&'static str, Act)>,
    /// Visible Stop / Waiting-to-stop button whenever a GPU may still cost money.
    pub stop: Option<MainButton>,
    pub known_title: String,
    pub help: Option<ProviderHelp>,
    pub known: Vec<(&'static str, Text)>,
}

/// The session had a GPU at the last news, or could have one.
fn may_cost(s: &Snapshot) -> bool {
    s.phase.paying() || matches!(s.phase, Phase::Starting(_) | Phase::Checking { .. })
}
impl Lost {
    fn then(&self, now: Now) -> Now {
        Now { at: self.since, ..now }
    }
    pub fn page(&self, s: &Snapshot, now: Now) -> LostView {
        let at = now.wall(self.since);
        let text = Text::from(format!("The background session ended at {at}. {} ", self.why.trim()));
        let warning = match s.phase.rental() {
            Some(r) => {
                let text = Text::from("The GPU ")
                    .strong(format!("may still be running and cost {}", hourly(r.offer.price)))
                    .plain(format!(". {}", ends_alone(s, r, now)));
                Some(if self.stop_waits {
                    text.plain(" Icepick will stop it as soon as it reconnects.")
                } else {
                    text
                })
            }
            None if s.may_cost() => Some("It's unclear whether a GPU is still running.".into()),
            None => None,
        };
        LostView {
            title: self.title(s),
            text: if warning.is_some() {
                text
            } else {
                text.plain("No GPU was running.")
            },
            warning,
            again: (!self.trying).then_some(("Reconnect", Act::TakeOver)),
            stop: may_cost(s).then(|| self.button(true)),
            known_title: format!("Last known at {at}"),
            known: self.known(s, now),
            help: s.phase.rental().map(ProviderHelp::from),
        }
    }
    pub(crate) fn title(&self, s: &Snapshot) -> &'static str {
        if may_cost(s) {
            "GPU not monitored"
        } else {
            "Session disconnected"
        }
    }
    fn known(&self, s: &Snapshot, now: Now) -> Vec<(&'static str, Text)> {
        let then = self.then(now);
        let state = MenuBarView::of(s, then).text;
        let mut known = vec![("State", state.into())];
        if let Some(r) = s.phase.rental() {
            known.push(("Spent", money(r.spent(then.at)).into()));
        }
        known
    }
    /// The left column.
    pub fn rail(&self, s: &Snapshot, now: Now) -> RailView {
        let rental = s.phase.rental();
        let on = may_cost(s);
        let say = |text: &str| Text::default().strong(text);
        RailView {
            word: "LOST",
            moving: false,
            mountain: Mountain {
                mood: if on { Mood::Red } else { Mood::Dark },
                lit: if on { Lit::Half } else { Lit::Nothing },
                level: 1.0,
                search: false,
                beam: 0.0,
                glint: false,
            },
            place: rental.map_or_else(
                || "Session disconnected".into(),
                |_| RailView::of(s, None, self.then(now)).place,
            ),
            fit: String::new(),
            money: Some(Money {
                big: rental.map_or_else(|| "–".into(), |r| money(r.spent(self.since))),
                label: "spent",
                line: rental.map_or_else(
                    || format!("As of {}", now.wall(self.since)).into(),
                    |r| format!("As of {} · {}", now.wall(self.since), hourly(r.offer.price)).into(),
                ),
                live: rental.is_some(),
            }),
            end: End {
                gauge: None,
                text: say(if on { "GPU not monitored" } else { "Showing last known state" }),
                more: self.why.clone(),
                tone: if on { Tone::Red } else { Tone::Amber },
            },
            budget: None,
            button: self.button(on),
            model: None,
            model_tag: None,
        }
    }
    fn button(&self, on: bool) -> MainButton {
        let (label, look, act) = match (on, self.stop_waits) {
            (true, false) => ("Stop GPU", Look::Danger, Some(Act::Ask(Ask::Stop))),
            (true, true) => ("Waiting to stop", Look::Stop, None),
            (false, _) => ("Reconnect", Look::Start, (!self.trying).then_some(Act::TakeOver)),
        };
        let icon = (label == "Stop GPU").then_some(Icon::Stop);
        MainButton { label, icon, look, act }
    }
    /// The disconnected page replaces every tab and owns Reconnect.
    pub fn sidebar(&self, s: &Snapshot) -> SidebarView {
        SidebarView {
            dot_tone: LOST.1,
            status_label: LOST.0.into(),
            spend_time: spend_time(s, self.since),
            others: also_running(s),
            other_count: s.others.len(),
            budget: None,
            action: None,
        }
    }
    /// The item in the menu bar.
    pub fn menu_bar(&self) -> MenuBarView {
        MenuBarView {
            text: "Lost".into(),
            moving: false,
        }
    }
    /// The questions that make sense now. All others are about a session that nobody has.
    pub fn question(&self, ask: Ask, s: &Snapshot, now: Now) -> Option<QuestionView> {
        let rental = s.phase.rental();
        let price = rental.map_or(Usd::ZERO, |r| r.offer.price);
        match ask {
            Ask::Stop if may_cost(s) && !self.stop_waits => Some(QuestionView {
                title: "Stop the GPU?".into(),
                text: format!(
                    "Icepick can't stop it right now, but will stop it as soon as the session reconnects.{}{}",
                    rental.map_or_else(String::new, |r| format!(
                        " You can also delete it on the {} website.",
                        r.offer.provider()
                    )),
                    other_place(s)
                        .map(|place| format!(" Also running: {place} will keep running."))
                        .unwrap_or_default()
                ),
                yes: Some(("Stop GPU", Act::Send(Command::Stop))),
                other: None,
                no: "Not now",
            }),
            Ask::Quit | Ask::Leave if !may_cost(s) => crate::question(ask, s, now),
            Ask::Quit | Ask::Leave => Some(QuestionView {
                title: "GPU not monitored".into(),
                text: match rental {
                    Some(r) => format!(
                        "If you quit now, it may keep running and cost {}. {}",
                        hourly(price),
                        ends_alone(s, r, now)
                    ),
                    None => "If you quit now, a GPU may still be running and costing money. Icepick can't check.".into(),
                },
                yes: Some(("Try to stop and quit", Act::StopAndQuit)),
                other: Some((QUIT_MAY_BILL, Act::Quit)),
                no: "Cancel",
            }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use chrono::TimeDelta;
    use icepick_fakes::scenes;

    fn lost() -> Lost {
        Lost {
            since: now().at - TimeDelta::minutes(10),
            why: "The keychain said no.".into(),
            trying: false,
            stop_waits: false,
        }
    }
    #[test]
    fn the_last_state_is_never_shown_as_if_it_were_true_now() {
        for scene in scenes::all() {
            let (s, name) = (&scene.snapshot, scene.name);
            let rail = lost().rail(s, now());
            assert_eq!(
                (rail.word, rail.moving, rail.mountain.glint),
                ("LOST", false, false),
                "{name}"
            );
            assert_eq!(rail.end.more, "The keychain said no.", "{name}");
            let on = may_cost(s);
            assert_eq!(rail.mountain.lit == Lit::Half, on, "{name}");
            assert_eq!(
                rail.button.act == Some(Act::Ask(Ask::Stop)),
                on,
                "{name}: whoever may pay can say stop"
            );
            let quit = lost().question(Ask::Quit, s, now());
            assert_eq!(quit.is_some(), s.may_cost(), "{name}");
            if on {
                assert_eq!(quit.expect("quit").other, Some((QUIT_MAY_BILL, Act::Quit)), "{name}");
            }
            assert_eq!(lost().question(Ask::Stop, s, now()).is_some(), on, "{name}");
        }
    }
    #[test]
    fn the_numbers_have_the_time_of_the_last_news() {
        let s = scene("ready");
        let rail = lost().rail(&s, now());
        let money = rail.money.expect("a GPU is rented");
        assert_eq!(
            (money.big.as_str(), money.line.to_string()),
            ("$1.35", "As of 14:22 · $0.63/hr".into())
        );
        let page = lost().page(&s, now());
        assert_eq!(
            (page.title, page.known_title.as_str()),
            ("GPU not monitored", "Last known at 14:22")
        );
        let text = page.text.to_string() + &page.warning.expect("billing warning").to_string();
        assert!(
            text.contains("The keychain said no. The GPU may still be running and cost $0.63/hr."),
            "{text}"
        );
        assert!(text.contains("Lium will hard-stop it at 00:13"), "{text}");
        let known: Vec<_> = page.known.iter().map(|(name, value)| format!("{name} {value}")).collect();
        assert_eq!(known, ["State On", "Spent $1.35"]);
        let help = page.help.expect("provider");
        assert_eq!(help.provider, icepick_model::Provider::Lium);
        assert_eq!(help.pod.as_deref(), Some("lm-04169"));
    }
    #[test]
    fn a_wish_to_stop_is_shown_and_not_asked_twice() {
        let waits = Lost {
            stop_waits: true,
            ..lost()
        };
        let s = scene("ready");
        let button = waits.rail(&s, now()).button;
        assert_eq!((button.label, button.act), ("Waiting to stop", None));
        assert_eq!(waits.question(Ask::Stop, &s, now()), None);
        let page = waits.page(&s, now());
        assert!(
            page.warning
                .expect("billing warning")
                .to_string()
                .ends_with("Icepick will stop it as soon as it reconnects.")
        );
        let stop = page.stop.expect("waiting stop button");
        assert_eq!((stop.label, stop.act), ("Waiting to stop", None));
        let active_stop = lost().page(&s, now()).stop.expect("stop button");
        assert_eq!(
            (active_stop.label, active_stop.icon, active_stop.act),
            ("Stop GPU", Some(Icon::Stop), Some(Act::Ask(Ask::Stop)))
        );
        assert_eq!(lost().page(&scene("off"), now()).stop, None);
    }
    #[test]
    fn only_the_lost_page_offers_to_reconnect() {
        let s = scene("ready");
        let side = lost().sidebar(&s);
        assert_eq!((side.status_label.as_str(), side.dot_tone), ("Not monitored", Tone::Red));
        assert_eq!(side.spend_time.as_deref(), Some("$1.35 · 2:09:02"), "as of the last news");
        assert_eq!(side.others, None);
        assert_eq!(side.action, None);
        assert_eq!(lost().page(&s, now()).again, Some(("Reconnect", Act::TakeOver)));
        let trying = Lost { trying: true, ..lost() };
        assert_eq!(trying.sidebar(&s).action, None);
        assert_eq!(lost().sidebar(&scene("off")).dot_tone, Tone::Red);
        assert_eq!(
            lost().sidebar(&scene("ready-another")).others.as_deref(),
            Some("Also running: Vast, $0.45/hr")
        );
    }
    #[test]
    fn who_tries_already_cannot_try_twice() {
        let trying = Lost { trying: true, ..lost() };
        assert_eq!(lost().page(&scene("off"), now()).again, Some(("Reconnect", Act::TakeOver)));
        assert_eq!(trying.page(&scene("off"), now()).again, None);
        assert_eq!(trying.rail(&scene("off"), now()).button.act, None);
    }
    #[test]
    fn nothing_else_can_be_asked_without_a_session() {
        let s = scene("off");
        for ask in [Ask::NewKey, Ask::Remove(icepick_model::Provider::Lium), Ask::Quit, Ask::Leave] {
            assert_eq!(lost().question(ask, &s, now()), None, "{ask:?}");
        }
        assert_eq!(lost().rail(&s, now()).button.label, "Reconnect");
    }
}
