//! Everything that deletes or ends something asks first. The safe answer has the focus, Esc gives it.
use crate::{
    Act, Doubt, Now,
    doubt::{other_gpus, other_place},
    format::{hourly, minutes, money, names},
    settings::{Need, need},
    speed::silent_for,
};
use icepick_model::{Command, Failure, Phase, Provider, Ready, Rental, Snapshot, Time, Usd, market};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// An earlier GPU may still be running.
    Start,
    /// Also cancels a start: the words follow the state, even if it changes while the question is open.
    Stop,
    NewKey,
    /// The GPU that a new key does not show: is it really gone?
    Forget,
    Remove(Provider),
    Quit,
    /// Quit too, but the session belongs to `icepick serve` and goes on without the window.
    Leave,
}
#[derive(Clone, Debug, PartialEq)]
pub struct QuestionView {
    pub title: String,
    pub text: String,
    /// Confirms the requested action. `None` means it is unavailable (e.g. the key is still needed).
    pub yes: Option<(&'static str, Act)>,
    /// A different action, such as stopping a GPU before removing a provider.
    pub other: Option<(&'static str, Act)>,
    /// The safe answer.
    pub no: &'static str,
}

/// Confirmation shown before applying a spending limit that immediately stops a running GPU.
pub fn stop_for_budget(next: icepick_model::Settings) -> QuestionView {
    QuestionView {
        title: "Stop the GPU now?".into(),
        text: "You’ve already reached this limit. Applying it stops the running GPU and blocks new starts.".into(),
        yes: Some(("Apply and stop", Act::Send(Command::SaveSettings(next)))),
        other: None,
        no: "Cancel",
    }
}

/// `None`: there is nothing to ask (any more). An open question closes, and Quit just quits.
pub fn question(ask: Ask, s: &Snapshot, now: Now) -> Option<QuestionView> {
    match ask {
        Ask::Start => start(s, None, now),
        Ask::Stop => stop(s, now),
        Ask::NewKey => Some(QuestionView {
            title: "Create a new API key?".into(),
            text: "Starting with your next session, tools using the old key will stop working.".into(),
            yes: Some(("Create new key", Act::Send(Command::NewIcepickKey))),
            other: None,
            no: "Keep current key",
        }),
        Ask::Forget => forget(s),
        Ask::Remove(p) => remove(p, s),
        Ask::Quit => quit(s, now, ends_alone),
        Ask::Leave => quit(s, now, goes_on),
    }
}
/// Revalidate the selected offer and spending limits while the question is open.
pub fn start(s: &Snapshot, pick: Option<&icepick_model::OfferId>, now: Now) -> Option<QuestionView> {
    if s.unsure.is_empty()
        || s.phase.paying()
        || !matches!(s.phase, Phase::Off { .. } | Phase::Failed(_))
        || crate::stats::enforced_start_block(s, now).is_some()
    {
        return None;
    }
    let act = crate::market::Target::of(s, pick).start()?;
    let who = names(&s.unsure.iter().map(|u| u.provider).collect::<Vec<_>>());
    Some(QuestionView {
        title: "Start another GPU?".into(),
        text: format!("{who} may still be billing you for an earlier GPU. Starting now could mean paying for both."),
        yes: Some(("Start anyway", act)),
        other: None,
        no: "Cancel",
    })
}

fn stop(s: &Snapshot, now: Now) -> Option<QuestionView> {
    let make = |title: &str, text, yes, no| {
        Some(QuestionView {
            title: title.into(),
            text,
            yes: Some((yes, Act::Send(Command::Stop))),
            other: None,
            no,
        })
    };
    let deleted = |r: &Rental| {
        let next = minutes(market::start_seconds(&r.offer, s.settings.ai));
        format!("The rented pod will be deleted. Starting again takes ~{next}.")
    };
    let ask = match &s.phase {
        Phase::Starting(x) => {
            let text = match &x.rental {
                // The request is out, and its answer is not here.
                Some(r) if r.pod.is_empty() => format!(
                    "{} may have already rented the GPU at {}. If so, it will be deleted and you'll only pay for the time used.",
                    r.offer.provider(),
                    hourly(r.offer.price)
                ),
                Some(r) => {
                    let spent = r.spent(now.at);
                    let spent = if spent < Usd::cents(1) {
                        "less than $0.01".into()
                    } else {
                        money(spent)
                    };
                    format!(
                        "The rented pod will be deleted. You've spent {spent} so far, and the next start begins from scratch."
                    )
                }
                None => "No GPU has been rented yet, so cancelling costs nothing.".into(),
            };
            make("Cancel start?", text, "Cancel start", "Keep starting")
        }
        Phase::Ready(r) => {
            let text = deleted(&r.rental);
            let text = match busy(r, now) {
                Some(doing) => format!("The model is {doing}. Its response will be cut off. {text}"),
                None => text,
            };
            make("Stop the GPU?", text, "Stop GPU", "Keep running")
        }
        Phase::Failed(f) if f.why == Failure::OtherAccount => {
            let text = "Icepick will try to delete the GPU, though the new key can't see it. If it stays running, delete it on the provider's website.";
            make("Stop the GPU?", text.into(), "Stop GPU", "Not now")
        }
        Phase::Failed(f) => {
            let text = deleted(f.rental.as_ref()?);
            make("Stop the GPU?", text, "Stop GPU", "Not now")
        }
        Phase::Checking { known, .. } => {
            let r = known.as_ref()?;
            let next = minutes(market::start_seconds(&r.offer, s.settings.ai));
            let text = format!(
                "Icepick is still checking if this GPU is running. If it is, it will be deleted. Starting again takes ~{next}."
            );
            make("Stop the GPU?", text, "Stop GPU", "Not now")
        }
        Phase::Setup | Phase::Off { .. } | Phase::Stopping(_) => None,
    };
    let other = other_place(s).map(|place| format!(" Also running: {place} will keep running."));
    ask.map(|q| QuestionView {
        text: q.text + &other.unwrap_or_default(),
        ..q
    })
}
fn forget(s: &Snapshot) -> Option<QuestionView> {
    let Phase::Failed(f) = &s.phase else { return None };
    // Only Icepick knows if an unconfirmed stop is one of a GPU that has another name now, so it can still say no.
    let hidden = matches!(f.why, Failure::OtherAccount | Failure::StopUnconfirmed);
    let r = f.rental.as_ref().filter(|_| hidden)?;
    let (p, price) = (r.offer.provider(), hourly(r.offer.price));
    Some(QuestionView {
        title: "Confirm GPU is deleted?".into(),
        text: format!(
            "Check the {p} website first. If the GPU is still running, it will keep costing {price} and Icepick will stop monitoring it."
        ),
        yes: Some(("Mark as deleted", Act::Send(Command::Forget))),
        other: None,
        no: "Cancel",
    })
}
/// `None` also when the machine is silent: then nobody knows.
fn busy(r: &Ready, now: Now) -> Option<&'static str> {
    let writing = r.samples.last().is_some_and(|s| s.writing > 0.0);
    (r.idle_since.is_none() && silent_for(r, now).is_none()).then_some(if writing {
        "currently generating"
    } else {
        "processing a request"
    })
}
fn remove(p: Provider, s: &Snapshot) -> Option<QuestionView> {
    s.accounts.iter().find(|a| a.provider == p)?;
    if let Some(need) = need(s, p) {
        let (title, why) = match need {
            Need::Stop => ("Stop the GPU first", "stop the running GPU"),
            Need::Check => (
                "Wait for check to finish",
                "check if a GPU from an earlier session is still running",
            ),
        };
        let stop = match &s.phase {
            Phase::Starting(x) if x.offer.provider() == p => Some(("Cancel start", Act::Ask(Ask::Stop))),
            Phase::Stopping(_) | Phase::Checking { .. } => None,
            phase if phase.rental().is_some_and(|r| r.offer.provider() == p) => Some(("Stop GPU", Act::Ask(Ask::Stop))),
            _ => None,
        };
        return Some(QuestionView {
            title: title.into(),
            text: format!("Icepick needs your {p} key to {why}."),
            no: if stop.is_some() { "Cancel" } else { "OK" },
            yes: None,
            other: stop,
        });
    }
    let on = if s.unsure.iter().any(|u| u.provider == p) {
        format!(" {p} didn't confirm whether a GPU is still running, so check its website first.")
    } else {
        String::new()
    };
    Some(QuestionView {
        title: format!("Remove {p}?"),
        text: format!(
            "Icepick will remove this API key. You won't be able to rent on {p} until you reconnect it. Your account and balance won't be affected.{on}"
        ),
        yes: Some(("Remove", Act::Send(Command::RemoveProvider(p)))),
        other: None,
        no: "Cancel",
    })
}
pub(crate) const QUIT_MAY_BILL: &str = "Quit, may keep billing";
const QUIT_BILLING: &str = "Quit, keep billing";

/// `after`: what happens to a GPU that is on when the user only quits.
fn quit(s: &Snapshot, now: Now, after: fn(&Snapshot, &Rental, Now) -> String) -> Option<QuestionView> {
    let extra = other_gpus(s);
    let stop = match (extra.is_some(), s.phase.rental().map(|r| r.offer.provider())) {
        (true, Some(Provider::Lium)) => "Stop Lium GPU and quit",
        (true, Some(Provider::Vast)) => "Stop Vast GPU and quit",
        (true, Some(Provider::RunPod)) => "Stop RunPod GPU and quit",
        _ => "Stop GPU and quit",
    };
    let make = |title: &str, mut text: String, yes, other| {
        if let Some(extra) = &extra {
            text.push_str(&format!("\n\n{extra}, and quitting won't stop it."));
        }
        Some(QuestionView {
            title: title.into(),
            text,
            yes: Some((yes, Act::StopAndQuit)),
            other: Some((other, Act::Quit)),
            no: "Cancel",
        })
    };
    if let Phase::Starting(x) = &s.phase
        && x.rental.as_ref().is_none_or(|r| r.pod.is_empty())
    {
        let text = format!(
            "If you quit now, the GPU may still be rented and cost {}.",
            hourly(x.offer.price)
        );
        return make("GPU rental in progress", text, "Cancel start and quit", QUIT_MAY_BILL);
    }
    if let Phase::Checking { asked, known } = &s.phase {
        if let Some(r) = known {
            let price = hourly(r.offer.price);
            let text = format!(
                "A GPU was running earlier, and {} hasn't responded yet. If you quit now, it may keep running and cost {price}. {}",
                r.offer.provider(),
                after(s, r, now)
            );
            return make("GPU may still be running", text, stop, QUIT_MAY_BILL);
        }
        let open: Vec<Provider> = asked.iter().filter(|(_, done)| !done).map(|(p, _)| *p).collect();
        let who = if open.is_empty() {
            "the providers".into()
        } else {
            names(&open)
        };
        let text = format!("Still checking {who}. If you quit now and a GPU is running, it will keep costing money.");
        return make("Still checking for running GPUs", text, "Stop and quit", QUIT_MAY_BILL);
    }
    let Some(r) = s.phase.rental() else {
        // Nothing of this session is on. But that is not all.
        let (text, label) = if let Some(other) = extra {
            (format!("{other}, and quitting won't stop it."), QUIT_BILLING)
        } else {
            let doubt = Doubt::of(s)?;
            (
                format!("{}. If you quit now, Icepick can't check.", doubt.sentence()),
                QUIT_MAY_BILL,
            )
        };
        return Some(QuestionView {
            title: "A GPU may still be running".into(),
            text,
            yes: Some((label, Act::Quit)),
            other: None,
            no: "Cancel",
        });
    };
    let price = hourly(r.offer.price);
    match &s.phase {
        Phase::Starting(_) => {
            let text = format!("If you quit now, it keeps costing {price}. {}", after(s, r, now));
            make("GPU is still starting", text, "Cancel start and quit", QUIT_BILLING)
        }
        Phase::Stopping(_) => {
            let text = format!(
                "{} hasn't confirmed deletion yet. Until then, it may keep costing {price}.",
                r.offer.provider()
            );
            make("GPU is still stopping", text, "Quit when stopped", QUIT_MAY_BILL)
        }
        Phase::Failed(f) if f.why == Failure::StopUnconfirmed => {
            let text = format!("Stop isn't confirmed yet. If you quit now, the GPU may keep running and cost {price}.");
            make("GPU may still be running", text, stop, QUIT_MAY_BILL)
        }
        Phase::Failed(f) if f.why == Failure::OtherAccount => {
            let text = format!("The new key can't see this GPU, so it may keep running and cost {price}.");
            make("GPU may still be running", text, stop, QUIT_MAY_BILL)
        }
        _ => {
            let text = format!("If you quit now, it keeps running at {price}. {}", after(s, r, now));
            make("GPU is still running", text, stop, QUIT_BILLING)
        }
    }
}
/// The idle minutes and the hard end of this rental.
fn limits(s: &Snapshot, r: &Rental) -> (u32, Time) {
    match &s.phase {
        Phase::Ready(x) => (x.idle_minutes, x.ends),
        _ if let Some(fixed) = &r.limits => (fixed.idle_minutes, fixed.ends),
        _ => (
            s.settings.idle_minutes,
            r.since + chrono::TimeDelta::hours(s.settings.longest_hours.into()),
        ),
    }
}
/// `icepick serve` watches the machine like the app does, also on Lium.
fn goes_on(s: &Snapshot, r: &Rental, now: Now) -> String {
    let (idle, ends) = limits(s, r);
    format!(
        "Icepick stays running in the background and auto-stops it after {idle} min idle, or by {} at the latest.",
        now.wall(ends)
    )
}
/// When a machine ends without Icepick. Not every provider lets it delete itself after a quiet time.
pub(crate) fn ends_alone(s: &Snapshot, r: &Rental, now: Now) -> String {
    let (idle, ends) = limits(s, r);
    let left = now.until(ends);
    let (p, at) = (r.offer.provider(), now.wall(ends));
    if left == 0 {
        format!("Its max session limit is up, so {p} should stop it soon.")
    } else if p.stops_when_idle() {
        // Everywhere else the provider has a time limit of its own, in case that the machine does not end itself.
        let alone = if p == Provider::Vast {
            " The GPU stops itself; Vast has no server-side time limit."
        } else {
            ""
        };
        format!("It auto-stops after {idle} min idle, or by {at} at the latest.{alone}")
    } else {
        let most: Usd = r.offer.price.for_seconds(left);
        format!(
            "Without Icepick running, idle auto-stop won't trigger. {p} will hard-stop it at {at}, costing up to {} more.",
            money(most)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use chrono::TimeDelta;
    use icepick_fakes::scenes;

    #[test]
    fn uncertain_start_keeps_the_selected_offer_and_rechecks_it() {
        let mut s = scene("off-unsure");
        let pick = crate::market::Target::of(&s, None).offer().expect("offer").id.clone();
        let q = start(&s, Some(&pick), now()).expect("confirm");
        assert_eq!(q.no, "Cancel");
        assert!(q.text.contains("Lium may still be billing"));
        assert_eq!(q.yes, Some(("Start anyway", Act::Send(Command::Start(Some(pick.clone()))))));
        s.market.offers = Default::default();
        assert!(start(&s, Some(&pick), now()).is_none());
        assert!(question(Ask::Start, &scene("off"), now()).is_none());
        assert!(question(Ask::Start, &scene("ready"), now()).is_none());
    }
    #[test]
    fn whoever_pays_is_asked_before_the_program_quits() {
        for scene in scenes::all() {
            let asks = question(Ask::Quit, &scene.snapshot, now());
            assert_eq!(asks.is_some(), scene.snapshot.may_cost(), "{}", scene.name);
            let Some(q) = asks else { continue };
            let quit = q.other.as_ref().or(q.yes.as_ref()).expect("quit");
            assert!(matches!(quit, (QUIT_BILLING | QUIT_MAY_BILL, Act::Quit)), "{}", scene.name);
            let ways = (q.yes.expect("yes").1, q.other.map(|(_, act)| act));
            if scene.name == "off-unsure" {
                // Nothing that Icepick could stop.
                assert_eq!(ways, (Act::Quit, None));
            } else {
                assert_eq!(ways, (Act::StopAndQuit, Some(Act::Quit)), "{}", scene.name);
            }
        }
    }
    #[test]
    fn a_second_gpu_is_not_forgotten_when_the_program_quits() {
        let mut off = scene("off");
        off.others = scene("ready-another").others;
        let only_other = question(Ask::Quit, &off, now()).expect("still billing");
        assert_eq!(only_other.yes, Some((QUIT_BILLING, Act::Quit)));
        let single = question(Ask::Quit, &scene("ready"), now()).expect("a question");
        assert_eq!(single.yes, Some(("Stop GPU and quit", Act::StopAndQuit)));
        let q = question(Ask::Quit, &scene("ready-another"), now()).expect("a question");
        assert_eq!(q.yes, Some(("Stop Lium GPU and quit", Act::StopAndQuit)));
        let text = q.text;
        assert!(
            text.ends_with("\n\nAnother GPU is running on Vast, $0.45/hr, and quitting won't stop it."),
            "{text}"
        );
        let q = question(Ask::Quit, &scene("checking-known"), now()).expect("a question");
        assert!(
            q.text.contains("Lium hasn't responded yet") && q.text.contains("$0.63/hr"),
            "{}",
            q.text
        );
        let stop_text = question(Ask::Stop, &scene("ready-another"), now()).expect("a question").text;
        assert!(
            stop_text.ends_with(" Also running: Vast, $0.45/hr will keep running."),
            "{stop_text}"
        );
    }
    #[test]
    fn who_quits_during_the_check_hears_that_nobody_knows() {
        let q = question(Ask::Quit, &scene("checking"), now()).expect("a question");
        assert_eq!(q.title, "Still checking for running GPUs");
        assert!(q.text.starts_with("Still checking Vast and Lium."), "{}", q.text);
        assert_eq!(
            (q.yes.expect("yes").1, q.other.expect("other").1, q.no),
            (Act::StopAndQuit, Act::Quit, "Cancel")
        );
    }
    #[test]
    fn a_window_that_only_looks_on_says_that_the_session_goes_on() {
        for scene in scenes::all() {
            let [quit, leave] = [Ask::Quit, Ask::Leave].map(|ask| question(ask, &scene.snapshot, now()));
            assert_eq!(quit.is_some(), leave.is_some(), "{}", scene.name);
        }
        let text = question(Ask::Leave, &scene("ready"), now()).expect("a question").text;
        assert_eq!(
            text,
            "If you quit now, it keeps running at $0.63/hr. Icepick stays running in the background and auto-stops it \
             after 30 min idle, or by 00:13 at the latest."
        );
    }
    #[test]
    fn on_lium_only_the_time_limit_ends_a_forgotten_gpu() {
        let mut s = scene("ready");
        let text = |s: &Snapshot| question(Ask::Quit, s, now()).expect("a question").text;
        assert!(
            text(&s).ends_with("Lium will hard-stop it at 00:13, costing up to $6.10 more."),
            "{}",
            text(&s)
        );
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.rental.offer.id.provider = Provider::Vast;
        assert!(
            text(&s).ends_with("or by 00:13 at the latest. The GPU stops itself; Vast has no server-side time limit."),
            "{}",
            text(&s)
        );
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.rental.offer.id.provider = Provider::RunPod;
        assert!(text(&s).ends_with("It auto-stops after 30 min idle, or by 00:13 at the latest."));
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.rental.offer.id.provider = Provider::Vast;
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.ends = now().at - TimeDelta::seconds(1);
        assert!(text(&s).ends_with("so Vast should stop it soon."));
    }
    #[test]
    fn a_stop_says_what_is_lost() {
        let text = |name| question(Ask::Stop, &scene(name), now()).map(|q| q.text).unwrap_or_default();
        assert!(text("ready").starts_with("The model is currently generating. Its response will be cut off."));
        assert!(text("ready-quiet").starts_with("The rented pod will be deleted."));
        assert!(
            text("ready-silent").starts_with("The rented pod will be deleted."),
            "nobody knows if it writes"
        );
        assert!(text("starting-image").contains("You've spent less than $0.01 so far"));
        assert_eq!(
            text("starting-rent"),
            "No GPU has been rented yet, so cancelling costs nothing."
        );
        // From the moment when the request leaves, no text says that this is free.
        let quit = question(Ask::Quit, &scene("starting-asked"), now()).expect("a question").text;
        assert!(text("starting-asked").contains("may have already rented the GPU") && quit.contains("may still be rented"));
        assert!(text("starting-download").contains("You've spent $0.02 so far"));
    }
    #[test]
    fn only_a_gpu_that_nobody_can_ask_about_is_forgotten() {
        let asked: Vec<_> = scenes::all()
            .iter()
            .filter(|scene| question(Ask::Forget, &scene.snapshot, now()).is_some())
            .map(|scene| scene.name)
            .collect();
        assert_eq!(asked, ["failed-stop", "failed-strange"]);
    }
    #[test]
    fn a_question_closes_when_there_is_nothing_left_to_stop() {
        assert!(question(Ask::Stop, &scene("checking-known"), now()).is_some());
        for name in ["off", "off-unsure", "setup", "checking", "stopping", "failed-gone"] {
            assert_eq!(question(Ask::Stop, &scene(name), now()), None, "{name}");
        }
    }
    #[test]
    fn the_key_that_stops_the_gpu_cannot_be_removed() {
        let s = scene("ready");
        let q = question(Ask::Remove(Provider::Lium), &s, now()).expect("a question");
        assert!(q.yes.is_none(), "disconnect must stay blocked while the key is needed");
        assert_eq!((q.other, q.no), (Some(("Stop GPU", Act::Ask(Ask::Stop))), "Cancel"));
        let q = question(Ask::Remove(Provider::Vast), &s, now()).expect("a question");
        assert_eq!(q.yes.expect("yes").1, Act::Send(Command::RemoveProvider(Provider::Vast)));
        assert_eq!(question(Ask::Remove(Provider::Vast), &scene("setup"), now()), None);
        let q = question(Ask::Remove(Provider::Vast), &scene("checking"), now()).expect("a question");
        assert_eq!((q.title.as_str(), q.yes), ("Wait for check to finish", None));
    }
}
