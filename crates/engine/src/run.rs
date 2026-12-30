//! One GPU from the wish to rent it until the provider says that it is gone.
use crate::{
    limits::{ABANDONED, HARD_END, OWN_STOP, READY, SETTLES, UNSEEN, on_wall},
    message::Now,
};
use chrono::TimeDelta;
use icepick_model::{
    Failure, Limits, Offer, Phase, Provider, Ready, Rental, Secret, Settings, StopReason, StopStep, Time, Totals, Usd,
    ports::{Order, Plan, Pod},
};
use std::{collections::VecDeque, time::Duration};

pub(crate) struct Run {
    /// The id of the pod is empty while we do not know it. The mark is ours, so the pod can always be found with it.
    pub(crate) rental: Rental,
    /// What the best pick tries after this one. Empty: the user picked this GPU, or nothing else is left.
    pub(crate) next: VecDeque<Offer>,
    pub(crate) attempt: u32,
    /// What went wrong with the GPU before this one.
    pub(crate) before: Option<Failure>,
    /// As they were at the start. Only a new port counts at once.
    pub(crate) settings: Settings,
    pub(crate) key: Secret,
    pub(crate) limits: Limits,
    /// What the offer said, whatever the provider bills later.
    pub(crate) quoted: Usd,
    /// The provider has named a price, and it was compared with `quoted`.
    pub(crate) price_checked: bool,
    /// The rent request has left and has no answer yet.
    pub(crate) asking: bool,
    /// The note of an earlier run of the program names it. When it ended, nobody may have looked.
    pub(crate) remembered: bool,
    /// The provider has listed the pod, for the key that we have now.
    pub(crate) seen: bool,
    /// The provider said that nothing was rented. One look at its list confirms it.
    pub(crate) denied: bool,
    /// How many times in a row the provider did not list the pod.
    pub(crate) absent: u32,
    /// When the machine or its provider last showed that the pod is there.
    pub(crate) alive: Time,
    /// The pod is there, but it does not have our name any more. So no list shows it, and we may not delete it.
    pub(crate) not_ours: bool,
    /// The list does not have the pod of the last run any more. This delete has left to be sure of it.
    pub(crate) making_sure: bool,
    pub(crate) next_look: Duration,
    /// The last sign of life from the provider or the machine.
    pub(crate) news: Duration,
    /// What the model wrote and read on this GPU.
    pub(crate) tokens: Counter,
    /// Why it is being given back. The first reason stays.
    pub(crate) reason: Option<StopReason>,
    pub(crate) stage: Stage,
}
/// Adds up what the machine reports. Its own counters begin at zero again when its engine starts again.
#[derive(Default)]
pub(crate) struct Counter {
    pub(crate) all: Totals,
    seen: Totals,
}
impl Counter {
    pub(crate) fn see(&mut self, new: Totals) {
        // Also what a machine says while its engine does not answer. The same counters can come back after that.
        if new == Totals::default() {
            return;
        }
        let old = std::mem::replace(&mut self.seen, new);
        let again = new.written < old.written || new.read < old.read;
        let old = if again { Totals::default() } else { old };
        self.all.written += new.written - old.written;
        self.all.read += new.read - old.read;
    }
}
pub(crate) enum Stage {
    /// The rent request waits for the plan, and for a moment for every provider to say which GPUs of ours are on.
    Planning {
        plan: Option<Plan>,
        since: Duration,
    },
    Writing(Plan),
    Renting,
    /// After a restart of the program: is it still there?
    Looking,
    Following(Box<Follow>),
    Ending(Ending),
}
pub(crate) struct Follow {
    pub(crate) began: Duration,
    /// It was on before the program started. Trouble on this computer, like a port in use, does not end it.
    pub(crate) found: bool,
    pub(crate) pod: Pod,
    pub(crate) line: Option<Line>,
    pub(crate) next_connect: Duration,
    /// The last answer of the machine, or the time when we began to wait for it.
    pub(crate) heard: Now,
    pub(crate) answered: bool,
    /// Somebody else uses the GPU since then.
    pub(crate) foreign: Option<Duration>,
    /// What the window showed before the connection was lost.
    pub(crate) kept: Option<Ready>,
    /// It has to stop, but nobody has seen it for a while. Its provider is asked first whether it is still on.
    pub(crate) checking: bool,
}
pub(crate) struct Line {
    pub(crate) number: u64,
    pub(crate) up: bool,
    pub(crate) address: (String, u16),
    /// When the question left that has no answer yet.
    pub(crate) asked: Option<Time>,
    pub(crate) next_report: Duration,
}
pub(crate) struct Ending {
    pub(crate) then: Then,
    pub(crate) began: Duration,
    /// The line has to close first: it removes the keys of this start.
    pub(crate) closing: Option<u64>,
    /// A delete has no answer yet.
    pub(crate) deleting: bool,
    /// The provider accepted the delete.
    pub(crate) deleted: Option<Now>,
    pub(crate) next_delete: Duration,
    /// The pod was gone before we stopped it. It did not cost money after this time.
    pub(crate) ended: Option<Time>,
    /// See [`Run::own_end`].
    pub(crate) own_end: Option<Time>,
}
pub(crate) enum Then {
    Off,
    /// Take the next best GPU. If there is none, this is what went wrong.
    Next(Trouble),
}
pub(crate) struct Trouble {
    pub(crate) note: String,
    pub(crate) failure: Failure,
}
impl Trouble {
    pub(crate) fn start(text: impl Into<String>) -> Self {
        let text = text.into();
        Self::machine(text.clone(), text)
    }
    /// `note` is read beside "Second GPU of up to 10.", `text` below "The start failed".
    pub(crate) fn machine(note: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            note: note.into(),
            failure: Failure::Start(text.into()),
        }
    }
}

impl Run {
    pub(crate) fn new(mut rental: Rental, settings: Settings, key: Secret, stage: Stage, now: Now) -> Self {
        let context = settings.ai.context_for_gpu(&rental.offer.gpu, settings.context);
        let limits = rental
            .limits
            .get_or_insert_with(|| Limits {
                idle_minutes: settings.idle_minutes,
                ends: rental.since + TimeDelta::hours(settings.longest_hours.into()),
                context,
                ai: settings.ai,
                vpn_port: settings.vpn.then_some(settings.vpn_port),
                gpu: Some(rental.offer.gpu.clone()),
            })
            .clone();
        Self {
            quoted: rental.offer.price,
            // Only a start has a price that the user agreed to just now.
            price_checked: matches!(stage, Stage::Looking),
            alive: rental.since,
            not_ours: false,
            making_sure: false,
            rental,
            limits,
            next: VecDeque::new(),
            attempt: 1,
            before: None,
            settings,
            key,
            asking: false,
            remembered: false,
            seen: false,
            denied: false,
            absent: 0,
            next_look: now.awake,
            news: now.awake,
            tokens: Counter::default(),
            reason: None,
            stage,
        }
    }
    pub(crate) fn provider(&self) -> Provider {
        self.rental.offer.provider()
    }
    pub(crate) fn order(&self) -> Order {
        Order {
            offer: self.rental.offer.clone(),
            ai: self.limits.ai,
            boot_id: self.rental.boot_id.clone(),
            settings: self.settings.provider(self.provider()),
            ends: self.limits.ends,
        }
    }
    /// The provider does not list the pod. Is that enough to believe that it does not cost money?
    /// `key_tail`: the end of the key that the provider was asked with.
    pub(crate) fn gone(&self, now: Now, key_tail: &str) -> bool {
        let after = |limit: Duration, since: Time| (now.wall - since).num_seconds() >= limit.as_secs() as i64;
        if self.strange(key_tail) {
            // This account proves nothing.
            return self.absent > 1 && after(HARD_END, self.limits.ends);
        }
        // A pod that was never listed can be too new for the list. A delete does not find it either.
        let deleted = self.seen && matches!(&self.stage, Stage::Ending(e) if e.deleted.is_some());
        let settled = after(if self.asking { ABANDONED } else { SETTLES }, self.rental.since);
        self.absent > 0 && (deleted || self.denied || settled && self.absent > 1)
    }
    /// Nobody can say whether it was on all the time until now.
    pub(crate) fn unseen(&self, now: Time) -> bool {
        now - self.alive > on_wall(UNSEEN)
    }
    /// When the machine has ended itself at the latest, if nobody uses it any more. `None`: only its hard end is certain.
    pub(crate) fn own_end(&self, phase: &Phase) -> Option<Time> {
        let Stage::Following(f) = &self.stage else { return None };
        let quiet = match phase {
            // It gets ready without us, or gives up.
            Phase::Starting(_) => f.heard.wall.max(self.rental.since + on_wall(READY)),
            _ => f.idle_since(phase).unwrap_or(f.heard.wall),
        };
        let end = quiet + TimeDelta::minutes(self.limits.idle_minutes.into()) + on_wall(OWN_STOP);
        self.provider().stops_when_idle().then_some(end)
    }
    /// The key that rented or saw this pod is not the one of now, and with this one it was never listed.
    pub(crate) fn strange(&self, key_tail: &str) -> bool {
        !self.seen && other_key(&self.rental, key_tail)
    }
    pub(crate) fn line(&mut self) -> Option<&mut Line> {
        match &mut self.stage {
            Stage::Following(f) => f.line.as_mut(),
            _ => None,
        }
    }
}
/// Asked with this key, a list without the pod proves nothing: it can be the list of another account.
pub(crate) fn other_key(rental: &Rental, key_tail: &str) -> bool {
    !rental.key_tail.is_empty() && rental.key_tail != key_tail
}
/// The mark of one GPU. It has to be unique, not secret: the standard library seeds this from the system.
pub(crate) fn boot_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    format!("{:016x}", std::hash::RandomState::new().build_hasher().finish())
}

impl Ending {
    pub(crate) fn step(&self) -> StopStep {
        match (self.closing, self.deleted) {
            (Some(_), _) => StopStep::Disconnect,
            (None, None) => StopStep::Delete,
            (None, Some(_)) => StopStep::Confirm,
        }
    }
}
impl Follow {
    /// Since when nobody has used the GPU. Without a connection nobody can: requests come only through this computer.
    pub(crate) fn idle_since(&self, phase: &Phase) -> Option<Time> {
        match phase {
            Phase::Ready(ready) => ready.idle_since,
            Phase::Failed(_) => Some(self.kept.as_ref().and_then(|r| r.idle_since).unwrap_or(self.heard.wall)),
            _ => None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use icepick_fakes::scenes;

    fn at(seconds: i64) -> Time {
        scenes::now() + TimeDelta::seconds(seconds)
    }
    #[test]
    fn when_a_pod_that_is_not_listed_is_believed_to_be_gone() {
        let now = |seconds| Now {
            wall: at(seconds),
            awake: Duration::ZERO,
            offset: chrono::Offset::fix(&chrono::Utc),
        };
        let mut run = Run::new(
            scenes::rental(0),
            Settings::default(),
            Secret::default(),
            Stage::Renting,
            now(0),
        );
        let mut gone = |asking, denied, absent, seconds| {
            (run.asking, run.denied, run.absent) = (asking, denied, absent);
            run.gone(now(seconds), "")
        };
        assert!(!gone(false, false, 5, 170), "a late pod may still come");
        assert!(!gone(false, false, 1, 190) && gone(false, false, 2, 190));
        assert!(!gone(true, false, 9, 590), "the request has no answer yet");
        assert!(gone(true, false, 9, 610), "and will not get one");
        assert!(gone(false, true, 1, 1) && !gone(false, true, 0, 1), "one look confirms a no");
    }
    #[test]
    fn a_list_of_another_account_proves_nothing_before_the_hard_end() {
        let now = |seconds| Now {
            wall: at(seconds),
            awake: Duration::ZERO,
            offset: chrono::Offset::fix(&chrono::Utc),
        };
        let mut rental = scenes::rental(0);
        rental.key_tail = "a1b2".into();
        let mut run = Run::new(rental, Settings::default(), Secret::default(), Stage::Looking, now(0));
        run.absent = 9;
        assert!(run.gone(now(200), "a1b2") && !run.gone(now(200), "9z9z"));
        let hard_end = 12 * 3600 + 600;
        assert!(!run.gone(now(hard_end - 1), "9z9z") && run.gone(now(hard_end), "9z9z"));
        run.seen = true;
        assert!(run.gone(now(200), "9z9z"), "this account had it");
    }
    #[test]
    fn tokens_are_added_up_when_the_engine_starts_again() {
        let mut tokens = Counter::default();
        let mut see = |written, read| {
            tokens.see(Totals { written, read });
            (tokens.all.written, tokens.all.read)
        };
        // Already counted before this program looked for the first time.
        assert_eq!(see(100, 9_000), (100, 9_000));
        assert_eq!((see(100, 9_000), see(250, 9_500)), ((100, 9_000), (250, 9_500)));
        assert_eq!(
            (see(0, 0), see(250, 9_500)),
            ((250, 9_500), (250, 9_500)),
            "no answer is no new start"
        );
        assert_eq!((see(0, 0), see(40, 9_800)), ((250, 9_500), (290, 19_300)), "but this is one");
        assert_eq!(see(50, 9_900), (300, 19_400));
    }
    #[test]
    fn marks_are_valid_and_different() {
        let marks: std::collections::BTreeSet<String> = (0..100).map(|_| boot_id()).collect();
        assert!(marks.len() == 100 && marks.iter().all(|m| icepick_model::ports::is_boot_id(m)));
    }
}
