//! What the list of the provider says about our pod.
use crate::{
    give_back::stopping,
    limits::*,
    message::Effect,
    run::{Stage, Then, Trouble},
    state::State,
    words,
};
use icepick_model::{
    Closed, Failed, Failure, Phase, Rental, StopReason, Time, Totals, Usd,
    ports::{Pod, Result},
};
use std::sync::Arc;

impl State {
    pub(crate) fn run_seen(&mut self, pods: Result<Vec<Pod>>) {
        let Some(run) = &mut self.run else { return };
        if matches!(run.stage, Stage::Planning { .. } | Stage::Writing(_)) {
            return;
        }
        let provider = run.provider();
        // The GPU has to stop, and this is the answer to whether it is still on.
        let checking = match &mut run.stage {
            Stage::Following(f) => std::mem::take(&mut f.checking),
            _ => false,
        };
        let found = match pods {
            Ok(list) => list.into_iter().find(|p| p.boot_id == run.rental.boot_id),
            Err(_) if matches!(run.stage, Stage::Looking) => return self.lose(),
            // Better a stop for one that is off than one that stays on.
            Err(_) if checking => return self.stop_if_due(),
            Err(_) => return,
        };
        if checking && found.as_ref().is_none_or(|p| p.deleting) {
            if self.is_strange(provider) {
                // The list of another account.
                return self.stop_if_due();
            }
            self.found_off();
        }
        let Some(pod) = found else {
            return self.not_listed();
        };
        let Some(run) = &mut self.run else { return };
        if let (false, Stage::Ending(ending)) = (run.seen, &mut run.stage) {
            // Only now a delete can work, so the time for it begins.
            ending.began = self.now.awake;
        }
        (run.seen, run.absent) = (true, 0);
        if pod.deleting {
            self.say(format!("{provider} has deleted the GPU and is still cleaning up."));
            return self.gone();
        }
        let tail = self.key_tail(provider);
        let Some(run) = &mut self.run else { return };
        (run.alive, run.not_ours) = (self.now.wall, false);
        let starting = matches!((&run.stage, &self.phase), (Stage::Following(_), Phase::Starting(_)));
        let old = (&run.rental.pod, &run.rental.key_tail);
        if old != (&pod.id, &tail) {
            (run.rental.pod, run.rental.key_tail) = (pod.id.clone(), tail);
            self.out.push(Effect::Running(Some(run.rental.clone())));
            self.show_rental();
        }
        // The answer to the rent request does not always name a price.
        let dearer = if starting { self.dearer(pod.price) } else { None };
        if self.bill(pod.price) {
            self.say(format!("{provider} bills {} an hour now.", pod.price));
        }
        if let Some(trouble) = dearer {
            return self.trouble(trouble);
        }
        self.known_again();
        match self.run.as_ref().map(|r| &r.stage) {
            Some(Stage::Looking) => {
                self.say("The GPU of the last session is still on. Connecting again.");
                self.follow(pod, true);
            }
            Some(Stage::Following(_)) => {
                self.still_on(pod);
                if checking {
                    self.stop_if_due();
                }
            }
            Some(Stage::Ending(_)) => self.still_listed(),
            _ => {}
        }
    }
    /// The key of now belongs to the right account after all.
    fn known_again(&mut self) {
        let now = self.now.wall;
        let Phase::Failed(failed) = &mut self.phase else { return };
        if failed.why != Failure::OtherAccount {
            return;
        }
        let Some(run) = &self.run else { return };
        if let Stage::Ending(ending) = &run.stage {
            self.phase = stopping(&run.rental, now, ending.step());
        } else {
            failed.why = Failure::Lost;
        }
    }
    /// What the provider bills counts, not what its offer said. Answers whether that is another price for people.
    pub(crate) fn bill(&mut self, price: Usd) -> bool {
        let Some(run) = &mut self.run else { return false };
        let old = std::mem::replace(&mut run.rental.offer.price, price);
        if price == Usd::ZERO || price == old {
            // Zero means that the provider does not say.
            run.rental.offer.price = old;
            return false;
        }
        self.out.push(Effect::Running(Some(run.rental.clone())));
        self.show_rental();
        price.to_string() != old.to_string()
    }
    /// The window shows the rental as it is now.
    pub(crate) fn show_rental(&mut self) {
        let Some(new) = self.run.as_ref().map(|r| &r.rental) else {
            return;
        };
        let shown = match &mut self.phase {
            Phase::Starting(s) => {
                s.offer.price = new.offer.price;
                return s.rental = Some(new.clone());
            }
            Phase::Checking { known, .. } => return *known = Some(new.clone()),
            Phase::Ready(r) => &mut r.rental,
            Phase::Stopping(s) => &mut s.rental,
            Phase::Failed(Failed {
                rental: Some(rental), ..
            }) => rental,
            _ => return,
        };
        shown.clone_from(new);
    }
    fn still_on(&mut self, pod: Pod) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        let Stage::Following(f) = &mut run.stage else { return };
        f.pod = pod;
        // After the first answer only the machine itself counts as a sign of life.
        if !f.answered {
            run.news = now.awake;
            if let Phase::Starting(s) = &mut self.phase {
                (s.heard, s.silent) = (now.wall, false);
            }
        }
        // The provider moved the pod to another address.
        let quiet = now.awake - f.heard.awake > 3 * BEAT;
        if let Some(line) = f
            .line
            .take_if(|l| (quiet || !l.up) && f.pod.ssh.as_ref().is_some_and(|a| *a != l.address))
        {
            f.next_connect = now.awake;
            self.out.push(Effect::Drop(line.number));
        }
        self.connect();
    }
    /// The id is new, or a delete was accepted long ago and did nothing: the pod was too new for it, or it was ignored.
    fn still_listed(&mut self) {
        let now = self.now.awake;
        let Some(ending) = self.ending() else { return };
        if ending.deleted.is_some_and(|at| now - at.awake > DELETE_AGAIN) {
            ending.deleted = None;
        }
        if ending.deleted.is_none() && now >= ending.next_delete {
            self.delete();
        }
        self.show_step();
    }
    fn not_listed(&mut self) {
        let now = self.now;
        let Some(tail) = self.run.as_ref().map(|r| self.key_tail(r.provider())) else {
            return;
        };
        let Some(run) = &mut self.run else { return };
        run.absent += 1;
        // A pod that lost our name is not in the list either. Only an accepted delete tells the two apart.
        let open = matches!(&run.stage, Stage::Ending(e) if e.deleted.is_none() && !run.rental.pod.is_empty());
        let gone = run.gone(now, &tail) && (run.strange(&tail) || !open && !run.not_ours);
        if run.strange(&tail) && !gone {
            return self.show_strange();
        }
        if gone {
            return self.gone();
        }
        run.next_look = run.next_look.min(now.awake + 2 * BEAT_FAST);
        match &run.stage {
            // Every answer of the machine sets this back: one that answers is there, whatever the list says.
            Stage::Following(_) if run.seen && run.absent > 1 => self.gone(),
            Stage::Ending(_) => self.still_listed(),
            _ => {}
        }
    }
    /// The provider does not have the pod any more.
    fn gone(&mut self) {
        let Some(run) = &mut self.run else { return };
        let provider = run.provider();
        match &run.stage {
            Stage::Ending(_) => self.finish(),
            Stage::Looking => {
                let Rental { pod, boot_id, .. } = run.rental.clone();
                // `seen`: the provider is deleting it.
                if pod.is_empty() || run.seen {
                    return self.off_already();
                }
                // The list can be wrong, or the pod has another name now. Then it must not cost money without anybody who knows about it.
                if !std::mem::replace(&mut run.making_sure, true) {
                    self.out.push(Effect::Delete { provider, pod, boot_id });
                }
            }
            Stage::Following(f) => {
                let last_seen = f.answered.then_some(f.heard.wall);
                let text = format!("{provider} ended the GPU, or it stopped itself.");
                match self.phase {
                    Phase::Starting(_) => self.trouble(Trouble::machine("The last one disappeared.", text)),
                    _ => {
                        self.say(text);
                        self.end(Then::Off, StopReason::Failed);
                    }
                }
                if let Some(ending) = self.ending() {
                    ending.ended = last_seen;
                }
            }
            _ => {}
        }
    }
    pub(crate) fn off_already(&mut self) {
        self.say("The GPU of the last session is off.");
        self.finish();
    }
    /// The provider has another key now, and its list does not have the pod.
    fn show_strange(&mut self) {
        let Some(run) = &mut self.run else { return };
        run.next_look = self.now.awake + 6 * BEAT;
        let provider = run.provider();
        let ending = matches!(run.stage, Stage::Ending(_));
        // While the machine answers, or a stop is still being tried, the window has something better to show.
        let shown = match &self.phase {
            Phase::Checking { .. } => false,
            Phase::Failed(f) => f.why == Failure::OtherAccount,
            _ => true,
        };
        if !shown {
            self.phase = Phase::Failed(Failed {
                why: Failure::OtherAccount,
                offer: Some(run.rental.offer.clone()),
                rental: Some(run.rental.clone()),
            });
        }
        self.say(format!(
            "The new {provider} key does not show the GPU. It may belong to another account, so the GPU may still cost money."
        ));
        if ending {
            self.show_step();
        }
    }

    pub(crate) fn write_closed(&mut self, rental: &Rental, ended: Time, at_most: bool, used: Totals, reason: Option<StopReason>) {
        let closed = self.record(rental, ended, at_most, used, reason);
        self.say(format!(
            "{}: the GPU is off. {}{} for {}.",
            closed.provider,
            if closed.at_most { "At most " } else { "" },
            closed.spent,
            words::clock(closed.seconds)
        ));
    }
    /// For the history, once for each GPU. `at_most`: nobody saw the end. Without a `reason` nobody here ended it.
    pub(crate) fn record(
        &mut self,
        rental: &Rental,
        ended: Time,
        at_most: bool,
        used: Totals,
        reason: Option<StopReason>,
    ) -> Closed {
        let mut closed = Closed {
            at_most,
            reason: Some(reason.unwrap_or(StopReason::Recovered)),
            ..rental.closed(ended, used)
        };
        let history = Arc::make_mut(&mut self.history);
        let before = history.iter().position(|old| old.same_gpu(&closed));
        if let Some(old) = before.map(|at| &history[at]).filter(|old| !closed.corrects(old)) {
            // The last run of the program ended after it wrote this line, and before it cleared the note about the GPU.
            closed = old.clone();
        } else {
            if let Some(at) = before {
                history.remove(at);
            }
            history.push(closed.clone());
            history.drain(..history.len().saturating_sub(Closed::KEPT));
            self.out.push(Effect::History(closed.clone()));
        }
        self.last = Some(closed.clone());
        self.given_back.insert(rental.boot_id.clone());
        closed
    }
}
