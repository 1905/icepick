//! Close the line, delete the pod, and ask the provider until it is gone.
use crate::{
    limits::*,
    message::{Effect, Question},
    run::{Ending, Run, Stage, Then, other_key},
    state::State,
};
use icepick_model::{
    Failed, Failure, Phase, Rental, StopReason, StopStep, Stopping, Time,
    ports::{Error, Result},
};
use std::time::Duration;

impl State {
    pub(crate) fn stop_run(&mut self) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        match &mut run.stage {
            // No request has left.
            Stage::Planning { .. } | Stage::Writing(_) => {
                self.drop_run();
                self.out.push(Effect::Running(None));
                self.say("The start is cancelled. Nothing was rented.");
                self.rest();
            }
            Stage::Ending(ending) => {
                ending.then = Then::Off;
                let again = matches!(self.phase, Phase::Failed(_));
                if again {
                    (ending.began, ending.deleted) = (now.awake, None);
                }
                if again || matches!(self.phase, Phase::Starting(_)) {
                    self.phase = stopping(&run.rental, now.wall, ending.step());
                    self.show_step();
                    self.say("Stopping.");
                }
                if again {
                    self.delete();
                }
            }
            _ => {
                self.say("Stopping.");
                self.end(Then::Off, StopReason::Manual);
            }
        }
    }
    /// `seen`: the provider has listed it.
    pub(crate) fn stop_stray(&mut self, stray: Rental, seen: bool) {
        let tail = self.key_tail(stray.offer.provider());
        let mut run = Run::new(stray, self.settings.clone(), self.key.clone(), Stage::Looking, self.now);
        run.seen = seen && !other_key(&run.rental, &tail);
        if run.seen {
            run.alive = self.now.wall;
        }
        self.run = Some(run);
        self.end(Then::Off, StopReason::Recovered);
        self.next_beat();
    }
    pub(crate) fn end(&mut self, then: Then, why: StopReason) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        run.reason.get_or_insert(why);
        let ending = Ending {
            began: now.awake,
            closing: run.line().map(|l| l.number),
            deleting: false,
            deleted: None,
            next_delete: now.awake,
            ended: None,
            own_end: run.own_end(&self.phase),
            then,
        };
        (run.absent, run.next_look, run.rental.stopping) = (0, now.awake, true);
        // Before anything else: a program that ends now goes on with this at its next launch.
        if !self.damaged {
            self.out.push(Effect::Running(Some(run.rental.clone())));
        }
        match (&mut self.phase, &ending.then) {
            // Another GPU follows, so for the user this is still the start.
            (Phase::Starting(s), Then::Next(trouble)) if !run.next.is_empty() => {
                (s.rental, s.note) = (Some(run.rental.clone()), Some(trouble.note.clone()));
            }
            (phase, _) => *phase = stopping(&run.rental, now.wall, ending.step()),
        }
        if let Some(line) = ending.closing {
            let tail = matches!(ending.then, Then::Next(_));
            self.out.push(Effect::Close { line, tail });
        }
        run.stage = Stage::Ending(ending);
        self.delete();
        // Until this one is gone, the others can say whether nothing at all is on.
        self.ask_unchecked();
    }
    pub(crate) fn line_closed(&mut self, line: u64, tail: Vec<String>) {
        let Some(ending) = self.ending().filter(|e| e.closing == Some(line)) else {
            return;
        };
        ending.closing = None;
        for text in tail {
            self.say(format!("GPU: {text}"));
        }
        self.delete();
    }
    pub(crate) fn ending(&mut self) -> Option<&mut Ending> {
        match self.run.as_mut().map(|r| &mut r.stage) {
            Some(Stage::Ending(ending)) => Some(ending),
            _ => None,
        }
    }
    /// Without the id of the pod we can only look for our mark in the list of the provider.
    pub(crate) fn delete(&mut self) {
        let now = self.now.awake;
        let Some(run) = &mut self.run else { return };
        let (provider, pod, boot_id) = (run.provider(), run.rental.pod.clone(), run.rental.boot_id.clone());
        let Stage::Ending(ending) = &mut run.stage else { return };
        if ending.closing.is_some() || ending.deleting {
            return;
        }
        if pod.is_empty() {
            self.look(Duration::ZERO);
        } else {
            let slow = matches!(self.phase, Phase::Failed(_));
            let again = if slow { 6 * BEAT } else { DELETE_AGAIN };
            (ending.deleting, ending.next_delete) = (true, now + again);
            self.out.push(Effect::Delete { provider, pod, boot_id });
        }
        self.show_step();
    }
    pub(crate) fn deleted(&mut self, boot_id: &str, result: Result<()>) {
        let now = self.now;
        let Some(run) = self.run.as_mut().filter(|r| r.rental.boot_id == boot_id) else {
            return;
        };
        let provider = run.provider();
        match result {
            Ok(()) => run.not_ours = false,
            Err(Error::NotOurs) => (run.not_ours, run.alive) = (true, now.wall),
            // That says nothing about the pod.
            Err(_) => {}
        }
        if matches!(run.stage, Stage::Looking) {
            let absent = std::mem::take(&mut run.making_sure) && run.absent > 1;
            if result.is_err() {
                self.end(Then::Off, StopReason::Recovered);
            } else if absent {
                self.off_already();
                self.answered(provider);
            }
            return;
        }
        let Stage::Ending(ending) = &mut run.stage else { return };
        ending.deleting = false;
        match result {
            Ok(()) => {
                ending.deleted = Some(now);
                run.next_look = now.awake;
                if run.seen {
                    // Only a list from now on counts.
                    run.absent = 0;
                }
                self.show_step();
                self.look(2 * BEAT_FAST);
            }
            Err(Error::Refused) => self.key_refused(provider),
            Err(Error::NotOurs) => {
                let pod = run.rental.pod.clone();
                self.unconfirmed(Failure::StopUnconfirmed);
                self.say(format!(
                    "Pod {pod} at {provider} does not have the name from Icepick any more, so Icepick cannot stop it. It still costs money. Stop it on the website of {provider}."
                ));
            }
            Err(e) => self.say(format!("{provider} did not delete the GPU: {e}. Icepick tries again.")),
        }
    }
    pub(crate) fn show_step(&mut self) {
        let Some(run) = &self.run else { return };
        let Stage::Ending(ending) = &run.stage else { return };
        let (step, note) = (ending.step(), self.why_slow(run));
        if let Phase::Stopping(s) = &mut self.phase {
            (s.step, s.note) = (step, note.clone());
        }
        if let Some(note) = note {
            self.say(note);
        }
    }
    /// A stop takes about ten seconds, but a pod that was never listed needs minutes until it is certain.
    fn why_slow(&self, run: &Run) -> Option<String> {
        let provider = run.provider();
        let why = if run.absent == 0 || run.seen || run.denied {
            return None;
        } else if run.strange(&self.key_tail(provider)) {
            format!("The new {provider} key does not show the GPU. It may belong to another account.")
        } else if run.rental.pod.is_empty() {
            format!("{provider} did not say whether it rented the GPU. Icepick checks until it is certain.")
        } else {
            format!("{provider} does not list the new GPU yet. Icepick checks until it is certain.")
        };
        Some(why)
    }
    pub(crate) fn beat_ending(&mut self) {
        let now = self.now.awake;
        let Some(strange) = self.run.as_ref().map(|r| r.strange(&self.key_tail(r.provider()))) else {
            return;
        };
        let Some(run) = &mut self.run else { return };
        let limit = if run.seen || strange {
            CONFIRM
        } else {
            SETTLES + DELETE_AGAIN
        };
        let provider = run.provider();
        let Stage::Ending(ending) = &mut run.stage else { return };
        if !matches!(self.phase, Phase::Failed(_)) && now - ending.began > limit {
            self.unconfirmed(if strange {
                Failure::OtherAccount
            } else {
                Failure::StopUnconfirmed
            });
            self.say(format!(
                "{provider} did not confirm that the GPU is off. It may still cost money. Icepick keeps asking."
            ));
        }
        let slow = matches!(self.phase, Phase::Failed(_));
        self.look(if slow { 6 * BEAT } else { 2 * BEAT_FAST });
        if self.ending().is_some_and(|e| e.deleted.is_none() && now >= e.next_delete) {
            self.delete();
        }
    }
    /// Nobody knows that it is off, so no other GPU starts, and Icepick goes on asking.
    fn unconfirmed(&mut self, why: Failure) {
        let Some(run) = &mut self.run else { return };
        if let Stage::Ending(ending) = &mut run.stage {
            ending.then = Then::Off;
        }
        self.phase = Phase::Failed(Failed {
            why,
            offer: Some(run.rental.offer.clone()),
            rental: Some(run.rental.clone()),
        });
    }
    /// Icepick cannot ask about this GPU any more, and the user says that it is gone.
    pub(crate) fn forget(&mut self) {
        let strange = matches!(&self.phase, Phase::Failed(f) if f.why == Failure::OtherAccount);
        if self.run.as_ref().is_none_or(|r| !strange && !r.not_ours) {
            return self
                .say("Nothing to forget: this is only for a GPU that a new key does not show, or that has another name now.");
        }
        let Some(run) = self.drop_run() else { return };
        self.say(format!(
            "{}: the user says that the GPU is gone. Icepick no longer watches it.",
            run.provider()
        ));
        self.record(
            &run.rental,
            self.now.wall.min(run.limits.ends),
            true,
            run.tokens.all,
            run.reason,
        );
        self.nothing_runs();
        if run.not_ours {
            // Its last list still had this GPU.
            self.unchecked.insert(run.provider(), false);
            self.ask(run.provider(), Question::Pods);
        }
        self.rest();
    }
    /// The provider confirmed it: this GPU does not cost money any more.
    pub(crate) fn finish(&mut self) {
        let now = self.now.wall;
        let Some(mut run) = self.run.take() else { return };
        let (provider, tail) = (run.provider(), self.key_tail(run.provider()));
        let strange = run.strange(&tail);
        let (then, ended, own_end, deleted) = match std::mem::replace(&mut run.stage, Stage::Looking) {
            Stage::Ending(e) => (e.then, e.ended, e.own_end, e.deleted),
            _ => (Then::Off, None, None, None),
        };
        // It was gone when we came: after an earlier run of the program, after this computer slept, or without a network.
        let at_most = run.remembered && !run.seen || strange || run.unseen(now);
        let ended = if at_most {
            // A delete also works for a pod that the account does not have, or that is too new to be found.
            let known = |at: Time| !strange && (run.seen || at - run.rental.since > on_wall(SETTLES));
            let deleted = deleted.map(|at| at.wall).filter(|at| known(*at));
            // At its hard end at the latest, but not before somebody saw it.
            let first = [own_end, deleted]
                .into_iter()
                .flatten()
                .fold(now.min(run.limits.ends), Time::min);
            first.max(run.alive)
        } else {
            ended.map_or(now, |at| at.max(run.alive))
        };
        if run.rental.pod.is_empty() {
            self.say("Nothing was rented.");
        } else {
            self.write_closed(&run.rental, ended, at_most, run.tokens.all, run.reason);
        }
        self.nothing_runs();
        self.run = Some(run);
        match then {
            Then::Off => {
                self.drop_run();
                self.tidy(provider);
                self.ask_unchecked();
                match &mut self.phase {
                    // The others still have to answer.
                    Phase::Checking { known, .. } => *known = None,
                    _ => self.rest(),
                }
                self.refresh(None);
            }
            Then::Next(trouble) => {
                self.next_or_fail(trouble);
                self.tidy(provider);
            }
        }
    }
}

pub(crate) fn stopping(rental: &Rental, since: Time, step: StopStep) -> Phase {
    Phase::Stopping(Stopping {
        rental: rental.clone(),
        since,
        step,
        note: None,
    })
}
