//! Ask for the plan, write the rental down, rent, and try the next offer if that fails.
use crate::{
    limits::ASK_FIRST,
    message::{Effect, Question},
    run::{Run, Stage, Then, Trouble, boot_id},
    state::State,
    words,
};
use icepick_model::{
    Ai, Failed, Failure, Offer, Phase, Provider, Rental, Starting, Step, StopReason, Usd, market,
    ports::{Error, Order, Plan, Pod, Result},
};
use std::collections::VecDeque;

impl State {
    /// `next`: what to try after this one. Empty for a GPU that the user picked.
    pub(crate) fn rent(
        &mut self,
        offer: Offer,
        ai: Ai,
        vpn: Option<bool>,
        next: VecDeque<Offer>,
        attempt: u32,
        note: Option<String>,
    ) {
        let since = self.now.wall;
        let rental = Rental {
            pod: String::new(),
            boot_id: boot_id(),
            offer: offer.clone(),
            since,
            limits: None,
            stopping: false,
            key_tail: self.key_tail(offer.provider()),
        };
        let stage = Stage::Planning {
            plan: None,
            since: self.now.awake,
        };
        let mut effective = self.settings.with_ai(ai);
        effective.context = ai.context_for_gpu(&offer.gpu, effective.context);
        if let Some(vpn) = vpn {
            effective.vpn = vpn;
        }
        let mut run = Run::new(rental, effective, self.key.clone(), stage, self.now);
        (run.next, run.attempt) = (next, attempt);
        self.phase = Phase::Starting(Starting {
            offer,
            ai,
            rental: None,
            since,
            step: Step::Rent,
            step_since: since,
            took: vec![],
            download: None,
            heard: since,
            silent: false,
            attempt,
            note,
        });
        self.out.push(Effect::Plan {
            order: run.order(),
            settings: run.settings.clone(),
            key: run.key.clone(),
        });
        self.run = Some(run);
        // Beside the plan, so it takes no time of its own: is a GPU of ours on that we do not know about?
        self.doubt_all();
        if attempt == 1 {
            self.ask_again(None);
        } else {
            self.ask_unchecked();
        }
        self.next_beat();
    }
    pub(crate) fn planned(&mut self, boot_id: &str, plan: Result<Plan>) {
        let ours = |r: &&mut Run| r.rental.boot_id == boot_id && matches!(r.stage, Stage::Planning { plan: None, .. });
        let Some(run) = self.run.as_mut().filter(ours) else {
            // The start was cancelled while its keys were made.
            return self.out.push(Effect::Forget(boot_id.into()));
        };
        match (plan, &mut run.stage) {
            (Ok(new), Stage::Planning { plan, .. }) => {
                *plan = Some(new);
                self.may_rent();
            }
            (Err(e), _) => self.not_started(Failure::Start(e.to_string())),
            _ => {}
        }
    }
    /// Goes on when the plan is here and the providers have said that no other GPU of ours is on. One that stays silent does not
    /// hold up the start: a GPU there that no note names is rare, and the window says that nobody knows.
    pub(crate) fn may_rent(&mut self) {
        let Some(Stage::Planning { since, .. }) = self.run.as_ref().map(|r| &r.stage) else {
            return;
        };
        let patient = self.now.awake - *since < ASK_FIRST;
        if !self.strays.is_empty() {
            return self.another_is_on();
        }
        let mut waiting = self.unchecked.iter().filter(|(_, silent)| !**silent).map(|(p, _)| *p);
        if patient && waiting.any(|p| self.open.contains_key(&(p, Question::Pods))) {
            return;
        }
        if let Some(hit) = self.enforced_budget_hit(None) {
            self.drop_run();
            let text = words::no_start(hit);
            self.say(text.clone());
            self.fail(Failure::Start(text), None);
            return;
        }
        let now = self.now.wall;
        if let Some(run) = &mut self.run
            && let Stage::Planning { plan, .. } = &mut run.stage
            && let Some(plan) = plan.take()
        {
            run.stage = Stage::Writing(plan);
            run.rental.since = now;
            self.out.push(Effect::Running(Some(run.rental.clone())));
            self.go_on_without_answer();
        }
    }
    fn another_is_on(&mut self) {
        self.say("Another GPU is on already, so nothing is rented.");
        self.drop_run();
        self.rest();
    }
    /// The rent request leaves only now, when the rental is on the disk.
    pub(crate) fn written(&mut self, boot_id: Option<&str>, result: Result<()>) {
        let ours = |r: &&mut Run| boot_id == Some(&r.rental.boot_id) && matches!(r.stage, Stage::Writing(_));
        match (self.run.as_mut().filter(ours), result) {
            (Some(_), Ok(())) if !self.strays.is_empty() => {
                self.out.push(Effect::Running(None));
                self.another_is_on();
            }
            (Some(run), Ok(())) => {
                let Stage::Writing(plan) = std::mem::replace(&mut run.stage, Stage::Renting) else {
                    return;
                };
                (run.asking, run.absent, run.rental.since) = (true, 0, self.now.wall);
                let order = run.order();
                self.say(format!(
                    "Renting on {}, {} an hour.",
                    words::at(&order.offer),
                    order.offer.price
                ));
                self.out.push(Effect::Rent { order, plan });
                // From here a GPU can cost money, and what the providers said before does not count any more.
                self.show_rental();
                self.doubt_all();
                self.keep_checking();
            }
            (Some(_), Err(e)) => {
                let text = format!("Icepick could not save the start, so it rented nothing: {e}");
                self.not_started(Failure::Start(text));
            }
            (None, Err(e)) => self.say(format!("Icepick could not save which GPU is on: {e}")),
            (None, Ok(())) => {}
        }
    }
    pub(crate) fn rented(&mut self, order: &Order, pod: Result<Pod>) {
        let provider = order.offer.provider();
        let Some(run) = self.run.as_mut().filter(|r| r.rental.boot_id == order.boot_id) else {
            // We gave up on this one already. If it was not found and deleted since then, it goes back now.
            if let Some(pod) = pod.ok().filter(|p| !self.given_back.contains(&p.boot_id)) {
                self.late(order.offer.clone(), pod);
            }
            return;
        };
        run.asking = false;
        let renting = matches!(run.stage, Stage::Renting);
        match pod {
            Ok(pod) => {
                run.rental.since = pod.created.clamp(run.rental.since, self.now.wall.max(run.rental.since));
                (run.rental.pod, run.alive) = (pod.id.clone(), run.rental.since);
                self.out.push(Effect::Running(Some(run.rental.clone())));
                self.show_rental();
                let dearer = self.dearer(pod.price);
                self.bill(pod.price);
                if !renting {
                    return self.delete();
                }
                self.say_rented(&order.offer);
                if let Some(trouble) = dearer {
                    return self.trouble(trouble);
                }
                self.follow(pod, false);
            }
            Err(e) => {
                let sure = matches!(e, Error::Gone | Error::Unavailable(_) | Error::NoMoney | Error::Refused);
                // Every other error leaves open what happened.
                run.denied = sure || matches!(e, Error::Other(_));
                if e == Error::Refused {
                    self.key_refused(provider);
                }
                let trouble = self.refusal(provider, e);
                self.say(trouble.note.clone());
                match (renting, sure) {
                    (true, true) => {
                        self.out.push(Effect::Running(None));
                        self.next_or_fail(trouble);
                    }
                    // The provider may have rented it all the same.
                    (true, false) => self.end(Then::Next(trouble), StopReason::Failed),
                    (false, true) => self.finish(),
                    (false, false) => {}
                }
            }
        }
    }
    /// The first price that the provider names for a new GPU, against the one that the user agreed to. Zero: it does not say yet.
    pub(crate) fn dearer(&mut self, price: Usd) -> Option<Trouble> {
        let run = self.run.as_mut().filter(|r| !r.price_checked && price > Usd::ZERO)?;
        run.price_checked = true;
        let (provider, quoted) = (run.provider(), run.quoted);
        let text = format!("{provider} bills {price} an hour, but its offer said {quoted}. Icepick gave the GPU back.");
        (price > quoted + Usd::cents(1)).then(|| Trouble::machine("The last one was dearer than its offer.", text))
    }
    fn refusal(&mut self, provider: Provider, e: Error) -> Trouble {
        // The other GPUs of this provider would be refused as well.
        if matches!(e, Error::NoMoney | Error::Refused)
            && let Some(run) = &mut self.run
        {
            run.next.retain(|o| o.provider() != provider);
        }
        match e {
            Error::Gone => Trouble {
                note: "Somebody else was faster at the last one.".into(),
                failure: Failure::Gone,
            },
            Error::Unavailable(why) => Trouble::machine(
                format!("{provider} could not rent out the last one."),
                format!("{provider} cannot rent out this GPU now. {why}"),
            ),
            Error::NoMoney => Trouble {
                note: format!("Not enough money at {provider}."),
                failure: Failure::NoMoney,
            },
            Error::Refused => Trouble::start(format!("{provider} refuses the key. Connect it again in the settings.")),
            Error::Silent(_) | Error::MaybeRented(_) => {
                Trouble::start(format!("{provider} did not say whether it rented the GPU."))
            }
            e @ (Error::Other(_) | Error::AlreadyRunning(_) | Error::NotOurs) => {
                Trouble::start(format!("{provider} did not rent the GPU: {e}"))
            }
        }
    }
    /// The run is over and nothing of it is rented.
    pub(crate) fn drop_run(&mut self) -> Option<Run> {
        let run = self.run.take()?;
        self.out.push(Effect::Forget(run.rental.boot_id.clone()));
        Some(run)
    }
    /// Nothing is rented and `running` is empty: try the next best GPU, or say what went wrong.
    pub(crate) fn next_or_fail(&mut self, trouble: Trouble) {
        let Some(mut run) = self.drop_run() else { return };
        // The one that did not work cost money too.
        if !run.next.is_empty() && self.over_budget() {
            return self.refresh(None);
        }
        while let Some(offer) = run.next.pop_front() {
            // The settings of now: a price limit or the cloud can have changed since the first one was picked.
            if market::may_pick(&offer, &self.accounts, run.settings.ai) {
                self.rent(
                    offer,
                    run.settings.ai,
                    Some(run.settings.vpn),
                    run.next,
                    run.attempt + 1,
                    Some(trouble.note),
                );
                if let Some(run) = &mut self.run {
                    run.before = Some(trouble.failure);
                }
                return;
            }
        }
        self.fail(trouble.failure, Some(run.rental.offer));
        self.refresh(None);
    }
    /// The reason is on this computer. Another GPU would not help.
    fn not_started(&mut self, failure: Failure) {
        if let Failure::Start(text) = &failure {
            self.say(text.clone());
        }
        let run = self.drop_run();
        self.fail(failure, run.map(|r| r.rental.offer));
        self.out.push(Effect::Running(None));
    }
    /// Nothing is rented. Whether nothing at all costs money, only the providers can say.
    pub(crate) fn fail(&mut self, why: Failure, offer: Option<Offer>) {
        self.phase = Phase::Failed(Failed {
            why,
            offer,
            rental: None,
        });
        self.ask_unchecked();
    }
}
