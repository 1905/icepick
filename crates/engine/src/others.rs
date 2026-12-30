//! What is on beside the GPU of this session, and who did not answer that question yet.
//!
//! "Off" is a fact only when every connected provider has listed our pods after the last rent request.
use crate::{
    limits::{HARD_END, RECHECK, SETTLES},
    message::{Effect, Question, Timer},
    run::other_key,
    state::State,
    words,
};
use chrono::TimeDelta;
use icepick_model::{
    Check, Failed, Failure, Gpu, Offer, OfferId, Phase, Place, Provider, Rental, Settings, Time, Totals, Unsure, Usd,
    ports::{Error, Pod, Result},
};
use icepick_view::format::names;
use std::collections::BTreeSet;

/// A GPU with our mark that this session does not use.
pub(crate) struct Stray {
    pub rental: Rental,
    /// We rented it ourselves and gave up on it before the answer came. It goes back without a question.
    ours: bool,
    /// The provider has listed it.
    seen: bool,
    /// How many times in a row it was not in the list.
    absent: u32,
}
impl Stray {
    fn found(provider: Provider, pod: &Pod, key_tail: String) -> Self {
        let offer = Offer {
            id: OfferId {
                provider,
                reference: pod.id.clone(),
            },
            gpu: Gpu {
                name: pod.gpu_name.clone(),
                vram_gb: 0,
                vram_mib: None,
            },
            place: Place::default(),
            price: pod.price,
            traffic_per_gb: Usd::ZERO,
            net_mbps: None,
            reliability: None,
            interruptible: false,
            host_ram_gb: None,
        };
        Self {
            rental: rental(offer, pod, key_tail),
            ours: false,
            seen: true,
            absent: 0,
        }
    }
    fn is_listed(&mut self, pod: &Pod, key_tail: &str) -> bool {
        (self.seen, self.absent) = (true, 0);
        self.rental.key_tail = key_tail.into();
        if pod.price > Usd::ZERO {
            self.rental.offer.price = pod.price;
        }
        true
    }
    /// It is not in the list. Is that enough? The same rules as for the GPU of a session.
    fn is_gone(&mut self, now: Time, key_tail: &str) -> bool {
        self.absent += 1;
        let after = |limit: std::time::Duration, since: Time| (now - since).num_seconds() >= limit.as_secs() as i64;
        let certain = if other_key(&self.rental, key_tail) {
            after(HARD_END, self.ends())
        } else {
            self.seen || after(SETTLES, self.rental.since)
        };
        certain && self.absent > 1
    }
    /// The hard end, whoever rented it.
    fn ends(&self) -> Time {
        let longest = Settings::LONGEST_HOURS.into_iter().max().unwrap_or_default();
        let limits = self.rental.limits.as_ref().map(|l| l.ends);
        limits.unwrap_or(self.rental.since + TimeDelta::hours(longest.into()))
    }
}
fn rental(offer: Offer, pod: &Pod, key_tail: String) -> Rental {
    Rental {
        pod: pod.id.clone(),
        boot_id: pod.boot_id.clone(),
        since: pod.created,
        limits: None,
        stopping: false,
        key_tail,
        offer,
    }
}

/// Who has answered?
impl State {
    /// What the providers said about our GPUs does not count any more. One that was silent still is.
    pub(crate) fn doubt_all(&mut self) {
        let silent = |p| self.unchecked.get(&p).copied().unwrap_or_default();
        self.unchecked = self.accounts.iter().map(|a| (a.provider, silent(a.provider))).collect();
    }
    /// The start does not wait any longer. The window goes on saying who did not answer.
    pub(crate) fn go_on_without_answer(&mut self) {
        let silent: Vec<Provider> = self.unchecked.keys().copied().collect();
        self.unchecked.values_mut().for_each(|silent| *silent = true);
        if !silent.is_empty() {
            self.say(format!(
                "Nobody knows whether a GPU is on at {}. The start goes on.",
                names(&silent)
            ));
        }
    }
    /// The provider has a new key, which may belong to another account.
    pub(crate) fn doubt(&mut self, provider: Provider) {
        self.unchecked.insert(provider, false);
        if let Some(run) = self.run.as_mut().filter(|r| r.provider() == provider) {
            (run.seen, run.absent) = (false, 0);
        }
    }
    /// Asking again with a key that is refused is of no use, unless the user wants it.
    pub(crate) fn ask_unchecked(&mut self) {
        for provider in self.worth_asking() {
            self.ask(provider, Question::Pods);
        }
    }
    /// The user wants to know, so a key that is refused is tried again too.
    pub(crate) fn ask_again(&mut self, provider: Option<Provider>) {
        let unchecked = self
            .unchecked
            .iter_mut()
            .filter(|(p, _)| provider.is_none_or(|only| only == **p));
        let chosen: Vec<Provider> = unchecked
            .map(|(p, silent)| {
                *silent = false;
                *p
            })
            .collect();
        chosen.into_iter().for_each(|p| self.ask(p, Question::Pods));
    }
    fn worth_asking(&self) -> Vec<Provider> {
        let refused = |p: Provider| self.account(p).is_some_and(|a| a.check == Check::Refused);
        self.unchecked.keys().copied().filter(|p| !refused(*p)).collect()
    }
    pub(crate) fn unsure(&self) -> Vec<Unsure> {
        let providers = self.accounts.iter().map(|a| a.provider);
        let unsure = |provider| {
            Some(self.unchecked.get(&provider)).flatten().map(|silent| Unsure {
                provider,
                silent: *silent,
            })
        };
        providers.filter_map(unsure).collect()
    }
    pub(crate) fn others(&self) -> Vec<Rental> {
        let shown = self.phase.rental().map(|r| r.boot_id.as_str());
        let others = self.strays.iter().map(|s| &s.rental);
        others.filter(|r| Some(r.boot_id.as_str()) != shown).cloned().collect()
    }
    /// A GPU of this provider is on, or may be.
    pub(crate) fn uses(&self, provider: Provider) -> bool {
        let run = self.run.iter().map(|r| &r.rental);
        let strays = self.strays.iter().map(|s| &s.rental);
        run.chain(strays).any(|r| r.offer.provider() == provider)
    }
    /// The key of this provider does not show the GPU that we know there.
    pub(crate) fn is_strange(&self, provider: Provider) -> bool {
        let tail = self.key_tail(provider);
        let run = self.run.iter().any(|r| r.provider() == provider && r.strange(&tail));
        let stray = |s: &Stray| s.rental.offer.provider() == provider && other_key(&s.rental, &tail);
        run || self.strays.iter().any(stray)
    }
}

/// The provider says which of our GPUs are on.
impl State {
    pub(crate) fn pods(&mut self, provider: Provider, pods: Result<Vec<Pod>>) {
        match &pods {
            Ok(list) => {
                self.unchecked.remove(&provider);
                self.find_strays(provider, list);
            }
            Err(e) => self.no_list(provider, e),
        }
        if self.run.as_ref().is_some_and(|r| r.provider() == provider) {
            self.run_seen(pods);
        }
        self.answered(provider);
    }
    /// It is clear now what is on at this provider, or that it does not say.
    pub(crate) fn answered(&mut self, provider: Provider) {
        if let Phase::Checking { asked, .. } = &mut self.phase {
            // A pod whose rent request had no answer when the program ended can still appear there.
            let looking = self.run.as_ref().is_some_and(|r| r.provider() == provider);
            asked
                .iter_mut()
                .filter(|(p, _)| *p == provider)
                .for_each(|(_, done)| *done = !looking);
            self.checked();
        } else if self.run.is_none() {
            self.show_strays();
        }
        self.go_on();
    }
    /// A provider has answered, or nobody waits for its answer any more.
    pub(crate) fn go_on(&mut self) {
        if self.damaged && self.run.is_none() {
            self.nothing_runs();
        }
        self.may_rent();
        self.keep_checking();
        self.sweep();
    }
    fn no_list(&mut self, provider: Provider, e: &Error) {
        if *e == Error::Refused {
            self.key_refused(provider);
        }
        let Some(silent) = self.unchecked.get_mut(&provider) else {
            return;
        };
        *silent = true;
        if *e != Error::Refused {
            self.say(format!(
                "{provider} did not say whether a GPU is on: {e}. Icepick asks again."
            ));
        }
    }
    fn find_strays(&mut self, provider: Provider, pods: &[Pod]) {
        let (now, tail) = (self.now.wall, self.key_tail(provider));
        let run = self.run.as_ref().map(|r| r.rental.boot_id.clone());
        // One that is being deleted does not cost money any more, even if it stays in the list for days.
        let mut listed: Vec<&Pod> = pods
            .iter()
            .filter(|p| !p.deleting && Some(&p.boot_id) != run.as_ref())
            .collect();
        for mut stray in std::mem::take(&mut self.strays) {
            let here = stray.rental.offer.provider() == provider;
            let at = listed.iter().position(|p| p.boot_id == stray.rental.boot_id);
            let on = match at {
                Some(at) => stray.is_listed(listed.remove(at), &tail),
                None => !here || !stray.is_gone(now, &tail),
            };
            if on {
                self.strays.push(stray);
            } else if stray.ours {
                self.write_closed(&stray.rental, now, false, Totals::default(), None);
            }
        }
        for pod in listed {
            self.say(format!(
                "A GPU that this program did not start is on at {provider}: pod {}.",
                pod.id
            ));
            self.strays.push(Stray::found(provider, pod, tail.clone()));
        }
    }
    /// The window shows one that is gone or has changed, or none although one is on.
    fn show_strays(&mut self) {
        let right = self
            .phase
            .rental()
            .map_or(self.strays.is_empty(), |shown| self.strays.iter().any(|s| s.rental == *shown));
        if !right || self.strays.iter().any(|s| s.ours) {
            self.rest();
        }
    }
    /// The launch is over when no GPU of the last run is left to look for, and every provider was asked or one has a GPU of ours.
    pub(crate) fn checked(&mut self) {
        if let Phase::Checking { asked, .. } = &self.phase
            && (asked.iter().all(|(_, done)| *done) || !self.strays.is_empty())
            && self.run.is_none()
        {
            self.rest();
        }
    }

    pub(crate) fn keep_checking(&mut self) {
        if !self.rechecking && !(self.worth_asking().is_empty() && self.strays.is_empty()) {
            self.rechecking = true;
            self.out.push(Effect::After(RECHECK, Timer::Recheck));
        }
    }
    pub(crate) fn recheck(&mut self) {
        self.rechecking = false;
        self.ask_unchecked();
        let strays = self.strays.iter().map(|s| s.rental.offer.provider());
        for provider in strays.collect::<BTreeSet<_>>() {
            self.ask(provider, Question::Pods);
        }
        // Until the provider confirms it.
        let ours = self.strays.iter().filter(|s| s.ours).map(|s| delete(&s.rental));
        self.out.extend(ours);
        self.keep_checking();
    }
}

/// What to do about it.
impl State {
    /// Clears the note about the running GPU. One that cannot be read stays until every provider has answered.
    pub(crate) fn nothing_runs(&mut self) {
        if !self.damaged || self.unchecked.is_empty() {
            self.damaged = false;
            self.out.push(Effect::Running(None));
        }
    }
    /// The session of this program is over.
    pub(crate) fn rest(&mut self) {
        if let Some(at) = self.strays.iter().position(|s| s.ours) {
            let late = self.strays.remove(at);
            return self.stop_stray(late.rental, late.seen);
        }
        self.phase = match self.strays.first() {
            Some(stray) => Phase::Failed(Failed {
                why: Failure::Leftover,
                offer: Some(stray.rental.offer.clone()),
                rental: Some(stray.rental.clone()),
            }),
            None if self.accounts.is_empty() => Phase::Setup,
            None => Phase::Off { last: self.last.clone() },
        };
    }
    /// A rent request that we did not wait for any more was answered after all.
    pub(crate) fn late(&mut self, offer: Offer, pod: Pod) {
        self.say(format!("A GPU came late on {}. It goes back.", words::at(&offer)));
        let tail = self.key_tail(offer.provider());
        let price = if pod.price > Usd::ZERO { pod.price } else { offer.price };
        let rental = rental(Offer { price, ..offer }, &pod, tail);
        self.out.push(delete(&rental));
        self.strays.push(Stray {
            rental,
            ours: true,
            seen: false,
            absent: 0,
        });
        self.keep_checking();
        if self.run.is_none() {
            self.rest();
        }
    }
    /// The user has seen it and wants it off.
    pub(crate) fn give_back(&mut self, boot_id: &str) {
        let Some(at) = self.strays.iter().position(|s| s.rental.boot_id == boot_id) else {
            return;
        };
        let stray = self.strays.remove(at);
        self.say(format!("Stopping the GPU on {}.", words::at(&stray.rental.offer)));
        self.stop_stray(stray.rental, stray.seen);
    }

    /// Once after the launch, when it is certain which GPUs are on: what older ones have left behind here and at the providers.
    fn sweep(&mut self) {
        if self.swept || !self.unchecked.is_empty() {
            return;
        }
        self.swept = true;
        self.out.push(Effect::Starts);
        let providers: Vec<Provider> = self.accounts.iter().map(|a| a.provider).collect();
        providers.into_iter().for_each(|p| self.tidy(p));
    }
    pub(crate) fn tidy(&mut self, provider: Provider) {
        self.out.push(Effect::Tidy(provider, self.known()));
    }
    pub(crate) fn forget_old(&mut self, starts: Vec<String>) {
        let known = self.known();
        let old = starts.into_iter().filter(|id| !known.contains(id));
        self.out.extend(old.map(Effect::Forget));
    }
    fn known(&self) -> Vec<String> {
        let run = self.run.iter().map(|r| &r.rental);
        let strays = self.strays.iter().map(|s| &s.rental);
        run.chain(strays).map(|r| r.boot_id.clone()).collect()
    }
}
fn delete(rental: &Rental) -> Effect {
    Effect::Delete {
        provider: rental.offer.provider(),
        pod: rental.pod.clone(),
        boot_id: rental.boot_id.clone(),
    }
}
