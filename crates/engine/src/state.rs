//! The session as a value. [`State::handle`] takes what happened and says what to do next. It never waits and never touches the world.
//! This file has the launch, the commands and the log; `market` has accounts and offers, `others` everything that is on beside the
//! GPU of this session, `rent`, `follow`, `seen` and `give_back` the life of that one, which `run` describes.
use crate::{
    limits::{MARKET, UNSEEN, on_wall},
    message::{Answer, Effect, Event, Now, Question, Timer},
    others::Stray,
    run::Run,
    words,
};
use icepick_model::{
    Account, Ai, BudgetHit, Check, Closed, Command, Failed, Failure, GpuPreference, LogLine, Market, OfferId, Phase, Provider,
    Rental, Secret, Settings, Snapshot, Time,
    market::{self, Blocked},
    ports::Result,
    settings::ProviderSettings,
    stats,
};
use icepick_view::format::{count, names};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Arc,
};

/// What the last run of the program left behind.
pub(crate) struct Saved {
    pub settings: Settings,
    pub running: Result<Option<Rental>>,
    pub last: Option<Closed>,
    pub history: Result<Vec<Closed>>,
    /// Connected providers with the end of their key.
    pub keys: Vec<(Provider, String)>,
    pub icepick_key: Secret,
    /// The one that the GPU of `running` was started with.
    pub running_key: Option<Secret>,
}
/// Somebody wants the best GPU, but the offers are not here yet.
pub(crate) struct Wish {
    /// `None`: the one of the settings, also if they change until the offers are here.
    pub(crate) ai: Option<Ai>,
    /// One-off VPN override for this start only. `None`: use `settings.vpn`.
    pub(crate) vpn: Option<bool>,
    /// One-off GPU preference override for this start only. `None`: use `settings.gpu`.
    pub(crate) gpu: Option<GpuPreference>,
    /// They were asked for once more, because nothing fits.
    pub(crate) asked_again: bool,
}

pub(crate) struct State {
    pub(crate) now: Now,
    pub(crate) out: Vec<Effect>,
    pub(crate) phase: Phase,
    /// The one GPU that we rent, use or give back.
    pub(crate) run: Option<Run>,
    pub(crate) accounts: Vec<Account>,
    pub(crate) market: Market,
    pub(crate) settings: Settings,
    pub(crate) key: Secret,
    pub(crate) last: Option<Closed>,
    /// The sessions that are over, oldest first. The spending limits count them.
    pub(crate) history: Arc<Vec<Closed>>,
    pub(crate) wish: Option<Wish>,
    /// Questions without an answer, and when they left. An answer with another number is old.
    pub(crate) open: BTreeMap<(Provider, Question), (u64, Time)>,
    pub(crate) counter: u64,
    log: Arc<Vec<LogLine>>,
    /// Providers that did not say yet which GPUs of ours are on: after the launch, after a rent request, with a new key.
    /// `true`: it was asked and gave no answer.
    pub(crate) unchecked: BTreeMap<Provider, bool>,
    /// The file that names the running GPU cannot be read. It stays until every provider has answered.
    pub(crate) damaged: bool,
    /// GPUs with our mark beside the one of this session.
    pub(crate) strays: Vec<Stray>,
    /// The marks of GPUs that are certainly off.
    pub(crate) given_back: BTreeSet<String>,
    /// A [`Timer::Recheck`] is on its way.
    pub(crate) rechecking: bool,
    /// What earlier runs left behind was looked for.
    pub(crate) swept: bool,
    /// OpenCode was told that our model answers, or that it does not. `None`: neither since the launch.
    pub(crate) tools_have_it: Option<bool>,
    watched: bool,
}

impl State {
    const LOG_LINES: usize = 300;

    pub fn launch(saved: Saved, now: Now) -> (Self, Vec<Effect>) {
        let account = |(provider, key_tail): (Provider, String)| {
            let ProviderSettings { price_cap, cloud } = saved.settings.provider(provider);
            Account {
                provider,
                key_tail,
                price_cap,
                cloud,
                check: Check::Never,
            }
        };
        let accounts: Vec<Account> = saved.keys.into_iter().map(account).collect();
        let mut state = Self {
            now,
            out: vec![],
            phase: Phase::Checking {
                asked: accounts.iter().map(|a| (a.provider, false)).collect(),
                known: None,
            },
            run: None,
            unchecked: BTreeMap::new(),
            damaged: saved.running.is_err(),
            accounts,
            market: Market::default(),
            settings: saved.settings.possible(),
            key: saved.icepick_key,
            last: saved.last,
            history: Arc::default(),
            wish: None,
            open: BTreeMap::new(),
            counter: 0,
            log: Arc::default(),
            strays: vec![],
            given_back: BTreeSet::new(),
            rechecking: false,
            swept: false,
            tools_have_it: None,
            watched: false,
        };
        match saved.history {
            Ok(history) => state.history = Arc::new(stats::once(&history).into_iter().cloned().collect()),
            Err(e) => state.say(format!(
                "The past sessions cannot be read, so the spending limits count only from now on: {e}"
            )),
        }
        state.doubt_all();
        match saved.running {
            Ok(Some(rental)) => state.look_for(rental, saved.running_key),
            Ok(None) => {}
            Err(e) => state.say(format!(
                "The note about the last GPU cannot be read, so every provider is asked: {e}"
            )),
        }
        state.ask_unchecked();
        if state.accounts.is_empty() && state.run.is_none() {
            state.rest();
        }
        state.refresh(None);
        state.out.push(Effect::After(MARKET, Timer::Market));
        state.tools_follow();
        let effects = std::mem::take(&mut state.out);
        (state, effects)
    }

    pub fn handle(&mut self, now: Now, event: Event) -> Vec<Effect> {
        self.now = now;
        match event {
            Event::Command(command) => self.command(command),
            Event::Timer(Timer::Beat(boot_id)) => self.beat(&boot_id),
            Event::Timer(Timer::Market) => self.market_time(),
            Event::Timer(Timer::Recheck) => self.recheck(),
            Event::Watched(watched) => self.watched = watched,
            Event::Answer {
                provider,
                number,
                answer,
            } => self.answer(provider, number, answer),
            Event::Planned { boot_id, plan } => self.planned(&boot_id, plan),
            Event::Written { boot_id, result } => self.written(boot_id.as_deref(), result),
            Event::Rented { order, pod } => self.rented(&order, pod),
            Event::Deleted { boot_id, result } => self.deleted(&boot_id, result),
            Event::Connected { line, result } => self.connected(line, result),
            Event::Reported { line, report, alive } => self.reported(line, report, alive),
            Event::Closed { line, tail } => self.line_closed(line, tail),
            Event::NewKey(Ok(key)) => {
                self.key = key;
                self.say("New Icepick key. It counts from the next start.");
            }
            Event::NewKey(Err(e)) => self.say(format!("No new Icepick key: {e}")),
            Event::Starts(ids) => self.forget_old(ids),
            Event::Note(text) => self.say(text),
        }
        self.tools_follow();
        std::mem::take(&mut self.out)
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            phase: self.phase.clone(),
            accounts: self.accounts.clone(),
            market: self.market.clone(),
            settings: self.settings.clone(),
            icepick_key_tail: self.key_now().tail(),
            unsure: self.unsure(),
            others: self.others(),
            log: self.log.clone(),
            history: self.history.clone(),
        }
    }
    /// The key that tools need: a GPU knows only the one of its start.
    pub fn key_now(&self) -> &Secret {
        self.run.as_ref().map_or(&self.key, |r| &r.key)
    }

    /// A line for people. The same line twice in a row says nothing new.
    pub(crate) fn say(&mut self, text: impl Into<String>) {
        let text = text.into();
        let line = text.lines().next().unwrap_or_default().trim_end_matches('.');
        let text: String = line.chars().take(200).collect();
        if self.log.last().is_some_and(|l| l.text == text) {
            return;
        }
        let log = Arc::make_mut(&mut self.log);
        if log.len() == Self::LOG_LINES {
            log.remove(0);
        }
        log.push(LogLine { at: self.now.wall, text });
    }
    pub(crate) fn new_log(&mut self) {
        self.log = Arc::default();
    }

    fn command(&mut self, command: Command) {
        match command {
            Command::Start(pick) => self.start(pick, None, None, None),
            Command::StartWith(ai, pick) => self.start(pick, Some(ai), None, None),
            Command::StartOptions { offer, ai, vpn, gpu } => self.start(offer, ai, vpn, gpu),
            Command::Stop => self.stop(),
            Command::Dismiss => match &self.phase {
                Phase::Failed(Failed { rental: None, .. }) => self.rest(),
                _ => self.say("Nothing to dismiss."),
            },
            Command::Forget => self.forget(),
            Command::Refresh(provider) => self.refresh_now(provider),
            Command::SaveProvider { provider, key, settings } => self.save_provider(provider, key, settings),
            Command::RemoveProvider(provider) => self.remove_provider(provider),
            Command::SaveSettings(settings) => self.save_settings(settings),
            Command::SetupOpenCode { name } => self.setup_opencode(name),
            Command::NewIcepickKey => self.out.push(Effect::NewKey),
        }
    }

    fn start(&mut self, pick: Option<OfferId>, ai: Option<Ai>, vpn: Option<bool>, gpu: Option<GpuPreference>) {
        if !self.free() {
            return self.say("Start ignored: first the last GPU must be off and a provider connected.");
        }
        if self.damaged && !self.unchecked.is_empty() {
            // The note could name a GPU at any of them.
            let silent: Vec<Provider> = self.unchecked.keys().copied().collect();
            self.ask_again(None);
            return self.say(format!(
                "Nothing is started: the note about the last GPU cannot be read, and {} did not say whether one is on. Icepick asks again.",
                names(&silent)
            ));
        }
        self.wish = None;
        if self.over_budget() {
            return;
        }
        match pick {
            Some(id) => self.start_picked(&id, ai.unwrap_or(self.settings.ai), vpn),
            None => {
                self.wish = Some(Wish {
                    ai,
                    vpn,
                    gpu,
                    asked_again: false,
                });
                self.start_best();
            }
        }
    }
    /// `live`: the GPU that is on. What it has cost until now counts too.
    pub(crate) fn budget_hit(&self, live: Option<&Rental>) -> Option<BudgetHit> {
        stats::budget_hit(&self.history, live, &self.settings, self.now.wall, self.now.offset)
    }
    /// An enforced spending limit is reached (`None` in warnings-only mode).
    pub(crate) fn enforced_budget_hit(&self, live: Option<&Rental>) -> Option<BudgetHit> {
        stats::enforced_budget_hit(&self.history, live, &self.settings, self.now.wall, self.now.offset)
    }
    /// An enforced spending limit is reached, so nothing more is rented, and the user hears why.
    pub(crate) fn over_budget(&mut self) -> bool {
        let Some(hit) = self.enforced_budget_hit(None) else {
            return false;
        };
        let text = words::no_start(hit);
        self.say(text.clone());
        self.fail(Failure::Start(text), None);
        true
    }
    /// Nothing is on, and nothing is on its way.
    fn free(&self) -> bool {
        matches!(self.phase, Phase::Off { .. } | Phase::Failed(Failed { rental: None, .. })) && self.run.is_none()
    }
    /// The offers are here, or nobody will answer any more.
    pub(crate) fn grant(&mut self) {
        if self.wish.is_none() {
            return;
        }
        if self.free() {
            self.start_best();
        } else {
            self.wish = None;
        }
    }
    fn start_picked(&mut self, id: &OfferId, ai: Ai, vpn: Option<bool>) {
        let Some(offer) = self.market.offers.iter().find(|o| o.id == *id).cloned() else {
            self.fail(Failure::Gone, None);
            return self.refresh(Some(id.provider));
        };
        match market::blocked(&offer, &self.accounts, ai) {
            None => {
                self.new_log();
                self.rent(offer, ai, vpn, VecDeque::new(), 1, None);
            }
            Some(Blocked::NoMoney) => {
                self.fail(Failure::NoMoney, Some(offer));
                self.refresh(Some(id.provider));
            }
            Some(_) => self.say(format!("Start ignored: Icepick cannot use this {} now.", offer.gpu.name)),
        }
    }

    fn stop(&mut self) {
        self.wish = None;
        if self.run.is_some() {
            return self.stop_run();
        }
        match self.phase.rental().map(|r| r.boot_id.clone()) {
            Some(shown) => self.give_back(&shown),
            None => self.say("Nothing to stop."),
        }
    }

    fn save_settings(&mut self, new: Settings) {
        if new.idle_minutes == 0 || new.longest_hours == 0 || new.port == 0 || new.vpn_port == 0 || new.context == 0 {
            return self.say("Settings ignored: a time, a port or the context is zero.");
        }
        if new.vpn && new.vpn_port == new.port {
            return self.say("Settings ignored: the GPU VPN port cannot be the same as the local API port.");
        }
        if new.context > new.ai.longest_context() {
            return self.say(format!(
                "Settings ignored: {} works with at most {} tokens of context.",
                new.ai.name(),
                count(new.ai.longest_context().into())
            ));
        }
        // Providers have their own command, so that an old window cannot bring a removed one back.
        let providers = self.settings.providers.clone();
        let new = Settings { providers, ..new }.possible();
        let old = std::mem::replace(&mut self.settings, new);
        if old == self.settings {
            return;
        }
        self.out.push(Effect::Settings(self.settings.clone()));
        self.settings_changed(&old);
    }

    fn save_provider(&mut self, provider: Provider, key: Option<Secret>, settings: ProviderSettings) {
        let works = self.account(provider).map(|a| a.check != Check::Refused);
        // Another key may belong to another account, which cannot delete our GPU. One that is of no use for that may go.
        if key.is_some() && works == Some(true) && self.uses(provider) && !self.is_strange(provider) {
            return self.say(format!("Stop the GPU first: only the present {provider} key can delete it."));
        }
        let ProviderSettings { price_cap, cloud } = settings;
        self.settings.providers.insert(provider, settings);
        self.out.push(Effect::Settings(self.settings.clone()));
        if let Some(account) = self.accounts.iter_mut().find(|a| a.provider == provider) {
            (account.price_cap, account.cloud) = (price_cap, cloud);
        }
        if let Some(key) = key {
            let account = Account {
                provider,
                key_tail: key.tail(),
                price_cap,
                cloud,
                check: Check::Never,
            };
            self.accounts.retain(|a| a.provider != provider);
            self.accounts.push(account);
            self.accounts.sort_by_key(|a| a.provider);
            self.open.retain(|(p, _), _| *p != provider);
            self.out.push(Effect::Key(provider, Some(key)));
            self.doubt(provider);
            self.ask(provider, Question::Pods);
            self.refresh(Some(provider));
            self.say(format!("{provider} is connected."));
        }
        if matches!(self.phase, Phase::Setup) && !self.accounts.is_empty() {
            self.rest();
        }
    }

    fn remove_provider(&mut self, provider: Provider) {
        if self.account(provider).is_none() {
            return;
        }
        if self.uses(provider) {
            return self.say(format!("Stop the GPU first: only this key can delete it at {provider}."));
        }
        self.wish = None;
        self.accounts.retain(|a| a.provider != provider);
        self.settings.providers.remove(&provider);
        self.unchecked.remove(&provider);
        self.open.retain(|(p, _), _| *p != provider);
        self.forget_offers(provider);
        self.out.push(Effect::Key(provider, None));
        self.out.push(Effect::Settings(self.settings.clone()));
        self.say(format!("{provider} is removed."));
        if let Phase::Checking { asked, .. } = &mut self.phase {
            asked.retain(|(p, _)| *p != provider);
            self.checked();
        } else if self.accounts.is_empty() && self.run.is_none() {
            self.rest();
        }
        self.go_on();
    }

    pub(crate) fn account(&self, provider: Provider) -> Option<&Account> {
        self.accounts.iter().find(|a| a.provider == provider)
    }
    pub(crate) fn key_tail(&self, provider: Provider) -> String {
        self.account(provider).map(|a| a.key_tail.clone()).unwrap_or_default()
    }

    /// One open question of each kind for each provider is enough.
    pub(crate) fn ask(&mut self, provider: Provider, question: Question) {
        if self.open.contains_key(&(provider, question)) {
            return;
        }
        self.counter += 1;
        self.open.insert((provider, question), (self.counter, self.now.wall));
        self.out.push(Effect::Ask {
            provider,
            question,
            number: self.counter,
        });
    }
    fn answer(&mut self, provider: Provider, number: u64, answer: Answer) {
        let question = (provider, answer.question());
        let Some(&(_, asked)) = self.open.get(&question).filter(|(open, _)| *open == number) else {
            return;
        };
        self.open.remove(&question);
        if question.1 == Question::Pods && self.now.wall - asked > on_wall(UNSEEN) {
            // This computer slept in between. What was on before that says nothing about now.
            return self.ask(provider, Question::Pods);
        }
        match answer {
            Answer::Pods(pods) => self.pods(provider, pods),
            Answer::Balance(balance) => self.balance(provider, balance),
            Answer::Offers(offers) => self.offers(provider, offers),
        }
    }

    fn market_time(&mut self) {
        if self.watched && self.phase.rental().is_none() && self.run.is_none() {
            self.refresh(None);
        }
        self.out.push(Effect::After(MARKET, Timer::Market));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use icepick_model::ports::Error;
    use std::time::Duration;

    fn now(seconds: u64) -> Now {
        Now {
            wall: icepick_fakes::now() + chrono::TimeDelta::seconds(seconds as i64),
            awake: Duration::from_secs(seconds),
            offset: chrono::Offset::fix(&chrono::Utc),
        }
    }
    fn launched() -> (State, Vec<Effect>) {
        let saved = Saved {
            settings: Settings::default(),
            running: Ok(None),
            last: None,
            history: Ok(vec![]),
            keys: vec![(Provider::Lium, "a1b2".into())],
            icepick_key: Secret::default(),
            running_key: None,
        };
        State::launch(saved, now(0))
    }
    fn number_of(effects: &[Effect], wanted: Question) -> u64 {
        let number = |e: &Effect| match e {
            Effect::Ask { question, number, .. } if *question == wanted => Some(*number),
            _ => None,
        };
        effects.iter().find_map(number).unwrap()
    }
    fn no_pods(number: u64) -> Event {
        Event::Answer {
            provider: Provider::Lium,
            number,
            answer: Answer::Pods(Ok(vec![])),
        }
    }

    #[test]
    fn an_answer_to_the_old_key_does_not_count() {
        let (mut state, effects) = launched();
        let old = number_of(&effects, Question::Pods);
        let effects = state.handle(
            now(1),
            Event::Command(Command::SaveProvider {
                provider: Provider::Lium,
                key: Some(Secret::new("another-key-of-lium")),
                settings: ProviderSettings::default(),
            }),
        );
        let new = number_of(&effects, Question::Pods);
        state.handle(now(2), no_pods(old));
        assert!(matches!(state.phase, Phase::Checking { .. }));
        state.handle(now(2), no_pods(new));
        assert!(matches!(state.phase, Phase::Off { .. }));
    }
    #[test]
    fn an_answer_from_before_the_computer_slept_does_not_count() {
        let (mut state, effects) = launched();
        let effects = state.handle(now(8 * 3600), no_pods(number_of(&effects, Question::Pods)));
        assert!(matches!(state.phase, Phase::Checking { .. }), "it is asked again");
        state.handle(now(8 * 3600 + 1), no_pods(number_of(&effects, Question::Pods)));
        assert!(matches!(state.phase, Phase::Off { .. }));
    }
    #[test]
    fn a_wish_to_start_does_not_outlive_the_answers() {
        let offers = || Event::Answer {
            provider: Provider::Lium,
            number: 0,
            answer: Answer::Offers(Ok(icepick_fakes::offers())),
        };
        let answered = |state: &mut State, effects: &[Effect]| {
            let Event::Answer { provider, answer, .. } = offers() else {
                return;
            };
            let number = number_of(effects, Question::Offers);
            state.handle(
                now(9),
                Event::Answer {
                    provider,
                    number,
                    answer,
                },
            );
        };
        let start = || Event::Command(Command::Start(None));
        let key = || Command::SaveProvider {
            provider: Provider::Lium,
            key: Some(Secret::new("another-key-of-lium")),
            settings: ProviderSettings::default(),
        };
        let off = || {
            let (mut state, effects) = launched();
            state.handle(now(1), no_pods(number_of(&effects, Question::Pods)));
            (state, effects)
        };
        // The offers are on their way: it starts when they are here.
        let (mut state, effects) = off();
        state.handle(now(2), start());
        answered(&mut state, &effects);
        assert!(matches!(state.phase, Phase::Starting(_)));
        // The provider is removed before it answers, and connected again later.
        let (mut state, _) = off();
        state.handle(now(2), start());
        state.handle(now(3), Event::Command(Command::RemoveProvider(Provider::Lium)));
        let effects = state.handle(now(4), Event::Command(key()));
        answered(&mut state, &effects);
        assert!(state.run.is_none());
        // Its key is refused, so nobody will answer: the user hears that now.
        let (mut state, _) = off();
        state.offers(Provider::Lium, Err(Error::Refused));
        state.balance(Provider::Lium, Err(Error::Refused));
        state.handle(now(2), start());
        assert!(matches!(state.phase, Phase::Failed(_)) && state.wish.is_none());
    }
    #[test]
    fn a_question_is_open_only_once() {
        let (mut state, _) = launched();
        let effects = state.handle(now(1), Event::Command(Command::Refresh(None)));
        assert!(effects.iter().all(|e| !matches!(e, Effect::Ask { .. })));
    }
    #[test]
    fn the_log_is_short_and_does_not_repeat_itself() {
        let (mut state, _) = launched();
        for text in ["Stopping.", "Stopping.", "first line\nsecond line", &"x".repeat(900)] {
            state.say(text);
        }
        let lines: Vec<_> = state.log.iter().map(|l| l.text.len()).collect();
        assert_eq!(lines, ["Stopping".len(), "first line".len(), 200]);
        (0..1000).for_each(|i| state.say(i.to_string()));
        assert_eq!((state.log.len(), state.log.last().unwrap().text.as_str()), (300, "999"));
    }
    #[test]
    fn a_stop_right_after_the_start_sends_no_request() {
        let (mut state, effects) = launched();
        state.handle(now(1), no_pods(number_of(&effects, Question::Pods)));
        state.offers(Provider::Lium, Ok(icepick_fakes::offers()));
        let effects = state.handle(now(2), Event::Command(Command::Start(None)));
        let order = effects.into_iter().find_map(|e| {
            if let Effect::Plan { order, .. } = e {
                Some(order)
            } else {
                None
            }
        });
        state.handle(now(3), Event::Command(Command::Stop));
        let plan = icepick_model::ports::Plan {
            image: String::new(),
            entrypoint: vec![],
            command: vec![],
            env: vec![],
            ports: vec![],
            disk_gb: 0,
        };
        let boot_id = order.unwrap().boot_id;
        let late = state.handle(now(4), Event::Planned { boot_id, plan: Ok(plan) });
        assert!(late.iter().all(|e| matches!(e, Effect::Forget(_))) && matches!(state.phase, Phase::Off { .. }));
    }
}
