//! Accounts and offers. Every provider answers for itself, a slow one holds up nobody.
use crate::{message::Question, state::State, words};
use icepick_model::{
    Check, Failure, GpuPreference, Offer, Provider, Usd, market,
    ports::{Error, Result},
};
use std::{collections::VecDeque, sync::Arc};

/// Older offers are asked for again before Icepick says that nothing is free.
const FRESH_S: i64 = 60;

impl State {
    /// Because somebody asked: the balance shows that it is being looked up.
    pub(crate) fn refresh_now(&mut self, provider: Option<Provider>) {
        for account in self.accounts.iter_mut().filter(|a| provider.is_none_or(|p| p == a.provider)) {
            account.check = Check::Asking;
        }
        self.refresh(provider);
        self.ask_again(provider);
    }
    /// Quietly: a known balance stays until the new one is here.
    pub(crate) fn refresh(&mut self, provider: Option<Provider>) {
        // A refused key stays refused until there is a new one, or somebody asks.
        let providers = self.accounts.iter().filter(|a| a.check != Check::Refused).map(|a| a.provider);
        let chosen: Vec<Provider> = providers.filter(|p| provider.is_none_or(|only| only == *p)).collect();
        for p in chosen {
            self.ask(p, Question::Balance);
            self.ask(p, Question::Offers);
            if !self.market.asking.contains(&p) {
                self.market.asking.push(p);
            }
            let account = self.accounts.iter_mut().find(|a| a.provider == p);
            account
                .filter(|a| a.check.balance().is_none())
                .into_iter()
                .for_each(|a| a.check = Check::Asking);
        }
    }
    pub(crate) fn balance(&mut self, provider: Provider, balance: Result<Usd>) {
        let at = self.now.wall;
        self.check(
            provider,
            match balance {
                Ok(balance) => Check::Works { balance, at },
                Err(Error::Refused) => Check::Refused,
                Err(e) => Check::Silent(e.to_string()),
            },
        );
    }
    pub(crate) fn key_refused(&mut self, provider: Provider) {
        self.check(provider, Check::Refused);
        self.say(format!("{provider} refuses the key. Connect it again in the settings."));
    }
    fn check(&mut self, provider: Provider, check: Check) {
        if let Some(account) = self.accounts.iter_mut().find(|a| a.provider == provider) {
            account.check = check;
        }
    }
    pub(crate) fn offers(&mut self, provider: Provider, offers: Result<Vec<Offer>>) {
        self.forget_offers(provider);
        match offers {
            Ok(new) => {
                Arc::make_mut(&mut self.market.offers).extend(new);
                Arc::make_mut(&mut self.market.offers).sort_by_key(Offer::provider);
                self.market.at = Some(self.now.wall);
            }
            Err(e) => self.market.failed.push((provider, e.to_string())),
        }
        if self.market.asking.is_empty() {
            self.grant();
        }
    }
    pub(crate) fn forget_offers(&mut self, provider: Provider) {
        self.market.asking.retain(|p| *p != provider);
        self.market.failed.retain(|(p, _)| *p != provider);
        if self.market.offers.iter().any(|o| o.provider() == provider) {
            Arc::make_mut(&mut self.market.offers).retain(|o| o.provider() != provider);
        }
    }

    pub(crate) fn start_best(&mut self) {
        let ai = self.wish.as_ref().and_then(|w| w.ai).unwrap_or(self.settings.ai);
        let vpn = self.wish.as_ref().and_then(|w| w.vpn);
        let gpu = self.wish.as_ref().and_then(|w| w.gpu).unwrap_or(self.settings.gpu);
        let mut next: VecDeque<Offer> = market::fallbacks_for(&self.market.offers, &self.accounts, ai, gpu)
            .into_iter()
            .cloned()
            .collect();
        if let Some(first) = next.pop_front() {
            self.wish = None;
            self.new_log();
            return self.rent(first, ai, vpn, next, 1, None);
        }
        let old = self.market.at.is_none_or(|at| (self.now.wall - at).num_seconds() > FRESH_S);
        if old && let Some(wish) = self.wish.as_mut().filter(|w| !w.asked_again) {
            wish.asked_again = true;
            self.refresh(None);
        }
        // Only as long as somebody will answer: a forgotten wish must not rent a GPU later.
        if !self.market.asking.is_empty() {
            return;
        }
        self.wish = None;
        let text = match gpu {
            GpuPreference::Any => "No supported GPU is free within your price limits and your balance.".into(),
            pref => format!("No {} is free within your price limits and your balance.", pref.label()),
        };
        self.fail(Failure::Start(text), None);
    }

    /// The balance that the provider told us gets smaller while a GPU of it is on.
    pub(crate) fn charge(&mut self) {
        let Some(rental) = self.run.as_ref().map(|r| &r.rental).filter(|r| !r.pod.is_empty()) else {
            return;
        };
        let account = self.accounts.iter_mut().find(|a| a.provider == rental.offer.provider());
        if let Some(Check::Works { balance, at }) = account.map(|a| &mut a.check) {
            if *at < rental.since {
                // The provider did not know about this rental yet.
                (*balance, *at) = (*balance - rental.offer.download_cost(rental.ai()), rental.since);
            }
            let seconds = (self.now.wall - *at).num_seconds().max(0);
            if seconds > 0 {
                *balance = *balance - rental.offer.price.for_seconds(seconds);
                *at += chrono::TimeDelta::seconds(seconds);
            }
        }
    }
    /// What the user reads while a GPU is on.
    pub(crate) fn say_rented(&mut self, offer: &Offer) {
        self.say(format!("Rented on {}, {} an hour.", words::at(offer), offer.price));
    }
}
