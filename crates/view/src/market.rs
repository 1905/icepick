//! What can be rented: filters and offers. The rules are in [`icepick_model::market`].
use crate::{
    Act, GpuPickerView, ModelSelectorView, Selector, Text, Toggle, Tone,
    dashboard::{measured_tok_s, per_million},
    format::{clock, context_short, gpu_vram, hourly, money, names, place, plural},
    settings::balance,
};
use icepick_model::{
    Ai, Check, Command, Filter, GpuPreference, Offer, OfferId, Order, Phase, Provider, Snapshot, Support,
    market::{self, Blocked, Row},
};
use std::collections::HashMap;

/// What the window remembers about the market.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Choice {
    pub filter: Filter,
    /// `None` leaves it to the best pick.
    pub pick: Option<OfferId>,
}

/// What the Start button would rent.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Target<'a> {
    Ready {
        offer: &'a Offer,
        /// Picked by the user: exactly this one or nothing.
        own: bool,
    },
    Blocked {
        offer: &'a Offer,
        why: Blocked,
    },
    /// The user picked it, and now it is not in the list any more.
    Gone,
    Nothing,
}
impl<'a> Target<'a> {
    pub fn of(s: &'a Snapshot, pick: Option<&OfferId>) -> Self {
        let failed = match &s.phase {
            Phase::Failed(f) if f.rental.is_none() => Some(f),
            Phase::Setup | Phase::Off { .. } => None,
            _ => return Target::Nothing,
        };
        let find = |id: &OfferId| s.market.offers.iter().find(|o| o.id == *id);
        let own = |offer| match market::blocked(offer, &s.accounts, s.settings.ai) {
            Some(why) => Target::Blocked { offer, why },
            None => Target::Ready { offer, own: true },
        };
        let best = || {
            let best = market::best_for(&s.market.offers, &s.accounts, s.settings.ai, s.settings.gpu);
            best.map_or(Target::Nothing, |offer| Target::Ready { offer, own: false })
        };
        if let Some(f) = failed {
            // The same one again only if it is still there and can be rented.
            let again = f
                .offer
                .as_ref()
                .and_then(|o| find(&o.id))
                .filter(|_| f.why != icepick_model::Failure::Gone);
            return match again.map(own) {
                Some(ready @ Target::Ready { .. }) => ready,
                _ => best(),
            };
        }
        match pick {
            None => best(),
            Some(id) => match find(id) {
                Some(offer) => own(offer),
                None if s.market.asking.contains(&id.provider) => Target::Nothing,
                None => Target::Gone,
            },
        }
    }
    pub fn offer(&self) -> Option<&'a Offer> {
        match self {
            Target::Ready { offer, .. } | Target::Blocked { offer, .. } => Some(offer),
            Target::Gone | Target::Nothing => None,
        }
    }
    pub fn start(&self) -> Option<Act> {
        match self {
            Target::Ready { offer, own } => Some(Act::Send(Command::Start(own.then(|| offer.id.clone())))),
            _ => None,
        }
    }
}
/// Why the best pick finds nothing. One short line for the left column.
pub(crate) fn nothing_to_pick(s: &Snapshot) -> String {
    let ai = s.settings.ai;
    let fits = |o: &&Offer| {
        o.support(ai) == Support::Yes && market::has_enough_ram(o, ai) && s.settings.gpu.matches(&o.gpu) && !o.interruptible
    };
    let whys: Vec<_> = s
        .market
        .offers
        .iter()
        .filter(fits)
        .map(|o| market::blocked(o, &s.accounts, s.settings.ai))
        .collect();
    if s.accounts.is_empty() {
        "Connect a provider first".into()
    } else if whys.contains(&None) {
        "All GPUs exceed price cap".into()
    } else if !s.market.asking.is_empty() {
        format!("Checking {}…", names(&s.market.asking))
    } else if s.accounts.iter().all(|a| a.check == Check::Refused) {
        "Reconnect a provider".into()
    } else if whys.contains(&Some(Blocked::NoMoney)) {
        "Add funds to start".into()
    } else if let [first, ..] = silent(s)[..] {
        format!("{first} didn't respond")
    } else {
        match s.settings.gpu {
            GpuPreference::Any => "No supported GPU available".into(),
            pref => format!("No {} available", pref.label()),
        }
    }
}
fn refused(s: &Snapshot) -> Vec<Provider> {
    let accounts = s.accounts.iter().filter(|a| a.check == Check::Refused);
    accounts.map(|a| a.provider).collect()
}
/// Providers without an answer. One that refuses our key did answer.
fn silent(s: &Snapshot) -> Vec<Provider> {
    let refused = refused(s);
    let failed = s.market.failed.iter().map(|(p, _)| *p);
    failed.filter(|p| !refused.contains(p)).collect()
}
pub(crate) fn what_to_do(why: Blocked, p: Provider) -> String {
    match why {
        Blocked::TooSmall => "Too small for this model".into(),
        Blocked::LowRam => "Not enough host RAM for this model".into(),
        Blocked::NotSupportedYet => "Not supported yet".into(),
        Blocked::NotConnected => format!("Connect {p} first"),
        Blocked::KeyRefused => format!("Reconnect {p}"),
        Blocked::NoMoney => format!("Add funds to {p}"),
    }
}
fn why_not(why: Blocked) -> &'static str {
    match why {
        Blocked::TooSmall => "Too small for model",
        Blocked::LowRam => "Low host RAM",
        Blocked::NotSupportedYet => "Not supported yet",
        Blocked::NotConnected => "Not connected",
        Blocked::KeyRefused => "Key rejected",
        Blocked::NoMoney => "Add funds",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarketView {
    pub title: &'static str,
    /// Why nothing can be picked now.
    pub locked: &'static str,
    /// Region, provider, GPU, order. A chosen option is the complete new filter.
    pub filters: [Selector<Filter>; 4],
    /// The money at each provider, beside its option in the second filter.
    pub balances: Vec<Option<(String, Tone)>>,
    pub interruptible: Toggle<Filter>,
    pub count: String,
    /// Who still has to answer, and who did not.
    pub news: Option<(Text, Tone)>,
    pub offers: Vec<OfferView>,
    /// Instead of the offers.
    pub empty: String,
    /// Providers that could show more, with the word for the link to the settings.
    pub connect: Option<(Text, &'static str)>,
    pub model_selector: ModelSelectorView,
    /// The GPU filter, with what each card costs.
    pub gpu_picker: GpuPickerView,
    /// The connected providers, with the money there and its color.
    pub provider_pills: Vec<(Provider, String, Tone)>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct OfferView {
    pub id: OfferId,
    pub provider: Provider,
    pub gpu_name: String,
    pub vram: String,
    pub title: String,
    pub best: Option<&'static str>,
    pub interruptible: Option<&'static str>,
    /// A red badge.
    pub fee: Option<String>,
    pub blocked_note: Option<&'static str>,
    pub line: Text,
    pub start: String,
    pub start_line: String,
    /// Instead of `start_line` in a narrow window, where the badges need the space.
    pub start_short: &'static str,
    pub hourly: String,
    pub avg_tps: String,
    pub measured_per_million: String,
    pub price: String,
    pub price_unit: String,
    pub selected: bool,
    pub active: bool,
}
impl MarketView {
    pub fn of(s: &Snapshot, choice: &Choice) -> Self {
        let off = matches!(s.phase, Phase::Off { .. }) || matches!(&s.phase, Phase::Failed(f) if f.rental.is_none());
        let filter = Filter {
            gpu: s.settings.gpu,
            ..choice.filter.clone()
        };
        let ai = s.settings.ai;
        let rows = market::rows(&s.market.offers, &s.accounts, &filter, ai);
        let show_gpu = s
            .market
            .offers
            .iter()
            .any(|o| o.support(ai) == Support::Yes && market::has_enough_ram(o, ai) && o.gpu.name != "RTX 5090");
        let offers: Vec<_> = rows
            .iter()
            .map(|r| offer_view(r, choice, off, ai, s.settings.context, show_gpu))
            .collect();
        Self {
            title: if off { "Choose a GPU" } else { "Available GPUs" },
            locked: if s.phase.paying() {
                "Stop the GPU to rent another"
            } else {
                ""
            },
            filters: filters(&s.market.offers, &filter, ai),
            // The first option is all of them.
            balances: [None].into_iter().chain(Provider::ALL.map(|p| balance(s, p))).collect(),
            interruptible: Toggle {
                label: "Include spot GPUs",
                line: "",
                on: filter.interruptible,
                next: Filter {
                    interruptible: !filter.interruptible,
                    ..filter.clone()
                },
            },
            count: if offers.is_empty() && !s.market.asking.is_empty() {
                String::new()
            } else {
                plural(offers.len() as u64, "offer")
            },
            news: news(s),
            empty: if offers.is_empty() { empty(s) } else { String::new() },
            offers,
            connect: connect(s, &filter),
            model_selector: ModelSelectorView::of(s, choice.pick.as_ref()),
            gpu_picker: GpuPickerView::for_market(s, choice),
            provider_pills: Provider::ALL
                .into_iter()
                .filter_map(|p| balance(s, p).map(|(money, tone)| (p, money, tone)))
                .collect(),
        }
    }
    /// New offers must not move what somebody points at. `shown` are the rows in the window now, for the same filter.
    /// While they are `held`, each one stays in its place and new ones wait. Otherwise only the picked one stays when it is gone.
    pub fn steady(mut self, shown: &[OfferView], held: bool, pick: Option<&OfferId>) -> Self {
        if held && !shown.is_empty() {
            let mut new: HashMap<_, _> = self.offers.into_iter().map(|o| (o.id.clone(), o)).collect();
            let row = |old: &OfferView| new.remove(&old.id).unwrap_or_else(|| old.gone());
            self.offers = shown.iter().map(row).collect();
        } else if let Some(place) = shown.iter().position(|o| Some(&o.id) == pick)
            && self.offers.iter().all(|o| o.id != shown[place].id)
        {
            self.offers.insert(place.min(self.offers.len()), shown[place].gone());
        }
        if !self.offers.is_empty() {
            self.empty.clear();
        }
        self
    }
}
impl OfferView {
    /// Somebody else rented it, or the provider took it back.
    fn gone(&self) -> Self {
        Self {
            best: None,
            blocked_note: Some("Gone"),
            line: Text::default().provider(self.provider).plain(" · ").warning("Gone"),
            selected: false,
            active: false,
            ..self.clone()
        }
    }
}
/// "$2.03 download fee"
pub(crate) fn fee(o: &Offer, ai: Ai) -> String {
    format!("{} download fee", money(o.download_cost(ai)))
}
fn offer_view(r: &Row, choice: &Choice, off: bool, ai: Ai, context: u32, show_gpu: bool) -> OfferView {
    let o = &r.offer;
    let line = Text::default().provider(o.provider());
    let line = match r.blocked {
        Some(why) => {
            let line = line.plain(" · ").warning(why_not(why));
            if show_gpu {
                line.plain(format!(" · {}", gpu_vram(&o.gpu)))
            } else {
                line
            }
        }
        None if show_gpu => {
            let mut parts = vec![gpu_vram(&o.gpu)];
            if let Some(quant) = ai.quant_short(&o.gpu) {
                parts.push(quant.into());
            }
            parts.push(context_short(ai.context_for_gpu(&o.gpu, context)));
            line.plain(format!(" · {}", parts.join(" · ")))
        }
        None => line,
    };
    let (price, price_unit) = match o.usd_per_million_tokens(ai) {
        Some(per_m) => (hourly(o.price), format!("~{}/1M", money(per_m))),
        None => (money(o.price), "per hour".into()),
    };
    let avg_tps = measured_tok_s(ai, &o.gpu).map_or_else(|| "—".into(), |v| format!("{v}"));
    let measured_per_million = per_million(o, ai).map_or_else(|| "—".into(), |p| format!("~{}", money(p)));
    let uptime = o.reliability.map(|p| format!("{p:.1}% uptime")).unwrap_or_default();
    let active = off && r.blocked.is_none();
    OfferView {
        id: o.id.clone(),
        provider: o.provider(),
        gpu_name: o.gpu.name.clone(),
        vram: format!("{} GB", o.gpu.vram_gb),
        title: place(&o.place.label, o.provider()).into(),
        best: r.best.then_some("Best pick"),
        interruptible: o.interruptible.then_some("Spot"),
        fee: o.has_download_fee(ai).then(|| fee(o, ai)),
        blocked_note: r.blocked.map(why_not),
        line,
        start: format!("~{} start", clock(r.start_s.into())),
        start_line: uptime,
        start_short: "",
        hourly: money(o.price),
        avg_tps,
        measured_per_million,
        price,
        price_unit,
        selected: active && choice.pick.as_ref().map_or(r.best, |id| *id == o.id),
        active,
    }
}
fn gpu_filter_options(offers: &[Offer], ai: Ai, selected: GpuPreference) -> Vec<(String, GpuPreference)> {
    let mut options = vec![("Any GPU".into(), GpuPreference::Any)];
    for (label, tier) in [("32 GB+", GpuPreference::Gb32Plus), ("24 GB", GpuPreference::Gb24)] {
        if tier == selected || tier.supports(ai) {
            options.push((label.into(), tier));
        }
    }
    for card in GpuPreference::CARDS {
        if card == selected
            || (card.supports(ai)
                && offers
                    .iter()
                    .any(|o| o.support(ai) == Support::Yes && market::has_enough_ram(o, ai) && card.matches(&o.gpu)))
        {
            options.push((card.label().into(), card));
        }
    }
    options
}
fn filters(offers: &[Offer], f: &Filter, ai: Ai) -> [Selector<Filter>; 4] {
    // What is selected stays in the list, even when the last offer of it is gone.
    let mut zones = market::zones_for(offers, ai);
    zones.extend(f.zone.filter(|z| !zones.contains(z)));
    let zones = [("All regions".into(), None)]
        .into_iter()
        .chain(zones.into_iter().map(|z| (z.name().into(), Some(z))));
    let providers = [("All providers".into(), None)]
        .into_iter()
        .chain(Provider::ALL.map(|p| (p.name().into(), Some(p))));
    let gpus = gpu_filter_options(offers, ai, f.gpu);
    let orders = [
        ("Best first", Order::Best),
        ("Cheapest", Order::Cheapest),
        ("Fastest start", Order::FastestStart),
    ];
    [
        Selector::new("Region", &f.zone, zones.collect(), |zone| Filter { zone, ..f.clone() }),
        Selector::new("Provider", &f.provider, providers.collect(), |provider| Filter {
            provider,
            ..f.clone()
        }),
        Selector::new("GPU", &f.gpu, gpus, |gpu| Filter { gpu, ..f.clone() }),
        Selector::new("Order", &f.order, orders.map(|(n, o)| (n.into(), o)).to_vec(), |order| {
            Filter { order, ..f.clone() }
        }),
    ]
}
pub(crate) fn news(s: &Snapshot) -> Option<(Text, Tone)> {
    if !s.market.asking.is_empty() {
        return Some((format!("Checking {}…", names(&s.market.asking)).into(), Tone::Plain));
    }
    let say = |who: Vec<Provider>, one: &str, many: &str| match who[..] {
        [] => None,
        [p] => Some(format!("{p} {one}")),
        _ => Some(format!("{} {many}", names(&who))),
    };
    let parts = [
        say(refused(s), "rejected the key", "rejected the keys"),
        say(silent(s), "didn't respond", "didn't respond"),
    ];
    let parts: Vec<_> = parts.into_iter().flatten().collect();
    (!parts.is_empty()).then(|| (parts.join(", ").into(), Tone::Amber))
}
fn empty(s: &Snapshot) -> String {
    if s.market.offers.is_empty() && !s.market.asking.is_empty() {
        "Loading GPU offers…".into()
    } else if s.market.offers.is_empty() {
        "No offers available right now. Check back soon.".into()
    } else {
        "No matching offers. Try a different filter.".into()
    }
}
fn connect(s: &Snapshot, f: &Filter) -> Option<(Text, &'static str)> {
    let missing = |p: &Provider| f.provider.is_none_or(|x| x == *p) && s.accounts.iter().all(|a| a.provider != *p);
    let missing: Vec<_> = Provider::ALL.into_iter().filter(missing).collect();
    let text = match missing[..] {
        [] => return None,
        [one] => Text::default().provider(one).plain(" isn't connected."),
        [ref first @ .., last] => {
            let start = first.iter().enumerate().fold(Text::default(), |text, (i, p)| {
                if i > 0 {
                    text.plain(", ").provider(*p)
                } else {
                    text.provider(*p)
                }
            });
            start.plain(" and ").provider(last).plain(" aren't connected.")
        }
    };
    Some((text, "Connect"))
}
/// `8 RTX 5090 from $0.50/hr` or `5 GPUs from $0.25/hr` when multiple GPU models are available.
pub(crate) fn free_now(s: &Snapshot, p: Provider) -> Option<String> {
    let of_provider = Filter {
        provider: Some(p),
        gpu: s.settings.gpu,
        ..Filter::default()
    };
    let rows = market::rows(&s.market.offers, &s.accounts, &of_provider, s.settings.ai);
    let lowest = rows.iter().map(|r| r.offer.price).min()?;
    let first_name = &rows[0].offer.gpu.name;
    let all_same = rows.iter().all(|r| r.offer.gpu.name == *first_name);
    let label = if all_same {
        first_name.as_str()
    } else if rows.len() == 1 {
        "GPU"
    } else {
        "GPUs"
    };
    Some(format!("{} {label} from {}/hr", rows.len(), money(lowest)))
}
/// Prices of the offers of this provider that can run the model and stay until the end.
pub(crate) fn prices(s: &Snapshot, p: Provider) -> impl Iterator<Item = icepick_model::Usd> {
    let of_provider = Filter {
        provider: Some(p),
        gpu: s.settings.gpu,
        ..Filter::default()
    };
    let rows = market::rows(&s.market.offers, &s.accounts, &of_provider, s.settings.ai);
    rows.into_iter().map(|r| r.offer.price)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::scene;
    use icepick_fakes::scenes;
    use icepick_model::Usd;
    use std::sync::Arc;

    fn off() -> Snapshot {
        scene("off")
    }
    fn view(s: &Snapshot, filter: Filter) -> MarketView {
        MarketView::of(s, &Choice { filter, pick: None })
    }
    #[test]
    fn the_best_pick_is_first_marked_and_selected() {
        let v = view(&off(), Filter::default());
        assert!(v.offers[0].best.is_some() && v.offers[0].selected && v.offers[0].active);
        assert_eq!(v.offers.iter().filter(|o| o.best.is_some() || o.selected).count(), 1);
        assert_eq!(v.count, "17 offers");
    }
    #[test]
    fn an_own_pick_takes_the_selection() {
        let s = off();
        let id = s.market.offers[5].id.clone();
        let v = MarketView::of(
            &s,
            &Choice {
                pick: Some(id.clone()),
                ..Choice::default()
            },
        );
        assert_eq!(
            v.offers.iter().filter(|o| o.selected).map(|o| &o.id).collect::<Vec<_>>(),
            [&id]
        );
    }
    #[test]
    fn nothing_can_be_picked_while_a_gpu_is_on() {
        let v = view(&scene("ready"), Filter::default());
        assert!(v.offers.iter().all(|o| !o.active && !o.selected));
        assert_eq!(v.locked, "Stop the GPU to rent another");
    }
    #[test]
    fn unknown_facts_are_not_invented() {
        let mut s = off();
        let mut o = scenes::offer();
        (o.reliability, o.net_mbps, o.place) = (None, None, Default::default());
        s.market.offers = Arc::new(vec![o]);
        let v = view(&s, Filter::default());
        assert_eq!(
            (v.offers[0].title.as_str(), v.offers[0].start_line.as_str()),
            ("Unknown region", "")
        );
    }
    #[test]
    fn cards_that_icepick_does_not_run_on_are_not_there() {
        let s = off();
        assert!(s.market.offers.iter().any(|o| !o.gpu.runs()), "the scene has some");
        let any = Filter {
            interruptible: true,
            ..Filter::default()
        };
        let shown = view(&s, any).offers;
        let runs = |id: &OfferId| s.market.offers.iter().any(|o| o.id == *id && o.gpu.runs());
        assert!(!shown.is_empty() && shown.iter().all(|o| runs(&o.id)));
    }
    #[test]
    fn a_filter_option_keeps_the_other_filters() {
        let f = Filter {
            provider: Some(Provider::Lium),
            ..Filter::default()
        };
        let [zone, provider, gpu, _order] = view(&off(), f.clone()).filters;
        assert_eq!((provider.options[provider.selected].0.as_str(), zone.selected), ("Lium", 0));
        assert_eq!(zone.options[1].1.provider, Some(Provider::Lium));
        assert_eq!(provider.options[0].1, Filter::default());
        let gpu_labels: Vec<_> = gpu.options.iter().map(|o| o.0.as_str()).collect();
        assert_eq!(gpu_labels, ["Any GPU", "32 GB+", "24 GB", "RTX 5090"]);
        assert_eq!(gpu.options[1].1.provider, Some(Provider::Lium));
        assert_eq!(gpu.options[1].1.gpu, GpuPreference::Gb32Plus);
    }
    #[test]
    fn each_provider_has_its_balance_beside_it() {
        let mut s = off();
        let say = |s: &Snapshot| {
            let v = view(s, Filter::default());
            assert_eq!(v.balances.len(), v.filters[1].options.len());
            let text = |b: Option<(String, Tone)>| b.map_or_else(String::new, |(text, _)| text);
            v.balances.into_iter().map(text).collect::<Vec<_>>()
        };
        let money =
            |s: &mut Snapshot, p, check| s.accounts.iter_mut().find(|a| a.provider == p).expect("connected").check = check;
        let works = |cents| Check::Works {
            balance: Usd::cents(cents),
            at: scenes::now(),
        };
        money(&mut s, Provider::Vast, works(0));
        money(&mut s, Provider::Lium, works(1810));
        s.accounts.retain(|a| a.provider != Provider::RunPod);
        assert_eq!(say(&s), ["", "", "$0.00", "$18.10"]);
        let tones: Vec<_> = view(&s, Filter::default())
            .balances
            .into_iter()
            .flatten()
            .map(|b| b.1)
            .collect();
        assert_eq!(tones, [Tone::Red, Tone::Mint], "as in the settings");
        money(&mut s, Provider::Vast, Check::Asking);
        money(&mut s, Provider::Lium, Check::Refused);
        assert_eq!(say(&s), ["", "", "…", "–"], "no number that nobody knows");
    }
    #[test]
    fn the_header_has_the_money_of_the_connected_providers_only() {
        let mut s = off();
        s.accounts.retain(|a| a.provider != Provider::Vast);
        let pills = view(&s, Filter::default()).provider_pills;
        assert_eq!(
            pills,
            [
                (Provider::RunPod, "−$0.05".into(), Tone::Red),
                (Provider::Lium, "$19.22".into(), Tone::Mint)
            ]
        );
        assert!(view(&scene("setup"), Filter::default()).provider_pills.is_empty());
    }
    #[test]
    fn the_pickers_of_the_market_are_those_of_the_dashboard() {
        let s = off();
        let choice = Choice {
            pick: Some(s.market.offers[5].id.clone()),
            ..Choice::default()
        };
        let v = MarketView::of(&s, &choice);
        assert_eq!(v.model_selector, ModelSelectorView::of(&s, choice.pick.as_ref()));
        assert_eq!(v.gpu_picker, GpuPickerView::for_market(&s, &choice));
        assert_eq!(v.gpu_picker.subtitle, "Vast · $0.53/hr · 600 tok/s");
        let shown = v.offers.clone();
        let held = v.clone().steady(&shown, true, choice.pick.as_ref());
        assert_eq!(held, v, "only the rows are held");
    }
    #[test]
    fn the_left_column_says_why_nothing_can_start() {
        let say = |change: &dyn Fn(&mut Snapshot)| {
            let mut s = off();
            change(&mut s);
            assert_eq!(Target::of(&s, None), Target::Nothing);
            nothing_to_pick(&s)
        };
        let checks = |s: &mut Snapshot, check: Check| s.accounts.iter_mut().for_each(|a| a.check = check.clone());
        let broke = Check::Works {
            balance: Usd::ZERO,
            at: scenes::now(),
        };
        assert_eq!(say(&|s| s.accounts.clear()), "Connect a provider first");
        assert_eq!(say(&|s| checks(s, broke.clone())), "Add funds to start");
        assert_eq!(say(&|s| checks(s, Check::Refused)), "Reconnect a provider");
        assert_eq!(say(&|s| s.market.offers = Arc::default()), "No supported GPU available");
        assert_eq!(
            say(&|s| {
                s.market.offers = Arc::default();
                s.settings.gpu = GpuPreference::RtxPro4500;
            }),
            "No RTX PRO 4500 available"
        );
        assert_eq!(
            say(&|s| s.accounts.retain(|a| a.provider == Provider::RunPod)),
            "Add funds to start"
        );
        let cap = |s: &mut Snapshot| s.accounts.iter_mut().for_each(|a| a.price_cap = Usd::cents(30));
        assert_eq!(say(&cap), "All GPUs exceed price cap");
        assert_eq!(nothing_to_pick(&scene("off-asking")), "Checking RunPod, Vast and Lium…");
    }
    #[test]
    fn after_a_failure_the_same_gpu_only_if_it_is_still_there() {
        let mut s = scene("failed-money");
        assert!(matches!(Target::of(&s, None), Target::Ready { own: false, .. }));
        let same = s.market.offers[2].clone();
        let Phase::Failed(f) = &mut s.phase else { panic!("failed") };
        f.offer = Some(same.clone());
        assert_eq!(Target::of(&s, None), Target::Ready { offer: &same, own: true });
        let Phase::Failed(f) = &mut s.phase else { panic!("failed") };
        f.why = icepick_model::Failure::Gone;
        assert!(matches!(Target::of(&s, None), Target::Ready { own: false, .. }));
    }
    #[test]
    fn a_refused_key_is_not_called_silence() {
        let mut s = scene("off-trouble");
        s.market.failed.push((Provider::RunPod, "the key is refused".into()));
        let say = |s: &Snapshot| news(s).expect("news").0.to_string();
        assert_eq!(say(&s), "RunPod rejected the key, Lium didn't respond");
        s.accounts.iter_mut().for_each(|a| a.check = Check::Refused);
        assert_eq!(say(&s), "RunPod, Vast and Lium rejected the keys");
    }
    #[test]
    fn a_download_fee_has_a_badge_and_stands_last() {
        let v = MarketView::of(&scene("off"), &Choice::default());
        let fees: Vec<_> = v.offers.iter().map(|o| o.fee.as_deref()).collect();
        assert_eq!(
            fees[fees.len() - 3..],
            [
                Some("$0.20 download fee"),
                Some("$1.01 download fee"),
                Some("$2.03 download fee")
            ]
        );
        assert!(fees[..fees.len() - 3].iter().all(Option::is_none));
    }
    /// The rows as the window shows them: `>` is selected, `-` cannot be picked.
    fn rows(v: &MarketView) -> Vec<String> {
        let sign = |o: &OfferView| match (o.selected, o.active) {
            (true, _) => ">",
            (_, false) => "-",
            _ => "",
        };
        v.offers.iter().map(|o| format!("{}{}", sign(o), o.title)).collect()
    }
    /// Three offers: the first is the best pick.
    fn three() -> Snapshot {
        let mut s = off();
        let all = Arc::make_mut(&mut s.market.offers);
        all.retain(|o| ["South Korea", "Japan", "Taiwan"].contains(&o.place.label.as_str()) && o.gpu.name == "RTX 5090");
        s
    }
    #[test]
    fn rows_stay_under_the_mouse_and_a_gone_one_says_so() {
        let (mut s, choice) = (three(), Choice::default());
        let before = MarketView::of(&s, &choice);
        assert_eq!(rows(&before), [">South Korea", "Japan", "Taiwan"]);
        let all = Arc::make_mut(&mut s.market.offers);
        all.retain(|o| o.place.label != "Japan");
        all.iter_mut().find(|o| o.place.label == "Taiwan").expect("Taiwan").price = Usd::cents(20);
        let mut new = all[0].clone();
        (new.id.reference, new.place.label, new.price) = ("new".into(), "Norway".into(), Usd::cents(90));
        all.push(new);
        let fresh = MarketView::of(&s, &choice);
        assert_eq!(rows(&fresh), [">Taiwan", "South Korea", "Norway"]);
        let held = fresh.clone().steady(&before.offers, true, None);
        assert_eq!(rows(&held), ["South Korea", "-Japan", ">Taiwan"], "same places, new state");
        assert_eq!(
            (held.offers[1].line.to_string(), held.offers[2].price.as_str()),
            ("Lium · Gone".into(), "$0.20/hr")
        );
        assert_eq!(held.count, "3 offers", "what is really there");
        assert_eq!(fresh.clone().steady(&held.offers, false, None), fresh, "the mouse has left");
    }
    #[test]
    fn a_picked_offer_that_is_gone_stays_until_another_is_picked() {
        let mut s = three();
        let pick = |s: &Snapshot, place: &str| s.market.offers.iter().find(|o| o.place.label == place).map(|o| o.id.clone());
        let mut choice = Choice {
            pick: pick(&s, "Japan"),
            ..Choice::default()
        };
        let mut shown = MarketView::of(&s, &choice);
        Arc::make_mut(&mut s.market.offers).retain(|o| o.place.label != "Japan");
        for _ in 0..2 {
            shown = MarketView::of(&s, &choice).steady(&shown.offers, false, choice.pick.as_ref());
            assert_eq!(rows(&shown), ["South Korea", "-Japan", "Taiwan"]);
        }
        choice.pick = pick(&s, "Taiwan");
        shown = MarketView::of(&s, &choice).steady(&shown.offers, false, choice.pick.as_ref());
        assert_eq!(rows(&shown), ["South Korea", ">Taiwan"]);
    }
    #[test]
    fn a_list_that_was_empty_or_becomes_empty_shows_rows_or_words_never_both() {
        let (full, mut none) = (three(), three());
        none.market.offers = Arc::default();
        let of = |s: &Snapshot| MarketView::of(s, &Choice::default());
        assert_eq!(of(&full).steady(&[], true, None), of(&full), "the mouse was over the words");
        let held = of(&none).steady(&of(&full).offers, true, None);
        assert_eq!((held.offers.len(), held.empty.as_str()), (3, ""));
        assert!(!of(&none).steady(&held.offers, false, None).empty.is_empty());
    }
    #[test]
    fn missing_providers_are_named() {
        let mut s = off();
        assert_eq!(connect(&s, &Filter::default()), None);
        s.accounts.clear();
        let say = |f| connect(&s, &f).expect("missing").0.to_string();
        assert_eq!(say(Filter::default()), "RunPod, Vast and Lium aren't connected.");
        let vast = Filter {
            provider: Some(Provider::Vast),
            ..Filter::default()
        };
        assert_eq!(say(vast), "Vast isn't connected.");
    }
    #[test]
    fn non_5090_cards_show_hardware_fit_and_token_value_in_market_and_filter() {
        let mut s = off();
        let mut pro = scenes::offer();
        pro.id = OfferId {
            provider: Provider::Lium,
            reference: "pro-4000".into(),
        };
        pro.gpu = icepick_model::Gpu {
            name: "RTX PRO 4000".into(),
            vram_gb: 24,
            vram_mib: None,
        };
        pro.price = Usd::cents(23);
        // Mixed provider offers -> "GPUs" count; detail line stays clean and $/1M lives in the price column.
        Arc::make_mut(&mut s.market.offers).push(pro.clone());
        let v = view(&s, Filter::default());
        let pro_row = v.offers.iter().find(|o| o.id == pro.id).expect("RTX PRO 4000 row");
        assert_eq!(pro_row.line.to_string(), "Lium · RTX PRO 4000 24 GB · Q3 · 65K");
        assert_eq!(
            (pro_row.price.as_str(), pro_row.price_unit.as_str()),
            ("$0.23/hr", "~$0.20/1M")
        );
        assert_eq!(free_now(&s, Provider::Lium).as_deref(), Some("9 GPUs from $0.23/hr"));

        // Blocked multi-GPU row places the amber warning right after the provider so it never clips.
        let runpod_row = v.offers.iter().find(|o| o.provider == Provider::RunPod).expect("RunPod row");
        assert_eq!(runpod_row.line.to_string(), "RunPod · Add funds · RTX 5090 32 GB");

        // GPU filter includes live cards and MarketView locks Filter.gpu + Best pick to settings.gpu.
        let gpu_labels: Vec<_> = v.filters[2].options.iter().map(|o| o.0.as_str()).collect();
        assert_eq!(gpu_labels, ["Any GPU", "32 GB+", "24 GB", "RTX 5090", "RTX PRO 4000"]);
        let stale_choice = view(
            &s,
            Filter {
                gpu: GpuPreference::Rtx4090,
                ..Filter::default()
            },
        );
        assert_eq!(
            stale_choice.filters[2].options[stale_choice.filters[2].selected].0, "Any GPU",
            "MarketView always follows settings.gpu"
        );
        assert_eq!(
            stale_choice.offers.iter().find(|o| o.best.is_some()).map(|o| &o.id),
            Target::of(&s, None).offer().map(|o| &o.id),
            "Best pick in Market always agrees with Target::of"
        );

        // Changing settings.gpu filters MarketView, free_now, and prices consistently.
        s.settings.gpu = GpuPreference::RtxPro4000;
        let only_pro = view(&s, Filter::default());
        assert_eq!(only_pro.offers.len(), 1);
        assert!(only_pro.offers[0].best.is_some() && only_pro.offers[0].id == pro.id);
        assert_eq!(Target::of(&s, None).offer().map(|o| &o.id), Some(&pro.id));
        assert_eq!(free_now(&s, Provider::Lium).as_deref(), Some("1 RTX PRO 4000 from $0.23/hr"));
        assert_eq!(free_now(&s, Provider::Vast), None);
        assert_eq!(prices(&s, Provider::Lium).collect::<Vec<_>>(), [Usd::cents(23)]);
        assert!(prices(&s, Provider::Vast).next().is_none());

        // Preserves a selected card in the GPU dropdown even when no offers match it.
        s.settings.gpu = GpuPreference::Rtx4090;
        let filtered = view(&s, Filter::default());
        assert!(filtered.offers.is_empty());
        assert_eq!(filtered.filters[2].options[filtered.filters[2].selected].0, "RTX 4090");

        // Uniform non-5090 provider offers -> exact GPU name.
        s.settings.gpu = GpuPreference::Any;
        s.market.offers = Arc::new(vec![pro]);
        assert_eq!(free_now(&s, Provider::Lium).as_deref(), Some("1 RTX PRO 4000 from $0.23/hr"));
    }
}
