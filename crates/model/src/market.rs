//! What can be rented, in which order, and which one is the best pick. Pure functions.
use crate::{Account, Ai, Check, Cloud, GpuPreference, Offer, OfferId, Provider, Support, Usd, Zone};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;

/// "Best pick" tries at most this many offers, one after the other.
pub const MOST_TRIES: usize = 10;

/// Rent, image, connection, check and loading. Four complete starts needed 44, 62, 81 and 85 s without the download.
const FIXED_START_S: f64 = 70.0;
/// The fastest download of the model so far, in MB/s. Faster lines count as equal, so the cheaper one wins.
const FASTEST_MB_S: f64 = 283.0;
/// For an offer that does not name its line, in Mbit/s.
const UNKNOWN_LINE_MBPS: u32 = 800;
/// The part of the listed speed that we count on. Four machines reached 0.97 to 1.32 of it.
const USABLE_LINE: f64 = 0.95;
const SESSION_S: i64 = 2 * 3600;
/// A faster start may cost this much of the cheapest offer, in percent.
const MOST_COST_PCT: i64 = 115;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Order {
    #[default]
    Best,
    Cheapest,
    FastestStart,
}
/// Only offers of a card that our engine runs on come this far, see [`rows`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Filter {
    pub zone: Option<Zone>,
    pub provider: Option<Provider>,
    #[serde(default)]
    pub gpu: GpuPreference,
    pub order: Order,
    /// Also offers that the provider can take back.
    pub interruptible: bool,
}
impl Filter {
    /// An offer without a known place stays in every region: the machine can stand there.
    pub fn shows(&self, o: &Offer, ai: Ai) -> bool {
        o.support(ai) == Support::Yes
            && self.gpu.matches(&o.gpu)
            && has_enough_ram(o, ai)
            && (self.zone.is_none() || o.place.zone.is_none() || self.zone == o.place.zone)
            && self.provider.is_none_or(|p| p == o.provider())
            && (self.interruptible || !o.interruptible)
    }
}
/// Why the user cannot rent an offer now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Blocked {
    TooSmall,
    LowRam,
    NotSupportedYet,
    NotConnected,
    /// The provider does not accept the key any more.
    KeyRefused,
    NoMoney,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub offer: Offer,
    pub best: bool,
    pub blocked: Option<Blocked>,
    /// Expected seconds from the request to Ready.
    pub start_s: u32,
}

/// Expected seconds from the request to Ready, in steps of ten: the listed speed is not more exact than that.
pub fn start_seconds(offer: &Offer, ai: Ai) -> u32 {
    let line = f64::from(offer.net_mbps.filter(|n| *n > 0).unwrap_or(UNKNOWN_LINE_MBPS));
    let mb_s = (line / 8.0 * USABLE_LINE).clamp(1.0, FASTEST_MB_S);
    ((FIXED_START_S + ai.download_for_gpu(&offer.gpu) as f64 / 1e6 / mb_s) / 10.0).round() as u32 * 10
}
/// The start with its download, and two hours of use.
fn cost(offer: &Offer, ai: Ai) -> Usd {
    offer.price.for_seconds(i64::from(start_seconds(offer, ai)) + SESSION_S) + offer.download_cost(ai)
}
/// Deterministic integer score proportional to 2-hour session cost per 1M output tokens
/// (including startup billing and download fee), in picodollars per 1M tokens.
fn token_cost(offer: &Offer, ai: Ai) -> Option<u128> {
    let tok_s = u128::from(ai.expected_tok_s(&offer.gpu)?);
    let session_cost = u128::try_from(cost(offer, ai).0.max(0)).ok()?;
    let tokens = tok_s.checked_mul(SESSION_S as u128)?;
    Some(session_cost.saturating_mul(1_000_000_000_000) / tokens)
}
/// Whether the offer's reported host RAM meets the model's minimum (`None` means unknown and is allowed).
pub fn has_enough_ram(offer: &Offer, ai: Ai) -> bool {
    offer.host_ram_gb.is_none_or(|ram| ram >= ai.min_host_ram_gb())
}
/// Whether the offer's reported host RAM meets the model's preferred RAM tier (e.g. `>= 48 GB` for Qwen4).
fn has_preferred_ram(offer: &Offer, ai: Ai) -> bool {
    ai.preferred_host_ram_gb()
        .is_some_and(|pref| offer.host_ram_gb.is_some_and(|ram| ram >= pref))
}
/// The price cap does not count here: it only limits what Icepick picks by itself.
pub fn blocked(offer: &Offer, accounts: &[Account], ai: Ai) -> Option<Blocked> {
    match offer.support(ai) {
        Support::TooSmall => return Some(Blocked::TooSmall),
        Support::NotYet => return Some(Blocked::NotSupportedYet),
        Support::Yes => {}
    }
    if !has_enough_ram(offer, ai) {
        return Some(Blocked::LowRam);
    }
    match accounts.iter().find(|a| a.provider == offer.provider()).map(|a| &a.check) {
        None => Some(Blocked::NotConnected),
        Some(Check::Refused) => Some(Blocked::KeyRefused),
        Some(Check::Works { balance, .. }) if *balance <= Usd::ZERO => Some(Blocked::NoMoney),
        Some(_) => None,
    }
}
/// RunPod has two clouds, and the user wants one of them. Without an account it is the usual one.
fn right_cloud(offer: &Offer, accounts: &[Account]) -> bool {
    let wanted = accounts
        .iter()
        .find(|a| a.provider == Provider::RunPod)
        .map_or_else(Cloud::default, |a| a.cloud);
    offer.id.runpod_card().is_none_or(|(cloud, _)| cloud == wanted)
}
/// What Icepick may pick by itself: rentable, not above the price cap, and nobody can take it back.
pub fn may_pick(offer: &Offer, accounts: &[Account], ai: Ai) -> bool {
    let capped = |a: &Account| a.provider == offer.provider() && a.provider != Provider::RunPod && offer.price > a.price_cap;
    !offer.interruptible && right_cloud(offer, accounts) && blocked(offer, accounts, ai).is_none() && !accounts.iter().any(capped)
}
/// The fastest start among the offers whose cost per 1M output tokens is at most 15 % above the best one.
/// Prefers offers without a download fee, and within that 15 % window prefers hosts with preferred host RAM
/// (Qwen4 >= 48 GB).
fn pick(left: &[&Offer], ai: Ai) -> Option<usize> {
    let fee = left.iter().all(|o| o.has_download_fee(ai));
    let open = || (0..left.len()).filter(|i| left[*i].has_download_fee(ai) == fee);
    let limit = open()
        .filter_map(|i| token_cost(left[i], ai))
        .min()?
        .saturating_mul(MOST_COST_PCT as u128);
    let fits = open().filter(|i| token_cost(left[*i], ai).is_some_and(|c| c.saturating_mul(100) <= limit));
    fits.min_by_key(|i| {
        (
            !has_preferred_ram(left[*i], ai),
            start_seconds(left[*i], ai),
            token_cost(left[*i], ai).unwrap_or(u128::MAX),
            cost(left[*i], ai),
            &left[*i].id.reference,
        )
    })
}
pub fn best<'a>(offers: &'a [Offer], accounts: &[Account], ai: Ai) -> Option<&'a Offer> {
    best_for(offers, accounts, ai, GpuPreference::Any)
}
pub fn best_for<'a>(offers: &'a [Offer], accounts: &[Account], ai: Ai, gpu: GpuPreference) -> Option<&'a Offer> {
    let left: Vec<_> = offers
        .iter()
        .filter(|o| gpu.matches(&o.gpu) && may_pick(o, accounts, ai))
        .collect();
    pick(&left, ai).map(|i| left[i])
}
/// The order in which "best pick" tries the offers. The first one is [`best`], each next one is the best of those that are left.
pub fn fallbacks<'a>(offers: &'a [Offer], accounts: &[Account], ai: Ai) -> Vec<&'a Offer> {
    fallbacks_for(offers, accounts, ai, GpuPreference::Any)
}
pub fn fallbacks_for<'a>(offers: &'a [Offer], accounts: &[Account], ai: Ai, gpu: GpuPreference) -> Vec<&'a Offer> {
    let mut left: Vec<_> = offers
        .iter()
        .filter(|o| gpu.matches(&o.gpu) && may_pick(o, accounts, ai))
        .collect();
    std::iter::from_fn(|| pick(&left, ai).map(|i| left.remove(i)))
        .take(MOST_TRIES)
        .collect()
}
/// Everything that the filter lets through, in its order.
pub fn rows(offers: &[Offer], accounts: &[Account], filter: &Filter, ai: Ai) -> Vec<Row> {
    let best: Option<&OfferId> = best_for(offers, accounts, ai, filter.gpu).map(|o| &o.id);
    let row = |o: &Offer| Row {
        best: best == Some(&o.id),
        blocked: blocked(o, accounts, ai),
        start_s: start_seconds(o, ai),
        offer: o.clone(),
    };
    let mut rows: Vec<Row> = offers
        .iter()
        .filter(|o| filter.shows(o, ai) && right_cloud(o, accounts))
        .map(row)
        .collect();
    match filter.order {
        Order::Best => rows.sort_by_cached_key(|r| {
            (
                Reverse(r.best),
                r.blocked.is_some(),
                token_cost(&r.offer, ai).unwrap_or(u128::MAX),
                !has_preferred_ram(&r.offer, ai),
                cost(&r.offer, ai),
                r.start_s,
            )
        }),
        Order::Cheapest => rows.sort_by_key(|r| (r.offer.price, r.start_s)),
        Order::FastestStart => rows.sort_by_key(|r| (r.start_s, r.offer.price)),
    }
    // In every order. The sort is stable, so both halves keep it.
    rows.sort_by_key(|r| r.offer.has_download_fee(ai));
    rows
}
/// The regions for the filter, by name.
pub fn zones(offers: &[Offer]) -> Vec<Zone> {
    Zone::ALL
        .into_iter()
        .filter(|z| offers.iter().any(|o| o.gpu.runs() && o.place.zone == Some(*z)))
        .collect()
}
/// The regions that have at least one offer compatible with `ai`, by name.
pub fn zones_for(offers: &[Offer], ai: Ai) -> Vec<Zone> {
    Zone::ALL
        .into_iter()
        .filter(|z| {
            offers
                .iter()
                .any(|o| o.support(ai) == Support::Yes && has_enough_ram(o, ai) && o.place.zone == Some(*z))
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{Gpu, Place};

    fn offer(provider: Provider, name: &str, cents: i64, mbps: u32) -> Offer {
        Offer {
            id: OfferId {
                provider,
                reference: name.into(),
            },
            gpu: Gpu {
                name: "RTX 5090".into(),
                vram_gb: 32,
                vram_mib: None,
            },
            place: Place::default(),
            price: Usd::cents(cents),
            traffic_per_gb: Usd::ZERO,
            net_mbps: Some(mbps),
            reliability: None,
            interruptible: false,
            host_ram_gb: None,
        }
    }
    fn account(provider: Provider, check: Check) -> Account {
        Account {
            provider,
            key_tail: String::new(),
            price_cap: Usd::cents(120),
            cloud: Cloud::Secure,
            check,
        }
    }
    fn works(cents: i64) -> Check {
        Check::Works {
            balance: Usd::cents(cents),
            at: crate::Time::UNIX_EPOCH,
        }
    }
    fn all() -> Vec<Account> {
        Provider::ALL.map(|p| account(p, works(1000))).to_vec()
    }
    // Every number below is one of the model that was there first.
    fn start_seconds(offer: &Offer) -> u32 {
        super::start_seconds(offer, Ai::Qwen)
    }
    fn blocked(offer: &Offer, accounts: &[Account]) -> Option<Blocked> {
        super::blocked(offer, accounts, Ai::Qwen)
    }
    fn best<'a>(offers: &'a [Offer], accounts: &[Account]) -> Option<&'a Offer> {
        super::best(offers, accounts, Ai::Qwen)
    }
    fn fallbacks<'a>(offers: &'a [Offer], accounts: &[Account]) -> Vec<&'a Offer> {
        super::fallbacks(offers, accounts, Ai::Qwen)
    }
    fn rows(offers: &[Offer], accounts: &[Account], filter: &Filter) -> Vec<Row> {
        super::rows(offers, accounts, filter, Ai::Qwen)
    }
    fn names<'a>(offers: impl IntoIterator<Item = &'a Offer>) -> Vec<&'a str> {
        offers.into_iter().map(|o| o.id.reference.as_str()).collect()
    }

    #[test]
    fn a_start_is_the_fixed_part_and_the_download() {
        let s = |mbps| start_seconds(&offer(Provider::Lium, "", 50, mbps));
        // The released version needed 172 s and 213 s on a line of 2,200 Mbit/s.
        assert_eq!((s(2200), s(1240), s(610)), (210, 320, 580));
        assert_eq!((s(2400), s(5000), s(25_000)), (200, 200, 200), "no faster than ever measured");
        assert_eq!(s(0), s(800), "no line speed listed");
        let unknown = Offer {
            net_mbps: None,
            ..offer(Provider::Lium, "", 50, 1)
        };
        assert_eq!(start_seconds(&unknown), s(800));
        assert!(s(1) > 30_000, "a line of 1 Mbit/s does not divide by zero");
    }
    #[test]
    fn muse_has_half_the_download_and_picks_for_itself() {
        let s = |mbps| super::start_seconds(&offer(Provider::Lium, "", 50, mbps), Ai::Muse);
        assert_eq!((s(2400), s(1240), s(610)), (140, 200, 340));
        // The best pick, the order of the tries and the list agree about each model.
        let offers = [
            offer(Provider::Vast, "slow", 50, 800),
            offer(Provider::Lium, "fast", 57, 2400),
            offer(Provider::Lium, "a bit too dear", 60, 5000),
        ];
        for ai in Ai::ALL {
            let first = super::best(&offers, &all(), ai).unwrap();
            assert_eq!(first.id.reference, super::fallbacks(&offers, &all(), ai)[0].id.reference);
            let rows = super::rows(&offers, &all(), &Filter::default(), ai);
            assert!(rows[0].best && rows[0].offer.id == first.id);
            assert_eq!(rows[0].start_s, super::start_seconds(first, ai));
        }
        // An unsupported 24 GB card is too small for Qwen's base spec; for Muse only the engine is missing.
        let small = Offer {
            gpu: Gpu {
                name: "L4".into(),
                vram_gb: 24,
                vram_mib: None,
            },
            ..offer(Provider::Vast, "", 50, 2400)
        };
        let why = Ai::ALL.map(|ai| super::blocked(&small, &all(), ai));
        assert_eq!(why, [Some(Blocked::TooSmall), Some(Blocked::NotSupportedYet)]);
    }
    #[test]
    fn best_is_the_fastest_start_within_15_percent() {
        let offers = [
            offer(Provider::Vast, "cheap", 50, 800),
            offer(Provider::Lium, "fast", 57, 2400),
            offer(Provider::Lium, "faster but dear", 70, 5000),
        ];
        assert_eq!(best(&offers, &all()).unwrap().id.reference, "fast");
        assert_eq!(names(fallbacks(&offers, &all())), ["fast", "cheap", "faster but dear"]);
        assert_eq!(best(&[], &all()), None);
    }
    #[test]
    fn traffic_that_costs_extra_counts() {
        let mut cheap = offer(Provider::Vast, "cheap", 40, 2400);
        cheap.traffic_per_gb = Usd::from_dollars(0.05);
        let offers = [cheap, offer(Provider::Lium, "honest", 55, 2400)];
        assert_eq!(offers[0].download_cost(Ai::Qwen).to_string(), "$1.95");
        assert_eq!(offers[0].download_cost(Ai::Muse).to_string(), "$1.05");
        assert_eq!(names(fallbacks(&offers, &all())), ["honest", "cheap"]);
    }
    #[test]
    fn shows_only_the_cloud_of_runpod_that_the_user_wants() {
        let at = |cloud, cents| Offer {
            id: OfferId::runpod(cloud, "NVIDIA GeForce RTX 5090"),
            ..offer(Provider::RunPod, "", cents, 2400)
        };
        let offers = [
            at(Cloud::Secure, 139),
            at(Cloud::Community, 69),
            offer(Provider::Lium, "lium", 200, 2400),
        ];
        let mut accounts = all();
        let prices = |accounts: &[Account]| {
            rows(&offers, accounts, &Filter::default())
                .iter()
                .map(|r| r.offer.price)
                .collect::<Vec<_>>()
        };
        assert_eq!(prices(&accounts), [Usd::cents(139), Usd::cents(200)]);
        assert_eq!(
            prices(&[]),
            [Usd::cents(139), Usd::cents(200)],
            "not connected: the usual one"
        );
        accounts[0].cloud = Cloud::Community;
        assert_eq!(prices(&accounts), [Usd::cents(69), Usd::cents(200)]);
        assert_eq!(best(&offers, &accounts).unwrap().price, Usd::cents(69));
    }
    #[test]
    fn a_download_fee_stands_last_in_every_order() {
        let mut offers = vec![
            offer(Provider::Vast, "fee", 30, 5000),
            offer(Provider::Vast, "small fee", 31, 5000),
            offer(Provider::Lium, "slow", 90, 300),
            offer(Provider::RunPod, "dear", 139, 2400),
            offer(Provider::Vast, "below a cent", 60, 2400),
        ];
        offers[0].traffic_per_gb = Usd::from_dollars(0.02);
        offers[1].traffic_per_gb = Usd::from_dollars(0.001);
        offers[4].traffic_per_gb = Usd::from_dollars(0.0001);
        for order in [Order::Best, Order::Cheapest, Order::FastestStart] {
            let filter = Filter {
                order,
                ..Filter::default()
            };
            let rows = rows(&offers, &all(), &filter);
            let last: Vec<_> = rows[3..].iter().map(|r| r.offer.id.reference.as_str()).collect();
            assert!(last.contains(&"fee") && last.contains(&"small fee"), "{order:?}: {last:?}");
        }
        assert_eq!(
            names(fallbacks(&offers, &all()))[3..],
            ["small fee", "fee"],
            "picked only when nothing else is left"
        );
        assert_eq!(
            best(&offers[..2], &all()).unwrap().id.reference,
            "small fee",
            "better than nothing"
        );
    }
    #[test]
    fn equal_starts_go_to_the_cheaper_one() {
        let offers = [offer(Provider::Lium, "a", 55, 5000), offer(Provider::Lium, "b", 52, 2400)];
        assert_eq!(best(&offers, &all()).unwrap().id.reference, "b");
    }
    #[test]
    fn best_pick_respects_the_cap_but_an_own_pick_does_not() {
        let dear = [
            offer(Provider::Lium, "lium", 130, 2400),
            offer(Provider::RunPod, "runpod", 139, 5000),
        ];
        assert_eq!(
            names(fallbacks(&dear, &all())),
            ["runpod"],
            "RunPod has fixed prices and no cap"
        );
        assert_eq!(blocked(&dear[0], &all()), None);
        let at_the_cap = [offer(Provider::Vast, "vast", 120, 2400)];
        assert!(best(&at_the_cap, &all()).is_some());
    }
    #[test]
    fn best_pick_takes_nothing_that_can_be_taken_away() {
        let spot = [Offer {
            interruptible: true,
            ..offer(Provider::Lium, "spot", 10, 2400)
        }];
        assert_eq!(best(&spot, &all()), None);
        assert_eq!(blocked(&spot[0], &all()), None);
    }
    #[test]
    fn says_why_an_offer_is_blocked() {
        let o = offer(Provider::Vast, "", 50, 2400);
        let why = |check| blocked(&o, &[account(Provider::Vast, check)]);
        assert_eq!(blocked(&o, &[]), Some(Blocked::NotConnected));
        assert_eq!(
            (why(works(0)), why(works(-5))),
            (Some(Blocked::NoMoney), Some(Blocked::NoMoney))
        );
        assert_eq!((why(works(1)), why(Check::Refused)), (None, Some(Blocked::KeyRefused)));
        // Nobody knows yet that there is no money, so the user may try.
        assert_eq!(
            (why(Check::Never), why(Check::Asking), why(Check::Silent("timeout".into()))),
            (None, None, None)
        );
        let card = |name: &str, vram_gb| Offer {
            gpu: Gpu {
                name: name.into(),
                vram_gb,
                vram_mib: None,
            },
            ..o.clone()
        };
        assert_eq!(blocked(&card("RTX 4080", 16), &[]), Some(Blocked::TooSmall));
        assert_eq!(blocked(&card("L4", 24), &[]), Some(Blocked::TooSmall));
        assert_eq!(blocked(&card("H100", 80), &all()), Some(Blocked::NotSupportedYet));
    }
    #[test]
    fn best_pick_tries_at_most_ten() {
        let many: Vec<_> = (0..30)
            .map(|i| offer(Provider::Vast, &format!("{i:02}"), 50 + i, 2400))
            .collect();
        let tries = names(fallbacks(&many, &all()));
        assert_eq!((tries.len(), tries[0], tries[9]), (10, "00", "09"));
    }
    #[test]
    fn rows_follow_filter_and_order() {
        let mut offers = [
            offer(Provider::Vast, "asia", 50, 800),
            offer(Provider::Lium, "europe", 57, 2400),
            offer(Provider::RunPod, "anywhere", 139, 5000),
            offer(Provider::Lium, "spot", 20, 2400),
        ];
        offers[0].place.zone = Some(Zone::Asia);
        offers[1].place.zone = Some(Zone::Europe);
        offers[3].interruptible = true;
        let accounts = [account(Provider::Vast, works(0)), account(Provider::Lium, works(100))];
        let list = |f: Filter| {
            let rows = rows(&offers, &accounts, &f);
            rows.iter().map(|r| r.offer.id.reference.clone()).collect::<Vec<_>>()
        };
        let all = Filter::default;
        assert_eq!(list(all()), ["europe", "asia", "anywhere"], "rentable first, then the cost");
        assert_eq!(
            list(Filter {
                order: Order::Cheapest,
                interruptible: true,
                ..all()
            }),
            ["spot", "asia", "europe", "anywhere"]
        );
        assert_eq!(
            list(Filter {
                order: Order::FastestStart,
                ..all()
            }),
            ["europe", "anywhere", "asia"]
        );
        assert_eq!(
            list(Filter {
                zone: Some(Zone::Asia),
                ..all()
            }),
            ["asia", "anywhere"]
        );
        assert_eq!(
            list(Filter {
                provider: Some(Provider::Lium),
                ..all()
            }),
            ["europe"]
        );
        assert_eq!(zones(&offers), [Zone::Asia, Zone::Europe]);
    }
    #[test]
    fn only_cards_that_icepick_runs_on_are_shown() {
        let mut offers = ["H100", "RTX 5090", "RTX PRO 6000"].map(|name| Offer {
            gpu: Gpu {
                name: name.into(),
                vram_gb: 80,
                vram_mib: None,
            },
            ..offer(Provider::Vast, name, 50, 2400)
        });
        offers[0].place.zone = Some(Zone::Africa);
        offers[1].place.zone = Some(Zone::Asia);
        let rows = rows(&offers, &all(), &Filter::default());
        assert_eq!(
            rows.iter().map(|r| r.offer.gpu.name.as_str()).collect::<Vec<_>>(),
            ["RTX 5090"]
        );
        assert_eq!(zones(&offers), [Zone::Asia], "no region without one");
    }
    #[test]
    fn filters_by_gpu_preference_and_model_ram_and_prefers_48gb_within_15_percent() {
        let card = |id: &str, name: &str, vram_gb, cents: i64, ram: Option<u32>| Offer {
            gpu: Gpu {
                name: name.into(),
                vram_gb,
                vram_mib: None,
            },
            host_ram_gb: ram,
            ..offer(Provider::Vast, id, cents, 2400)
        };
        let offers = [
            card("p4000-16g", "RTX PRO 4000", 24, 20, Some(16)),
            card("p4000-32g", "RTX PRO 4000", 24, 25, Some(32)),
            card("p4500-64g", "RTX PRO 4500", 32, 40, Some(64)),
            card("5090-32g", "RTX 5090", 32, 40, Some(32)),
            card("5090-64g", "RTX 5090", 32, 45, Some(64)),
            card("p5000-128g", "RTX PRO 5000", 48, 70, Some(128)),
        ];

        // Qwen excludes < 24 GB host RAM (`p4000-16g`) and unmeasured cards (`p5000-128g`), and prefers >= 48 GB within
        // the 15% $/1M window (`5090-64g` at $0.45 is +12.5% over `5090-32g` at $0.40).
        assert_eq!(super::blocked(&offers[0], &all(), Ai::Qwen), Some(Blocked::LowRam));
        assert_eq!(super::blocked(&offers[0], &all(), Ai::Muse), None);
        assert_eq!(super::blocked(&offers[5], &all(), Ai::Qwen), Some(Blocked::NotSupportedYet));
        assert_eq!(super::blocked(&offers[5], &all(), Ai::Muse), Some(Blocked::NotSupportedYet));

        let qwen_order = names(super::fallbacks(&offers, &all(), Ai::Qwen));
        assert_eq!(
            qwen_order,
            ["5090-64g", "5090-32g", "p4500-64g", "p4000-32g"],
            "Qwen picks >= 48 GB inside 15% window, excludes 16 GB host and unmeasured cards, then orders by $/1M tokens"
        );
        assert_eq!(super::best(&offers, &all(), Ai::Qwen).unwrap().id.reference, "5090-64g");

        // Muse allows 16 GB host RAM and ranks by $/1M output tokens (`5090-32g` beats `p4000-16g`), excluding unmeasured cards.
        let muse_order = names(super::fallbacks(&offers, &all(), Ai::Muse));
        assert_eq!(muse_order[0], "5090-32g");
        assert!(muse_order.contains(&"p4000-16g"));
        assert!(!muse_order.contains(&"p5000-128g"));

        // Explicit GPU preference filters both `rows` and `best_for` across measured cards.
        for (gpu_pref, want) in [
            (GpuPreference::RtxPro4000, "p4000-32g"),
            (GpuPreference::RtxPro4500, "p4500-64g"),
            (GpuPreference::Rtx5090, "5090-64g"),
            (GpuPreference::Gb24, "p4000-32g"),
            (GpuPreference::Gb32Plus, "5090-64g"),
        ] {
            let best = super::best_for(&offers, &all(), Ai::Qwen, gpu_pref).unwrap();
            assert_eq!(best.id.reference, want, "{gpu_pref:?}");
            let filtered = super::rows(
                &offers,
                &all(),
                &Filter {
                    gpu: gpu_pref,
                    ..Filter::default()
                },
                Ai::Qwen,
            );
            assert!(!filtered.is_empty());
            assert!(filtered.iter().all(|r| gpu_pref.matches(&r.offer.gpu)));
            assert_eq!(filtered[0].offer.id.reference, want);
            assert!(filtered[0].best);
        }
        assert_eq!(super::best_for(&offers, &all(), Ai::Qwen, GpuPreference::RtxPro5000), None);
        assert!(
            super::rows(
                &offers,
                &all(),
                &Filter {
                    gpu: GpuPreference::RtxPro5000,
                    ..Filter::default()
                },
                Ai::Qwen,
            )
            .is_empty()
        );

        // Hosts with < 16 GB RAM are excluded even for Muse.
        let tiny_ram = [card("p4000-12g", "RTX PRO 4000", 24, 15, Some(12))];
        assert_eq!(super::blocked(&tiny_ram[0], &all(), Ai::Muse), Some(Blocked::LowRam));
        assert!(super::rows(&tiny_ram, &all(), &Filter::default(), Ai::Muse).is_empty());
        assert_eq!(super::best(&tiny_ram, &all(), Ai::Muse), None);

        // Ampere/Ada: measured cards (RTX 3090, RTX 4090) are rentable; unmeasured and 20 GB cards are hidden.
        let wave2 = [
            card("3090", "RTX 3090", 24, 18, Some(48)),
            card("3090ti", "RTX 3090 Ti", 24, 21, Some(48)),
            card("a5000", "RTX A5000", 24, 22, Some(64)),
            card("4090", "RTX 4090", 24, 30, Some(64)),
            card("a6000", "RTX A6000", 48, 45, Some(128)),
            card("a40", "A40", 48, 42, Some(128)),
            card("a4500", "RTX A4500", 20, 14, Some(48)),
            card("4000ada", "RTX 4000 Ada", 20, 16, Some(48)),
        ];
        for (pref, want) in [
            (GpuPreference::Rtx3090, "3090"),
            (GpuPreference::Rtx4090, "4090"),
            (GpuPreference::Gb24, "3090"),
        ] {
            for ai in Ai::ALL {
                let best = super::best_for(&wave2, &all(), ai, pref).unwrap();
                assert_eq!(best.id.reference, want, "{ai:?} {pref:?}");
            }
        }
        for unmeasured in [
            GpuPreference::Rtx3090Ti,
            GpuPreference::RtxA5000,
            GpuPreference::RtxA6000,
            GpuPreference::A40,
            GpuPreference::Gb32Plus,
        ] {
            for ai in Ai::ALL {
                assert_eq!(super::best_for(&wave2, &all(), ai, unmeasured), None, "{ai:?} {unmeasured:?}");
            }
        }
        for ai in Ai::ALL {
            let shown: Vec<_> = super::rows(&wave2, &all(), &Filter::default(), ai)
                .into_iter()
                .map(|r| r.offer.gpu.name)
                .collect();
            assert_eq!(shown, ["RTX 3090", "RTX 4090"], "{ai:?}");
        }
    }
    #[test]
    fn zones_for_hides_regions_with_only_model_incompatible_offers() {
        let mut muse_only_ecc = offer(Provider::Vast, "ecc-eu", 30, 2400);
        muse_only_ecc.gpu = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(23_028),
        };
        muse_only_ecc.place.zone = Some(Zone::Europe);

        let mut muse_only_ram = offer(Provider::Lium, "ram-asia", 20, 2400);
        muse_only_ram.gpu = Gpu {
            name: "RTX 3090".into(),
            vram_gb: 24,
            vram_mib: Some(24_576),
        };
        muse_only_ram.host_ram_gb = Some(16);
        muse_only_ram.place.zone = Some(Zone::Asia);

        let mut unmeasured_us = offer(Provider::Lium, "a6000-us", 45, 2400);
        unmeasured_us.gpu = Gpu {
            name: "RTX A6000".into(),
            vram_gb: 48,
            vram_mib: None,
        };
        unmeasured_us.place.zone = Some(Zone::America);

        let mut both_oceania = offer(Provider::Lium, "5090-au", 50, 2400);
        both_oceania.place.zone = Some(Zone::Oceania);

        let offers = [muse_only_ecc, muse_only_ram, unmeasured_us, both_oceania];
        assert_eq!(super::zones_for(&offers, Ai::Qwen), [Zone::Oceania]);
        assert_eq!(super::zones_for(&offers, Ai::Muse), [Zone::Asia, Zone::Europe, Zone::Oceania]);
    }
    #[test]
    fn qwen_ram_preference_stays_inside_15_percent_token_cost_window() {
        let card = |provider: Provider, id: &str, name: &str, vram_gb, cents: i64, ram: Option<u32>| Offer {
            gpu: Gpu {
                name: name.into(),
                vram_gb,
                vram_mib: None,
            },
            host_ram_gb: ram,
            ..offer(provider, id, cents, 2400)
        };
        // Fast cheap $0.40 5090 (47 GB, $0.19/1M) and $0.34 RunPod PRO 4500 (unknown RAM, $0.21/1M)
        // must beat slower expensive $0.45 PRO 4000 (64 GB, $0.40/1M) both in `best` and in `Order::Best`,
        // while unmeasured A40 is excluded completely.
        let offers = [
            card(Provider::Vast, "a40-64g", "A40", 48, 45, Some(64)),
            card(Provider::Vast, "p4000-64g", "RTX PRO 4000", 24, 45, Some(64)),
            card(Provider::RunPod, "rp-pro4500", "RTX PRO 4500", 32, 34, None),
            card(Provider::Lium, "5090-47g", "RTX 5090", 32, 40, Some(47)),
        ];
        assert_eq!(super::best(&offers, &all(), Ai::Qwen).unwrap().id.reference, "5090-47g");
        let rows = super::rows(&offers, &all(), &Filter::default(), Ai::Qwen);
        assert_eq!(
            rows.iter().map(|r| r.offer.id.reference.as_str()).collect::<Vec<_>>(),
            ["5090-47g", "rp-pro4500", "p4000-64g"]
        );
        assert!(rows[0].best);

        // RunPod PRO 4500 (unknown RAM) alone against $0.45 PRO 4000 (64 GB) also beats PRO 4000.
        assert_eq!(
            super::best(&offers[..3], &all(), Ai::Qwen).unwrap().id.reference,
            "rp-pro4500"
        );

        // Within 15% of best $/1M, a >= 48 GB host still beats a < 48 GB host.
        let close = [
            card(Provider::Lium, "5090-32g", "RTX 5090", 32, 40, Some(32)),
            card(Provider::Lium, "5090-64g", "RTX 5090", 32, 45, Some(64)),
        ];
        assert_eq!(super::best(&close, &all(), Ai::Qwen).unwrap().id.reference, "5090-64g");
    }
    #[test]
    fn start_seconds_and_ecc_respect_24gb_variant_differences() {
        let mut q4 = offer(Provider::Lium, "5090", 50, 1240);
        q4.gpu = Gpu {
            name: "RTX 5090".into(),
            vram_gb: 32,
            vram_mib: Some(32_607),
        };
        let mut q3 = offer(Provider::Lium, "4090", 30, 1240);
        q3.gpu = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(24_564),
        };
        // qwen4-q3 (31.78 GB) starts faster than qwen4-q4 (37.14 GB) on the same 1,240 Mbps link.
        assert_eq!(super::start_seconds(&q4, Ai::Qwen), 320);
        assert_eq!(super::start_seconds(&q3, Ai::Qwen), 290);

        // ECC-on 24 GB card (~23,028 MiB) is blocked and hidden for Qwen4, but shown and rentable for Muse.
        let mut ecc = q3.clone();
        ecc.id.reference = "4090-ecc".into();
        ecc.gpu.vram_mib = Some(23_028);
        assert_eq!(super::blocked(&ecc, &all(), Ai::Qwen), Some(Blocked::TooSmall));
        assert_eq!(super::blocked(&ecc, &all(), Ai::Muse), None);
        assert!(super::rows(&[ecc.clone()], &all(), &Filter::default(), Ai::Qwen).is_empty());
        assert_eq!(super::rows(&[ecc], &all(), &Filter::default(), Ai::Muse).len(), 1);
    }
    #[test]
    fn best_pick_ranks_by_measured_usd_per_million_output_tokens() {
        let card = |id: &str, name: &str, vram_gb, cents: i64| Offer {
            gpu: Gpu {
                name: name.into(),
                vram_gb,
                vram_mib: None,
            },
            host_ram_gb: Some(64),
            ..offer(Provider::Lium, id, cents, 2400)
        };

        // Muse: $0.18/hr RTX 3090 (260 tok/s, $0.19/1M) and $0.40/hr RTX 5090 (510 tok/s, $0.22/1M)
        // beat $0.32/hr RTX 4090 (313 tok/s, $0.28/1M) and $0.48/hr RTX PRO 4500 ($0.48/1M).
        let muse_offers = [
            card("pro4500", "RTX PRO 4500", 32, 48),
            card("4090", "RTX 4090", 24, 32),
            card("5090", "RTX 5090", 32, 40),
            card("3090", "RTX 3090", 24, 18),
        ];
        assert_eq!(muse_offers[3].usd_per_million_tokens(Ai::Muse).unwrap().to_string(), "$0.19");
        assert_eq!(muse_offers[2].usd_per_million_tokens(Ai::Muse).unwrap().to_string(), "$0.22");
        assert_eq!(muse_offers[1].usd_per_million_tokens(Ai::Muse).unwrap().to_string(), "$0.28");
        assert_eq!(muse_offers[0].usd_per_million_tokens(Ai::Muse).unwrap().to_string(), "$0.48");
        assert_eq!(
            names(super::fallbacks(&muse_offers, &all(), Ai::Muse)),
            ["3090", "5090", "4090", "pro4500"]
        );
        let muse_rows = super::rows(&muse_offers, &all(), &Filter::default(), Ai::Muse);
        assert_eq!(
            muse_rows.iter().map(|r| r.offer.id.reference.as_str()).collect::<Vec<_>>(),
            ["3090", "5090", "4090", "pro4500"]
        );
        assert!(muse_rows[0].best);
        // Cheapest still sorts strictly by raw hourly $/hr.
        let muse_cheap = super::rows(
            &muse_offers,
            &all(),
            &Filter {
                order: Order::Cheapest,
                ..Filter::default()
            },
            Ai::Muse,
        );
        assert_eq!(
            muse_cheap.iter().map(|r| r.offer.id.reference.as_str()).collect::<Vec<_>>(),
            ["3090", "4090", "5090", "pro4500"]
        );

        // Qwen4: $0.23/hr RTX PRO 4000 (314 tok/s, $0.20/1M, 180s qwen4-q3 start) is within 15% of
        // $0.40/hr RTX 5090 (600 tok/s, $0.19/1M, 200s qwen4-q4 start) and starts 20s faster, so both
        // beat $0.35/hr RTX 4090 ($0.30/1M), while unmeasured RTX A6000 is excluded.
        let qwen_offers = [
            card("a6000", "RTX A6000", 48, 50),
            card("4090", "RTX 4090", 24, 35),
            card("pro4000", "RTX PRO 4000", 24, 23),
            card("5090", "RTX 5090", 32, 40),
        ];
        assert_eq!(qwen_offers[3].usd_per_million_tokens(Ai::Qwen).unwrap().to_string(), "$0.19");
        assert_eq!(qwen_offers[2].usd_per_million_tokens(Ai::Qwen).unwrap().to_string(), "$0.20");
        assert_eq!(qwen_offers[1].usd_per_million_tokens(Ai::Qwen).unwrap().to_string(), "$0.30");
        assert_eq!(qwen_offers[0].usd_per_million_tokens(Ai::Qwen), None);
        assert_eq!(
            names(super::fallbacks(&qwen_offers, &all(), Ai::Qwen)),
            ["pro4000", "5090", "4090"]
        );
        let qwen_rows = super::rows(&qwen_offers, &all(), &Filter::default(), Ai::Qwen);
        assert_eq!(
            qwen_rows.iter().map(|r| r.offer.id.reference.as_str()).collect::<Vec<_>>(),
            ["pro4000", "5090", "4090"]
        );
        assert!(qwen_rows[0].best);
        let qwen_cheap = super::rows(
            &qwen_offers,
            &all(),
            &Filter {
                order: Order::Cheapest,
                ..Filter::default()
            },
            Ai::Qwen,
        );
        assert_eq!(
            qwen_cheap.iter().map(|r| r.offer.id.reference.as_str()).collect::<Vec<_>>(),
            ["pro4000", "4090", "5090"]
        );
    }
}
