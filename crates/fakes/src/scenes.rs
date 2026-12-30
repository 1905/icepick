//! One snapshot for each state of the window, with the numbers of the design.
use crate::offers;
use chrono::{TimeDelta, TimeZone, Utc};
use icepick_model::{settings::ProviderSettings, *};
use std::sync::Arc;

pub struct Scene {
    pub name: &'static str,
    pub snapshot: Snapshot,
}

/// "Now" in all scenes: 23 December 2026, 14:32:10 UTC.
pub fn now() -> Time {
    Utc.with_ymd_and_hms(2026, 12, 23, 14, 32, 10).unwrap()
}
fn ago(seconds: i64) -> Time {
    now() - TimeDelta::seconds(seconds)
}
/// The machine of the design: Lium, South Korea, $0.63.
pub fn offer() -> Offer {
    Offer {
        id: OfferId {
            provider: Provider::Lium,
            reference: "63784628".into(),
        },
        gpu: Gpu {
            name: "RTX 5090".into(),
            vram_gb: 32,
            vram_mib: None,
        },
        place: Place {
            label: "South Korea".into(),
            zone: Some(Zone::Asia),
        },
        price: Usd::cents(63),
        traffic_per_gb: Usd::ZERO,
        net_mbps: Some(2200),
        reliability: Some(99.6),
        interruptible: false,
        host_ram_gb: None,
    }
}
pub fn rental(seconds: i64) -> Rental {
    Rental {
        pod: "lm-04169".into(),
        boot_id: "0123456789abcdef".into(),
        offer: offer(),
        since: ago(seconds),
        limits: None,
        stopping: false,
        key_tail: String::new(),
    }
}
/// The rent request is out, and its answer is not here.
fn asked_for(seconds: i64) -> Rental {
    Rental {
        pod: String::new(),
        ..rental(seconds)
    }
}
/// A second one, that nobody wants.
fn another() -> Rental {
    let vast = offers().into_iter().find(|o| o.provider() == Provider::Vast);
    Rental {
        pod: "52607650".into(),
        boot_id: "00000000000000aa".into(),
        offer: vast.unwrap_or_else(offer),
        ..rental(600)
    }
}
pub fn machine() -> Machine {
    Machine {
        gpu_name: "NVIDIA GeForce RTX 5090".into(),
        gpu_memory_mb: Some(32_607),
        power_limit_w: Some(575.0),
        gpu_clock_mhz: Some(2865),
        memory_clock_mhz: Some(13_801),
        driver: "595.112.07".into(),
        cpu: "AMD EPYC 7302P".into(),
        threads: Some(32),
        memory_mb: Some(128_000),
        disk_mb: Some(263_000),
    }
}
/// Five minutes of work: prose, edits, pauses.
const WRITING: [u32; 60] = [
    0, 0, 412, 406, 418, 409, 0, 0, 538, 551, 1664, 1671, 0, 547, 540, 0, 0, 0, 1598, 1690, 1655, 0, 0, 529, 544, 552, 0, 410,
    405, 398, 0, 0, 0, 0, 556, 561, 1702, 1688, 1640, 0, 0, 548, 536, 0, 421, 415, 0, 1611, 1675, 542, 0, 0, 533, 549, 558, 0,
    1660, 1684, 551, 547,
];
/// `quiet`: the last values are zero, nobody asks. `bare`: an agent that reports only what version 0.1.0 did.
pub fn samples(quiet: usize, bare: bool) -> Samples {
    let (mut all, mut heat, mut written, mut read) = (Samples::default(), 62.0_f32, 98_000_u64, 700_000_u64);
    for (i, speed) in WRITING.into_iter().enumerate() {
        let v = if i + quiet >= WRITING.len() { 0 } else { speed };
        heat += ((if v > 1000 {
            67.0
        } else if v > 0 {
            64.0
        } else {
            42.0
        }) - heat)
            * 0.2;
        written += u64::from(v) * 5;
        read += u64::from(v) * 40;
        let more = |x: f32| (!bare).then_some(x);
        let idle = v == 0;
        all.push(Sample {
            at: ago((59 - i as i64) * 5),
            writing: v as f32,
            reading: if idle { 0.0 } else { 14_870.0 },
            busy: !idle,
            totals: Totals { written, read },
            gpu_load: Some(if idle { 0.0 } else { 94.0 + (v % 5) as f32 }),
            gpu_memory_mb: Some(27_443),
            power_w: more(if v > 1000 {
                548.0 + (v % 29) as f32
            } else if idle {
                64.0
            } else {
                455.0 + (v % 37) as f32
            }),
            temperature_c: more(heat.round()),
            cpu_load: more(if idle { 1.0 } else { 6.0 + (v % 4) as f32 }),
            memory_mb: Some(20_070),
            disk_mb: more(37_270.0).map(|d| d as u32),
            net_kb_s: more(v as f32 / 31.0),
        });
    }
    all
}
fn settings() -> Settings {
    let providers = Provider::ALL.into_iter().map(|p| (p, ProviderSettings::default())).collect();
    Settings {
        providers,
        ..Settings::default()
    }
}
fn account(provider: Provider, check: Check) -> Account {
    let key_tail = match provider {
        Provider::RunPod => "a1b2",
        Provider::Vast => "c0de",
        Provider::Lium => "84dd",
    };
    Account {
        provider,
        key_tail: key_tail.into(),
        price_cap: Usd::cents(120),
        cloud: Cloud::Secure,
        check,
    }
}
fn works(cents: i64) -> Check {
    Check::Works {
        balance: Usd::cents(cents),
        at: ago(4),
    }
}
/// A snapshot with all three providers, the market and this phase.
pub fn with(phase: Phase) -> Snapshot {
    let log = [
        "Rented on Lium, South Korea, $0.63 an hour",
        "Image loaded",
        "Connected",
        "Downloading from asia",
        "Ready after 2:59",
    ];
    let line = |(i, text): (usize, &str)| LogLine {
        at: ago(8342 - 40 * i as i64),
        text: text.into(),
    };
    Snapshot {
        phase,
        accounts: vec![
            account(Provider::RunPod, works(-5)),
            account(Provider::Vast, works(610)),
            account(Provider::Lium, works(1922)),
        ],
        market: Market {
            offers: Arc::new(offers()),
            asking: vec![],
            failed: vec![],
            at: Some(ago(20)),
        },
        settings: settings(),
        icepick_key_tail: "7e4d".into(),
        unsure: vec![],
        others: vec![],
        log: Arc::new(log.into_iter().enumerate().map(line).collect()),
        history: Arc::new(history()),
    }
}
/// The sessions of the last week, oldest first. The last one ended three hours ago.
pub fn history() -> Vec<Closed> {
    use Provider::{Lium, RunPod, Vast};
    use StopReason::{Failed, Idle, Manual, TimeLimit};
    const HOUR: i64 = 3600;
    let session = |(hours, provider, place, gpu, ai), (cents, seconds), (written, read), reason| Closed {
        provider,
        spent: Usd::cents(cents),
        seconds,
        ended: ago(hours * HOUR),
        at_most: false,
        gpu: Some(String::from(gpu)),
        ai: Some(ai),
        place: Some(String::from(place)),
        written,
        read,
        reason: Some(reason),
        boot_id: None,
    };
    vec![
        session(
            (150, Lium, "South Korea", "RTX 5090", Ai::Qwen),
            (252, 4 * HOUR),
            (3_120_400, 41_870_000),
            Manual,
        ),
        session(
            (126, Vast, "Spain", "RTX 3090", Ai::Qwen),
            (57, 3 * HOUR),
            (842_300, 9_460_000),
            Idle,
        ),
        session(
            (101, RunPod, "Romania", "RTX 4090", Ai::Muse),
            (138, 2 * HOUR),
            (694_100, 7_215_000),
            Manual,
        ),
        session((98, Vast, "Texas, US", "RTX PRO 4000", Ai::Qwen), (3, 412), (0, 0), Failed),
        session(
            (74, Lium, "Finland", "RTX PRO 4000", Ai::Muse),
            (168, 6 * HOUR),
            (1_906_800, 18_340_000),
            TimeLimit,
        ),
        session(
            (49, Vast, "Spain", "RTX 3090", Ai::Muse),
            (38, 2 * HOUR),
            (311_500, 2_980_000),
            Idle,
        ),
        session(
            (27, RunPod, "Czechia", "RTX 5090", Ai::Qwen),
            (207, 3 * HOUR),
            (2_250_900, 30_115_000),
            Manual,
        ),
        session(
            (3, Lium, "South Korea", "RTX 5090", Ai::Qwen),
            (146, 8342),
            (1_483_200, 19_640_000),
            Idle,
        ),
    ]
}
pub fn ready(seconds: i64, quiet: usize, idle_s: Option<i64>) -> Phase {
    let rental = rental(seconds);
    let ends = rental.since + TimeDelta::hours(12);
    Phase::Ready(Ready {
        rental,
        machine: machine(),
        samples: samples(quiet, false),
        idle_since: idle_s.map(ago),
        idle_minutes: 30,
        ends,
        restarting: false,
        vpn: false,
    })
}
/// The clock at which each step began on the real run of version 0.1, in seconds.
const MARKS: [i64; 7] = [0, 9, 34, 38, 41, 169, 176];
pub fn starting(seconds: i64) -> Starting {
    let at = MARKS.iter().rposition(|m| *m <= seconds).unwrap_or(0);
    let step = Step::ALL[at];
    let total = 36_239_000_000_u64;
    let done = (283_000_000 * (seconds - MARKS[4]).max(0) as u64).min(total);
    Starting {
        offer: offer(),
        ai: Ai::Qwen,
        rental: (at > 0).then(|| rental(seconds - MARKS[1])),
        since: ago(seconds),
        step,
        step_since: ago(seconds - MARKS[at]),
        took: (0..at).map(|i| (Step::ALL[i], MARKS[i + 1] - MARKS[i])).collect(),
        download: (step == Step::Download).then_some(Download {
            done,
            total,
            bytes_per_s: 283_000_000,
            checking: false,
        }),
        heard: ago(2),
        silent: false,
        attempt: 1,
        note: None,
    }
}
fn failed(why: Failure, paid: Option<i64>) -> Phase {
    Phase::Failed(Failed {
        why,
        offer: Some(offer()),
        rental: paid.map(rental),
    })
}

/// A GPU that is on and writes, with a change.
fn on(seconds: i64, change: &dyn Fn(&mut Ready)) -> Phase {
    let mut phase = ready(seconds, 0, None);
    if let Phase::Ready(r) = &mut phase {
        change(r);
    }
    phase
}
/// The same moment with the other model: on the GPU, and in the settings.
fn with_muse(mut s: Snapshot) -> Snapshot {
    s.settings = s.settings.with_ai(Ai::Muse);
    let context = s.settings.context;
    let limits = |r: &Rental| Limits {
        idle_minutes: 30,
        ends: r.since + TimeDelta::hours(12),
        context,
        ai: Ai::Muse,
        vpn_port: None,
        gpu: Some(r.offer.gpu.clone()),
    };
    match &mut s.phase {
        Phase::Ready(r) => {
            r.rental.limits = Some(limits(&r.rental));
            // About two thirds as fast, as measured, and with less on the card.
            r.samples = map(&r.samples, |s| {
                s.writing = (s.writing * 0.67).round();
                s.reading = (s.reading * 0.3).round();
                s.gpu_memory_mb = Some(24_510);
                s.memory_mb = Some(9_340);
            });
        }
        Phase::Starting(x) => {
            x.ai = Ai::Muse;
            x.rental.iter_mut().for_each(|r| r.limits = Some(limits(r)));
            x.download.iter_mut().for_each(|d| d.total = Ai::Muse.download());
        }
        _ => {}
    }
    s
}
/// Nobody has asked anything yet, for so many seconds.
fn forget(r: &mut Ready, seconds: i64) {
    r.idle_since = Some(ago(seconds));
    r.samples = map(&samples(60, false), |s| s.totals = Totals::default());
}
/// The same reports, but the last one came so many seconds ago.
fn later(samples: &Samples, seconds: i64) -> Samples {
    map(samples, |s| s.at -= TimeDelta::seconds(seconds))
}
fn map(samples: &Samples, change: impl Fn(&mut Sample)) -> Samples {
    let mut out = Samples::default();
    for sample in samples.iter() {
        let mut sample = sample.clone();
        change(&mut sample);
        out.push(sample);
    }
    out
}

/// Every state that the window can show.
pub fn all() -> Vec<Scene> {
    let last = history().remove(7);
    // The last session is the end of the history.
    let off = |last: Option<Closed>| {
        let mut s = with(Phase::Off { last: last.clone() });
        let past = Arc::make_mut(&mut s.history);
        past.pop();
        past.extend(last);
        s
    };
    let change = |mut s: Snapshot, f: &dyn Fn(&mut Snapshot)| {
        f(&mut s);
        s
    };
    let start = |f: &dyn Fn(&mut Starting), seconds: i64| {
        let mut s = starting(seconds);
        f(&mut s);
        with(Phase::Starting(s))
    };
    let scenes: Vec<(&'static str, Snapshot)> = vec![
        (
            "checking",
            with(Phase::Checking {
                asked: vec![(Provider::RunPod, true), (Provider::Vast, false), (Provider::Lium, false)],
                known: None,
            }),
        ),
        (
            // The program was closed while this one was on.
            "checking-known",
            with(Phase::Checking {
                asked: vec![(Provider::RunPod, true), (Provider::Vast, true), (Provider::Lium, false)],
                known: Some(rental(8342)),
            }),
        ),
        (
            // One provider did not answer, another one has not said anything yet.
            "checking-silent",
            change(
                with(Phase::Checking {
                    asked: vec![(Provider::RunPod, true), (Provider::Vast, false), (Provider::Lium, true)],
                    known: None,
                }),
                &|s| {
                    let unsure = |(provider, silent)| Unsure { provider, silent };
                    s.unsure = [(Provider::Vast, false), (Provider::Lium, true)].map(unsure).to_vec();
                },
            ),
        ),
        (
            "setup",
            change(with(Phase::Setup), &|s| {
                s.accounts.clear();
                s.market = Market::default();
                s.settings.providers.clear();
                s.log = Arc::default();
                s.history = Arc::default();
            }),
        ),
        ("off-first", change(off(None), &|s| s.history = Arc::default())),
        ("off", off(Some(last.clone()))),
        ("off-muse", with_muse(off(Some(last.clone())))),
        (
            "off-asking",
            change(off(Some(last.clone())), &|s| {
                s.market = Market {
                    asking: Provider::ALL.to_vec(),
                    ..Market::default()
                };
                s.accounts.iter_mut().for_each(|a| a.check = Check::Asking);
            }),
        ),
        (
            "off-none",
            change(off(Some(last.clone())), &|s| s.market.offers = Arc::default()),
        ),
        (
            "off-trouble",
            change(off(Some(last.clone())), &|s| {
                s.accounts[0].check = Check::Refused;
                s.accounts[1].check = works(170);
                s.accounts[2].check = Check::Silent("no answer after 10 s".into());
                s.market.failed = vec![(Provider::Lium, "no answer after 10 s".into())];
                s.market.offers = Arc::new(offers().into_iter().filter(|o| o.provider() == Provider::Vast).collect());
            }),
        ),
        (
            // The list of our pods did not come, but the balance did.
            "off-unsure",
            change(off(None), &|s| {
                s.unsure = vec![Unsure {
                    provider: Provider::Lium,
                    silent: true,
                }];
            }),
        ),
        (
            "off-at-most",
            off(Some(Closed {
                spent: Usd::cents(540),
                seconds: 12 * 3600,
                at_most: true,
                ..last.clone()
            })),
        ),
        ("starting-rent", start(&|_| (), 4)),
        ("starting-asked", start(&|s| s.rental = Some(asked_for(2)), 4)),
        ("starting-image", start(&|_| (), 20)),
        ("starting-download", start(&|_| (), 119)),
        ("starting-muse", with_muse(start(&|_| (), 80))),
        (
            "starting-check",
            start(
                &|s| {
                    s.download.iter_mut().for_each(|d| {
                        d.done = d.total;
                        d.checking = true;
                    });
                },
                167,
            ),
        ),
        (
            "starting-second",
            start(
                &|s| {
                    s.attempt = 2;
                    s.note = Some("The first one was busy with other work.".into());
                },
                60,
            ),
        ),
        (
            "starting-silent",
            start(
                &|s| {
                    s.silent = true;
                    s.heard = ago(75);
                },
                130,
            ),
        ),
        ("ready", with(ready(8342, 0, None))),
        (
            "ready-vpn",
            change(with(ready(8342, 0, None)), &|s| {
                s.settings.vpn = true;
                if let Phase::Ready(r) = &mut s.phase {
                    r.vpn = true;
                    r.rental.limits = Some(Limits {
                        idle_minutes: r.idle_minutes,
                        ends: r.ends,
                        context: s.settings.context,
                        ai: Ai::Qwen,
                        vpn_port: Some(EDITION.vpn_port),
                        gpu: Some(r.rental.offer.gpu.clone()),
                    });
                }
            }),
        ),
        (
            "ready-vpn-next",
            change(with(ready(8342, 0, None)), &|s| {
                s.settings.vpn = true;
            }),
        ),
        ("ready-muse", with_muse(with(ready(8342, 0, None)))),
        ("ready-quiet", with(ready(8342, 3, Some(14)))),
        ("ready-soon", with(ready(8342, 60, Some(1524)))),
        ("ready-new", with(ready(180, 60, Some(4)))),
        ("ready-first", with(on(180, &|r| forget(r, 60)))),
        ("ready-silent", with(on(8342, &|r| r.samples = later(&r.samples, 25)))),
        (
            "ready-restarting",
            with(on(8342, &|r| {
                r.restarting = true;
                r.idle_since = Some(ago(4));
                r.samples = samples(1, false);
            })),
        ),
        ("ready-ending", with(on(12 * 3600 - 250, &|_| ()))),
        (
            "ready-another",
            change(with(ready(8342, 0, None)), &|s| s.others = vec![another()]),
        ),
        (
            "ready-bare",
            change(with(ready(8342, 0, None)), &|s| {
                if let Phase::Ready(r) = &mut s.phase {
                    r.samples = samples(0, true);
                    r.machine = Machine {
                        gpu_name: r.machine.gpu_name.clone(),
                        gpu_memory_mb: Some(32_607),
                        ..Machine::default()
                    };
                }
            }),
        ),
        (
            "stopping",
            with(Phase::Stopping(Stopping {
                rental: rental(8342),
                since: ago(5),
                step: StopStep::Delete,
                note: None,
            })),
        ),
        (
            "stopping-unlisted",
            with(Phase::Stopping(Stopping {
                rental: rental(40),
                since: ago(25),
                step: StopStep::Confirm,
                note: Some("Lium does not list the new GPU yet. Icepick checks until it is certain.".into()),
            })),
        ),
        ("failed-gone", with(failed(Failure::Gone, None))),
        ("failed-money", with(failed(Failure::NoMoney, None))),
        (
            "failed-start",
            with(failed(
                Failure::Start("The model did not load: out of memory".into()),
                Some(195),
            )),
        ),
        ("failed-stop", with(failed(Failure::StopUnconfirmed, Some(8342)))),
        ("failed-lost", with(failed(Failure::Lost, Some(8342)))),
        (
            "failed-broke",
            with(failed(Failure::Broke("The model ended with an error".into()), None)),
        ),
        ("failed-leftover", with(failed(Failure::Leftover, Some(8342)))),
        ("failed-strange", with(failed(Failure::OtherAccount, Some(8342)))),
    ];
    scenes.into_iter().map(|(name, snapshot)| Scene { name, snapshot }).collect()
}
pub fn get(name: &str) -> Option<Snapshot> {
    all().into_iter().find(|s| s.name == name).map(|s| s.snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FakeBackend;
    use futures::StreamExt;

    #[test]
    fn scenes_have_one_name_each_and_only_paid_ones_have_a_rental() {
        let all = all();
        let names: std::collections::HashSet<_> = all.iter().map(|s| s.name).collect();
        assert_eq!(names.len(), all.len());
        for s in &all {
            let paid = ["ready", "stopping", "failed-s", "failed-l", "starting"]
                .iter()
                .any(|p| s.name.starts_with(p))
                && s.name != "starting-rent"
                || s.name == "checking-known";
            assert_eq!(s.snapshot.phase.paying(), paid, "{}", s.name);
        }
        let Some(Snapshot {
            phase: Phase::Ready(r), ..
        }) = get("ready")
        else {
            panic!("ready")
        };
        assert_eq!((r.samples.len(), r.rental.spent(now()).to_string()), (60, "$1.46".into()));
    }
    #[test]
    fn the_history_is_a_week_with_every_provider_and_both_models() {
        let all = history();
        assert!(all.windows(2).all(|two| two[0].ended < two[1].ended));
        assert!(
            ago(7 * 24 * 3600) < all[0].ended && all[7].ended < ago(8342),
            "before the GPU of the pictures"
        );
        for provider in Provider::ALL {
            assert!(all.iter().any(|c| c.provider == provider));
        }
        for gpu in ["RTX 5090", "RTX PRO 4000", "RTX 3090", "RTX 4090"] {
            assert!(all.iter().any(|c| c.gpu.as_deref() == Some(gpu)));
        }
        for ai in Ai::ALL {
            assert!(all.iter().any(|c| c.ai == Some(ai)));
        }
        for s in super::all() {
            if let Phase::Off { last } = &s.snapshot.phase {
                assert!(last.is_none() || s.snapshot.history.last() == last.as_ref(), "{}", s.name);
            }
        }
    }
    #[tokio::test]
    async fn a_backend_shows_the_newest_and_keeps_commands() {
        let fake = FakeBackend::new(get("off").unwrap());
        let mut updates = fake.updates();
        assert!(matches!(updates.next().await.unwrap().phase, Phase::Off { .. }));
        fake.set(get("ready").unwrap());
        fake.set(get("stopping").unwrap());
        assert!(matches!(updates.next().await.unwrap().phase, Phase::Stopping(_)));
        fake.send(Command::Stop);
        assert_eq!((fake.sent(), fake.sent()), (vec![Command::Stop], vec![]));
        assert_eq!(
            fake.test_key(Provider::Lium, Secret::new("a-bad-key-of-lium")).await,
            KeyReport::Refused
        );
        let KeyReport::Works { free_5090, cheapest, .. } = fake.test_key(Provider::Lium, Secret::new("a-good-key-of-lium")).await
        else {
            panic!("works")
        };
        assert_eq!((free_5090, cheapest), (8, Some(Usd::cents(50))));
    }
}
