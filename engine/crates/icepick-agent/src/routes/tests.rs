//! Simulated downloads with the real shape: 136 chunks of 256 MiB, 36.2 GB, 32 connections.
//! Time is virtual, so a run takes milliseconds. These numbers are a SIMULATION: they show
//! what the routing decides, not how fast any real network is.
use super::*;

const CHUNK: f64 = 268_435_456.0;
const CHUNKS: usize = 136;
const DT: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    /// Accepts connections and never answers.
    Silent,
    Refuse,
    Denied,
    Missing,
    Corrupt,
}
#[derive(Clone)]
struct Net {
    name: &'static str,
    /// MB/s per connection, and MB/s for the whole route.
    conn: f64,
    cap: f64,
    first_byte: f64,
    fault: Fault,
    /// From this second on: new speed per connection and new fault.
    change: Option<(f64, f64, Fault)>,
}
fn net(name: &'static str, conn: f64) -> Net {
    Net {
        name,
        conn,
        cap: 1e9,
        first_byte: 0.3,
        fault: Fault::None,
        change: None,
    }
}
impl Net {
    fn cap(mut self, mbps: f64) -> Self {
        self.cap = mbps;
        self
    }
    fn fault(mut self, fault: Fault) -> Self {
        self.fault = fault;
        self
    }
    fn change(mut self, at: f64, conn: f64, fault: Fault) -> Self {
        self.change = Some((at, conn, fault));
        self
    }
    fn at(&self, t: f64) -> (f64, Fault) {
        match self.change {
            Some((at, conn, fault)) if t >= at => (conn, fault),
            _ => (self.conn, self.fault),
        }
    }
}
struct Sim {
    /// Host link, MB/s.
    link: f64,
    conns: usize,
    chunks: usize,
    /// Relative spread of single connections.
    noise: f64,
    /// Seconds until a new connection reaches its full speed.
    ramp: f64,
    /// Relative change of a connection's speed from second to second.
    vary: f64,
    /// Fraction of connections that only trickle, at 0.1 MB/s.
    trickle: f64,
    /// On a full host link, a new connection takes 1 + `fresh` times the share of an old one.
    /// Seen on a real 1 Gbit host: 4.8 to 6.9 against 1.4 to 2.7 MB/s with equal counts.
    fresh: f64,
    seed: u64,
    /// Slowest acceptable host, MB/s, as in `ICEPICK_MIN_MBPS`.
    floor: f64,
    start: Option<&'static str>,
    routes: Vec<Net>,
}
struct Outcome {
    secs: f64,
    received: u64,
    /// Largest share of connections open at once.
    peak: usize,
    report: DownloadRoutes,
    moves: usize,
    trials: usize,
    /// The host check gave up, with this reason.
    rejected: Option<String>,
}
impl Outcome {
    fn share(&self, name: &str) -> f64 {
        self.report.routes.iter().find(|r| r.name == name).unwrap().share
    }
    fn stats(&self, name: &str) -> &RouteStats {
        self.report.routes.iter().find(|r| r.name == name).unwrap()
    }
    fn path(&self) -> Vec<&str> {
        self.report.switches.iter().map(|s| s.to.as_str()).collect()
    }
}
enum Work {
    Idle,
    Wait(Key, f64, f64),
    Open {
        key: Key,
        left: f64,
        lease: Lease,
        opened: f64,
        flowing: bool,
        /// Number of the connection, for its random speed.
        id: u64,
        mixed: bool,
    },
}
impl Default for Sim {
    fn default() -> Self {
        Self {
            link: 1200.0,
            conns: 32,
            chunks: CHUNKS,
            noise: 0.15,
            ramp: 0.0,
            vary: 0.0,
            trickle: 0.0,
            fresh: 0.0,
            seed: 7,
            floor: 0.0,
            start: Some("weur"),
            routes: vec![
                net("weur", 17.0),
                net("enam", 8.0),
                net("wnam", 6.0),
                net("apac", 3.0),
                net("huggingface", 17.0),
            ],
        }
    }
}
/// A fixed random number in 0..1 for each (a, b).
fn random(a: u64, b: u64) -> f64 {
    let mut x = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}
impl Sim {
    /// Speed of one connection, `age` seconds after its first byte, if nothing limits it.
    fn speed(&self, id: u64, full: f64, t: f64, age: f64) -> f64 {
        if random(id, 1) < self.trickle {
            return full.min(0.1);
        }
        let own = 1.0 + self.noise * (random(id, 2) * 2.0 - 1.0);
        let now = 1.0 + self.vary * (random(id, 1000 + t as u64) * 2.0 - 1.0);
        let ramp = if age < self.ramp { 0.1 + 0.9 * age / self.ramp } else { 1.0 };
        full * own * now * ramp
    }
    /// Shares the host link by weight. Nobody gets more than its demand.
    fn share_link(&self, demand: &mut [f64], weight: &[f64]) {
        let mut left = self.link;
        let mut open: Vec<usize> = (0..demand.len()).filter(|&i| demand[i] > 0.0).collect();
        while !open.is_empty() {
            let sum: f64 = open.iter().map(|&i| weight[i]).sum();
            let (done, rest): (Vec<_>, Vec<_>) = open.iter().partition(|&&i| demand[i] <= left * weight[i] / sum);
            if done.is_empty() {
                for &i in &open {
                    demand[i] = left * weight[i] / sum;
                }
                return;
            }
            left -= done.iter().map(|&i| demand[i]).sum::<f64>();
            open = rest;
        }
    }
    fn run(&self) -> Outcome {
        self.with(Policy::default())
    }
    fn with(&self, policy: Policy) -> Outcome {
        let zero = Instant::now();
        let at = |t: f64| zero + Duration::from_secs_f64(t);
        let specs = self
            .routes
            .iter()
            .map(|r| RouteSpec {
                name: r.name.into(),
                private: r.name != "huggingface",
                keep: r.name == "huggingface",
            })
            .collect();
        let mut router = Router::new(
            policy,
            specs,
            self.start,
            "test".into(),
            (self.chunks, self.chunks as u64 * CHUNK as u64),
            zero,
        );
        let mut check = HostCheck::new(crate::pod::SLOW_CHECK_AFTER, self.floor, zero);
        let mut rejected = None;
        let mut work: Vec<Work> = (0..self.conns).map(|_| Work::Idle).collect();
        let (mut next, mut done, mut t, mut ticked) = (0, 0, 0.0, 0.0);
        let (mut peak, mut moves, mut trials, mut trying) = (0, 0, 0, false);
        let mut id = self.seed * 1_000_000;
        let mut open = |router: &mut Router, key: Key, left: f64, t: f64| {
            id += 1;
            let lease = router.begin(key, left as u64, at(t)).unwrap();
            Work::Open {
                key,
                left,
                opened: t,
                flowing: false,
                id,
                mixed: left < CHUNK,
                lease,
            }
        };
        while done < self.chunks && rejected.is_none() {
            assert!(t < 3600.0, "download does not finish");
            for w in &mut work {
                match w {
                    Work::Idle if next < self.chunks => {
                        *w = open(&mut router, (0, next as i64), CHUNK, t);
                        next += 1;
                    }
                    Work::Wait(key, left, until) if t >= *until => {
                        *w = open(&mut router, *key, *left, t);
                    }
                    _ => {}
                }
            }
            peak = peak.max(work.iter().filter(|w| matches!(w, Work::Open { .. })).count());
            // Demand per stream, then the route limits, then the host link.
            let mut demand = vec![0.0; work.len()];
            let mut weight = vec![0.0; work.len()];
            let mut per_route = vec![0.0; self.routes.len()];
            for (i, w) in work.iter().enumerate() {
                if let Work::Open {
                    lease,
                    flowing: true,
                    id,
                    opened,
                    ..
                } = w
                {
                    let r = &self.routes[lease.route];
                    let age = t - opened - r.first_byte;
                    demand[i] = self.speed(*id, r.at(t).0, t, age);
                    weight[i] = demand[i] * (1.0 + self.fresh * (-age / 10.0).exp());
                    per_route[lease.route] += demand[i];
                }
            }
            for (d, w) in demand.iter_mut().zip(&work) {
                if let Work::Open { lease, .. } = w {
                    let r = lease.route;
                    *d *= (self.routes[r].cap / per_route[r].max(1e-9)).min(1.0);
                }
            }
            self.share_link(&mut demand, &weight);
            t += DT;
            for (w, d) in work.iter_mut().zip(&demand) {
                let Work::Open {
                    key,
                    left,
                    lease,
                    opened,
                    flowing,
                    mixed,
                    ..
                } = w
                else {
                    continue;
                };
                let (key, route) = (*key, lease.route);
                let (_, fault) = self.routes[route].at(t);
                if lease.stop.is_cancelled() {
                    let n = router.moved(key, at(t)).unwrap();
                    moves += 1;
                    let left = if n.restart { CHUNK } else { *left };
                    if n.wait.is_zero() {
                        *w = open(&mut router, key, left, t);
                    } else {
                        *w = Work::Wait(key, left, t + n.wait.as_secs_f64());
                    }
                    continue;
                }
                let failure = match fault {
                    Fault::Refuse => Some(Failure::Transient),
                    Fault::Denied if !*flowing => Some(Failure::Denied),
                    Fault::Missing if !*flowing => Some(Failure::Missing),
                    Fault::Silent if *flowing => None,
                    _ => None,
                };
                if !*flowing && fault != Fault::Silent && t - *opened >= self.routes[route].first_byte {
                    if let Some(f) = failure {
                        let n = router.failed(key, f, at(t)).unwrap();
                        let left = if n.restart { CHUNK } else { *left };
                        *w = Work::Wait(key, left, t + n.wait.as_secs_f64());
                        continue;
                    }
                    *flowing = true;
                    router.first_byte(key, at(t));
                }
                let bytes = if fault == Fault::Silent {
                    0.0
                } else {
                    (d * 1e6 * DT).min(*left)
                };
                lease.received(bytes as u64);
                *left -= bytes;
                if *left < 1.0 {
                    if fault == Fault::Corrupt {
                        let n = router.mismatch(key, at(t)).unwrap();
                        assert!(n.restart || *mixed);
                        *w = Work::Wait(key, CHUNK, t + n.wait.as_secs_f64());
                    } else {
                        router.verified(key, at(t));
                        done += 1;
                        *w = Work::Idle;
                    }
                }
            }
            if t - ticked >= policy.tick.as_secs_f64() {
                ticked = t;
                router.tick(at(t));
                rejected = check.observe(&mut router, at(t));
            }
            let now = matches!(router.mode, Mode::Trial(_));
            trials += usize::from(now && !trying);
            trying = now;
        }
        assert!(rejected.is_some() || router.streams.is_empty());
        let report = router.report(at(t));
        let kept = report.verified_bytes + report.discarded_bytes + report.unfinished_bytes;
        assert_eq!(kept as u64, router.received(), "bytes unaccounted for");
        Outcome {
            secs: t,
            received: router.received(),
            peak,
            report,
            moves,
            trials,
            rejected,
        }
    }
    /// The same download from one route only.
    fn alone(&self, name: &str) -> f64 {
        let mut routes = self.routes.clone();
        routes.retain(|r| r.name == name);
        Sim {
            routes,
            start: None,
            ..*self
        }
        .run()
        .secs
    }
}

#[test]
fn correct_location_is_used_at_once_and_kept() {
    let mut sim = Sim::default();
    sim.routes[4].conn = 9.0;
    let o = sim.run();
    assert_eq!((o.report.start.as_str(), o.path()), ("weur", vec![]));
    assert!(o.share("weur") > 0.85, "{:?}", o.report);
    // Testing the other routes costs little.
    assert!(o.secs < 1.08 * sim.alone("weur"), "{} {}", o.secs, sim.alone("weur"));
    assert!(o.peak <= 32);
}

#[test]
fn wrong_location_is_corrected_by_measurement() {
    let mut sim = Sim {
        start: Some("apac"),
        ..Default::default()
    };
    sim.routes[0].conn = 30.0;
    let o = sim.run();
    assert_eq!(o.report.start, "apac");
    assert_eq!(o.path().first(), Some(&"weur"), "{:?}", o.report.switches);
    assert!(o.share("weur") > 0.7, "{:?}", o.report);
    assert!(o.report.switches[0].reason.contains("MB/s per connection"));
    // Without a correction this start takes several times longer.
    assert!(o.secs < 0.35 * sim.alone("apac"));
    assert!(o.secs < 1.6 * sim.alone("weur"), "{} {}", o.secs, sim.alone("weur"));
}

#[test]
fn unknown_location_spreads_then_picks_the_fastest() {
    let mut sim = Sim {
        start: None,
        ..Default::default()
    };
    sim.routes[1].conn = 25.0;
    let o = sim.run();
    assert_eq!(o.report.start, "");
    assert_eq!(o.path().first(), Some(&"enam"), "{:?}", o.report.switches);
    // Streams on much slower routes move over at once instead of finishing there.
    for r in &mut sim.routes {
        r.conn = if r.name == "enam" { 30.0 } else { 11.0 };
    }
    let moved = sim.run();
    assert!(moved.share("enam") > 0.87, "{:?}", moved.report);
    assert!(o.secs < 1.6 * sim.alone("enam"), "{} {}", o.secs, sim.alone("enam"));
}

#[test]
fn near_equal_routes_do_not_flap() {
    for (a, b) in [(17.0, 17.0), (17.0, 19.0), (19.0, 17.0), (17.0, 20.0)] {
        for noise in [0.0, 0.15, 0.3] {
            let mut sim = Sim {
                noise,
                ..Default::default()
            };
            (sim.routes[0].conn, sim.routes[4].conn) = (a, b);
            let o = sim.run();
            // Changing once to a route that measures 18 % faster is fine. Coming back is not.
            let most = usize::from(b > 19.0);
            assert!(o.path().len() <= most, "{a} {b} {noise}: {:?}", o.report.switches);
        }
    }
}

#[test]
fn a_primary_that_slows_down_halfway_is_replaced() {
    let mut sim = Sim::default();
    sim.routes[0] = net("weur", 30.0).change(20.0, 3.0, Fault::None);
    let o = sim.run();
    assert_eq!(o.path().first(), Some(&"huggingface"), "{:?}", o.report.switches);
    assert!(o.report.switches[0].at_s > 20.0 && o.report.switches[0].at_s < 32.0);
    assert_eq!(o.received, o.report.verified_bytes as u64);
    // It never goes back to the slow route.
    assert!(o.path().iter().all(|p| *p == "huggingface"));
}

#[test]
fn a_primary_that_dies_halfway_is_replaced_at_once() {
    for fault in [Fault::Refuse, Fault::Silent, Fault::Denied] {
        let mut sim = Sim::default();
        sim.routes[0] = net("weur", 17.0).change(20.0, 17.0, fault);
        let o = sim.run();
        let last = o.report.current.as_str();
        assert!(last.starts_with("huggingface"), "{:?}", o.report.switches);
        assert!(o.secs < 2.0 * sim.alone("huggingface"), "{}", o.secs);
        if fault == Fault::Denied {
            let dropped: Vec<_> = o.report.routes.iter().map(|r| !r.dropped.is_empty()).collect();
            assert_eq!(dropped, [true, false, false, false, false]);
        }
    }
}

#[test]
fn a_second_route_is_used_when_it_raises_the_total() {
    // Each route is limited to 400 MB/s, and the host can take 1200.
    let mut sim = Sim::default();
    sim.routes[0] = net("weur", 40.0).cap(400.0);
    sim.routes[4] = net("huggingface", 25.0).cap(400.0);
    let o = sim.run();
    assert!(o.path().contains(&"weur+huggingface"), "{:?}", o.report.switches);
    assert!(o.secs < 0.75 * sim.alone("weur"), "{} {}", o.secs, sim.alone("weur"));
}

#[test]
fn a_second_route_is_dropped_when_the_total_stays_the_same() {
    // The host link is the limit, so another route cannot add anything.
    let sim = Sim {
        link: 500.0,
        ..Default::default()
    };
    let o = sim.run();
    assert!(o.path().is_empty(), "{:?}", o.report.switches);
    assert!(o.secs < 1.05 * sim.alone("weur"), "{} {}", o.secs, sim.alone("weur"));
}

#[test]
fn a_very_slow_region_cannot_delay_the_finish() {
    for speed in [0.001, 0.05, 0.5] {
        let mut sim = Sim::default();
        sim.routes[4].conn = 9.0;
        let clean = sim.run().secs;
        sim.routes[3].conn = speed;
        sim.routes[2].conn = speed;
        let o = sim.run();
        assert!(o.secs < 1.05 * clean, "{speed}: {} {clean}", o.secs);
        assert!(o.stats("apac").slow_moves > 0);
        assert_eq!(o.received, o.report.verified_bytes as u64);
    }
}

#[test]
fn dead_regions_cost_a_few_connections_for_a_few_seconds() {
    for fault in [Fault::Silent, Fault::Refuse, Fault::Missing, Fault::Corrupt] {
        let mut sim = Sim::default();
        for i in 1..4 {
            sim.routes[i] = net(sim.routes[i].name, 17.0).fault(fault);
        }
        let o = sim.run();
        assert!(o.secs < 1.25 * sim.alone("weur"), "{} {}", o.secs, sim.alone("weur"));
        for name in ["enam", "wnam", "apac"] {
            assert_eq!(o.stats(name).verified_bytes, 0);
            assert!(o.stats(name).failures > 0, "{:?}", o.report);
        }
    }
}

#[test]
fn hugging_face_alone_finishes_when_every_region_is_dead() {
    for fault in [Fault::Silent, Fault::Refuse, Fault::Denied, Fault::Missing, Fault::Corrupt] {
        let mut sim = Sim::default();
        for i in 0..4 {
            sim.routes[i] = net(sim.routes[i].name, 17.0).fault(fault);
        }
        let o = sim.run();
        assert_eq!(o.share("huggingface"), 1.0);
        // Wrong bytes only show when a whole chunk has arrived, 16 s at this speed.
        let lost = if fault == Fault::Corrupt { 25.0 } else { 15.0 };
        let alone = sim.alone("huggingface");
        assert!(o.secs < alone + lost, "{fault:?} {} {alone} {:?}", o.secs, o.report);
    }
}

#[test]
fn regions_finish_when_hugging_face_is_dead() {
    for fault in [Fault::Silent, Fault::Refuse, Fault::Denied, Fault::Missing, Fault::Corrupt] {
        let mut sim = Sim::default();
        sim.routes[4].fault = fault;
        let o = sim.run();
        assert_eq!(o.stats("huggingface").verified_bytes, 0);
        assert!(o.secs < 1.2 * sim.alone("weur"), "{}", o.secs);
        // The last resort is never dropped for good.
        assert!(o.stats("huggingface").dropped.is_empty());
    }
}

#[test]
fn few_connections_still_measure_and_correct() {
    for conns in 1..=3 {
        let mut sim = Sim {
            conns,
            chunks: 60,
            start: Some("apac"),
            ..Default::default()
        };
        sim.routes[0].conn = 60.0;
        let o = sim.run();
        assert_eq!(o.peak, conns);
        assert!(o.report.current.starts_with("weur"), "{conns}: {:?}", o.report);
        assert!(o.share("weur") > 0.5, "{conns}: {:?}", o.report);
    }
}

#[test]
fn mixed_chunk_with_a_wrong_digest_restarts_from_one_route() {
    let now = Instant::now();
    let after = |s: u64| now + Duration::from_secs(s);
    let spec = |name: &str, keep: bool| RouteSpec {
        name: name.into(),
        private: !keep,
        keep,
    };
    let mut r = Router::new(
        Policy::default(),
        vec![spec("weur", false), spec("huggingface", true)],
        Some("weur"),
        String::new(),
        (1, 100),
        now,
    );
    let key = (0, 0);
    let a = r.begin(key, 100, now).unwrap();
    r.first_byte(key, now);
    a.received(40);
    assert_eq!(a.route, 0);
    // A transient failure keeps the 40 bytes and continues elsewhere at once.
    let next = r.failed(key, Failure::Transient, after(1)).unwrap();
    assert_eq!(
        next,
        Next {
            wait: Duration::ZERO,
            restart: false
        }
    );
    let b = r.begin(key, 60, after(1)).unwrap();
    assert_eq!(b.route, 1);
    r.first_byte(key, after(1));
    b.received(60);
    // Nobody can be blamed for a mixed chunk, but it must start again.
    assert!(r.mismatch(key, after(2)).unwrap().restart);
    assert_eq!(r.report(after(2)).verified_bytes, 0);
    let c = r.begin(key, 100, after(3)).unwrap();
    r.first_byte(key, after(3));
    c.received(30);
    // From now on a move also restarts it, so the next digest has one owner.
    assert!(r.moved(key, after(4)).unwrap().restart);
    let d = r.begin(key, 100, after(4)).unwrap();
    r.first_byte(key, after(4));
    d.received(100);
    r.verified(key, after(5));
    let report = r.report(after(5));
    assert_eq!(report.verified_bytes, 100);
    assert_eq!(report.routes[d.route].verified_bytes, 100);
}

/// Random networks with connections that ramp up, vary and sometimes trickle: the router
/// must stay near the best single route, whatever the location said.
#[test]
fn random_networks_stay_close_to_the_best_single_route() {
    const CASES: u64 = 48;
    let names = ["weur", "enam", "wnam", "apac", "huggingface"];
    let one = |case: u64| {
        let mut n = 0;
        let mut pick = |lo: f64, hi: f64| {
            n += 1;
            lo + (hi - lo) * random(case, n)
        };
        let routes = names.map(|name| {
            let mut r = net(name, pick(1.5, 60.0)).cap(pick(150.0, 2500.0));
            r.first_byte = pick(0.05, 1.2);
            r
        });
        let rough = case % 2 == 1;
        let sim = Sim {
            link: pick(250.0, 1200.0),
            noise: 0.25,
            vary: if rough { 0.3 } else { 0.0 },
            ramp: if rough { 3.0 } else { 0.0 },
            fresh: if rough { 2.0 } else { 0.0 },
            trickle: if rough { 0.01 } else { 0.0 },
            seed: case + 1,
            start: [None, Some("weur"), Some("apac")][case as usize / 2 % 3],
            routes: routes.to_vec(),
            ..Default::default()
        };
        let clean = Sim {
            trickle: 0.0,
            routes: sim.routes.clone(),
            ..sim
        };
        let best = names.map(|n| clean.alone(n)).into_iter().fold(f64::MAX, f64::min);
        let o = sim.run();
        assert!(o.path().len() <= 3, "{case}: {:?}", o.report.switches);
        assert!(o.trials <= 4 && o.moves <= 100, "{case}: {} {}", o.trials, o.moves);
        (
            o.secs / best,
            format!("{case}: best {best:.0} s, {:.0} s, {:?}", o.secs, o.report),
        )
    };
    let all: Vec<_> = std::thread::scope(|s| {
        let parts: Vec<_> = (0..4)
            .map(|k| s.spawn(move || (k..CASES).step_by(4).map(one).collect::<Vec<_>>()))
            .collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    });
    let mean = all.iter().map(|a| a.0).sum::<f64>() / CASES as f64;
    let worst = all.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    println!(
        "SIMULATION: {CASES} random networks, mean {mean:.2}, worst {:.2} times the best single route",
        worst.0
    );
    assert!(mean < 1.1, "mean {mean}");
    assert!(worst.0 < 1.4, "{} {}", worst.0, worst.1);
}

/// The 1 Gbit host in California that showed the flapping: every route alone reaches 100 to
/// 110 MB/s. The first version of the router switched 4 to 14 times here, 10 on the real host.
fn california(seed: u64) -> Sim {
    Sim {
        link: 117.0,
        ramp: 2.0,
        vary: 0.2,
        fresh: 3.0,
        seed,
        start: Some("wnam"),
        routes: vec![
            net("weur", 15.2),
            net("enam", 14.7),
            net("wnam", 14.6),
            net("apac", 12.0),
            net("huggingface", 14.0),
        ],
        ..Default::default()
    }
}

#[test]
fn a_full_host_link_causes_no_flapping() {
    for seed in 1..=6 {
        let sim = california(seed);
        let o = sim.run();
        assert!(o.path().len() <= 2, "{seed}: {:?}", o.report.switches);
        assert!(o.trials <= 3, "{seed}: {} trials", o.trials);
        assert!(o.moves <= 50, "{seed}: {} moves", o.moves);
        assert_eq!((o.report.trials, o.report.moves), (o.trials as i64, o.moves as i64));
        assert!(o.secs < 1.03 * sim.alone("wnam"), "{seed}: {}", o.secs);
    }
    for (link, conn, seed) in [(250.0, 17.0, 1), (250.0, 17.0, 3), (500.0, 40.0, 3)] {
        let mut sim = Sim {
            link,
            ramp: 4.0,
            vary: 0.4,
            fresh: 3.0,
            seed,
            ..Default::default()
        };
        (sim.routes[0].conn, sim.routes[4].conn) = (conn, conn);
        let o = sim.run();
        assert!(
            o.path().len() <= 2 && o.trials <= 3 && o.moves <= 50,
            "{link}: {:?}",
            o.report
        );
    }
}

#[test]
fn a_degraded_route_is_left_even_on_a_full_host_link() {
    for seed in 1..=4 {
        let mut sim = california(seed);
        sim.routes[2] = net("wnam", 14.6).change(150.0, 1.0, Fault::None);
        let o = sim.run();
        let left = &o.report.switches[0];
        assert!(left.from.starts_with("wnam") && !left.to.contains("wnam"), "{left:?}");
        assert!((150.0..172.0).contains(&left.at_s), "{left:?}");
        assert!(o.path().len() <= 2 && o.trials <= 4, "{:?}", o.report.switches);
        assert!(o.secs < 1.12 * california(seed).run().secs, "{}", o.secs);
    }
}

#[test]
fn equal_routes_with_varying_connections_keep_the_primary() {
    for seed in 1..=6 {
        let o = Sim {
            ramp: 4.0,
            vary: 0.4,
            seed,
            ..Default::default()
        }
        .run();
        assert!(o.path().len() <= 2, "{seed}: {:?}", o.report.switches);
        assert!(o.path().iter().all(|p| p.starts_with("weur")), "{:?}", o.report.switches);
    }
}

#[test]
fn slow_regions_do_not_reject_a_host_that_hugging_face_can_feed() {
    for rough in [0.0, 1.0] {
        let mut sim = Sim {
            floor: 100.0,
            ramp: 3.0 * rough,
            vary: 0.3 * rough,
            ..Default::default()
        };
        for r in &mut sim.routes[..4] {
            r.conn = 2.0;
        }
        sim.routes[4].conn = 12.0;
        let o = sim.run();
        assert_eq!(o.rejected, None);
        assert_eq!(o.path().first(), Some(&"huggingface"));
        assert!(o.secs < sim.alone("huggingface") + 25.0, "{}", o.secs);
        // Too slow on both: the host is given up after the second measurement.
        sim.routes[4].conn = 2.5;
        let o = sim.run();
        let reason = o.rejected.unwrap();
        assert!(reason.starts_with("host: download too slow"), "{reason}");
        assert!(reason.contains("from huggingface (min 100)"), "{reason}");
        assert!((30.0..32.0).contains(&o.secs), "{}", o.secs);
        // Hugging Face does not work at all.
        sim.routes[4].fault = Fault::Refuse;
        let o = sim.run();
        assert!(o.rejected.is_some() && o.secs < 32.0, "{}", o.secs);
    }
    // A fast host is measured once and left alone.
    let o = Sim {
        floor: 100.0,
        ..Default::default()
    }
    .run();
    assert!(o.rejected.is_none() && o.path().is_empty());
}

#[test]
fn slow_but_living_regions_lose_to_hugging_face_without_a_host_check() {
    let mut sim = Sim::default();
    for r in &mut sim.routes[..4] {
        r.conn = 1.0;
    }
    let o = sim.run();
    assert_eq!(o.path(), ["huggingface"], "{:?}", o.report.switches);
    assert!(o.secs < sim.alone("huggingface") + 25.0, "{}", o.secs);
}

#[test]
fn trickling_connections_never_hold_up_the_download() {
    for seed in 1..=6 {
        // No budget at all for other moves: rescues must not depend on it.
        for max_moves in [0, 4] {
            let sim = Sim {
                trickle: 0.01,
                ramp: 2.0,
                vary: 0.2,
                seed,
                ..Default::default()
            };
            let clean = Sim {
                trickle: 0.0,
                routes: sim.routes.clone(),
                ..sim
            };
            let policy = Policy {
                max_moves,
                ..Default::default()
            };
            let (o, c) = (sim.with(policy), clean.with(policy));
            assert!(o.secs < c.secs + 15.0, "{seed}: {} {}", o.secs, c.secs);
        }
    }
}

#[test]
fn one_refused_bucket_costs_only_that_route() {
    let mut sim = Sim::default();
    sim.routes[1].fault = Fault::Denied;
    let o = sim.run();
    let dropped = |o: &Outcome| o.report.routes.iter().filter(|r| !r.dropped.is_empty()).count();
    assert_eq!(dropped(&o), 1);
    assert!(o.stats("wnam").verified_bytes > 0 && o.share("weur") > 0.7, "{:?}", o.report);
    // All tokens dead: a quick refusal per region, then Hugging Face alone.
    for r in &mut sim.routes[..4] {
        r.fault = Fault::Denied;
    }
    let o = sim.run();
    assert_eq!((dropped(&o), o.share("huggingface")), (4, 1.0));
    assert!(o.secs < sim.alone("huggingface") + 3.0, "{}", o.secs);
}

/// A router driven by hand: streams get a fixed speed in MB/s.
struct Hand {
    r: Router,
    now: Instant,
    leases: HashMap<Key, Lease>,
}
impl Hand {
    fn new(names: &[&str], chunks: usize) -> Self {
        let specs = names
            .iter()
            .map(|n| RouteSpec {
                name: (*n).into(),
                private: *n != "huggingface",
                keep: *n == "huggingface",
            })
            .collect();
        let now = Instant::now();
        let total = (chunks, chunks as u64 * CHUNK as u64);
        let policy = Policy {
            probe_chunks: 0,
            ..Default::default()
        };
        Self {
            r: Router::new(policy, specs, Some(names[0]), String::new(), total, now),
            now,
            leases: HashMap::new(),
        }
    }
    fn open(&mut self, n: i64) -> usize {
        let left = CHUNK as u64 - self.kept(n);
        let lease = self.r.begin((0, n), left, self.now).unwrap();
        self.r.first_byte((0, n), self.now);
        let route = lease.route;
        self.leases.insert((0, n), lease);
        route
    }
    fn kept(&self, n: i64) -> u64 {
        let chunk = self.r.chunks.get(&(0, n));
        chunk.map_or(0, |c| c.segments.iter().map(|s| s.bytes).sum())
    }
    fn flow(&mut self, secs: f64, speeds: &[(i64, f64)]) {
        for _ in 0..(secs * 2.0) as usize {
            self.now += Duration::from_millis(500);
            for (n, speed) in speeds {
                let lease = &self.leases[&(0, *n)];
                if !lease.stop.is_cancelled() {
                    lease.received((speed * 0.5e6) as u64);
                }
            }
            self.r.tick(self.now);
        }
    }
    fn stopped(&self, n: i64) -> bool {
        self.leases[&(0, n)].stop.is_cancelled()
    }
    /// Gives a route a verified speed of about 17 MB/s.
    fn verify(&mut self, n: i64) {
        self.open(n);
        self.flow(16.0, &[(n, CHUNK / 16e6)]);
        self.r.verified((0, n), self.now);
    }
}

#[test]
fn a_trickling_stream_is_rescued_again_and_again() {
    let mut h = Hand::new(&["weur"], 20);
    (0..4).for_each(|n| _ = h.open(n));
    // Its budget for other moves is used up.
    h.r.chunks.get_mut(&(0, 0)).unwrap().moves = 99;
    for round in 0..7 {
        h.flow(5.5, &[(0, 0.1), (1, 5.0), (2, 5.0), (3, 5.0)]);
        assert!(h.stopped(0), "round {round}");
        assert!(!h.r.moved((0, 0), h.now).unwrap().restart);
        h.open(0);
    }
    assert!(!h.stopped(1) && !h.stopped(2) && !h.stopped(3));
}

#[test]
fn a_chunk_that_stays_slow_after_two_new_connections_takes_another_route() {
    let mut h = Hand::new(&["weur", "huggingface"], 20);
    (0..4).for_each(|n| _ = h.open(n));
    h.r.routes[1].rate = Some(5e6);
    let mut routes = vec![];
    for _ in 0..3 {
        h.flow(5.5, &[(0, 0.1), (1, 5.0), (2, 5.0), (3, 5.0)]);
        h.r.moved((0, 0), h.now).unwrap();
        routes.push(h.open(0));
    }
    assert_eq!(routes, [0, 0, 1]);
}

#[test]
fn the_last_stream_is_not_its_own_yardstick() {
    let mut h = Hand::new(&["huggingface"], 2);
    h.verify(0);
    h.open(1);
    h.flow(5.5, &[(1, 0.1)]);
    assert!(h.stopped(1));
}

#[test]
fn a_stream_does_not_trickle_on_because_all_others_do_too() {
    let mut h = Hand::new(&["huggingface"], 20);
    h.verify(0);
    (1..5).for_each(|n| _ = h.open(n));
    let all = [(1, 0.1), (2, 0.1), (3, 0.1), (4, 0.1)];
    h.flow(11.0, &all);
    assert!(!h.stopped(1), "a short common dip is no reason");
    h.flow(5.0, &all);
    assert!(h.stopped(1) && h.stopped(4));
    // Without any verified speed the absolute limit applies.
    let mut h = Hand::new(&["huggingface"], 2);
    h.open(0);
    h.flow(16.0, &[(0, 0.1)]);
    assert!(h.stopped(0));
}

/// Runs a trial of Hugging Face as a second route and returns how many of its four streams
/// were taken back at the end.
fn taken_back_after_a_trial(primary: f64, second: f64) -> usize {
    let mut h = Hand::new(&["weur", "huggingface"], 100);
    h.verify(0);
    let all: Vec<i64> = (1..9).collect();
    all.iter().for_each(|&n| _ = h.open(n));
    let steady: Vec<_> = all.iter().map(|&n| (n, 10.0)).collect();
    h.flow(6.0, &steady);
    h.r.routes[1].rate = Some(10e6);
    h.r.routes[1].samples = 2;
    h.flow(0.5, &steady);
    assert_eq!(h.r.trials, 1);
    let moved: Vec<i64> = all.iter().copied().filter(|&n| h.stopped(n)).collect();
    assert_eq!(moved.len(), 4);
    for &n in &moved {
        h.r.moved((0, n), h.now).unwrap();
        assert_eq!(h.open(n), 1);
    }
    let speed = |n: i64| if moved.contains(&n) { second } else { primary };
    while matches!(h.r.mode, Mode::Trial(_)) {
        h.flow(0.5, &all.iter().map(|&n| (n, speed(n))).collect::<Vec<_>>());
    }
    assert!(matches!(h.r.mode, Mode::Solo) && h.r.quiet != Quiet::No);
    moved.iter().filter(|&&n| h.stopped(n)).count()
}

#[test]
fn streams_of_a_useless_trial_stay_unless_they_cost_speed() {
    // The total did not move, 80 MB/s before and after.
    assert_eq!(taken_back_after_a_trial(12.0, 8.0), 0);
    // It fell to 60: they are twice as fast on the primary.
    assert_eq!(taken_back_after_a_trial(10.0, 5.0), 4);
}

#[test]
fn on_a_full_host_a_slow_stream_moves_only_if_it_would_outlast_the_rest() {
    for (chunks, moves) in [(100, false), (6, true)] {
        let mut h = Hand::new(&["weur"], chunks);
        h.verify(0);
        (1..6).for_each(|n| _ = h.open(n));
        h.r.quiet = Quiet::HostLimit;
        h.flow(5.5, &[(1, 2.0), (2, 8.0), (3, 8.0), (4, 8.0), (5, 8.0)]);
        assert_eq!(h.stopped(1), moves, "{chunks} chunks");
        assert!(!h.stopped(2));
    }
}

#[test]
fn the_last_chunks_only_move_for_a_large_gain() {
    let mut h = Hand::new(&["weur", "huggingface"], 2);
    h.verify(0);
    h.r.routes[1].rate = Some(17e6);
    h.r.routes[1].samples = 5;
    h.open(1);
    // One slow measurement, and half of the usual speed for the rest of the chunk.
    h.flow(5.5, &[(1, 8.0)]);
    h.flow(15.0, &[(1, 8.0)]);
    assert!(!h.stopped(1));
}

#[test]
fn a_chunk_that_needs_one_route_moves_only_when_it_is_nearly_dead() {
    let mut h = Hand::new(&["weur", "huggingface"], 20);
    h.verify(0);
    h.r.routes[1].rate = Some(17e6);
    (1..5).for_each(|n| _ = h.open(n));
    h.r.chunks.get_mut(&(0, 1)).unwrap().single = true;
    h.flow(12.0, &[(1, 17.0), (2, 17.0), (3, 17.0), (4, 17.0)]);
    // Trials, drains and the host check leave it alone.
    for rule in [Rule::Trial, Rule::Drain, Rule::TestDone, Rule::HostCheck] {
        assert!(!h.r.hand_over((0, 1), 1, rule, 9.0));
        assert!(h.r.hand_over((0, 2), 1, rule, 9.0));
    }
    h.r.moved((0, 2), h.now).unwrap();
    // 64 MB are left. At a seventh of the speed that still beats starting again.
    h.flow(10.0, &[(1, 2.5), (3, 17.0), (4, 17.0)]);
    assert!(!h.stopped(1));
    h.flow(10.0, &[(1, 0.1), (3, 17.0), (4, 17.0)]);
    assert!(h.stopped(1));
    assert!(h.r.moved((0, 1), h.now).unwrap().restart);
}

#[test]
fn hugging_face_gets_another_chance_when_the_last_region_is_dropped() {
    // Hugging Face answered 403 for this chunk once. Then the only region fails.
    let excluded = |region_fails: &dyn Fn(&mut Hand)| {
        let mut h = Hand::new(&["weur", "huggingface"], 20);
        assert_eq!(h.open(0), 0);
        h.r.failed((0, 0), Failure::Transient, h.now).unwrap();
        assert_eq!(h.open(0), 1);
        let next = h.r.failed((0, 0), Failure::Missing, h.now).unwrap();
        assert!(!next.wait.is_zero());
        region_fails(&mut h);
        h
    };
    // While the chunk waits for its next round:
    let mut h = excluded(&|h| {
        assert_eq!(h.open(1), 0);
        h.r.failed((0, 1), Failure::Denied, h.now).unwrap();
    });
    assert_eq!(h.open(0), 1);
    // While the region is sending it: wait a little, then ask Hugging Face again.
    let mut h = excluded(&|h| {
        assert_eq!(h.open(0), 0);
        for n in 1..4 {
            h.open(n);
        }
        for n in 1..4 {
            h.r.mismatch((0, n), h.now).unwrap();
        }
        assert!(h.stopped(0), "the region was dropped for wrong digests");
    });
    let next = h.r.moved((0, 0), h.now).unwrap();
    assert!(next.restart && !next.wait.is_zero(), "{next:?}");
    assert_eq!(h.open(0), 1);
}

/// `cargo test -p icepick-agent --lib simulation_table -- --ignored --nocapture`
#[test]
#[ignore = "prints the simulated comparison"]
fn simulation_table() {
    let base = Sim::default;
    let edit = |f: &dyn Fn(&mut Sim)| {
        let mut s = base();
        f(&mut s);
        s
    };
    println!("SIMULATION: 136 x 256 MiB, 32 connections. Seconds.");
    println!(
        "{:<44} {:>7} {:>7} {:>7} {:>7} {:>7}  route changes",
        "scenario", "hf only", "start", "routed", "trials", "moves"
    );
    for (name, sim) in [
        ("near region 2x faster than HF", edit(&|s| s.routes[0].conn = 34.0)),
        ("near region equal to HF", base()),
        ("HF 2x faster than the near region", edit(&|s| s.routes[0].conn = 8.5)),
        (
            "wrong location (apac), weur 2x HF",
            edit(&|s| {
                s.start = Some("apac");
                s.routes[0].conn = 34.0;
            }),
        ),
        (
            "no location, weur 2x HF",
            edit(&|s| {
                s.start = None;
                s.routes[0].conn = 34.0;
            }),
        ),
        (
            "both limited to 500 MB/s per route",
            edit(&|s| {
                s.routes[0].cap = 500.0;
                s.routes[4].cap = 500.0;
            }),
        ),
        ("host link 500 MB/s", edit(&|s| s.link = 500.0)),
        (
            "near region drops to 10% after 20 s",
            edit(&|s| {
                s.routes[0] = net("weur", 34.0).change(20.0, 3.4, Fault::None);
            }),
        ),
        (
            "all regions dead",
            edit(&|s| {
                s.start = None;
                s.routes[..4].iter_mut().for_each(|r| r.fault = Fault::Silent);
            }),
        ),
        ("one bucket answers 403", edit(&|s| s.routes[1].fault = Fault::Denied)),
        (
            "regions 2, HF 12 MB/s, host check 100",
            edit(&|s| {
                s.floor = 100.0;
                s.routes[..4].iter_mut().for_each(|r| r.conn = 2.0);
                s.routes[4].conn = 12.0;
            }),
        ),
        (
            "equal routes, connections ramp up and vary",
            edit(&|s| (s.ramp, s.vary) = (4.0, 0.4)),
        ),
        (
            "the same, 1% of connections trickle",
            edit(&|s| (s.ramp, s.vary, s.trickle) = (4.0, 0.4, 0.01)),
        ),
        ("1 Gbit host in California", california(1)),
        ("the same, primary degrades after 150 s", {
            let mut s = california(1);
            s.routes[2] = net("wnam", 14.6).change(150.0, 1.0, Fault::None);
            s
        }),
    ] {
        let o = sim.run();
        assert_eq!(o.rejected, None);
        // The host check would reject the slow start route.
        let start = match sim.start {
            Some(n) if sim.floor == 0.0 => format!("{:.0}", sim.alone(n)),
            _ => "-".into(),
        };
        println!(
            "{name:<44} {:>7.0} {start:>7} {:>7.0} {:>7} {:>7}",
            sim.alone("huggingface"),
            o.secs,
            o.trials,
            o.moves
        );
        for s in &o.report.switches {
            println!("    {:>5.1} s  {}: {}", s.at_s, s.to, s.reason);
        }
    }
}
