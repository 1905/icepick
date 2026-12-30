//! Chooses the download route for every model chunk.
//!
//! Level 1: the host's location picks the primary route, which gets most of the first
//! requests at once. Level 2: a few real chunks on every other route confirm or correct
//! that. A route needs verified chunks before it can take over, and a change of primary
//! first runs as a short trial with half of the connections. Only the total speed decides
//! the trial: on a full host link new connections push old ones aside, so the route that
//! was opened last always looks faster per connection.
//!
//! This is a state machine without I/O. Callers pass the time in, so tests can simulate
//! a whole download.
use crate::{Error, Result, download::MAX_RESUMES, pod::SlowGate};
use icepick_proto::{DownloadRoutes, RouteStats, RouteSwitch};
use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

fn seconds<S: serde::Serializer>(d: &Duration, s: S) -> std::result::Result<S::Ok, S::Error> {
    s.serialize_f64(d.as_secs_f64())
}
/// Tuning constants. The defaults come from a simulation that was fitted to one real host
/// with a 1 Gbit link. Check them with `icepick-agent bench-sources` on faster hosts.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Policy {
    /// Chunks that each non-primary route gets as a test at the start.
    pub probe_chunks: usize,
    /// Largest fraction of all started chunks that may be tests.
    pub probe_share: f64,
    /// Verified chunks before a route's speed counts. One sample is too noisy.
    pub min_samples: u32,
    /// A challenger must be this many times faster per connection to become primary.
    pub switch_margin: f64,
    /// A trial changes the routes only if the total speed grows by this factor. On a full
    /// host link the speed per connection says nothing: new connections push old ones aside.
    pub total_gain: f64,
    /// Fraction of the connections a challenger gets during a trial, and a second route keeps.
    pub trial_share: f64,
    /// A route slower than this fraction of the primary is not worth a trial as a second route.
    pub add_ratio: f64,
    /// Start of a trial that is not measured: new connections are still speeding up.
    #[serde(serialize_with = "seconds")]
    pub settle: Duration,
    /// Measured part of a trial.
    #[serde(serialize_with = "seconds")]
    pub trial: Duration,
    /// Wait before a replaced route can have another trial, or before a failing one is used again.
    #[serde(serialize_with = "seconds")]
    pub cooldown: Duration,
    /// No trials for this time after one that did not raise the total.
    #[serde(serialize_with = "seconds")]
    pub trial_pause: Duration,
    /// When the total stays below this fraction of its normal value, trials start at once.
    pub degraded: f64,
    /// No trial of a second route when the download would finish sooner than this.
    #[serde(serialize_with = "seconds")]
    pub min_remaining: Duration,
    /// Window for live speeds.
    #[serde(serialize_with = "seconds")]
    pub rate_window: Duration,
    /// A stream's own speed is judged over this time. It also bounds the cost of a slow test.
    /// A stream that is `slow_factor` times too slow can always move, however often.
    #[serde(serialize_with = "seconds")]
    pub slow_after: Duration,
    /// Move a stream when that finishes its chunk this many times sooner.
    pub slow_factor: f64,
    /// A stream slower than this, in MB/s, is stuck even if nothing else is known.
    pub min_stream: f64,
    /// Move a stream after this many slow measurements even if all others are slow too.
    pub stuck_after: u32,
    /// Assumed cost of opening a new connection.
    #[serde(serialize_with = "seconds")]
    pub setup: Duration,
    /// A stream without a first byte after this time is moved and counts as a failure.
    #[serde(serialize_with = "seconds")]
    pub first_byte_limit: Duration,
    /// Most moves of one chunk for trials and other optimizations. Rescues do not count.
    pub max_moves: u32,
    /// Consecutive failures before a route rests for `cooldown`.
    pub unhealthy_after: u32,
    /// Wrong or missing chunks before a region or a user's chunk store is dropped for good.
    pub max_bad_chunks: u32,
    /// Wait after every route failed a chunk; doubled, tripled and so on in later rounds.
    #[serde(serialize_with = "seconds")]
    pub retry: Duration,
    /// How often the caller runs `tick`.
    #[serde(serialize_with = "seconds")]
    pub tick: Duration,
}
impl Default for Policy {
    fn default() -> Self {
        let s = Duration::from_secs;
        Self {
            probe_chunks: 2,
            probe_share: 0.25,
            min_samples: 2,
            switch_margin: 1.25,
            total_gain: 1.10,
            trial_share: 0.5,
            add_ratio: 0.5,
            settle: s(2),
            trial: s(3),
            cooldown: s(10),
            trial_pause: s(60),
            degraded: 0.75,
            min_remaining: s(15),
            rate_window: s(3),
            slow_after: s(5),
            slow_factor: 3.0,
            min_stream: 0.3,
            stuck_after: 3,
            setup: s(1),
            first_byte_limit: s(5),
            max_moves: 4,
            unhealthy_after: 3,
            max_bad_chunks: 3,
            retry: s(1),
            tick: Duration::from_millis(500),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RouteSpec {
    pub name: String,
    /// Uses its own temporary credentials. One rejection drops this route.
    pub private: bool,
    /// Never dropped for good. True for Hugging Face, which must be able to finish alone.
    pub keep: bool,
}
/// File index and first byte of the chunk.
pub type Key = (usize, i64);

/// Permission to read one chunk, or the rest of it, from one route.
pub struct Lease {
    pub route: usize,
    /// Cancelled when the router moves this stream. Bytes already read stay valid.
    pub stop: CancellationToken,
    bytes: Arc<AtomicU64>,
    route_bytes: Arc<AtomicU64>,
}
impl Lease {
    pub fn received(&self, n: u64) {
        self.bytes.fetch_add(n, Ordering::Relaxed);
        self.route_bytes.fetch_add(n, Ordering::Relaxed);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    /// Expired or rejected credentials.
    Denied,
    /// This route cannot supply this chunk.
    Missing,
    /// Worth another try.
    Transient,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Next {
    /// Zero: another route can start now.
    pub wait: Duration,
    /// Throw away the bytes on disk and start the chunk again.
    pub restart: bool,
}

#[derive(Default)]
struct Route {
    name: String,
    private: bool,
    keep: bool,
    received: Arc<AtomicU64>,
    /// Open streams, and those past their first byte.
    active: usize,
    flowing: usize,
    /// Sum over streams of the time since their first byte.
    stream_secs: f64,
    begun: usize,
    probes: usize,
    /// Verified bytes per second and connection.
    rate: Option<f64>,
    samples: u32,
    failures_in_row: u32,
    rests: u32,
    rest_until: Option<Instant>,
    trial_after: Option<Instant>,
    bad_chunks: u32,
    dropped: String,
    first_byte_ms: Vec<i64>,
    verified_bytes: u64,
    verified_secs: f64,
    verified_chunks: i64,
    failures: i64,
    slow_moves: i64,
}
struct Stream {
    route: usize,
    /// A test of a route that is not in use.
    probe: bool,
    /// Bytes missing when this stream started.
    left: u64,
    begun: Instant,
    first: Option<Instant>,
    /// Where the current speed measurement of this stream started.
    mark: (Instant, u64),
    /// Slow measurements in a row, compared with verified speeds.
    slow: u32,
    bytes: Arc<AtomicU64>,
    stop: CancellationToken,
}
struct Segment {
    route: usize,
    bytes: u64,
    secs: f64,
}
#[derive(Default)]
struct Chunk {
    size: u64,
    /// Routes that cannot supply this chunk, and routes that failed in this round. Bit sets.
    excluded: u32,
    tried: u32,
    rounds: u32,
    /// Moves that only save time, and moves that save the chunk.
    moves: u32,
    rescues: u32,
    /// Route for the next segment, set when a stream is moved.
    prefer: Option<usize>,
    segments: Vec<Segment>,
    /// A chunk assembled from several routes failed its digest. Take it from one route only.
    single: bool,
}
#[derive(Clone)]
struct Sample {
    at: Instant,
    /// Received bytes and stream seconds per route.
    routes: Vec<(u64, f64)>,
}
/// Why a stream was taken away. The first three are rescues.
#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// No first byte.
    Silent,
    /// Much slower than the other streams.
    Slow,
    /// Much slower than verified speeds for a long time, while others are slow too.
    Stuck,
    /// A test has seen enough of a slower route.
    TestDone,
    Trial,
    /// Its route was replaced.
    Drain,
    HostCheck,
}
impl Rule {
    fn name(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::Slow => "slow",
            Self::Stuck => "stuck",
            Self::TestDone => "test done",
            Self::Trial => "trial",
            Self::Drain => "drain",
            Self::HostCheck => "host check",
        }
    }
    fn rescue(self) -> bool {
        matches!(self, Self::Silent | Self::Slow | Self::Stuck)
    }
}
/// Whether trials make sense now.
#[derive(Clone, Copy, PartialEq)]
enum Quiet {
    No,
    /// The last trial did not raise the total.
    Until(Instant),
    /// The other route was faster per connection, yet the total stayed the same: the host is
    /// full. Speeds per connection mean nothing until the total itself drops.
    HostLimit,
}
struct Trial {
    route: usize,
    /// Total speed before the trial.
    before: f64,
    since: Instant,
    base: Option<Sample>,
}
#[derive(Default)]
struct Verdict {
    go: Option<(usize, Rule, f64)>,
    /// Slower than verified speeds allow.
    stuck: bool,
}
enum Mode {
    /// No location and no measurement yet: spread chunks evenly.
    Spread,
    Solo,
    Trial(Trial),
    /// The primary and a second route that raised the total, and the total they reached.
    Pair(usize, f64),
}

pub struct Router {
    policy: Policy,
    routes: Vec<Route>,
    primary: Option<usize>,
    mode: Mode,
    streams: HashMap<Key, Stream>,
    chunks: HashMap<Key, Chunk>,
    waiting: usize,
    total: u64,
    discarded: u64,
    samples: VecDeque<Sample>,
    /// Best total speed since the routes in use last changed, and since when it is far below.
    normal: f64,
    low_since: Option<Instant>,
    quiet: Quiet,
    /// The host check measures the last resort alone until then.
    hold: Option<Instant>,
    moves: i64,
    trials: i64,
    /// A second route was already tried with this primary.
    added: bool,
    /// Last change of the routes in use. Speeds need time to settle after it.
    changed: Instant,
    started: Instant,
    accrued: Instant,
    start: (String, String),
    switches: Vec<RouteSwitch>,
}

/// A part smaller than this fraction of its chunk is no speed sample.
const MIN_PART: u64 = 8;

const fn bit(route: usize) -> u32 {
    1 << route
}
fn mb(rate: f64) -> f64 {
    rate / 1e6
}

impl Router {
    /// `chunks` and `total` describe the whole download, all files together.
    pub fn new(
        policy: Policy,
        specs: Vec<RouteSpec>,
        start: Option<&str>,
        reason: String,
        (chunks, total): (usize, u64),
        now: Instant,
    ) -> Self {
        assert!((1..=32).contains(&specs.len()), "route count");
        let primary = start.and_then(|name| specs.iter().position(|s| s.name == name));
        let routes: Vec<_> = specs
            .into_iter()
            .map(|s| Route {
                name: s.name,
                private: s.private,
                keep: s.keep,
                ..Default::default()
            })
            .collect();
        let name = primary.map_or(String::new(), |p| routes[p].name.clone());
        tracing::info!(
            service = "icepick-agent",
            route = if name.is_empty() { "none" } else { &name },
            reason,
            routes = %routes.iter().map(|r| r.name.as_str()).collect::<Vec<_>>().join(","),
            "download start route"
        );
        Self {
            policy,
            routes,
            primary,
            mode: if primary.is_some() { Mode::Solo } else { Mode::Spread },
            streams: HashMap::new(),
            chunks: HashMap::new(),
            waiting: chunks,
            total,
            discarded: 0,
            samples: VecDeque::new(),
            normal: 0.0,
            low_since: None,
            quiet: Quiet::No,
            hold: None,
            moves: 0,
            trials: 0,
            added: false,
            changed: now,
            started: now,
            accrued: now,
            start: (name, reason),
            switches: Vec::new(),
        }
    }

    // ---- one chunk ----

    /// Picks a route for the `left` remaining bytes of a chunk.
    pub fn begin(&mut self, key: Key, left: u64, now: Instant) -> Result<Lease> {
        self.accrue(now);
        if !self.chunks.contains_key(&key) {
            self.waiting = self.waiting.saturating_sub(1);
            let chunk = Chunk {
                size: left,
                ..Default::default()
            };
            self.chunks.insert(key, chunk);
        }
        self.reopen(key);
        let (i, probe) = self
            .pick(key, now)
            .ok_or_else(|| Error::Permanent("no download route can supply a model chunk".into()))?;
        let route = &mut self.routes[i];
        route.active += 1;
        route.begun += 1;
        route.probes += usize::from(probe);
        let (stop, bytes) = (CancellationToken::new(), Arc::new(AtomicU64::new(0)));
        self.streams.insert(
            key,
            Stream {
                route: i,
                probe,
                left,
                begun: now,
                first: None,
                mark: (now, 0),
                slow: 0,
                bytes: bytes.clone(),
                stop: stop.clone(),
            },
        );
        Ok(Lease {
            route: i,
            stop,
            bytes,
            route_bytes: route.received.clone(),
        })
    }
    /// Routes that are not dropped and not excluded for this chunk.
    fn usable(&self, key: Key) -> Vec<usize> {
        let excluded = self.chunks.get(&key).map_or(0, |c| c.excluded);
        (0..self.routes.len())
            .filter(|&i| self.routes[i].dropped.is_empty() && excluded & bit(i) == 0)
            .collect()
    }
    /// The last resort gets another chance when nothing else is left for this chunk.
    /// Returns whether it was needed.
    fn reopen(&mut self, key: Key) -> bool {
        if !self.usable(key).is_empty() {
            return false;
        }
        let kept = (0..self.routes.len()).filter(|&i| self.routes[i].keep);
        let kept: u32 = kept.map(bit).sum();
        self.chunks.entry(key).or_default().excluded &= !kept;
        true
    }
    /// The route for the next stream, and whether it is a test.
    fn pick(&mut self, key: Key, now: Instant) -> Option<(usize, bool)> {
        let usable = self.usable(key);
        let chunk = self.chunks.entry(key).or_default();
        let (tried, prefer) = (chunk.tried, chunk.prefer.take());
        let fresh = chunk.segments.is_empty() && chunk.moves + chunk.rescues == 0 && tried == 0;
        // Healthy routes that did not just fail this chunk, then whatever is left.
        let set = [
            usable
                .iter()
                .copied()
                .filter(|&i| self.healthy(i, now) && tried & bit(i) == 0)
                .collect::<Vec<_>>(),
            usable.iter().copied().filter(|&i| tried & bit(i) == 0).collect(),
            usable,
        ]
        .into_iter()
        .find(|s| !s.is_empty())?;
        if let Some(i) = prefer.filter(|i| set.contains(i)) {
            return Some((i, false));
        }
        let least = |of: &[usize]| {
            of.iter()
                .copied()
                .filter(|i| set.contains(i))
                .min_by_key(|&i| (self.routes[i].active, self.routes[i].begun))
        };
        let second = match &self.mode {
            Mode::Trial(t) => Some(t.route),
            Mode::Pair(j, _) => Some(*j),
            _ => None,
        };
        let Some(p) = self.primary else {
            return least(&set).map(|i| (i, false));
        };
        if let Some(j) = second {
            return least(&[p, j]).or_else(|| self.best(&set)).map(|i| (i, false));
        }
        if fresh
            && !self.holding(now)
            && let Some(i) = self.probe(&set, p)
        {
            return Some((i, true));
        }
        if set.contains(&p) {
            return Some((p, false));
        }
        self.best(&set).map(|i| (i, false))
    }
    fn holding(&self, now: Instant) -> bool {
        self.hold.is_some_and(|t| now < t)
    }
    /// A route that still needs a test chunk, while tests stay under their share.
    fn probe(&self, set: &[usize], primary: usize) -> Option<usize> {
        let (probes, begun) = self.routes.iter().fold((0, 0), |(p, b), r| (p + r.probes, b + r.begun));
        if (probes + 1) as f64 > self.policy.probe_share * (begun + 1) as f64 {
            return None;
        }
        set.iter()
            .copied()
            .filter(|&i| {
                let r = &self.routes[i];
                i != primary && r.probes < self.policy.probe_chunks && r.samples < self.policy.min_samples
            })
            .min_by_key(|&i| self.routes[i].probes)
    }
    /// Verified routes first, then the original files, then routes without a bad chunk,
    /// then speed.
    fn best(&self, set: &[usize]) -> Option<usize> {
        let trust = |i: usize| {
            let r = &self.routes[i];
            let verified = r.rate.is_some();
            (verified, !verified && r.keep, r.bad_chunks == 0)
        };
        set.iter()
            .copied()
            .rev()
            .max_by(|&a, &b| trust(a).cmp(&trust(b)).then(self.speed(a).total_cmp(&self.speed(b))))
    }
    /// Known speed per connection, zero if there is none.
    fn speed(&self, i: usize) -> f64 {
        self.live(i).or(self.routes[i].rate).unwrap_or_default()
    }
    fn healthy(&self, i: usize, now: Instant) -> bool {
        let r = &self.routes[i];
        r.dropped.is_empty() && r.rest_until.is_none_or(|t| t <= now)
    }

    pub fn first_byte(&mut self, key: Key, now: Instant) {
        self.accrue(now);
        if let Some(s) = self.streams.get_mut(&key)
            && s.first.is_none()
        {
            s.first = Some(now);
            s.mark = (now, 0);
            let r = &mut self.routes[s.route];
            r.flowing += 1;
            r.first_byte_ms.push((now - s.begun).as_millis() as i64);
        }
    }
    /// Closes the stream and keeps what it delivered as a segment of the chunk.
    fn close(&mut self, key: Key, now: Instant) -> Option<usize> {
        self.accrue(now);
        let s = self.streams.remove(&key)?;
        let r = &mut self.routes[s.route];
        r.active -= 1;
        let bytes = s.bytes.load(Ordering::Relaxed);
        if let Some(first) = s.first {
            r.flowing -= 1;
            if bytes > 0 {
                let secs = (now - first).as_secs_f64();
                self.chunks.entry(key).or_default().segments.push(Segment {
                    route: s.route,
                    bytes,
                    secs,
                });
            }
        }
        Some(s.route)
    }
    /// The whole chunk matched its digest: every route that supplied a part gets credit.
    pub fn verified(&mut self, key: Key, now: Instant) {
        self.close(key, now);
        let chunk = self.chunks.entry(key).or_default();
        let segments = std::mem::take(&mut chunk.segments);
        let size: u64 = segments.iter().map(|s| s.bytes).sum();
        if let Some(last) = segments.last() {
            self.routes[last.route].verified_chunks += 1;
        }
        for s in segments {
            let r = &mut self.routes[s.route];
            r.verified_bytes += s.bytes;
            r.verified_secs += s.secs;
            r.failures_in_row = 0;
            // The clock starts at the first byte, so connection setup is not in the speed.
            // A short piece says little about it.
            if s.bytes >= size / MIN_PART && s.secs > 0.0 {
                let rate = s.bytes as f64 / s.secs;
                r.rate = Some(r.rate.map_or(rate, |old| (old + rate) / 2.0));
                r.samples += 1;
            }
        }
        self.steer(now);
    }
    /// The chunk is complete but its digest is wrong.
    pub fn mismatch(&mut self, key: Key, now: Instant) -> Result<Next> {
        let last = self.close(key, now);
        let chunk = self.chunks.entry(key).or_default();
        let segments = std::mem::take(&mut chunk.segments);
        let route = segments.first().map(|s| s.route).or(last).unwrap_or(0);
        let mixed = segments.iter().any(|s| s.route != route);
        self.discarded += segments.iter().map(|s| s.bytes).sum::<u64>();
        if mixed {
            // Any of the routes can be at fault. Repeat with one route to find out.
            chunk.single = true;
            for s in &segments {
                self.routes[s.route].failures += 1;
            }
            return self.next(key, true);
        }
        self.routes[route].failures += 1;
        self.bad_chunk(key, route, "wrong digest");
        self.after_failure(key, route, true, now)
    }
    /// The router took the stream away.
    pub fn moved(&mut self, key: Key, now: Instant) -> Result<Next> {
        self.close(key, now);
        let restart = self.restart_if_single(key);
        if self.usable(key).is_empty() {
            return self.next(key, restart);
        }
        Ok(Next {
            wait: Duration::ZERO,
            restart,
        })
    }
    pub fn failed(&mut self, key: Key, failure: Failure, now: Instant) -> Result<Next> {
        let Some(route) = self.close(key, now) else {
            return Err(Error::Permanent("unknown download stream".into()));
        };
        self.routes[route].failures += 1;
        match failure {
            Failure::Denied if self.routes[route].private => {
                // Only this route: a refusal can concern one bucket. If all tokens are dead,
                // each region costs one quick refusal.
                let r = &mut self.routes[route];
                if r.dropped.is_empty() {
                    r.dropped = "credentials expired or rejected".into();
                    tracing::warn!(
                        service = "icepick-agent",
                        route = r.name,
                        "R2 credentials expired or rejected, route dropped"
                    );
                }
            }
            Failure::Denied | Failure::Missing => self.bad_chunk(key, route, "chunk not available"),
            Failure::Transient => self.unreliable(route, now),
        }
        let restart = self.restart_if_single(key);
        self.after_failure(key, route, restart, now)
    }
    fn restart_if_single(&mut self, key: Key) -> bool {
        let chunk = self.chunks.entry(key).or_default();
        if !chunk.single {
            return false;
        }
        self.discarded += chunk.segments.drain(..).map(|s| s.bytes).sum::<u64>();
        true
    }
    fn unreliable(&mut self, route: usize, now: Instant) {
        let r = &mut self.routes[route];
        r.failures_in_row += 1;
        if r.failures_in_row >= self.policy.unhealthy_after {
            let rest = self.policy.cooldown * (1 << r.rests.min(3));
            r.rests += 1;
            // One more failure after the rest is enough for the next one.
            r.failures_in_row = self.policy.unhealthy_after - 1;
            r.rest_until = Some(now + rest);
            tracing::warn!(
                service = "icepick-agent",
                route = r.name,
                rest_s = rest.as_secs_f64(),
                "download route keeps failing, resting it"
            );
        }
    }
    fn bad_chunk(&mut self, key: Key, route: usize, why: &str) {
        self.chunks.entry(key).or_default().excluded |= bit(route);
        let r = &mut self.routes[route];
        r.bad_chunks += 1;
        if !r.keep && r.bad_chunks >= self.policy.max_bad_chunks && r.dropped.is_empty() {
            r.dropped = format!("{why} {} times", r.bad_chunks);
            // Do not finish or build on anything else this route is sending.
            for (key, s) in self.streams.iter().filter(|(_, s)| s.route == route) {
                self.chunks.entry(*key).or_default().single = true;
                s.stop.cancel();
            }
        }
        let r = &self.routes[route];
        tracing::warn!(
            service = "icepick-agent",
            route = r.name,
            file = key.0,
            offset = key.1,
            dropped = !r.dropped.is_empty(),
            "download route: {why}"
        );
    }
    fn after_failure(&mut self, key: Key, route: usize, restart: bool, now: Instant) -> Result<Next> {
        self.steer(now);
        let chunk = self.chunks.entry(key).or_default();
        chunk.tried |= bit(route);
        let (excluded, tried) = (chunk.excluded, chunk.tried);
        let elsewhere = (0..self.routes.len()).any(|i| self.healthy(i, now) && (excluded | tried) & bit(i) == 0);
        if elsewhere {
            return Ok(Next {
                wait: Duration::ZERO,
                restart,
            });
        }
        self.next(key, restart)
    }
    /// Every route failed this chunk once: wait, then start another round.
    fn next(&mut self, key: Key, restart: bool) -> Result<Next> {
        let chunk = self.chunks.entry(key).or_default();
        chunk.rounds += 1;
        chunk.tried = 0;
        let rounds = chunk.rounds;
        if rounds as usize > MAX_RESUMES {
            return Err(Error::msg(format!(
                "chunk at {}: every route failed {MAX_RESUMES} times",
                key.1
            )));
        }
        self.reopen(key);
        Ok(Next {
            wait: self.policy.retry * rounds,
            restart,
        })
    }

    // ---- the whole download ----

    fn accrue(&mut self, now: Instant) {
        let dt = now.saturating_duration_since(self.accrued).as_secs_f64();
        for r in &mut self.routes {
            r.stream_secs += r.flowing as f64 * dt;
        }
        self.accrued = self.accrued.max(now);
    }
    fn sample(&self, now: Instant) -> Sample {
        Sample {
            at: now,
            routes: self
                .routes
                .iter()
                .map(|r| (r.received.load(Ordering::Relaxed), r.stream_secs))
                .collect(),
        }
    }
    /// Speed per connection of a route between two samples. Needs enough stream time.
    fn between(&self, a: &Sample, b: &Sample, i: usize) -> Option<f64> {
        let secs = b.routes[i].1 - a.routes[i].1;
        (secs >= self.policy.rate_window.as_secs_f64() / 3.0).then(|| (b.routes[i].0 - a.routes[i].0) as f64 / secs)
    }
    fn live(&self, i: usize) -> Option<f64> {
        self.between(self.samples.front()?, self.samples.back()?, i)
    }
    /// Received bytes per second over all routes.
    fn total_speed(a: &Sample, b: &Sample) -> f64 {
        let sum = |s: &Sample| s.routes.iter().map(|r| r.0).sum::<u64>();
        (sum(b) - sum(a)) as f64 / (b.at - a.at).as_secs_f64().max(1e-9)
    }
    fn live_total(&self) -> f64 {
        match (self.samples.front(), self.samples.back()) {
            (Some(a), Some(b)) if b.at > a.at => Self::total_speed(a, b),
            _ => 0.0,
        }
    }
    fn time_left(&self) -> f64 {
        let received: u64 = self.routes.iter().map(|r| r.received.load(Ordering::Relaxed)).sum();
        let left = (self.total + self.discarded).saturating_sub(received);
        left as f64 / self.live_total().max(1.0)
    }
    /// Run every `policy.tick`: measures, moves slow streams and adjusts the routes.
    pub fn tick(&mut self, now: Instant) {
        self.accrue(now);
        self.samples.push_back(self.sample(now));
        while self.samples.get(1).is_some_and(|s| now - s.at >= self.policy.rate_window) {
            self.samples.pop_front();
        }
        self.watch_total(now);
        self.move_slow_streams(now);
        self.steer(now);
    }
    fn watch_total(&mut self, now: Instant) {
        let total = self.live_total();
        if matches!(self.mode, Mode::Trial(_)) {
            self.low_since = None;
            return;
        }
        if self.steady(now) {
            self.normal = self.normal.max(total);
        }
        let low = total < self.policy.degraded * self.normal;
        self.low_since = low.then(|| self.low_since.unwrap_or(now));
    }
    /// The current speeds belong to the current routes.
    fn steady(&self, now: Instant) -> bool {
        now - self.changed >= self.policy.settle + self.policy.rate_window
    }
    /// Chunks often end together, so a short dip of the total means nothing.
    fn degraded(&self, now: Instant) -> bool {
        self.low_since.is_some_and(|t| now - t >= self.policy.rate_window)
    }

    /// Takes a stream away from its route. Its bytes so far are kept, except in a chunk that
    /// needs a single route: that one only moves to be rescued.
    fn hand_over(&mut self, key: Key, to: usize, rule: Rule, factor: f64) -> bool {
        let max = self.policy.max_moves;
        let chunk = self.chunks.entry(key).or_default();
        if rule.rescue() {
            chunk.rescues += 1;
        } else if chunk.single || (rule != Rule::HostCheck && chunk.moves >= max) {
            return false;
        } else {
            chunk.moves += 1;
        }
        chunk.prefer = Some(to);
        let s = &self.streams[&key];
        s.stop.cancel();
        self.moves += 1;
        let from = s.route;
        if rule.rescue() || rule == Rule::TestDone {
            self.routes[from].slow_moves += 1;
        }
        tracing::info!(
            service = "icepick-agent",
            rule = rule.name(),
            factor = (factor * 100.0).round() / 100.0,
            file = key.0,
            offset = key.1,
            from = self.routes[from].name,
            to = self.routes[to].name,
            "chunk moved"
        );
        true
    }
    /// Usual speed of a stream on this route: live if at least two streams show it, so that a
    /// lone trickling stream is not its own yardstick, else the verified speed.
    fn usual(&self, i: usize) -> Option<f64> {
        let (a, b) = (self.samples.front()?, self.samples.back()?);
        let secs = b.routes[i].1 - a.routes[i].1;
        if secs >= 1.5 * self.policy.rate_window.as_secs_f64() {
            return Some((b.routes[i].0 - a.routes[i].0) as f64 / secs);
        }
        self.routes[i].rate
    }
    fn move_slow_streams(&mut self, now: Instant) {
        let mut keys: Vec<Key> = self.streams.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            let s = &self.streams[&key];
            if s.stop.is_cancelled() {
                continue;
            }
            let route = s.route;
            if s.first.is_none() {
                // Nothing is lost here, so any route that is not silent itself will do.
                let waited = (now - s.begun).as_secs_f64() / self.policy.first_byte_limit.as_secs_f64();
                let mut others = self.usable(key);
                others.retain(|&i| i != route && self.healthy(i, now));
                if waited >= 1.0
                    && let Some(to) = self.best(&others)
                {
                    self.hand_over(key, to, Rule::Silent, waited);
                    self.routes[route].failures += 1;
                    self.unreliable(route, now);
                }
                continue;
            }
            if now - s.mark.0 < self.policy.slow_after {
                continue;
            }
            let found = self.judge_stream(key, now);
            let s = self.streams.get_mut(&key).expect("listed stream");
            s.mark = (now, s.bytes.load(Ordering::Relaxed));
            s.slow = if found.stuck { s.slow + 1 } else { 0 };
            if let Some((to, rule, factor)) = found.go {
                self.hand_over(key, to, rule, factor);
            }
        }
    }
    /// Compares the time a stream still needs with the time after a move.
    fn judge_stream(&self, key: Key, now: Instant) -> Verdict {
        let (s, chunk) = (&self.streams[&key], &self.chunks[&key]);
        let route = s.route;
        let bytes = s.bytes.load(Ordering::Relaxed);
        let speed = (bytes - s.mark.1) as f64 / (now - s.mark.0).as_secs_f64();
        let left = s.left.saturating_sub(bytes) as f64;
        // A chunk that needs a single route starts again after a move.
        let work = if chunk.single { chunk.size as f64 } else { left };
        let setup = self.policy.setup.as_secs_f64();
        let ratio = |own: f64, other: f64| (left / own.max(1.0)) / (work / other.max(1.0) + setup);
        // Only the primary may take streams before it has a verified chunk.
        let mut ready = self.usable(key);
        ready.retain(|&i| self.healthy(i, now) && (self.routes[i].rate.is_some() || self.primary == Some(i)));
        let fastest = |set: &[usize]| {
            set.iter()
                .filter_map(|&i| self.usual(i).map(|v| (i, v)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
        };
        // Zero: no speed is known yet, so only the absolute limit applies.
        let (mut to, best) = match fastest(&ready) {
            Some(found) => found,
            None => match self.best(&ready) {
                Some(to) => (to, 0.0),
                None => return Verdict::default(),
            },
        };
        let in_use = self.primary == Some(route)
            || match &self.mode {
                Mode::Trial(t) => t.route == route,
                Mode::Pair(j, _) => *j == route,
                _ => false,
            };
        let mut fair = best;
        // At the end there are no more trials, so every stream looks at all routes.
        if in_use && self.waiting > 0 {
            // A whole route that is slow is a matter for a trial. Look for streams that are
            // slower than the others, and give them a new connection. If that did not help
            // twice, take another route.
            fair = self.usual(route).unwrap_or(best).min(best);
            if chunk.rescues < 2 && ready.contains(&route) {
                to = route;
            } else {
                ready.retain(|&i| i != route);
                to = fastest(&ready).map_or(to, |f| f.0);
            }
        }
        // On a full host a slow stream leaves its share to the others. It only matters when
        // it would outlast them.
        let harmless = self.quiet == Quiet::HostLimit && left / speed.max(1.0) < self.time_left();
        let factor = if fair > 0.0 { ratio(speed, fair) } else { 0.0 };
        // Verified speeds also show when every stream is slow.
        let known = self.routes[to].rate.unwrap_or_default();
        let known = known.max(self.policy.min_stream * 1e6 * self.policy.slow_factor);
        let known = ratio(speed, known);
        let stuck = known >= self.policy.slow_factor && !harmless;
        let go = if harmless {
            None
        } else if factor >= self.policy.slow_factor {
            Some((to, Rule::Slow, factor))
        } else if stuck && s.slow + 1 >= self.policy.stuck_after {
            Some((to, Rule::Stuck, known))
        } else if s.probe && bytes >= s.left / MIN_PART && factor >= self.policy.switch_margin {
            Some((to, Rule::TestDone, factor))
        } else {
            None
        };
        Verdict { go, stuck }
    }
    fn current(&self) -> String {
        let name = |i: usize| self.routes[i].name.as_str();
        match (self.primary, &self.mode) {
            (None, _) => String::new(),
            (Some(p), Mode::Pair(j, _)) => format!("{}+{}", name(p), name(*j)),
            (Some(p), _) => name(p).into(),
        }
    }
    fn change(&mut self, primary: usize, mode: Mode, reason: String, now: Instant) {
        let from = self.current();
        self.changed = now;
        if self.primary != Some(primary) {
            self.added = false;
        }
        self.normal = 0.0;
        self.low_since = None;
        self.quiet = Quiet::No;
        self.primary = Some(primary);
        self.mode = mode;
        let to = self.current();
        let at_s = (now - self.started).as_secs_f64();
        tracing::info!(
            service = "icepick-agent",
            from = if from.is_empty() { "none" } else { &from },
            to,
            at_s,
            reason,
            "download route changed"
        );
        self.switches.push(RouteSwitch { at_s, from, to, reason });
    }
    /// Moves the streams of one route that finish `factor` times sooner on another.
    fn drain(&mut self, from: usize, to: usize, factor: f64, now: Instant) {
        let setup = self.policy.setup.as_secs_f64();
        let speed = self.speed(to).max(1.0);
        let gains: Vec<(Key, f64)> = self
            .streams
            .iter()
            .filter(|(key, s)| {
                let excluded = self.chunks.get(key).map_or(0, |c| c.excluded);
                s.route == from && !s.stop.is_cancelled() && excluded & bit(to) == 0
            })
            .map(|(key, s)| {
                let bytes = s.bytes.load(Ordering::Relaxed);
                let secs = s.first.map_or(0.0, |f| (now - f).as_secs_f64());
                let own = (bytes as f64 / secs.max(0.1)).max(1.0);
                let left = s.left.saturating_sub(bytes) as f64;
                (*key, (left / own) / (left / speed + setup))
            })
            .filter(|(_, gain)| *gain >= factor)
            .collect();
        for (key, gain) in gains {
            self.hand_over(key, to, Rule::Drain, gain);
        }
    }

    fn steer(&mut self, now: Instant) {
        let healthy: Vec<usize> = (0..self.routes.len()).filter(|&i| self.healthy(i, now)).collect();
        let Some(p) = self.primary else {
            self.choose_first(&healthy, now);
            return;
        };
        if !self.healthy(p, now) {
            // Failures, not speed: there is nothing left to compare.
            if let Some(to) = self.best(&healthy) {
                let r = &self.routes[p];
                let why = if r.dropped.is_empty() {
                    format!("{} keeps failing", r.name)
                } else {
                    format!("{} dropped: {}", r.name, r.dropped)
                };
                self.change(to, Mode::Solo, why, now);
            }
            return;
        }
        match self.mode {
            Mode::Spread => {}
            Mode::Solo => self.consider(p, &healthy, now),
            Mode::Trial(_) => self.judge(p, now),
            Mode::Pair(j, total) => self.check_pair(p, j, total, now),
        }
    }
    /// No location: the fastest measured route becomes the primary.
    fn choose_first(&mut self, healthy: &[usize], now: Instant) {
        let rate = |i: usize| self.routes[i].rate.unwrap_or_default();
        let Some(to) = healthy
            .iter()
            .copied()
            .max_by(|&a, &b| rate(a).total_cmp(&rate(b)))
            .filter(|&i| self.routes[i].samples >= self.policy.min_samples)
        else {
            return;
        };
        let reason = format!("fastest measured, {:.1} MB/s per connection", mb(rate(to)));
        self.change(to, Mode::Solo, reason, now);
        for from in (0..self.routes.len()).filter(|&i| i != to) {
            self.drain(from, to, self.policy.switch_margin, now);
        }
    }
    /// Is another route worth a trial?
    fn consider(&mut self, p: usize, healthy: &[usize], now: Instant) {
        // No new chunks to steer. Slow streams at the end are moved one by one.
        if self.waiting == 0 || self.holding(now) {
            return;
        }
        let degraded = self.degraded(now);
        let quiet = match self.quiet {
            Quiet::No => false,
            Quiet::Until(t) => now < t,
            Quiet::HostLimit => true,
        };
        // A trial compares totals, so the total before it must belong to the current routes.
        if (quiet && !degraded) || !self.steady(now) {
            return;
        }
        let Some(own) = self.live(p).or(self.routes[p].rate) else {
            return;
        };
        let need = if degraded { 1 } else { self.policy.min_samples };
        let rate = |i: usize| self.routes[i].rate.unwrap_or_default();
        let Some(j) = healthy
            .iter()
            .copied()
            .filter(|&i| {
                let r = &self.routes[i];
                i != p && r.samples >= need && (degraded || r.trial_after.is_none_or(|t| t <= now))
            })
            .max_by(|&a, &b| rate(a).total_cmp(&rate(b)))
        else {
            return;
        };
        // Measured at different times and connection counts: a reason to try, not to switch.
        let faster = rate(j) >= self.policy.switch_margin * own;
        let add = !self.added
            && rate(j) >= self.policy.add_ratio * own
            && self.routes[p].samples > 0
            // Streams that still finish on other routes would be credited to the second one.
            && 4 * self.routes[p].active >= 3 * self.routes.iter().map(|r| r.active).sum::<usize>()
            && self.time_left() >= self.policy.min_remaining.as_secs_f64();
        if !faster && !add {
            return;
        }
        let (ap, aj) = (self.routes[p].active, self.routes[j].active);
        let share = (self.policy.trial_share * (ap + aj) as f64) as usize;
        if share == 0 {
            // One connection cannot be split, and both speeds come from one connection.
            if faster {
                let reason = self.faster_reason(j, rate(j), p, own);
                self.routes[p].trial_after = Some(now + self.policy.cooldown);
                self.change(j, Mode::Solo, reason, now);
                self.drain(p, j, self.policy.switch_margin, now);
            }
            return;
        }
        if !faster {
            self.added = true;
        }
        // The total to beat. A dip between two rounds of chunks must not make it too low.
        // After a real drop, count what the primary alone would reach: streams that are
        // still on other routes from an earlier trial hide how slow it is.
        let before = if degraded {
            let all: usize = self.routes.iter().map(|r| r.active).sum();
            self.live_total().min(own * all as f64)
        } else {
            self.live_total().max(0.95 * self.normal)
        };
        self.trials += 1;
        tracing::info!(
            service = "icepick-agent",
            route = self.routes[j].name,
            primary = self.routes[p].name,
            route_mbps = mb(rate(j)),
            primary_mbps = mb(own),
            total_mbps = mb(before),
            goal = if faster { "faster route" } else { "second route" },
            "download route trial"
        );
        let mut from: Vec<(u64, Key)> = self
            .streams
            .iter()
            .filter(|(key, s)| {
                s.route == p && !s.stop.is_cancelled() && self.chunks.get(key).map_or(0, |c| c.excluded) & bit(j) == 0
            })
            .map(|(k, s)| (s.left.saturating_sub(s.bytes.load(Ordering::Relaxed)), *k))
            .collect();
        from.sort_unstable_by(|a, b| b.cmp(a));
        let factor = rate(j) / own.max(1.0);
        for (_, key) in from.into_iter().take(share.saturating_sub(aj)) {
            self.hand_over(key, j, Rule::Trial, factor);
        }
        self.mode = Mode::Trial(Trial {
            route: j,
            before,
            since: now,
            base: None,
        });
    }
    fn faster_reason(&self, j: usize, to: f64, p: usize, from: f64) -> String {
        format!(
            "{} {:.1} MB/s per connection, {} {:.1}",
            self.routes[j].name,
            mb(to),
            self.routes[p].name,
            mb(from)
        )
    }
    /// Ends a trial: switch, use both routes, or go back.
    fn judge(&mut self, p: usize, now: Instant) {
        let sample = self.sample(now);
        let Mode::Trial(t) = &mut self.mode else {
            return;
        };
        let (j, before) = (t.route, t.before);
        if !self.healthy(j, now) {
            self.mode = Mode::Solo;
            return;
        }
        let Mode::Trial(t) = &mut self.mode else {
            return;
        };
        if now - t.since < self.policy.settle {
            return;
        }
        let base = t.base.get_or_insert_with(|| sample.clone()).clone();
        let measured = now - base.at;
        if measured < self.policy.trial {
            return;
        }
        let (own, other) = (self.between(&base, &sample, p), self.between(&base, &sample, j));
        let (Some(own), Some(other)) = (own, other) else {
            if measured >= self.policy.trial * 2 {
                self.end_trial(j, now);
            }
            return;
        };
        let total = Self::total_speed(&base, &sample);
        self.routes[p].rate = Some(own);
        self.routes[j].rate = Some(other);
        let faster = other >= self.policy.switch_margin * own;
        if total < self.policy.total_gain * before {
            tracing::info!(
                service = "icepick-agent",
                route = self.routes[j].name,
                route_mbps = mb(other),
                primary_mbps = mb(own),
                before_mbps = mb(before),
                total_mbps = mb(total),
                host_limit = faster,
                "download route trial did not raise the total"
            );
            self.end_trial(j, now);
            self.normal = before.max(total);
            if faster {
                self.quiet = Quiet::HostLimit;
            }
            // Bring the streams back if they cost speed there. If the total did not move,
            // they are fine where they are.
            let costly = total < 0.9 * before;
            let factor = if costly {
                self.policy.switch_margin
            } else {
                self.policy.slow_factor
            };
            self.drain(j, p, factor, now);
        } else if faster {
            self.routes[p].trial_after = Some(now + self.policy.cooldown);
            let reason = format!(
                "{}, total from {:.0} to {:.0} MB/s",
                self.faster_reason(j, other, p, own),
                mb(before),
                mb(total)
            );
            self.change(j, Mode::Solo, reason, now);
            self.drain(p, j, self.policy.switch_margin, now);
        } else {
            let reason = format!(
                "second route raised the total from {:.0} to {:.0} MB/s",
                mb(before),
                mb(total)
            );
            self.change(p, Mode::Pair(j, total), reason, now);
        }
    }
    /// Goes back to the primary alone and pauses trials.
    fn end_trial(&mut self, j: usize, now: Instant) {
        self.routes[j].trial_after = Some(now + self.policy.cooldown);
        self.quiet = Quiet::Until(now + self.policy.trial_pause);
        self.changed = now;
        self.mode = Mode::Solo;
    }
    fn check_pair(&mut self, p: usize, j: usize, total: f64, now: Instant) {
        if !self.healthy(j, now) {
            let reason = format!("{} keeps failing", self.routes[j].name);
            self.change(p, Mode::Solo, reason, now);
            return;
        }
        // Together they are worth it as long as the total holds.
        if self.waiting == 0 || !self.degraded(now) {
            return;
        }
        let (Some(a), Some(b)) = (self.live(p), self.live(j)) else {
            return;
        };
        let (fast, slow) = if a >= b { (p, j) } else { (j, p) };
        let reason = format!(
            "both routes together slowed from {:.0} to {:.0} MB/s",
            mb(total.max(self.normal)),
            mb(self.live_total())
        );
        self.routes[p].rate = Some(a);
        self.routes[j].rate = Some(b);
        self.routes[slow].trial_after = Some(now + self.policy.cooldown);
        self.change(fast, Mode::Solo, reason, now);
        self.drain(slow, fast, self.policy.switch_margin, now);
    }

    /// The host looks too slow. Use only the last resort for `hold`, to see whether slow
    /// regions are the cause. Returns its name, or `None` if it is not available.
    pub fn fall_back(&mut self, hold: Duration, now: Instant) -> Option<String> {
        let to = (0..self.routes.len()).find(|&i| self.routes[i].keep && self.healthy(i, now))?;
        self.hold = Some(now + hold);
        if self.primary != Some(to) || !matches!(self.mode, Mode::Solo) {
            let reason = format!("host check, total {:.0} MB/s", mb(self.live_total()));
            self.change(to, Mode::Solo, reason, now);
        }
        let others: Vec<Key> = self
            .streams
            .iter()
            .filter(|(key, s)| {
                let excluded = self.chunks.get(key).map_or(0, |c| c.excluded);
                s.route != to && !s.stop.is_cancelled() && excluded & bit(to) == 0
            })
            .map(|(key, _)| *key)
            .collect();
        for key in others {
            self.hand_over(key, to, Rule::HostCheck, 1.0);
        }
        Some(self.routes[to].name.clone())
    }

    // ---- report ----

    pub fn received(&self) -> u64 {
        self.routes.iter().map(|r| r.received.load(Ordering::Relaxed)).sum()
    }
    /// Received bytes per second and connection since the start, per route.
    pub fn flow(&mut self, now: Instant) -> Vec<Option<f64>> {
        self.accrue(now);
        self.routes
            .iter()
            .map(|r| {
                let bytes = r.received.load(Ordering::Relaxed);
                (bytes > 0 && r.stream_secs > 0.0).then(|| bytes as f64 / r.stream_secs)
            })
            .collect()
    }
    pub fn report(&self, now: Instant) -> DownloadRoutes {
        let secs = (now - self.started).as_secs_f64().max(1e-9);
        let verified: u64 = self.routes.iter().map(|r| r.verified_bytes).sum();
        DownloadRoutes {
            start: self.start.0.clone(),
            start_reason: self.start.1.clone(),
            current: self.current(),
            switches: self.switches.clone(),
            routes: self
                .routes
                .iter()
                .map(|r| {
                    let mut first = r.first_byte_ms.clone();
                    first.sort_unstable();
                    RouteStats {
                        name: r.name.clone(),
                        verified_bytes: r.verified_bytes as i64,
                        verified_chunks: r.verified_chunks,
                        received_bytes: r.received.load(Ordering::Relaxed) as i64,
                        failures: r.failures,
                        slow_moves: r.slow_moves,
                        mbps: mb(r.verified_bytes as f64 / secs),
                        conn_mbps: mb(r.verified_bytes as f64 / r.verified_secs.max(1e-9)),
                        first_byte_ms: first.get(first.len() / 2).copied().unwrap_or_default(),
                        share: r.verified_bytes as f64 / verified.max(1) as f64,
                        dropped: r.dropped.clone(),
                    }
                })
                .collect(),
            verified_bytes: verified as i64,
            discarded_bytes: self.discarded as i64,
            unfinished_bytes: self.received().saturating_sub(verified + self.discarded) as i64,
            moves: self.moves,
            trials: self.trials,
            mbps: mb(verified as f64 / secs),
        }
    }
}

/// Rejects a host that is too slow for the model. When the first measurement of all routes
/// together is too low, slow regions can be the reason, so the last resort is measured
/// alone before the host is given up.
pub struct HostCheck {
    after: Duration,
    floor_mbps: f64,
    gate: SlowGate,
    /// Start of the current measurement.
    from: (Instant, u64),
    alone: bool,
}
impl HostCheck {
    pub fn new(after: Duration, floor_mbps: f64, now: Instant) -> Self {
        Self {
            after,
            floor_mbps,
            gate: SlowGate::new(after, floor_mbps, "all routes".into()),
            from: (now, 0),
            alone: false,
        }
    }
    /// Returns the reason to give up on this host.
    pub fn observe(&mut self, router: &mut Router, now: Instant) -> Option<String> {
        let received = router.received();
        let bytes = (received - self.from.1) as i64;
        let error = self.gate.observe(now - self.from.0, bytes)?;
        if !self.alone {
            let hold = self.after / 2;
            if let Some(name) = router.fall_back(hold, now) {
                tracing::warn!(service = "icepick-agent", error, next = name, "slow host check");
                self.alone = true;
                self.from = (now, received);
                self.gate = SlowGate::new(hold, self.floor_mbps, name);
                return None;
            }
        }
        Some(error)
    }
}

#[cfg(test)]
mod tests;
