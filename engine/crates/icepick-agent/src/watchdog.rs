use chrono::{DateTime, Utc};
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct Sample {
    pub at: DateTime<Utc>,
    /// The numbers of the engine could be read.
    pub ok: bool,
    /// Without numbers: its log shows work since the last look.
    pub worked: bool,
    pub processing: i64,
    pub deferred: i64,
    pub prompt_tokens: i64,
    pub gen_tokens: i64,
}

pub struct Config {
    /// So long without work, and also so long without knowing: see [`Reason::Blind`].
    pub idle: Duration,
    pub expires_at: DateTime<Utc>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    Idle,
    Expired,
    /// No numbers and no sign of work for as long as the user pays for an idle machine. Idleness is not proven then, but nobody
    /// may pay for ever for a machine that cannot be watched. An engine that works shows it in its log, so this never ends work.
    Blind,
}

impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Expired => "expired",
            Self::Blind => "failed",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    Kill { reason: Reason },
    Wait { reason: Reason, kill_in: Duration },
}

impl Decision {
    pub fn reason(&self) -> Reason {
        match *self {
            Self::Kill { reason } | Self::Wait { reason, .. } => reason,
        }
    }
    pub fn kill_in(&self) -> Duration {
        match *self {
            Self::Kill { .. } => Duration::ZERO,
            Self::Wait { kill_in, .. } => kill_in,
        }
    }
    pub fn is_kill(&self) -> bool {
        matches!(self, Self::Kill { .. })
    }
}

pub struct State {
    ready: bool,
    last_active: DateTime<Utc>,
    /// The last look that could read the numbers.
    known: DateTime<Utc>,
    previous: Option<(i64, i64)>,
    failed: i64,
}

impl State {
    pub fn new(start: DateTime<Utc>) -> Self {
        Self {
            ready: false,
            last_active: start,
            known: start,
            previous: None,
            failed: 0,
        }
    }
    /// Once. An engine that is started again is not use, so the idle time goes on.
    pub fn set_ready(&mut self, at: DateTime<Utc>) {
        self.ready = true;
        (self.last_active, self.known) = (at, at);
    }
    pub fn was_ready(&self) -> bool {
        self.ready
    }
    pub fn worked(&mut self, at: DateTime<Utc>) {
        if self.ready {
            self.last_active = self.last_active.max(at);
        }
    }
    pub fn observe(&mut self, s: Sample) {
        if !s.ok {
            self.failed += 1;
            if s.worked {
                self.worked(s.at);
            }
            return;
        }
        (self.failed, self.known) = (0, s.at);
        let totals = (s.prompt_tokens, s.gen_tokens);
        let moved = self.previous.is_some_and(|previous| previous != totals);
        self.previous = Some(totals);
        if s.processing > 0 || s.deferred > 0 || moved {
            self.worked(s.at);
        }
    }
    /// Only what is proven: without numbers the time stands still. The next ones tell about all the time in between, because the
    /// totals only grow.
    pub fn idle_for(&self, now: DateTime<Utc>) -> Duration {
        let until = if self.failed > 0 { self.known } else { now };
        if self.ready {
            (until - self.last_active).to_std().unwrap_or_default()
        } else {
            Duration::ZERO
        }
    }
    /// Since when nobody knows if the engine works.
    fn blind_for(&self, now: DateTime<Utc>) -> Duration {
        if self.ready && self.failed > 0 {
            let since = self.known.max(self.last_active);
            (now - since).to_std().unwrap_or_default()
        } else {
            Duration::ZERO
        }
    }
    pub fn failed_samples(&self) -> i64 {
        self.failed
    }
    pub fn decide(&self, now: DateTime<Utc>, cfg: &Config) -> Decision {
        let expiry = (cfg.expires_at - now).to_std().unwrap_or_default();
        if expiry.is_zero() {
            return Decision::Kill { reason: Reason::Expired };
        }
        if self.ready {
            let idle = cfg.idle.saturating_sub(self.idle_for(now));
            if idle.is_zero() {
                return Decision::Kill { reason: Reason::Idle };
            }
            let blind = cfg.idle.saturating_sub(self.blind_for(now));
            if blind.is_zero() {
                return Decision::Kill { reason: Reason::Blind };
            }
            let left = idle.min(blind);
            if left < expiry {
                return Decision::Wait {
                    reason: Reason::Idle,
                    kill_in: left,
                };
            }
        }
        Decision::Wait {
            reason: Reason::Expired,
            kill_in: expiry,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeDelta;

    fn start() -> DateTime<Utc> {
        "2026-09-23T10:00:00Z".parse().unwrap()
    }
    fn min(n: u64) -> Duration {
        Duration::from_secs(n * 60)
    }
    fn sample(at: i64, processing: i64, deferred: i64, tokens: i64, ok: bool) -> Sample {
        Sample {
            at: start() + TimeDelta::minutes(at),
            ok,
            worked: false,
            processing,
            deferred,
            prompt_tokens: tokens,
            gen_tokens: 0,
        }
    }
    #[test]
    fn decide() {
        let cases = [
            ("not ready never idles", false, vec![], 300, false, Reason::Expired, 420),
            ("idle 29m", true, vec![], 29, false, Reason::Idle, 1),
            ("idle 31m", true, vec![], 31, true, Reason::Idle, 0),
            (
                "busy keeps alive",
                true,
                vec![sample(25, 1, 0, 0, true)],
                31,
                false,
                Reason::Idle,
                24,
            ),
            (
                "deferred keeps alive",
                true,
                vec![sample(25, 0, 2, 0, true)],
                31,
                false,
                Reason::Idle,
                24,
            ),
            (
                "tokens moved reset",
                true,
                vec![sample(1, 0, 0, 10, true), sample(20, 0, 0, 50, true)],
                40,
                false,
                Reason::Idle,
                10,
            ),
            (
                "without numbers the idle time stands still",
                true,
                vec![sample(5, 0, 0, 7, true), sample(6, 0, 0, 0, false)],
                31,
                false,
                Reason::Idle,
                4,
            ),
            (
                "but not for ever",
                true,
                vec![sample(5, 0, 0, 7, true), sample(6, 0, 0, 0, false)],
                35,
                true,
                Reason::Blind,
                0,
            ),
            (
                "the next numbers tell about the time without",
                true,
                vec![sample(5, 0, 0, 7, true), sample(6, 0, 0, 0, false), sample(29, 0, 0, 7, true)],
                31,
                true,
                Reason::Idle,
                0,
            ),
            (
                "and that it worked then",
                true,
                vec![sample(5, 0, 0, 7, true), sample(6, 0, 0, 0, false), sample(29, 0, 0, 8, true)],
                31,
                false,
                Reason::Idle,
                28,
            ),
            (
                "work in the log is work",
                true,
                vec![
                    sample(5, 0, 0, 7, true),
                    Sample {
                        worked: true,
                        ..sample(33, 0, 0, 0, false)
                    },
                ],
                34,
                false,
                Reason::Idle,
                29,
            ),
            (
                "expired while busy",
                true,
                vec![Sample {
                    at: start() + TimeDelta::hours(12) - TimeDelta::seconds(1),
                    ok: true,
                    processing: 1,
                    ..Default::default()
                }],
                720,
                true,
                Reason::Expired,
                0,
            ),
        ];
        for (name, ready, samples, now, kill, reason, remaining) in cases {
            let mut state = State::new(start());
            if ready {
                state.set_ready(start());
            }
            for sm in samples {
                state.observe(sm);
            }
            let d = state.decide(
                start() + TimeDelta::minutes(now),
                &Config {
                    idle: min(30),
                    expires_at: start() + TimeDelta::hours(12),
                },
            );
            assert_eq!(
                (d.is_kill(), d.reason(), d.kill_in()),
                (kill, reason, min(remaining)),
                "{name}"
            );
        }
    }
    #[test]
    fn expired_at_start() {
        assert_eq!(
            State::new(start()).decide(
                start(),
                &Config {
                    idle: min(30),
                    expires_at: start() - TimeDelta::minutes(1)
                }
            ),
            Decision::Kill { reason: Reason::Expired }
        );
    }
    #[test]
    fn failed_samples() {
        let mut s = State::new(start());
        s.observe(Sample::default());
        s.observe(Sample::default());
        assert_eq!(s.failed_samples(), 2);
        s.observe(Sample {
            ok: true,
            ..Default::default()
        });
        assert_eq!(s.failed_samples(), 0);
    }
}
