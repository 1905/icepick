//! How long Icepick waits. All of these count the time that this computer was awake, except
//! [`SETTLES`], [`ABANDONED`], [`HARD_END`], [`UNSEEN`] and [`OWN_STOP`].
use chrono::TimeDelta;
use std::time::Duration;

const fn s(seconds: u64) -> Duration {
    Duration::from_secs(seconds)
}
/// One question to a provider.
pub const ASK: Duration = s(20);
/// One question to the machine.
pub const REPORT: Duration = s(10);
/// One try to connect. The image may load for longer, then the next try follows.
pub const CONNECT: Duration = s(120);
pub const DELETE: Duration = s(60);
pub const CLOSE: Duration = s(5);

/// Before a rent request leaves, every provider is asked whether a GPU is on. A silent one holds it up for this long at most.
pub const ASK_FIRST: Duration = s(10);
/// A rent request without a clear answer can still make a pod for this long. No provider names a limit. Our request gives up after one
/// minute, so this is three times as long.
pub const SETTLES: Duration = s(180);
/// A rent request that still has no answer now will not get one. The list of the provider counts.
pub const ABANDONED: Duration = s(10 * 60);
/// After the hard end of a rental: then it is off, also at a provider that we cannot ask about it any more.
pub const HARD_END: Duration = s(10 * 60);
/// Neither the machine nor its provider has shown the GPU for this long: this computer slept, or had no network. The GPU may have
/// ended by itself since then, so time that nobody saw is not billed as if somebody had.
pub const UNSEEN: Duration = s(120);
/// How late the machine can be when it ends itself after its idle time.
pub const OWN_STOP: Duration = s(120);
/// A running GPU that answers: is its price still the same?
pub const PRICE_LOOK: Duration = s(10 * 60);
/// From the rental until the provider has started the machine. Real ones took 30 to 40 s. One was still
/// "pending" after 4 minutes, and it cost money all the time.
pub const NOT_STARTED: Duration = s(4 * 60);
/// From the rental to the first answer of the machine, while it loads the image: 394 MB, on a slow line about a minute.
pub const FIRST_ANSWER: Duration = s(12 * 60);
/// From the rental to Ready.
pub const READY: Duration = s(40 * 60);
/// A machine that answered before and is quiet now, during a start.
pub const NO_ANSWER: Duration = s(5 * 60);
/// After this the window stops moving.
pub const SILENT: Duration = s(60);
/// After this a running GPU counts as lost.
pub const LOST: Duration = s(120);
/// The machine looks at its GPU every 30 seconds, so this is work in two looks: not a short peak.
pub const FOREIGN_WORK: Duration = s(35);
pub const FOREIGN_LOAD: f32 = 50.0;

/// A delete that the provider did not confirm.
pub const CONFIRM: Duration = s(120);
/// After a delete that failed, or that was accepted and did nothing.
pub const DELETE_AGAIN: Duration = s(10);
/// Making links and keys for one start.
pub const PLAN: Duration = s(120);

pub const BEAT_FAST: Duration = s(1);
pub const BEAT: Duration = s(5);
pub const MARKET: Duration = s(5 * 60);
pub const RECHECK: Duration = s(30);

/// The same time for the clock on the wall.
pub const fn on_wall(time: Duration) -> TimeDelta {
    TimeDelta::seconds(time.as_secs() as i64)
}
