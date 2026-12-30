use async_trait::async_trait;
use chrono::{FixedOffset, Offset, TimeDelta, Utc};
use icepick_model::{Time, ports::Clock};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::time::Instant;

/// Starts at [`now`](crate::now) and follows Tokio, so with paused time a whole session takes a moment.
pub struct FakeClock {
    start: Instant,
    slept: Mutex<TimeDelta>,
    zone: Mutex<FixedOffset>,
}
impl FakeClock {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            start: Instant::now(),
            slept: Mutex::default(),
            zone: Mutex::new(Utc.fix()),
        })
    }
    /// The user lives in this time zone. Without it, in that of London.
    pub fn moves_to(&self, zone: FixedOffset) {
        *self.zone.lock().unwrap() = zone;
    }
    /// The laptop was closed: the clock on the wall went on, everything in this program stood still.
    pub fn laptop_sleeps(&self, time: Duration) {
        *self.slept.lock().unwrap() += TimeDelta::from_std(time).unwrap();
    }
}
#[async_trait]
impl Clock for FakeClock {
    fn now(&self) -> Time {
        crate::now() + TimeDelta::from_std(self.start.elapsed()).unwrap() + *self.slept.lock().unwrap()
    }
    fn offset(&self, _: Time) -> FixedOffset {
        *self.zone.lock().unwrap()
    }
    async fn sleep(&self, time: Duration) {
        tokio::time::sleep(time).await;
    }
}
