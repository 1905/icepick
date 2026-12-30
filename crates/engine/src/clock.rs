use async_trait::async_trait;
use chrono::{FixedOffset, Local, Offset};
use icepick_model::{Time, ports::Clock};
use std::time::Duration;

/// The clock of this computer. Its sleep stands still while the computer sleeps.
pub struct SystemClock;
#[async_trait]
impl Clock for SystemClock {
    fn now(&self) -> Time {
        chrono::Utc::now()
    }
    fn offset(&self, at: Time) -> FixedOffset {
        at.with_timezone(&Local).offset().fix()
    }
    async fn sleep(&self, time: Duration) {
        tokio::time::sleep(time).await;
    }
}
