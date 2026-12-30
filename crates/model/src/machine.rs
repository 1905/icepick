use crate::Time;
use serde::{Deserialize, Serialize};

/// One look at the machine and the engine, every five seconds. `None`: the agent does not report it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub at: Time,
    /// Tokens per second while writing, 0 when quiet.
    pub writing: f32,
    pub reading: f32,
    pub busy: bool,
    pub totals: Totals,
    pub gpu_load: Option<f32>,
    pub gpu_memory_mb: Option<u32>,
    pub power_w: Option<f32>,
    pub temperature_c: Option<f32>,
    pub cpu_load: Option<f32>,
    pub memory_mb: Option<u32>,
    pub disk_mb: Option<u32>,
    pub net_kb_s: Option<f32>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    pub written: u64,
    pub read: u64,
}
/// What does not change during a rental.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Machine {
    pub gpu_name: String,
    pub gpu_memory_mb: Option<u32>,
    pub power_limit_w: Option<f32>,
    pub gpu_clock_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    pub driver: String,
    pub cpu: String,
    pub threads: Option<u32>,
    pub memory_mb: Option<u32>,
    pub disk_mb: Option<u32>,
}

/// The last five minutes: at most [`Samples::MAX`] values, oldest first.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Samples(std::collections::VecDeque<Sample>);
impl Samples {
    pub const MAX: usize = 60;
    pub const EVERY_S: u64 = 5;
    pub fn push(&mut self, s: Sample) {
        if self.0.len() == Self::MAX {
            self.0.pop_front();
        }
        self.0.push_back(s);
    }
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &Sample> + ExactSizeIterator {
        self.0.iter()
    }
    pub fn last(&self) -> Option<&Sample> {
        self.0.back()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
