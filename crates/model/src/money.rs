use serde::{Deserialize, Serialize};
use std::{
    fmt,
    iter::Sum,
    ops::{Add, Sub},
};

/// US dollars in millionths. Exact for prices, sums and comparisons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Usd(pub i64);

impl Usd {
    pub const ZERO: Usd = Usd(0);
    pub fn from_dollars(d: f64) -> Self {
        Self((d * 1e6).round() as i64)
    }
    pub const fn cents(c: i64) -> Self {
        Self(c * 10_000)
    }
    pub fn dollars(self) -> f64 {
        self.0 as f64 / 1e6
    }
    /// A price per hour, for this many seconds.
    pub fn for_seconds(self, seconds: i64) -> Self {
        Self((self.0 as i128 * seconds as i128 / 3600) as i64)
    }
}
/// `$1.46`, `−$0.05`, rounded to cents.
impl fmt::Display for Usd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cents = (self.0.abs() + 5_000) / 10_000;
        let sign = if self.0 < 0 && cents > 0 { "−" } else { "" };
        write!(f, "{sign}${}.{:02}", cents / 100, cents % 100)
    }
}
impl Add for Usd {
    type Output = Usd;
    fn add(self, o: Usd) -> Usd {
        Usd(self.0 + o.0)
    }
}
impl Sub for Usd {
    type Output = Usd;
    fn sub(self, o: Usd) -> Usd {
        Usd(self.0 - o.0)
    }
}
impl Sum for Usd {
    fn sum<I: Iterator<Item = Usd>>(i: I) -> Usd {
        i.fold(Usd::ZERO, Add::add)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shows_cents_and_sign() {
        assert_eq!(Usd::from_dollars(1.4599).to_string(), "$1.46");
        assert_eq!(Usd::cents(-5).to_string(), "−$0.05");
        assert_eq!(Usd(-10).to_string(), "$0.00");
        assert_eq!(Usd::cents(1920).to_string(), "$19.20");
    }
    #[test]
    fn price_for_a_time() {
        assert_eq!(Usd::cents(63).for_seconds(8342).to_string(), "$1.46");
        assert_eq!(Usd::cents(45).for_seconds(0), Usd::ZERO);
    }
}
