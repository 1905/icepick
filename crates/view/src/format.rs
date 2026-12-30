//! How numbers, money and times look, in one place.
use chrono::{FixedOffset, NaiveDateTime, Offset};
use icepick_model::{Gpu, Provider, Time, Usd};

/// The moment of drawing, and how to find the local time: the window passes the time zone of the computer.
#[derive(Clone, Copy, Debug)]
pub struct Now {
    pub at: Time,
    /// The offset at a moment: it can change during a session.
    pub zone: fn(Time) -> FixedOffset,
}
impl Now {
    /// The clock and the time zone of this computer.
    pub fn here() -> Self {
        Self {
            at: chrono::Utc::now(),
            zone: |t| t.with_timezone(&chrono::Local).offset().fix(),
        }
    }
    /// Whole seconds since then, 0 if the clocks do not agree.
    pub fn since(self, t: Time) -> i64 {
        (self.at - t).num_seconds().max(0)
    }
    pub fn until(self, t: Time) -> i64 {
        (t - self.at).num_seconds().max(0)
    }
    fn local(self, t: Time) -> NaiveDateTime {
        t.with_timezone(&(self.zone)(t)).naive_local()
    }
    /// `02:13`
    pub fn wall(self, t: Time) -> String {
        self.local(t).format("%H:%M").to_string()
    }
    /// `22:32:10`
    pub fn wall_seconds(self, t: Time) -> String {
        self.local(t).format("%H:%M:%S").to_string()
    }
    /// `24 December 2026, 18:20`
    pub fn date(self, t: Time) -> String {
        self.local(t).format("%-d %B %Y, %H:%M").to_string()
    }
    /// `22:32`, or `22 Dec, 22:32` if it was not today.
    pub fn day(self, t: Time) -> String {
        if self.local(t).date() == self.local(self.at).date() {
            self.wall(t)
        } else {
            self.local(t).format("%-d %b, %H:%M").to_string()
        }
    }
}

/// `0:09`, `4:36`, `2:19:02`
pub fn clock(seconds: i64) -> String {
    let s = seconds.max(0);
    let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}
/// `857,350`
pub fn count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() * 4 / 3);
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}
/// `547` from a measured value.
pub fn whole(x: f32) -> String {
    count(x.max(0.0).round() as u64)
}
/// `547 tok/s`, `22.8K tok/s`
pub fn tok_s(speed: f32) -> String {
    if speed.round() >= 1000.0 {
        format!("{:.1}K tok/s", speed / 1000.0)
    } else {
        format!("{} tok/s", whole(speed))
    }
}
/// `$19.22`, `$1,250.00`, `−$0.05`
pub fn money(m: Usd) -> String {
    let text = m.to_string();
    let Some((sign, whole, cents)) = text
        .split_once('$')
        .and_then(|(sign, n)| n.split_once('.').map(|(w, c)| (sign, w, c)))
    else {
        return text;
    };
    format!("{sign}${}.{cents}", whole.parse().map_or_else(|_| whole.to_owned(), count))
}
/// `$0.63/hr`
pub fn hourly(price: Usd) -> String {
    format!("{}/hr", money(price))
}
/// `61%`. 100 % only when everything is there.
pub fn percent(part: f32) -> String {
    format!("{}%", (part.clamp(0.0, 1.0) * 100.0) as u32)
}
/// `36.2`: files, as providers and downloads count them.
pub fn file_gb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e9)
}
/// Memory and disks. The machine reports 1024 × 1024 bytes and calls them MB.
pub fn gb(mb: u32) -> f32 {
    mb as f32 / 1024.0
}
/// `3 minutes`, rounded up.
pub fn minutes(seconds: u32) -> String {
    plural(u64::from(seconds.div_ceil(60)), "minute")
}
/// `1 hour`, `12 hours`
pub fn plural(n: u64, one: &str) -> String {
    format!("{} {one}{}", count(n), if n == 1 { "" } else { "s" })
}
/// `RunPod, Vast and Lium`
pub fn names(all: &[Provider]) -> String {
    match all {
        [] => String::new(),
        [one] => one.to_string(),
        [first @ .., last] => format!("{} and {last}", first.iter().map(|p| p.name()).collect::<Vec<_>>().join(", ")),
    }
}
/// `South Korea`, or what to say if the provider does not tell.
pub fn place(label: &str, provider: Provider) -> &str {
    match (label, provider) {
        ("", Provider::RunPod) => "Any region",
        ("", _) => "Unknown region",
        _ => label,
    }
}
/// `RTX PRO 4000 24 GB`, avoiding duplicate VRAM suffixes on names like `RTX PRO 5000 72 GB`.
pub fn gpu_vram(gpu: &Gpu) -> String {
    if gpu.vram_gb == 0 {
        return gpu.name.clone();
    }
    let suffix = format!("{} GB", gpu.vram_gb);
    if gpu.name.ends_with(&suffix) {
        gpu.name.clone()
    } else {
        format!("{} {suffix}", gpu.name)
    }
}
/// `65K`, `131K`, `262K` from exact token counts like `65_536`.
pub fn context_short(tokens: u32) -> String {
    if tokens >= 1000 {
        format!("{}K", tokens / 1000)
    } else {
        tokens.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeDelta, TimeZone, Utc};

    fn now() -> Now {
        Now {
            at: Utc.with_ymd_and_hms(2026, 12, 23, 14, 32, 10).single().expect("a real time"),
            zone: |_| FixedOffset::east_opt(8 * 3600).expect("a real zone"),
        }
    }
    #[test]
    fn clocks() {
        assert_eq!(
            [0, 9, 60, 276, 3600, 8342].map(clock),
            ["0:00", "0:09", "1:00", "4:36", "1:00:00", "2:19:02"]
        );
        assert_eq!(clock(-3), "0:00");
    }
    #[test]
    fn numbers() {
        assert_eq!(
            [0, 999, 1000, 857_350, 1_234_567].map(count),
            ["0", "999", "1,000", "857,350", "1,234,567"]
        );
        assert_eq!(
            (whole(546.6), whole(-1.0), whole(f32::NAN)),
            ("547".into(), "0".into(), "0".into())
        );
        assert_eq!(
            [0.0, 546.6, 999.4, 999.6, 22_840.0].map(tok_s),
            ["0 tok/s", "547 tok/s", "999 tok/s", "1.0K tok/s", "22.8K tok/s"]
        );
        assert_eq!(
            [0.0, 0.609, 0.9999, 1.0, 7.0].map(percent),
            ["0%", "60%", "99%", "100%", "100%"]
        );
        assert_eq!(
            [1, 60, 61, 210].map(minutes),
            ["1 minute", "1 minute", "2 minutes", "4 minutes"]
        );
    }
    #[test]
    fn moneys() {
        let all = [1922, -5, 125_000, -125_000, 0].map(|c| money(Usd::cents(c)));
        assert_eq!(all, ["$19.22", "−$0.05", "$1,250.00", "−$1,250.00", "$0.00"]);
    }
    #[test]
    fn wall_time_is_local_and_names_another_day() {
        let n = now();
        assert_eq!((n.wall(n.at), n.wall_seconds(n.at)), ("22:32".into(), "22:32:10".into()));
        assert_eq!(n.day(n.at - TimeDelta::hours(22)), "00:32");
        assert_eq!(n.day(n.at - TimeDelta::hours(23)), "22 Dec, 23:32");
    }
    #[test]
    fn a_wrong_clock_never_gives_negative_times() {
        let n = now();
        assert_eq!(
            (n.since(n.at + TimeDelta::hours(1)), n.until(n.at - TimeDelta::hours(1))),
            (0, 0)
        );
    }
    #[test]
    fn lists() {
        use Provider::{Lium, RunPod, Vast};
        assert_eq!(names(&[]), "");
        assert_eq!(names(&[Vast]), "Vast");
        assert_eq!(names(&[Vast, Lium]), "Vast and Lium");
        assert_eq!(names(&[RunPod, Vast, Lium]), "RunPod, Vast and Lium");
    }
}
