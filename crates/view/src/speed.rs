//! The page of a running GPU: how fast it writes, and how tools reach it.
use crate::{
    Now, Selector, Status, Tone,
    format::{clock, count, whole},
    machine,
};
use icepick_model::{Ai, Ready, Sample, Samples, Settings, Snapshot};

/// Round up to a useful scale without clipping peaks above the usual range.
fn ceiling(peak: f32) -> f32 {
    if peak <= 500.0 {
        500.0
    } else {
        (peak / 1000.0).ceil() * 1000.0
    }
}
/// Four reports are missing.
const SILENT_S: i64 = 20;

#[derive(Clone, Debug, PartialEq)]
pub struct SpeedView {
    /// The model that runs, whatever the settings say now.
    pub ai: Ai,
    pub big: String,
    /// The big number is from the last answer: dimmed.
    pub rest: bool,
    pub unit: &'static str,
    pub state: Status,
    pub chart: Chart,
    /// Number and what it counts.
    pub facts: [(String, &'static str); 3],
    /// Live default reasoning effort for the running model.
    pub effort: Selector<Settings>,
    pub actions: ReadyActions,
    pub access: [CopyRow; 2],
    /// Optional GPU VPN exit proxy card or next-start note.
    pub vpn: Option<machine::VpnView>,
    /// `RTX PRO 4000 24 GB`, `Q3`, `65K`, `125 W`, `61 °C`: hardware fit and what the machine reports.
    pub machine: Vec<String>,
    pub more: &'static str,
}
/// Action bar above Base URL / API key on the Ready screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadyActions {
    /// Highlight the primary OpenCode CTA when waiting for requests or the chart is empty.
    pub emphasize: bool,
    pub open_opencode: &'static str,
    pub opencode_setup: &'static str,
    pub setup_opencode: &'static str,
}
/// The same buttons on the dashboard and on the connect page.
pub type Actions = ReadyActions;
impl Actions {
    pub(crate) fn redesigned(emphasize: bool) -> Self {
        Self {
            emphasize,
            open_opencode: "Open in OpenCode",
            opencode_setup: "OpenCode setup",
            setup_opencode: "Set up OpenCode",
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Chart {
    pub ceiling: f32,
    /// Sixty places for five minutes, the newest one last. `None`: no report from this moment.
    pub columns: Vec<Option<Column>>,
    /// Height from 0 to 1, and the number beside it.
    pub lines: Vec<(f32, String)>,
    pub from: &'static str,
    pub to: &'static str,
    /// In the middle of an empty chart.
    pub empty: &'static str,
    pub spoken: String,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    /// 0 to 1 of the scale.
    pub height: f32,
    /// This is what the model writes now: white.
    pub live: bool,
    pub tip: String,
}
/// A value with a Copy button. The key itself comes from the backend when the button is pressed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopyRow {
    pub label: &'static str,
    pub shown: String,
    pub copy: Copy,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copy {
    Address,
    Key,
}

/// Reports in sixty places by their time, anchored to `now` (right edge = now). A pause or disconnect leaves places empty.
pub(crate) fn places(samples: &Samples, now: Now) -> Vec<Option<&Sample>> {
    let mut out = vec![None; Samples::MAX];
    let (mut at, mut later): (usize, Option<&Sample>) = (Samples::MAX, None);
    for s in samples.iter().rev() {
        let place = match later {
            None => {
                let age_ms = (now.at - s.at).num_milliseconds().max(0) as f64;
                let age_slots = (age_ms / 1000.0 / Samples::EVERY_S as f64).round() as usize;
                let Some(p) = (Samples::MAX - 1).checked_sub(age_slots) else {
                    break;
                };
                p
            }
            Some(l) => {
                let ms = (l.at - s.at).num_milliseconds() as f64;
                let gap = (ms / 1000.0 / Samples::EVERY_S as f64).round().max(1.0) as usize;
                let Some(p) = at.checked_sub(gap) else { break };
                p
            }
        };
        out[place] = Some(s);
        (at, later) = (place, Some(s));
    }
    out
}
pub(crate) fn ago(at: icepick_model::Time, now: Now) -> String {
    match now.since(at) {
        0..5 => "now".into(),
        seconds => format!("{} ago", clock(seconds)),
    }
}
/// Seconds without a report, if that is too long.
pub(crate) fn silent_for(r: &Ready, now: Now) -> Option<i64> {
    r.samples.last().map(|s| now.since(s.at)).filter(|s| *s >= SILENT_S)
}
/// The speed of the last answer in the last five minutes.
pub(crate) fn last_written(r: &Ready) -> Option<u64> {
    last(&r.samples, |s| s.writing)
}
/// The last prompt speed that was measured in the last five minutes.
pub(crate) fn last_read(r: &Ready) -> Option<u64> {
    last(&r.samples, |s| s.reading)
}
fn last(samples: &Samples, value: impl Fn(&Sample) -> f32) -> Option<u64> {
    samples.iter().rev().map(value).find(|v| *v >= 0.5).map(|v| v.round() as u64)
}
fn writing(r: &Ready) -> bool {
    r.samples.last().is_some_and(|s| s.writing >= 0.5)
}
pub(crate) const WRITING: &str = "Generating";
pub(crate) fn state(r: &Ready, now: Now) -> Status {
    let totals = r.samples.last().map(|s| s.totals).unwrap_or_default();
    match (silent_for(r, now), r.idle_since) {
        (None, _) if r.restarting => Status::new("Engine restarting", Tone::Amber, None),
        (Some(s), _) => Status::new(format!("No response for {}", clock(s)), Tone::Amber, None),
        (_, None) if writing(r) => Status::new(WRITING, Tone::Ice, None),
        (_, None) => Status::new("Processing", Tone::Ice, None),
        (_, Some(_)) if totals.read == 0 && totals.written == 0 => Status::new("Waiting for requests", Tone::Plain, None),
        (_, Some(t)) => Status::new(format!("Idle · {}", clock(now.since(t))), Tone::Plain, None),
    }
}

impl SpeedView {
    pub fn of(r: &Ready, s: &Snapshot, now: Now) -> Self {
        let (speed, live) = (last_written(r), writing(r) && silent_for(r, now).is_none());
        let known = |v: Option<u64>| v.map_or_else(|| "–".into(), count);
        let totals = r.samples.last().map(|s| s.totals);
        let chart = Chart::of(&r.samples, live, now);
        let emphasize = !chart.empty.is_empty();
        let ai = r.rental.ai();
        Self {
            ai,
            big: known(speed),
            rest: !live,
            unit: if live || speed.is_none() {
                "tokens/sec"
            } else {
                "tokens/sec (last)"
            },
            state: state(r, now),
            chart,
            facts: [
                (known(last_read(r)), "tok/s prompt speed"),
                (known(totals.map(|t| t.written)), "tokens generated"),
                (known(totals.map(|t| t.read)), "prompt tokens"),
            ],
            effort: crate::settings::efforts(ai, &s.settings, "Reasoning"),
            actions: ReadyActions {
                emphasize,
                open_opencode: "Open OpenCode",
                opencode_setup: "OpenCode setup",
                setup_opencode: "Set up OpenCode",
            },
            access: [address(s), key(s)],
            vpn: machine::VpnView::of(r, &s.settings),
            machine: machine::short(r),
            more: "Machine details",
        }
    }
}
pub(crate) fn address(s: &Snapshot) -> CopyRow {
    CopyRow {
        label: "Base URL",
        shown: s.settings.address(),
        copy: Copy::Address,
    }
}
fn key(s: &Snapshot) -> CopyRow {
    CopyRow {
        label: "API key",
        shown: format!("sk-…{}", s.icepick_key_tail),
        copy: Copy::Key,
    }
}
impl Chart {
    fn of(samples: &Samples, live: bool, now: Now) -> Self {
        let visible = places(samples, now);
        let most = visible.iter().flatten().map(|s| s.writing).fold(0.0, f32::max);
        let ceiling = ceiling(most);
        let column = |s: &Sample| {
            let speed = if s.writing >= 0.5 {
                format!("{} tokens/sec", whole(s.writing))
            } else {
                "Idle".into()
            };
            Column {
                height: (s.writing / ceiling).clamp(0.0, 1.0),
                live: false,
                tip: format!("{speed} · {}", ago(s.at, now)),
            }
        };
        let mut columns: Vec<_> = visible.into_iter().map(|s| s.map(column)).collect();
        if let Some(Some(newest)) = columns.last_mut() {
            newest.live = live;
        }
        let quiet = most < 0.5;
        Self {
            columns,
            ceiling,
            lines: [0.0, 0.5, 1.0].map(|h| (h, whole(h * ceiling))).to_vec(),
            from: "5 min ago",
            to: "now",
            empty: if quiet { "No generation in the last 5 minutes" } else { "" },
            spoken: if quiet {
                "Generation speed: no activity in the last 5 minutes".into()
            } else {
                format!("Generation speed in the last 5 minutes, peak {} tokens/sec", whole(most))
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use chrono::TimeDelta;
    use icepick_fakes::scenes;
    use icepick_model::Phase;

    fn view(name: &str) -> SpeedView {
        let s = scene(name);
        let Phase::Ready(r) = &s.phase else { panic!("{name}") };
        SpeedView::of(r, &s, now())
    }
    fn changed(change: impl Fn(&mut Ready)) -> SpeedView {
        let s = scene("ready");
        let Phase::Ready(mut r) = s.phase.clone() else {
            panic!("ready")
        };
        change(&mut r);
        SpeedView::of(&r, &s, now())
    }
    fn samples(ages: &[i64]) -> Samples {
        let mut out = Samples::default();
        let one = scenes::samples(0, false).last().cloned().expect("a sample");
        for ms in ages {
            out.push(Sample {
                at: now().at - TimeDelta::milliseconds(*ms),
                ..one.clone()
            });
        }
        out
    }
    fn filled(s: &Samples) -> Vec<usize> {
        places(s, now())
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|_| i))
            .collect()
    }

    #[test]
    fn shows_the_speed_of_now_or_of_the_last_answer() {
        let v = view("ready");
        assert_eq!((v.big.as_str(), v.rest, v.unit), ("547", false, "tokens/sec"));
        assert!(!v.actions.emphasize, "active GPU uses plain CTA");
        assert_eq!((v.state.text.to_string(), v.state.tone), ("Generating".into(), Tone::Ice));
        let v = view("ready-quiet");
        assert_eq!((v.rest, v.unit), (true, "tokens/sec (last)"));
        assert!(!v.actions.emphasize);
        assert_eq!(v.state.text.to_string(), "Idle · 0:14");
        let v = view("ready-soon");
        assert!(v.actions.emphasize, "empty chart highlights OpenCode CTA");
        assert_eq!(
            (v.big.as_str(), v.unit, v.chart.empty),
            ("–", "tokens/sec", "No generation in the last 5 minutes")
        );
        assert!(view("ready-first").actions.emphasize, "waiting for requests highlights CTA");
    }
    #[test]
    fn the_scale_fits_the_visible_peak() {
        let v = view("ready");
        assert_eq!(v.chart.columns.len(), 60);
        assert_eq!(v.chart.ceiling, 2000.0);
        assert_eq!(
            [0.0, 500.0, 501.0, 1700.0, 3001.0].map(ceiling),
            [500.0, 500.0, 1000.0, 2000.0, 4000.0]
        );
        let old = Chart::of(&samples(&[360_000]), false, now());
        assert_eq!(old.ceiling, 500.0);
        assert!(!old.empty.is_empty());
        let last = v.chart.columns[59].as_ref().expect("the newest");
        assert_eq!(
            (last.height, last.live, last.tip.as_str()),
            (547.0 / 2000.0, true, "547 tokens/sec · now")
        );
        assert_eq!(
            v.chart.columns[48].as_ref().expect("a column").tip,
            "1,675 tokens/sec · 0:55 ago"
        );
        assert!(v.chart.columns.iter().flatten().filter(|c| c.live).count() == 1);
    }
    #[test]
    fn reports_that_are_a_little_late_leave_no_hole() {
        let ages: Vec<i64> = (0..60).rev().map(|i| i * 5_300).collect();
        assert_eq!(filled(&samples(&ages)), (0..60).collect::<Vec<_>>());
    }
    #[test]
    fn a_laptop_that_slept_leaves_a_hole() {
        assert_eq!(filled(&samples(&[1_000_000, 65_000, 5_000, 0])), [46, 58, 59]);
        assert_eq!(filled(&samples(&[])), [0_usize; 0]);
    }
    #[test]
    fn no_report_for_a_while_is_said_and_not_called_writing() {
        let v = changed(|r| r.samples = samples(&[30_000, 25_000]));
        assert_eq!(
            (v.state.text.to_string(), v.state.tone, v.rest),
            ("No response for 0:25".into(), Tone::Amber, true)
        );
        assert!(v.chart.columns.iter().flatten().all(|c| !c.live));
        assert_eq!(
            filled(&samples(&[30_000, 25_000])),
            [53, 54],
            "stale samples anchor to their actual age before now, leaving trailing gaps"
        );
    }
    #[test]
    fn a_new_gpu_has_no_numbers_yet() {
        let v = changed(|r| (r.samples, r.idle_since) = (Samples::default(), Some(now().at)));
        assert_eq!(
            (v.big.as_str(), v.state.text.to_string()),
            ("–", "Waiting for requests".into())
        );
        assert_eq!(v.facts.map(|(n, _)| n), ["–", "–", "–"]);
        assert_eq!(v.machine, ["RTX 5090 32 GB", "Q4", "65K"]);
    }
    #[test]
    fn the_key_is_never_complete() {
        assert_eq!(view("ready").access[1].shown, "sk-…7e4d");
    }
    #[test]
    fn reasoning_effort_shows_only_the_running_models_levels() {
        let qwen = view("ready");
        fn labels(v: &SpeedView) -> Vec<&str> {
            v.effort.options.iter().map(|o| o.0.as_str()).collect()
        }
        assert_eq!(labels(&qwen), ["Off", "Low", "High", "XHigh"]);
        assert_eq!(qwen.effort.selected, 2);
        let muse = view("ready-muse");
        assert_eq!(labels(&muse), ["Low", "Medium", "High", "XHigh"]);
        assert_eq!(muse.effort.selected, 0);
        // Selecting an option updates the running model's effort even when settings point elsewhere.
        let mut s = scene("ready-muse");
        s.settings = s.settings.with_ai(Ai::Qwen);
        let Phase::Ready(r) = &s.phase else { panic!("ready-muse") };
        let v = SpeedView::of(r, &s, now());
        assert_eq!(v.effort.options[1].1.effort(Ai::Muse), icepick_model::Effort::Medium);
        assert_eq!(v.effort.options[1].1.effort(Ai::Qwen), icepick_model::Effort::High);
    }
}
