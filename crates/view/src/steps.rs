//! The way from one state to the other: checking at launch, the start, the stop.
use crate::{
    Now, Text, Tone,
    format::{clock, file_gb, hourly, money, percent},
};
use icepick_model::{Download, Provider, Starting, Step, StopStep, Stopping, Unsure, market};

/// Loading the model onto the GPU, after the download.
const AFTER_DOWNLOAD_S: i64 = 10;
/// The speed of the first seconds says nothing about the rest.
const TRUST_SPEED_AFTER_S: i64 = 10;
const STOP_S: i64 = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepState {
    Done,
    Now,
    Wait,
}
#[derive(Clone, Debug, PartialEq)]
pub struct StepRow {
    pub name: Text,
    pub state: StepState,
    /// How long it took, how long it runs, or what came out.
    pub right: String,
    pub download: Option<DownloadView>,
}
/// The bar below the running step. `right` of the row is then the percent, in large digits.
#[derive(Clone, Debug, PartialEq)]
pub struct DownloadView {
    pub part: f32,
    pub got: String,
    pub left: String,
}
/// The large clock over the steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Timer {
    pub big: String,
    pub unit: String,
    pub state: String,
    pub tone: Tone,
}
#[derive(Clone, Debug, PartialEq)]
pub struct StepsView {
    /// Only needed in the footer when the timer shows the last response.
    pub footer_billing: Option<String>,
    pub timer: Timer,
    pub note: String,
    pub steps: Vec<StepRow>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct StoppingView {
    pub timer: Timer,
    /// Why it takes longer than usual.
    pub note: String,
    pub steps: Vec<StepRow>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CheckingView {
    pub title: &'static str,
    pub steps: Vec<StepRow>,
}

fn row(name: impl Into<Text>, state: StepState, right: impl Into<String>) -> StepRow {
    StepRow {
        name: name.into(),
        state,
        right: right.into(),
        download: None,
    }
}
fn state<T: Ord>(step: T, now: T) -> StepState {
    match step.cmp(&now) {
        std::cmp::Ordering::Less => StepState::Done,
        std::cmp::Ordering::Equal => StepState::Now,
        std::cmp::Ordering::Greater => StepState::Wait,
    }
}

/// The part of the model that is here, while it is being downloaded.
pub(crate) fn downloaded(s: &Starting) -> Option<f32> {
    (s.step == Step::Download).then(|| s.download.map_or(0.0, part))
}
fn part(d: Download) -> f32 {
    if d.checking {
        1.0
    } else if d.total == 0 {
        0.0
    } else {
        (d.done as f64 / d.total as f64).min(1.0) as f32
    }
}
/// The whole start from 0 to 1. Every step counts the same, so that short steps are seen too.
pub(crate) fn progress(s: &Starting) -> f32 {
    let done = Step::ALL.iter().filter(|x| **x < s.step).count() as f32;
    (done + downloaded(s).unwrap_or(0.0)) / Step::ALL.len() as f32
}
fn seconds_left(d: Download) -> Option<i64> {
    (d.bytes_per_s > 0).then(|| (d.total.saturating_sub(d.done) / d.bytes_per_s) as i64)
}
/// The whole start in seconds, in steps of ten. First from the offer, later from what the download really does.
pub(crate) fn expected_seconds(s: &Starting, now: Now) -> i64 {
    let gone = now.since(s.since);
    let real = match (s.step, s.download) {
        (Step::Download, Some(d)) if d.checking => Some(gone),
        (Step::Download, Some(d)) if !s.silent && now.since(s.step_since) >= TRUST_SPEED_AFTER_S => {
            seconds_left(d).map(|left| gone + left)
        }
        (Step::Load | Step::Ready, _) => Some((s.step_since - s.since).num_seconds()),
        _ => None,
    };
    real.map_or_else(
        || market::start_seconds(&s.offer, s.ai).into(),
        |s| (s + AFTER_DOWNLOAD_S + 5) / 10 * 10,
    )
}

impl StepsView {
    pub fn of(s: &Starting, now: Now) -> Self {
        let heard = now.since(s.heard);
        let mut billing = s.rental.as_ref().map(|r| {
            let rate = hourly(r.offer.price);
            if r.pod.is_empty() {
                format!("May be billing {rate}")
            } else {
                format!("Billing {rate} · {}", money(r.spent(now.at)))
            }
        });
        Self {
            timer: Timer {
                big: clock(now.since(s.since)),
                unit: format!("of ~{}", clock(expected_seconds(s, now))),
                state: if s.silent {
                    format!("Updated {heard}s ago")
                } else {
                    billing.take().unwrap_or_else(|| "Not billed yet".into())
                },
                tone: if s.silent { Tone::Amber } else { Tone::Plain },
            },
            footer_billing: billing,
            note: note(s),
            steps: Step::ALL.into_iter().map(|step| step_row(s, step, now)).collect(),
        }
    }
}
fn note(s: &Starting) -> String {
    if s.silent {
        let provider = s.offer.provider();
        return match &s.rental {
            None => format!("{provider} isn't responding. Wait or cancel start."),
            // The rent request is out.
            Some(r) if r.pod.is_empty() => {
                format!("{provider} isn't responding — the GPU may already be billing. Wait or cancel start.")
            }
            Some(_) => "The GPU stopped responding, but is still billing. Wait or cancel start.".into(),
        };
    }
    let why = s.note.as_deref().unwrap_or_default();
    if s.attempt > 1 && (s.attempt as usize) <= market::MOST_TRIES {
        format!("Attempt {} of {}. {why}", s.attempt, market::MOST_TRIES)
            .trim_end()
            .into()
    } else {
        why.into()
    }
}
fn step_row(s: &Starting, step: Step, now: Now) -> StepRow {
    let state = state(step, s.step);
    let took = s.took.iter().find(|(x, _)| *x == step);
    let mut row = row(
        step.label(),
        state,
        match state {
            StepState::Done => took.map(|(_, seconds)| clock(*seconds)).unwrap_or_default(),
            StepState::Now => clock(now.since(s.step_since)),
            StepState::Wait => String::new(),
        },
    );
    if state == StepState::Now
        && let Some(part) = downloaded(s)
    {
        row.right = percent(part);
        row.download = Some(download_view(s, part));
    }
    row
}
fn download_view(s: &Starting, part: f32) -> DownloadView {
    let gpu = s.rental.as_ref().map_or(&s.offer.gpu, |r| r.gpu());
    let d = s.download.filter(|d| d.total > 0).unwrap_or(Download {
        total: s.ai.download_for_gpu(gpu),
        ..s.download.unwrap_or_default()
    });
    let total = file_gb(d.total);
    let left = match seconds_left(d) {
        _ if d.checking => "Verifying files…".into(),
        _ if s.silent => "Last known".into(),
        Some(left) => format!("{} MB/s · {} left", d.bytes_per_s / 1_000_000, clock(left)),
        None => "Waiting for transfer…".into(),
    };
    DownloadView {
        part,
        got: if d.checking {
            format!("{total} GB downloaded")
        } else {
            format!("{} / {total} GB", file_gb(d.done.min(d.total)))
        },
        left,
    }
}

impl StoppingView {
    pub fn of(s: &Stopping, now: Now) -> Self {
        let gone = now.since(s.since);
        let steps = [
            (StopStep::Disconnect, "Close tunnel".into()),
            (
                StopStep::Delete,
                Text::from("Delete pod on ").provider(s.rental.offer.provider()),
            ),
            (StopStep::Confirm, "Confirm deletion".into()),
        ];
        Self {
            timer: Timer {
                big: clock(gone),
                unit: if s.note.is_some() {
                    "of up to 3 min".into()
                } else if gone <= 2 * STOP_S {
                    format!("of ~{STOP_S}s")
                } else {
                    "taking longer than usual".into()
                },
                state: format!(
                    "Still billing {} until {} confirms",
                    hourly(s.rental.offer.price),
                    s.rental.offer.provider()
                ),
                tone: Tone::Amber,
            },
            steps: steps
                .into_iter()
                .map(|(step, name)| {
                    let unclear = step == StopStep::Confirm && s.note.is_some();
                    row(name, state(step, s.step), if unclear { "Not confirmed" } else { "" })
                })
                .collect(),
            note: s.note.clone().unwrap_or_default(),
        }
    }
}
impl CheckingView {
    pub fn of(asked: &[(Provider, bool)], unsure: &[Unsure]) -> Self {
        let line = |&(p, done): &(Provider, bool)| {
            let (state, right) = if done && unsure.iter().any(|u| u.provider == p) {
                // No tick: a GPU may be on there.
                (StepState::Wait, "No response")
            } else if done {
                (StepState::Done, "Nothing running")
            } else {
                (StepState::Now, "Checking…")
            };
            row(Text::default().provider(p), state, right)
        };
        Self {
            title: "Checking for running GPUs",
            steps: asked.iter().map(line).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::now;
    use chrono::TimeDelta;
    use icepick_fakes::scenes;

    fn running(v: &StepsView) -> &StepRow {
        v.steps.iter().find(|r| r.state == StepState::Now).expect("a running step")
    }
    #[test]
    fn steps_are_done_running_or_waiting() {
        use StepState::{Done, Now, Wait};
        let v = StepsView::of(&scenes::starting(119), now());
        assert_eq!(
            v.steps.iter().map(|r| r.state).collect::<Vec<_>>(),
            [Done, Done, Done, Done, Now, Wait, Wait]
        );
        assert_eq!(v.steps[1].right, "0:25");
        let d = running(&v).download.as_ref().expect("the download");
        assert_eq!(
            (running(&v).right.as_str(), d.got.as_str(), d.left.as_str()),
            ("60%", "22.1 / 36.2 GB", "283 MB/s · 0:50 left")
        );
    }
    #[test]
    fn billing_moves_to_the_footer_only_when_the_timer_shows_the_last_response() {
        let mut s = scenes::starting(119);
        let active = StepsView::of(&s, now());
        assert_eq!(active.timer.state, "Billing $0.63/hr · $0.02");
        assert_eq!(active.footer_billing, None);
        s.silent = true;
        let silent = StepsView::of(&s, now());
        assert!(silent.timer.state.starts_with("Updated "));
        assert_eq!(silent.footer_billing, Some(active.timer.state));
    }
    #[test]
    fn the_expected_time_follows_the_real_download() {
        let mut s = scenes::starting(119);
        assert_eq!(expected_seconds(&s, now()), 180);
        s.download.as_mut().expect("the download").bytes_per_s = 100_000_000;
        assert_eq!(expected_seconds(&s, now()), 270);
        s.download.as_mut().expect("the download").bytes_per_s = 0;
        assert_eq!(expected_seconds(&s, now()), 210, "back to the estimate of the offer");
        assert_eq!(expected_seconds(&scenes::starting(20), now()), 210);
        assert_eq!(
            expected_seconds(&scenes::starting(43), now()),
            210,
            "too early to trust the speed"
        );
        assert_eq!(expected_seconds(&scenes::starting(171), now()), 180);
    }
    #[test]
    fn a_download_without_numbers_shows_no_nonsense() {
        let mut s = scenes::starting(60);
        for download in [None, Some(Download::default())] {
            s.download = download;
            let v = StepsView::of(&s, now());
            let d = running(&v).download.clone().expect("the download");
            assert_eq!(
                (running(&v).right.as_str(), d.got.as_str(), d.left.as_str()),
                ("0%", "0.0 / 37.1 GB", "Waiting for transfer…")
            );
        }
        s.download = Some(Download {
            done: 50,
            total: 40,
            bytes_per_s: 1,
            checking: false,
        });
        assert_eq!(progress(&s), 5.0 / 7.0);
    }
    #[test]
    fn twenty_four_gb_qwen_download_uses_exact_q3_size() {
        let mut s = scenes::starting(60);
        let gpu = icepick_model::Gpu {
            name: "RTX PRO 4000".into(),
            vram_gb: 24,
            vram_mib: Some(24_467),
        };
        s.offer.gpu = gpu.clone();
        if let Some(rental) = &mut s.rental {
            rental.offer.gpu = gpu;
        }
        s.download = None;
        let v = StepsView::of(&s, now());
        let d = running(&v).download.as_ref().expect("the download");
        assert_eq!(d.got, "0.0 / 31.8 GB");
    }
    #[test]
    fn notes_tell_what_happened_before() {
        let mut s = scenes::starting(60);
        assert_eq!(note(&s), "");
        s.attempt = 10;
        assert_eq!(note(&s), "Attempt 10 of 10.");
        s.attempt = 3;
        s.note = Some("The last one did not answer.".into());
        assert_eq!(note(&s), "Attempt 3 of 10. The last one did not answer.");
        s.silent = true;
        assert!(note(&s).contains("still billing"));
        s.rental.as_mut().expect("a rental").pod.clear();
        assert!(note(&s).contains("may already be billing"));
        s.rental = None;
        assert_eq!(note(&s), "Lium isn't responding. Wait or cancel start.");
    }
    #[test]
    fn a_slow_stop_does_not_promise_ten_seconds() {
        let mut s = Stopping {
            rental: scenes::rental(100),
            since: now().at,
            step: StopStep::Confirm,
            note: None,
        };
        assert_eq!(StoppingView::of(&s, now()).timer.unit, "of ~10s");
        s.since -= TimeDelta::seconds(45);
        let v = StoppingView::of(&s, now());
        assert_eq!(
            (v.timer.big.as_str(), v.timer.unit.as_str()),
            ("0:45", "taking longer than usual")
        );
        assert_eq!(v.steps[2].state, StepState::Now);
    }
}
