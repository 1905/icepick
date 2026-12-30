//! The left column: state, money, end, one button. And the item in the menu bar.
use crate::{
    Act, Ask, BudgetNotice, Doubt, Icon, Now, Selector, Text, Tone,
    doubt::other_place,
    format::{clock, context_short, hourly, money, names, percent},
    market::Target,
    settings::models,
    speed, stats, steps,
};
use icepick_model::{Ai, Command, Failure, Gpu, OfferId, Phase, Provider, Ready, Rental, Settings, Snapshot, Step, Usd, market};

#[derive(Clone, Debug, PartialEq)]
pub struct RailView {
    pub word: &'static str,
    /// In between two states: the letters, the bar and the light move. Otherwise everything stands still.
    pub moving: bool,
    pub mountain: Mountain,
    pub place: Text,
    /// Compact hardware fit readout (`24 GB · UD-Q3_K_XL · 65K`), empty when no GPU is shown.
    pub fit: String,
    /// Nothing while nothing is spent.
    pub money: Option<Money>,
    pub end: End,
    /// Spending-limit warning (80–99%) or reached notice (100%+), clickable to open Stats limits.
    pub budget: Option<BudgetNotice>,
    /// Above the button: what a start would load. Nothing while a GPU is on, because its model stays.
    pub model: Option<Selector<Settings>>,
    /// Compact label making clear that Icepick runs uncensored (abliterated) models.
    pub model_tag: Option<&'static str>,
    pub button: MainButton,
}
/// What the mountain shows. It is lit only while a GPU can cost money.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mountain {
    pub mood: Mood,
    pub lit: Lit,
    /// How high the light stands: 0 is the foot, 1 the summit. A little more also lights the last facet.
    pub level: f32,
    /// A light sweeps over the dark mountain.
    pub search: bool,
    /// Strength of the beam from the sky.
    pub beam: f32,
    /// The model writes: a glint runs over the ice.
    pub glint: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mood {
    Dark,
    Dawn,
    Ice,
    Amber,
    Red,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lit {
    Nothing,
    All,
    Summit,
    /// Every second facet: nobody knows if it is still on.
    Half,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Money {
    pub big: String,
    pub label: &'static str,
    pub line: Text,
    /// Money is running: the big number is ice blue.
    pub live: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct End {
    pub gauge: Option<Gauge>,
    pub text: Text,
    pub more: String,
    /// The color of the gauge, and of the strong part when it is more than ice.
    pub tone: Tone,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gauge {
    /// Time that is left, from 0 to 1.
    Left(f32),
    /// Progress of a start, from 0 to 1, in violet.
    Progress(f32),
    /// Nobody knows how long: a piece runs from side to side.
    Free,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MainButton {
    pub label: &'static str,
    pub icon: Option<Icon>,
    pub look: Look,
    /// `None`: the button is there, but inactive.
    pub act: Option<Act>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// Ice blue.
    Start,
    /// White.
    Stop,
    /// Red.
    Danger,
}

impl RailView {
    /// `pick` is the offer that the user chose in the market, `None` leaves it to the best pick.
    pub fn of(s: &Snapshot, pick: Option<&OfferId>, now: Now) -> Self {
        let target = Target::of(s, pick);
        let model = model(s);
        let model_tag = (model.is_some() || matches!(s.phase, Phase::Setup)).then_some("Uncensored · abliterated");
        Self {
            word: word(&s.phase),
            moving: s.phase.moving(),
            mountain: Mountain::of(s, now),
            place: place(s, &target),
            fit: fit(s, &target),
            money: money_of(s, now),
            end: end(s, &target, now),
            budget: stats::rail_budget_notice(s, now),
            model,
            model_tag,
            button: button(s, &target, now),
        }
    }
}
/// What the next start would load.
pub(crate) fn model(s: &Snapshot) -> Option<Selector<Settings>> {
    nothing_rented(&s.phase).then(|| models(&s.settings))
}
fn word(phase: &Phase) -> &'static str {
    match phase {
        Phase::Checking { .. } => "CHECKING",
        Phase::Setup => "SETUP",
        Phase::Off { .. } => "OFF",
        Phase::Starting(_) => "STARTING",
        Phase::Ready(_) => "ON",
        Phase::Stopping(_) => "STOPPING",
        Phase::Failed(_) => "FAILED",
    }
}

impl Mountain {
    const FULL: f32 = 1.1;
    /// A stop takes only a part of the light: the rest goes when the provider confirms.
    const STOPPING: f32 = 0.47;
    fn of(s: &Snapshot, now: Now) -> Self {
        let dark = Mountain {
            mood: Mood::Dark,
            lit: Lit::Nothing,
            level: Self::FULL,
            search: false,
            beam: 0.0,
            glint: false,
        };
        match &s.phase {
            Phase::Setup | Phase::Off { .. } => dark,
            Phase::Checking { known: Some(_), .. } => Mountain {
                mood: Mood::Dawn,
                lit: Lit::Half,
                search: true,
                ..dark
            },
            Phase::Checking { .. } => Mountain { search: true, ..dark },
            Phase::Starting(x) if x.step == Step::Rent => Mountain {
                mood: Mood::Dawn,
                // Once the request is out, nobody knows if one is on.
                lit: if x.rental.is_some() { Lit::Half } else { Lit::Nothing },
                // From here it climbs.
                level: 0.0,
                search: true,
                ..dark
            },
            Phase::Starting(x) => Mountain {
                mood: Mood::Dawn,
                lit: Lit::All,
                level: steps::progress(x) * 1.04,
                ..dark
            },
            Phase::Ready(r) if Ending::of(r, now).soon().is_some() => Mountain {
                mood: Mood::Amber,
                lit: Lit::Summit,
                ..dark
            },
            Phase::Ready(r) => {
                let busy = r.idle_since.is_none() && !r.restarting && speed::silent_for(r, now).is_none();
                Mountain {
                    mood: Mood::Ice,
                    lit: Lit::All,
                    beam: if busy { 1.0 } else { 0.42 },
                    glint: busy,
                    ..dark
                }
            }
            Phase::Stopping(_) => Mountain {
                mood: Mood::Dawn,
                lit: Lit::All,
                level: Self::STOPPING,
                ..dark
            },
            Phase::Failed(f) if f.rental.is_none() => dark,
            Phase::Failed(f) => Mountain {
                mood: Mood::Red,
                lit: if may_be_off(&f.why) { Lit::Half } else { Lit::All },
                ..dark
            },
        }
    }
}

/// The button starts one, as far as the provider is connected.
fn nothing_rented(phase: &Phase) -> bool {
    matches!(phase, Phase::Off { .. }) || matches!(phase, Phase::Failed(f) if f.rental.is_none())
}
/// Nobody knows whether this GPU is still on.
pub(crate) fn may_be_off(why: &Failure) -> bool {
    matches!(why, Failure::StopUnconfirmed | Failure::OtherAccount)
}
/// The rent request is out, and its answer is not here.
fn asked_for(r: &Rental) -> bool {
    r.pod.is_empty()
}

fn place(s: &Snapshot, target: &Target) -> Text {
    let nothing = || match Doubt::of(s) {
        Some(_) => "A GPU may be running".into(),
        None => "No GPU running".into(),
    };
    let at = |o: &icepick_model::Offer| {
        let line = Text::from(format!("{} on ", o.gpu.name)).provider(o.provider());
        if o.place.label.is_empty() {
            line
        } else {
            line.plain(format!(", {}", o.place.label))
        }
    };
    match &s.phase {
        Phase::Checking { known: Some(r), .. } => at(&r.offer),
        Phase::Checking { .. } => "Checking for running GPUs".into(),
        Phase::Starting(x) if x.step == Step::Rent => Text::from("Renting on ").provider(x.offer.provider()),
        Phase::Starting(x) => at(&x.offer),
        Phase::Ready(r) => at(&r.rental.offer),
        Phase::Stopping(x) => at(&x.rental.offer),
        Phase::Failed(f) => match &f.rental {
            None => nothing(),
            Some(r) if may_be_off(&f.why) => Text::from("May still run on ").provider(r.offer.provider()),
            Some(r) => Text::from("Still rented on ").provider(r.offer.provider()),
        },
        Phase::Setup | Phase::Off { .. } => target.offer().map_or_else(nothing, at),
    }
}
fn fit(s: &Snapshot, target: &Target) -> String {
    let info = match &s.phase {
        Phase::Checking { known: Some(r), .. } => Some((r.gpu(), r.ai(), r.context())),
        Phase::Stopping(x) => Some((x.rental.gpu(), x.rental.ai(), x.rental.context())),
        Phase::Ready(r) => Some((r.rental.gpu(), r.rental.ai(), r.rental.context())),
        Phase::Starting(x) if x.step != Step::Rent => {
            let gpu = x.rental.as_ref().map_or(&x.offer.gpu, Rental::gpu);
            let ctx = x
                .rental
                .as_ref()
                .map_or_else(|| x.ai.context_for_gpu(gpu, s.settings.context), Rental::context);
            Some((gpu, x.ai, ctx))
        }
        Phase::Setup | Phase::Off { .. } => target.offer().map(|o| {
            let ai = s.settings.ai;
            (&o.gpu, ai, ai.context_for_gpu(&o.gpu, s.settings.context))
        }),
        _ => None,
    };
    let Some((gpu, ai, ctx)) = info else {
        return String::new();
    };
    fit_of(ai, gpu, ctx).unwrap_or_default()
}
/// `32 GB · UD-Q4_K_XL · 65K`. `None`: the model does not run on this card.
pub(crate) fn fit_of(ai: Ai, gpu: &Gpu, context: u32) -> Option<String> {
    let quant = ai.quant_full(gpu)?;
    Some(format!("{} GB · {quant} · {}", gpu.vram_gb, context_short(context)))
}
pub(crate) fn money_of(s: &Snapshot, now: Now) -> Option<Money> {
    let still = |big: String, label, line: Text| {
        Some(Money {
            big,
            label,
            line,
            live: false,
        })
    };
    if let Some(r) = s.phase.rental() {
        let checking = matches!(&s.phase, Phase::Checking { .. });
        let unsure = checking || asked_for(r) || matches!(&s.phase, Phase::Failed(f) if may_be_off(&f.why));
        let price = hourly(r.offer.price);
        return Some(Money {
            big: money(r.spent(now.at)),
            label: if unsure { "so far" } else { "spent" },
            line: if unsure {
                let still = if asked_for(r) && !checking {
                    "rented"
                } else {
                    "still running"
                };
                format!("{price} if {still}").into()
            } else {
                format!("{price} · on for {}", clock(r.seconds(now.at))).into()
            },
            live: true,
        });
    }
    match &s.phase {
        Phase::Checking { .. } => still("–".into(), "spent", "Unknown".into()),
        Phase::Off { last: Some(last) } if money(last.spent) != money(Usd::ZERO) => {
            // There is room for two words beside the large number.
            let (label, line) = if last.at_most {
                ("at most", "Last session · ")
            } else {
                ("last session", "")
            };
            let line = Text::from(format!("{line}{} on ", clock(last.seconds))).provider(last.provider);
            still(money(last.spent), label, line)
        }
        _ if Doubt::of(s).is_some() => still("–".into(), "spent", "Unknown".into()),
        _ => None,
    }
}

/// What ends a running session next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ending {
    /// A request runs.
    Busy,
    Idle {
        left: i64,
        soon: bool,
    },
    /// The longest session is reached, even in the middle of an answer.
    Hard {
        left: i64,
    },
}
impl Ending {
    const SOON_S: i64 = 300;
    fn of(r: &Ready, now: Now) -> Self {
        let limit = idle_limit(r);
        let hard = now.until(r.ends);
        let idle = r.idle_since.map(|t| (limit - now.since(t)).max(0));
        if hard < Self::SOON_S && idle.is_none_or(|left| hard <= left) {
            return Ending::Hard { left: hard };
        }
        // A short limit would otherwise warn in every small pause.
        idle.map_or(Ending::Busy, |left| Ending::Idle {
            left,
            soon: left < Self::SOON_S.min(limit / 3),
        })
    }
    fn words(self) -> String {
        match self {
            Ending::Busy => String::new(),
            Ending::Idle { left: 0, .. } | Ending::Hard { left: 0 } => "Auto-stopping now".into(),
            Ending::Idle { left, .. } => format!("Auto-stops in {}", clock(left)),
            Ending::Hard { left } => format!("Auto-stops in {}", clock(left)),
        }
    }
    fn menu_words(self) -> String {
        match self {
            Ending::Busy => String::new(),
            Ending::Idle { left: 0, .. } | Ending::Hard { left: 0 } => "Auto-stopping now".into(),
            Ending::Idle { left, .. } => format!("Auto-stops in {} (idle)", clock(left)),
            Ending::Hard { left } => format!("Auto-stops in {} (max limit)", clock(left)),
        }
    }
    /// Seconds to the end, if it is time to say so.
    fn soon(self) -> Option<i64> {
        match self {
            Ending::Hard { left } | Ending::Idle { left, soon: true } => Some(left),
            _ => None,
        }
    }
}
/// The end that comes next, if it is time to say so.
pub(crate) fn soon(r: &Ready, now: Now) -> Option<String> {
    let ending = Ending::of(r, now);
    ending.soon().filter(|_| !r.restarting).map(|_| ending.menu_words())
}
fn idle_limit(r: &Ready) -> i64 {
    i64::from(r.idle_minutes) * 60
}
pub(crate) fn ready_end(r: &Ready, now: Now) -> End {
    let ending = Ending::of(r, now);
    let part = |left: i64| Some(Gauge::Left((left as f32 / idle_limit(r).max(1) as f32).min(1.0)));
    let (gauge, text) = match ending {
        Ending::Busy => (Some(Gauge::Left(1.0)), format!("Auto-stop: {}m idle", r.idle_minutes)),
        Ending::Idle { left, .. } | Ending::Hard { left } => (part(left), ending.words()),
    };
    let most = r.rental.spent(r.ends);
    // On providers without server-side idle stop, this computer must stay awake to trigger it.
    let caveat = match ending {
        Ending::Hard { left } if left > 0 => " (max limit)",
        Ending::Busy if !r.rental.offer.provider().stops_when_idle() => " if your computer stays awake",
        Ending::Idle { left, .. } if left > 0 => {
            if r.rental.offer.provider().stops_when_idle() {
                " (idle)"
            } else {
                " if your computer stays awake"
            }
        }
        _ => "",
    };
    let text = Text::default().strong(text);
    End {
        gauge,
        text: if caveat.is_empty() { text } else { text.plain(caveat) },
        more: format!("Hard stop {} · max {}", now.wall(r.ends), money(most)),
        tone: if ending.soon().is_some() { Tone::Amber } else { Tone::Ice },
    }
}
pub(crate) fn end(s: &Snapshot, target: &Target, now: Now) -> End {
    let end = end_of_this(s, target, now);
    let Some(place) = other_place(s).filter(|_| s.phase.paying() || !matches!(s.phase, Phase::Off { .. } | Phase::Setup)) else {
        return end;
    };
    let also = format!("Also running: {place}");
    if end.tone == Tone::Red {
        return End { more: also, ..end };
    }
    // A second GPU is worse than a limit that is minutes or hours away.
    End {
        more: end.text.to_string(),
        text: Text::default().strong(also),
        tone: Tone::Amber,
        ..end
    }
}
fn end_of_this(s: &Snapshot, target: &Target, now: Now) -> End {
    let say = |text: Text, tone| End {
        gauge: None,
        text,
        more: String::new(),
        tone,
    };
    let strong = |text: String| Text::default().strong(text);
    if let Some(doubt) = Doubt::of(s).filter(|_| nothing_rented(&s.phase)) {
        return End {
            more: Doubt::MORE.into(),
            ..say(strong(doubt.who), if doubt.asking { Tone::Plain } else { Tone::Amber })
        };
    }
    match &s.phase {
        Phase::Checking { asked, .. } => {
            let open: Vec<Provider> = asked.iter().filter(|(_, done)| !done).map(|(p, _)| *p).collect();
            let text = if open.is_empty() {
                "All providers checked".into()
            } else {
                format!("Checking {}…", names(&open))
            };
            End {
                gauge: Some(Gauge::Free),
                ..say(text.into(), Tone::Plain)
            }
        }
        Phase::Setup => say("Connect a provider first".into(), Tone::Plain),
        Phase::Off { .. } => target_end(s, target),
        Phase::Starting(x) if x.silent => say(strong(format!("No response for {}", clock(now.since(x.heard)))), Tone::Amber),
        Phase::Starting(x) if x.step == Step::Rent => End {
            gauge: Some(Gauge::Free),
            ..say(
                strong(match x.rental {
                    Some(_) => format!("Waiting for {}…", x.offer.provider()),
                    None => "Finding a GPU…".into(),
                }),
                Tone::Plain,
            )
        },
        Phase::Starting(x) => {
            let left = steps::expected_seconds(x, now) - now.since(x.since);
            let text = if left > 0 {
                format!("Ready in ~{}", clock(left))
            } else {
                "Taking longer…".into()
            };
            End {
                gauge: Some(Gauge::Progress(steps::progress(x))),
                ..say(strong(text), Tone::Plain)
            }
        }
        Phase::Ready(r) => ready_end(r, now),
        Phase::Stopping(x) => End {
            gauge: Some(Gauge::Free),
            more: x.note.as_ref().map(|_| "May take up to 3 min".into()).unwrap_or_default(),
            ..say(
                format!("Still billing until {} confirms", x.rental.offer.provider()).into(),
                Tone::Plain,
            )
        },
        Phase::Failed(f) if f.rental.is_none() => match target.offer() {
            Some(_) => target_end(s, target),
            None => say("No GPU running".into(), Tone::Plain),
        },
        Phase::Failed(f) if f.why == Failure::StopUnconfirmed => say(strong("Stop not confirmed".into()), Tone::Red),
        Phase::Failed(f) if f.why == Failure::OtherAccount => say(strong("Not visible on new key".into()), Tone::Red),
        Phase::Failed(_) => say(strong("Still billing until stopped".into()), Tone::Red),
    }
}
/// What Start would rent, or why it cannot.
fn target_end(s: &Snapshot, target: &Target) -> End {
    let (text, more) = match target {
        Target::Ready { offer, .. } => {
            let start = clock(market::start_seconds(offer, s.settings.ai).into());
            let more = match s.phase {
                // The place line says that nothing is rented, so the provider is named here.
                Phase::Failed(_) => format!("On {} · ready in ~{start}", offer.provider()),
                _ => format!("Ready in ~{start}"),
            };
            let more = if offer.has_download_fee(s.settings.ai) {
                format!("~{start} · {}", crate::market::fee(offer, s.settings.ai))
            } else {
                more
            };
            (hourly(offer.price), more)
        }
        Target::Blocked { offer, why } => (crate::market::what_to_do(*why, offer.provider()), hourly(offer.price)),
        Target::Gone => ("GPU was taken".into(), "Choose another".into()),
        Target::Nothing => {
            return End {
                gauge: None,
                text: crate::market::nothing_to_pick(s).into(),
                more: String::new(),
                tone: Tone::Plain,
            };
        }
    };
    End {
        gauge: None,
        text: Text::default().strong(text),
        more,
        tone: if matches!(target, Target::Blocked { .. }) {
            Tone::Amber
        } else {
            Tone::Plain
        },
    }
}
pub(crate) fn button(s: &Snapshot, target: &Target, now: Now) -> MainButton {
    let make = |label, icon, look, act| MainButton { label, icon, look, act };
    let stop = Some(Act::Ask(Ask::Stop));
    let start_act = if stats::enforced_start_block(s, now).is_some() {
        None
    } else {
        target
            .start()
            .map(|act| if s.unsure.is_empty() { act } else { Act::Ask(Ask::Start) })
    };
    let stop_label = match s.phase.rental().filter(|_| !s.others.is_empty()).map(|r| r.offer.provider()) {
        Some(Provider::Lium) => "Stop Lium GPU",
        Some(Provider::Vast) => "Stop Vast GPU",
        Some(Provider::RunPod) => "Stop RunPod GPU",
        None => "Stop GPU",
    };
    match &s.phase {
        Phase::Checking { known: Some(_), .. } => make(stop_label, Some(Icon::Stop), Look::Stop, stop),
        Phase::Checking { .. } => make("Checking…", Some(Icon::Ring), Look::Start, None),
        Phase::Setup | Phase::Off { .. } => make("Start GPU", Some(Icon::Start), Look::Start, start_act),
        Phase::Starting(_) => make("Cancel start", Some(Icon::Stop), Look::Stop, stop),
        Phase::Ready(_) => make(stop_label, Some(Icon::Stop), Look::Stop, stop),
        Phase::Stopping(_) => make("Stopping…", Some(Icon::Ring), Look::Stop, None),
        Phase::Failed(f) if f.rental.is_none() => {
            // The line above the button says what this start would rent, and for how much.
            let label = if matches!(target, Target::Ready { own: false, .. }) {
                "Start best pick"
            } else {
                "Try again"
            };
            make(label, Some(Icon::Start), Look::Start, start_act)
        }
        // The user already said yes to this stop, so there is nothing to ask again.
        Phase::Failed(f) if f.why == Failure::StopUnconfirmed => {
            make("Stop again", Some(Icon::Stop), Look::Danger, Some(Act::Send(Command::Stop)))
        }
        Phase::Failed(_) => make(stop_label, Some(Icon::Stop), Look::Danger, stop),
    }
}

/// The item in the menu bar: the state, never money.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuBarView {
    pub text: String,
    pub moving: bool,
}
impl MenuBarView {
    pub fn of(s: &Snapshot, now: Now) -> Self {
        let text = match &s.phase {
            Phase::Checking { .. } => "Checking".into(),
            Phase::Setup => "Setup".into(),
            Phase::Off { .. } => "Off".into(),
            Phase::Starting(x) => steps::downloaded(x).map_or_else(|| "Starting".into(), percent),
            Phase::Ready(r) => {
                let soon = Ending::of(r, now).soon();
                match soon {
                    _ if r.restarting => "Restarting".into(),
                    Some(left) => format!("Stops in {}", clock(left)),
                    None => "On".into(),
                }
            }
            Phase::Stopping(_) => "Stopping".into(),
            Phase::Failed(_) => "Failed".into(),
        };
        Self {
            text,
            moving: s.phase.moving(),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use chrono::TimeDelta;
    use icepick_fakes::scenes;

    fn rail(s: &Snapshot) -> RailView {
        RailView::of(s, None, now())
    }
    /// A session that is on, idle for so long, with this much time to its hard end.
    fn on(idle: Option<i64>, hard_s: i64, idle_minutes: u32) -> Snapshot {
        let mut s = scene("ready");
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.idle_since = idle.map(|i| now().at - TimeDelta::seconds(i));
        r.ends = now().at + TimeDelta::seconds(hard_s);
        r.idle_minutes = idle_minutes;
        s
    }

    #[test]
    fn the_light_is_on_only_while_money_can_run() {
        for scene in scenes::all() {
            let v = rail(&scene.snapshot);
            let paying = scene.snapshot.phase.paying();
            assert_eq!(v.mountain.lit != Lit::Nothing, paying, "{}", scene.name);
            assert_eq!(v.money.as_ref().is_some_and(|m| m.live), paying, "{}", scene.name);
            // A number that says nothing is noise.
            assert!(paying || v.money.is_none_or(|m| m.big != "$0.00"), "{}", scene.name);
            assert_eq!(v.moving, scene.snapshot.phase.moving(), "{}", scene.name);
        }
    }
    #[test]
    fn whoever_pays_can_always_stop() {
        for scene in scenes::all() {
            let button = rail(&scene.snapshot).button;
            let stops = matches!(button.act, Some(Act::Ask(Ask::Stop) | Act::Send(Command::Stop)));
            let deleting = matches!(scene.snapshot.phase, Phase::Stopping(_));
            assert!(!scene.snapshot.phase.paying() || stops || deleting, "{}", scene.name);
        }
    }
    #[test]
    fn the_end_warns_before_an_idle_stop() {
        let text = |s: &Snapshot| (rail(s).end.text.to_string(), rail(s).end.tone, rail(s).mountain.mood);
        assert_eq!(
            text(&on(None, 9999, 30)),
            (
                "Auto-stop: 30m idle if your computer stays awake".into(),
                Tone::Ice,
                Mood::Ice
            )
        );
        assert_eq!(
            text(&on(Some(1500), 9999, 30)),
            ("Auto-stops in 5:00 if your computer stays awake".into(), Tone::Ice, Mood::Ice)
        );
        assert_eq!(
            text(&on(Some(1501), 9999, 30)),
            (
                "Auto-stops in 4:59 if your computer stays awake".into(),
                Tone::Amber,
                Mood::Amber
            )
        );
        assert_eq!(text(&on(Some(1900), 9999, 30)).0, "Auto-stopping now");
        assert_eq!(MenuBarView::of(&on(Some(1524), 9999, 30), now()).text, "Stops in 4:36");
    }
    #[test]
    fn a_short_idle_limit_does_not_warn_in_every_pause() {
        assert_eq!(rail(&on(Some(5), 9999, 5)).end.tone, Tone::Ice);
        assert_eq!(rail(&on(Some(201), 9999, 5)).end.tone, Tone::Amber);
    }
    #[test]
    fn the_hard_end_warns_also_while_the_model_writes() {
        let v = rail(&on(None, 250, 30));
        assert_eq!(
            (v.end.text.to_string(), v.end.tone),
            ("Auto-stops in 4:10 (max limit)".into(), Tone::Amber)
        );
        assert_eq!(MenuBarView::of(&on(None, 250, 30), now()).text, "Stops in 4:10");
        // The idle stop comes first.
        let text = rail(&on(Some(1700), 250, 30)).end.text.to_string();
        assert_eq!(text, "Auto-stops in 1:40 if your computer stays awake");
    }
    /// On Lium only this computer counts the idle minutes, and one that sleeps does not count.
    #[test]
    fn a_machine_that_ends_itself_needs_nobody_awake() {
        for (idle, words) in [(None, "Auto-stop: 30m idle"), (Some(1500), "Auto-stops in 5:00 (idle)")] {
            let mut s = on(idle, 9999, 30);
            assert!(rail(&s).end.text.to_string().ends_with("if your computer stays awake"));
            let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
            r.rental.offer.id.provider = Provider::Vast;
            assert_eq!(rail(&s).end.text.to_string(), words);
        }
    }
    #[test]
    fn the_menu_bar_never_shows_money() {
        assert!(
            scenes::all()
                .iter()
                .all(|s| !MenuBarView::of(&s.snapshot, now()).text.contains('$'))
        );
    }
    #[test]
    fn nothing_moves_and_nothing_shines_when_the_machine_is_silent() {
        let mut s = scene("ready");
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        let mut old = r.samples.last().cloned().expect("a sample");
        old.at -= TimeDelta::seconds(60);
        r.samples = Default::default();
        r.samples.push(old);
        assert!(rail(&scene("ready")).mountain.glint && !rail(&s).mountain.glint);
    }
    #[test]
    fn start_rents_the_own_pick_or_leaves_it_to_the_best_one() {
        let s = scene("off");
        let own = s
            .market
            .offers
            .iter()
            .find(|o| o.price == Usd::cents(80) && o.gpu.name == "RTX 5090")
            .expect("an offer");
        let v = RailView::of(&s, Some(&own.id), now());
        assert_eq!(v.button.act, Some(Act::Send(Command::Start(Some(own.id.clone())))));
        assert_eq!(v.place.to_string(), "RTX 5090 on Lium, Slovakia");
        assert_eq!(v.fit, "32 GB · UD-Q4_K_XL · 65K");
        assert_eq!(rail(&s).button.act, Some(Act::Send(Command::Start(None))));
        assert_eq!(rail(&scene("ready-muse")).fit, "32 GB · NVFP4T · 131K");
    }
    #[test]
    fn the_model_can_be_chosen_only_where_a_start_loads_it() {
        for scene in scenes::all() {
            let v = rail(&scene.snapshot);
            let starts = matches!(v.button.label, "Start GPU" | "Start best pick" | "Try again");
            let setup = scene.snapshot.phase == Phase::Setup;
            assert_eq!(v.model.is_some(), starts && !setup, "{}", scene.name);
        }
        let mut s = scene("off");
        let model = rail(&s).model.expect("a choice");
        assert_eq!((model.options.len(), model.selected), (Ai::ALL.len(), 0));
        s.settings = model.options[1].1.clone();
        assert_eq!((s.settings.ai, rail(&s).model.expect("a choice").selected), (Ai::Muse, 1));
    }
    #[test]
    fn the_check_names_only_the_providers_that_are_still_open() {
        let mut s = scene("checking");
        assert_eq!(rail(&s).end.text.to_string(), "Checking Vast and Lium…");
        let Phase::Checking { asked, .. } = &mut s.phase else {
            panic!("checking")
        };
        asked.iter_mut().for_each(|a| a.1 = true);
        assert_eq!(rail(&s).end.text.to_string(), "All providers checked");
    }
    #[test]
    fn a_pick_that_is_gone_starts_nothing_else() {
        let s = scene("off");
        let gone = OfferId {
            provider: Provider::Vast,
            reference: "gone".into(),
        };
        let v = RailView::of(&s, Some(&gone), now());
        assert_eq!((v.end.text.to_string(), v.button.act), ("GPU was taken".into(), None));
    }
    #[test]
    fn spending_limit_warns_blocks_starts_and_leaves_stop_active() {
        // 85% daily warning: shows AMBER notice, Start remains enabled.
        let mut s = scene("off");
        s.settings.daily_budget = Some(Usd::cents(172)); // $1.46 / $1.72 = 84.88% -> 85%
        s.settings.stop_at_budget = true;
        let v = rail(&s);
        let notice = v.budget.expect("warning notice");
        assert_eq!((notice.tone, notice.text.as_str()), (Tone::Amber, "85% of daily limit used"));
        assert!(v.button.act.is_some());

        // 100% enforced daily limit: RED notice, Start disabled.
        s.settings.daily_budget = Some(Usd::cents(146));
        let v = rail(&s);
        let notice = v.budget.expect("reached notice");
        assert_eq!(
            (notice.tone, notice.text.as_str()),
            (Tone::Red, "Daily limit reached ($1.46)")
        );
        assert_eq!(v.button.act, None);

        // Warnings-only mode: RED notice stays, Start is re-enabled!
        s.settings.stop_at_budget = false;
        let v = rail(&s);
        assert_eq!(v.budget.expect("notice").tone, Tone::Red);
        assert!(v.button.act.is_some());

        // Running GPU with reached enforced limit: Stop GPU stays enabled!
        let mut on = scene("ready");
        on.settings.daily_budget = Some(Usd::cents(100));
        on.settings.stop_at_budget = true;
        let v = rail(&on);
        assert_eq!(v.budget.expect("notice").tone, Tone::Red);
        assert_eq!(v.button.label, "Stop GPU");
        assert_eq!(v.button.act, Some(Act::Ask(Ask::Stop)));
    }
}
