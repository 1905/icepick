//! The menu below the item in the menu bar of a Mac: what stands in it, and what each row does. The program only draws it.
use crate::{
    Act, Ask, Doubt, Lost, Now, Selector,
    doubt::other_place,
    failed,
    format::{clock, count, hourly, money, percent, place},
    market::{self, Target},
    rail::{self, Look, MainButton},
    speed, stats, steps,
};
use icepick_model::{Ai, EDITION, Filter, Offer, OfferId, Phase, Ready, Settings, Snapshot, market::rows};

/// From top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct MenuView(pub Vec<Row>);
#[derive(Clone, Debug, PartialEq)]
pub enum Row {
    /// Only to read. The first line is strong.
    Info(Vec<String>),
    Heading(&'static str),
    Item(Item),
    /// Another menu beside this one.
    More(&'static str, Vec<Row>),
    Line,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub label: String,
    /// Smaller, below the label. Often empty.
    pub line: String,
    pub checked: bool,
    /// With Cmd, while the menu is open.
    pub key: Option<char>,
    /// `None`: it is there, but cannot be chosen now.
    pub does: Option<Does>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Does {
    Act(Act),
    /// The next start loads this model.
    Model(Ai),
    /// The next start rents exactly this one. `None` leaves it to the best pick.
    Pick(Option<OfferId>),
    CopyAddress,
    Open,
    Settings,
    /// The market in the window, with everything in it.
    AllGpus,
}

/// How many GPUs the second menu has. The window has all of them.
const BEST: usize = 6;

impl MenuView {
    /// `pick` is the offer that the user chose, here or in the window.
    pub fn of(s: &Snapshot, pick: Option<&OfferId>, now: Now) -> Self {
        let target = Target::of(s, pick);
        let mut all = vec![Row::Info(head(s, now)), Row::Line, Row::Item(main(s, &target, now))];
        if let Some(choice) = rail::model(s) {
            all.extend([Row::Line, Row::Heading(choice.label)]);
            all.extend(models_of(choice));
        }
        // After a start that failed only the best one comes next, as in the window.
        if matches!(s.phase, Phase::Off { .. }) {
            all.extend([Row::Line, Row::More("GPU", gpus(s, &target))]);
        }
        Self::with_the_end(all)
    }
    fn with_the_end(mut all: Vec<Row>) -> Self {
        let item = |label: String, key, does| {
            Row::Item(Item {
                key,
                ..Item::new(label, Some(does))
            })
        };
        all.extend([
            Row::Line,
            item("Copy Base URL".into(), None, Does::CopyAddress),
            item(format!("Open {}", EDITION.name), None, Does::Open),
            item("Settings…".into(), Some(','), Does::Settings),
            Row::Line,
            item(format!("Quit {}", EDITION.name), Some('q'), Does::Act(Act::Ask(Ask::Quit))),
        ]);
        Self(all)
    }
    /// The row that starts or stops a GPU: the first one that can be chosen, or could be.
    pub fn main(&self) -> Option<&Item> {
        self.0.iter().find_map(|row| match row {
            Row::Item(item) => Some(item),
            _ => None,
        })
    }
}
impl Item {
    fn new(label: impl Into<String>, does: Option<Does>) -> Self {
        Self {
            label: label.into(),
            line: String::new(),
            checked: false,
            key: None,
            does,
        }
    }
    /// The big button of the window, in the words of a menu. So both can do the same at every moment.
    fn of(button: &MainButton) -> Self {
        let label = match button.label {
            "Checking…" => "Start GPU",
            // With dots: it asks first.
            "Stop GPU" | "Stopping…" => "Stop GPU…",
            "Cancel start" => "Cancel Start…",
            "Stop again" => "Stop Again",
            "Start best pick" => "Start Best Pick",
            "Try again" => "Try Again",
            "Waiting to stop" => "Waiting to Stop",
            other => other,
        };
        let mut item = Self::new(label, button.act.clone().map(Does::Act));
        if matches!(button.act, Some(Act::Ask(_))) && !item.label.ends_with('…') {
            item.label.push('…');
        }
        item
    }
}

fn main(s: &Snapshot, target: &Target, now: Now) -> Item {
    let button = rail::button(s, target, now);
    let starts = button.look == Look::Start && !matches!(s.phase, Phase::Checking { .. });
    Item {
        line: if starts {
            if let Some(hit) = stats::enforced_start_block(s, now) {
                format!("{} limit reached ({})", hit.name(), money(hit.limit()))
            } else {
                would_rent(s, target)
            }
        } else {
            String::new()
        },
        ..Item::of(&button)
    }
}
/// What Start rents, for how much, and how long it takes. Or why it cannot.
fn would_rent(s: &Snapshot, target: &Target) -> String {
    match target {
        Target::Ready { offer, .. } => format!("{} · {}", at(offer), costs(offer, &s.settings)),
        Target::Blocked { offer, why } => market::what_to_do(*why, offer.provider()),
        Target::Gone => "GPU was taken — choose another".into(),
        Target::Nothing => market::nothing_to_pick(s),
    }
}
fn at(offer: &Offer) -> &str {
    place(&offer.place.label, offer.provider())
}
fn costs(offer: &Offer, set: &Settings) -> String {
    let start = icepick_model::market::start_seconds(offer, set.ai);
    let fee = if offer.has_download_fee(set.ai) {
        format!(" · {}", market::fee(offer, set.ai))
    } else {
        String::new()
    };
    format!("{} · ~{} start{fee}", hourly(offer.price), clock(start.into()))
}
fn models_of(choice: Selector<Settings>) -> impl Iterator<Item = Row> {
    let selected = choice.selected;
    choice.options.into_iter().enumerate().map(move |(i, (_, new))| {
        Row::Item(Item {
            checked: i == selected,
            ..Item::new(new.ai.word(), Some(Does::Model(new.ai)))
        })
    })
}
fn gpus(s: &Snapshot, target: &Target) -> Vec<Row> {
    let filter = Filter {
        gpu: s.settings.gpu,
        ..Filter::default()
    };
    let all = rows(&s.market.offers, &s.accounts, &filter, s.settings.ai);
    let show_gpu = all.iter().any(|r| r.offer.gpu.name != "RTX 5090");
    let chosen = target.offer().map(|o| &o.id);
    let row = |r: &icepick_model::market::Row| {
        let gpu = if show_gpu {
            format!("{} · ", r.offer.gpu.name)
        } else {
            String::new()
        };
        Row::Item(Item {
            line: format!("{gpu}{} · {}", r.offer.provider(), costs(&r.offer, &s.settings)),
            checked: Some(&r.offer.id) == chosen,
            ..Item::new(at(&r.offer), Some(Does::Pick((!r.best).then(|| r.offer.id.clone()))))
        })
    };
    let mut best: Vec<Row> = all.iter().filter(|r| r.blocked.is_none()).take(BEST).map(row).collect();
    if !best.is_empty() {
        best.push(Row::Line);
    }
    best.push(Row::Item(Item::new("All GPUs…", Some(Does::AllGpus))));
    best
}

/// What is true now: the state, the money, the end.
fn head(s: &Snapshot, now: Now) -> Vec<String> {
    let spent = || rail::money_of(s, now).map(|m| format!("{} {} · {}", m.big, m.label, m.line));
    let mut lines = match &s.phase {
        Phase::Checking { known, .. } => {
            let known = known.as_ref().and_then(|_| spent());
            ["Checking for running GPUs".into()].into_iter().chain(known).collect()
        }
        Phase::Setup => vec!["No provider connected".into()],
        // "Off" would be a guess.
        Phase::Off { .. } if Doubt::of(s).is_some() => doubt(s),
        Phase::Off { last } => {
            let last = last.as_ref().and_then(|last| {
                let m = rail::money_of(s, now)?;
                let most = if last.at_most { "at most " } else { "" };
                Some(format!("Last session: {most}{} ({})", m.big, clock(last.seconds)))
            });
            ["Off".into()].into_iter().chain(last).collect()
        }
        Phase::Starting(x) => {
            let percent = steps::downloaded(x).map(|part| format!(" · {}", percent(part)));
            let then = match &x.rental {
                _ if x.silent => format!("No response for {}", clock(now.since(x.heard))),
                None => "No GPU rented yet".into(),
                // The request is out, and its answer is not here.
                Some(r) if r.pod.is_empty() => "May already be billing".into(),
                Some(_) => match steps::expected_seconds(x, now) - now.since(x.since) {
                    left @ 1.. => format!("Ready in ~{}", clock(left)),
                    _ => "Taking longer…".into(),
                },
            };
            let step = format!("{}{}", x.step.label(), percent.unwrap_or_default());
            vec!["Starting".into(), step, then]
        }
        Phase::Ready(r) => {
            let (ai, o) = (r.rental.ai().word(), &r.rental.offer);
            let at = if o.place.label.is_empty() {
                format!("{ai} on {}", o.provider())
            } else {
                format!("{ai} in {}", o.place.label)
            };
            let (spent, on) = (money(r.rental.spent(now.at)), clock(r.rental.seconds(now.at)));
            vec![doing(r, now), at, format!("{spent} spent · on for {on}")]
        }
        Phase::Stopping(x) => {
            let costs = format!("Still billing until {} confirms", x.rental.offer.provider());
            let note = x.note.as_ref().map(|_| "May take up to 3 min".into());
            ["Stopping".into(), costs].into_iter().chain(note).collect()
        }
        Phase::Failed(f) => {
            let title = failed::title(f).to_owned();
            match (&f.rental, Doubt::of(s)) {
                (Some(_), _) => [title].into_iter().chain(spent()).collect(),
                (None, Some(_)) => [title].into_iter().chain(doubt(s)).collect(),
                (None, None) => vec![title, "No GPU running".into()],
            }
        }
    };
    lines.extend(other_place(s).map(|place| format!("Also running: {place}")));
    lines
}
fn doubt(s: &Snapshot) -> Vec<String> {
    let doubt = Doubt::of(s);
    doubt.into_iter().flat_map(|d| [d.who, Doubt::MORE.into()]).collect()
}
fn doing(r: &Ready, now: Now) -> String {
    if let Some(end) = rail::soon(r, now) {
        return end;
    }
    let state = speed::state(r, now).text.to_string();
    match speed::last_written(r) {
        Some(speed) if state == speed::WRITING => format!("On · {} tok/s", count(speed)),
        _ => {
            if let Some(idle) = state.strip_prefix("Idle · ") {
                format!("On · idle {idle}")
            } else {
                let mut letters = state.chars();
                let first = letters.next().map(|c| c.to_ascii_lowercase());
                format!("On · {}", first.into_iter().chain(letters).collect::<String>())
            }
        }
    }
}

impl Lost {
    /// Nobody has the session: what was known last, and the way back.
    pub fn menu(&self, s: &Snapshot, now: Now) -> MenuView {
        let rail = self.rail(s, now);
        let mut lines = vec![self.title(s).to_owned()];
        if let Some(r) = s.phase.rental() {
            let spent = format!("{} spent at {}", money(r.spent(self.since)), now.wall(self.since));
            lines.extend([rail.place.to_string(), format!("{spent} · {}", hourly(r.offer.price))]);
        }
        MenuView::with_the_end(vec![Row::Info(lines), Row::Line, Row::Item(Item::of(&rail.button))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use chrono::TimeDelta;
    use icepick_fakes::scenes;
    use icepick_model::{Command, Provider};

    fn menu(s: &Snapshot) -> MenuView {
        MenuView::of(s, None, now())
    }
    fn info(view: &MenuView) -> Vec<&str> {
        match &view.0[0] {
            Row::Info(lines) => lines.iter().map(String::as_str).collect(),
            other => panic!("{other:?}"),
        }
    }
    fn head_of(name: &str) -> String {
        info(&menu(&scene(name))).join(" / ")
    }
    /// All rows that can be chosen, also those of the second menu.
    fn items(rows: &[Row]) -> Vec<&Item> {
        fn of(row: &Row) -> Vec<&Item> {
            match row {
                Row::Item(item) => vec![item],
                Row::More(_, rows) => items(rows),
                Row::Info(_) | Row::Heading(_) | Row::Line => vec![],
            }
        }
        rows.iter().flat_map(of).collect()
    }
    fn more(view: &MenuView) -> Option<&[Row]> {
        view.0.iter().find_map(|row| match row {
            Row::More(_, rows) => Some(&rows[..]),
            _ => None,
        })
    }

    #[test]
    fn whoever_pays_can_stop_and_nothing_else_starts() {
        for scene in scenes::all() {
            let (view, s) = (menu(&scene.snapshot), &scene.snapshot);
            let acts: Vec<_> = items(&view.0).into_iter().filter_map(|item| item.does.as_ref()).collect();
            let starts = acts
                .iter()
                .any(|does| matches!(does, Does::Act(Act::Send(Command::Start(_)))));
            assert!(!(starts && s.phase.paying()), "{}", scene.name);
            let main = view.main().expect("a row");
            let stops = matches!(main.does, Some(Does::Act(Act::Ask(Ask::Stop) | Act::Send(Command::Stop))));
            assert!(
                !s.phase.paying() || stops || matches!(s.phase, Phase::Stopping(_)),
                "{}",
                scene.name
            );
            // The same as the big button, at every moment.
            let big = crate::RailView::of(s, None, now()).button.act.map(Does::Act);
            assert_eq!(main.does, big, "{}", scene.name);
        }
    }
    #[test]
    fn a_stop_asks_first_and_its_row_says_so() {
        for scene in scenes::all() {
            let view = menu(&scene.snapshot);
            let main = view.main().expect("a row");
            match &main.does {
                Some(Does::Act(Act::Ask(_))) => assert!(main.label.ends_with('…'), "{}", scene.name),
                // The user has already said yes to this one.
                Some(Does::Act(Act::Send(Command::Stop))) => assert_eq!(scene.name, "failed-stop"),
                Some(_) => assert!(!main.label.ends_with('…'), "{}", scene.name),
                None => {}
            }
        }
    }
    /// "Off" and "No GPU running" only when that is certain.
    #[test]
    fn the_head_never_promises_too_much() {
        for scene in scenes::all() {
            let view = menu(&scene.snapshot);
            let lines = info(&view);
            let calm = lines[0] == "Off" || lines.contains(&"No GPU running");
            assert!(!(calm && scene.snapshot.may_cost()), "{}: {lines:?}", scene.name);
        }
    }
    #[test]
    fn the_head_of_each_state() {
        assert_eq!(head_of("checking"), "Checking for running GPUs");
        assert_eq!(head_of("off"), "Off / Last session: $1.46 (2:19:02)");
        assert_eq!(head_of("off-first"), "Off");
        assert_eq!(
            head_of("ready"),
            "On · 547 tok/s / Qwen4 in South Korea / $1.46 spent · on for 2:19:02"
        );
        assert_eq!(
            head_of("stopping").split(" / ").next(),
            Some("Stopping"),
            "and until when it costs money"
        );
        assert!(head_of("failed-stop").starts_with("Stop not confirmed / $1.46 so far · $0.63/hr if still running"));
        assert!(head_of("failed-gone").starts_with("GPU was taken / No GPU running"));
        assert!(head_of("starting-download").starts_with("Starting / Download model · 60% / Ready in ~"));
        assert_eq!(head_of("starting-rent"), "Starting / Rent GPU / No GPU rented yet");
    }
    #[test]
    fn it_says_when_the_gpu_stops_soon() {
        let mut s = scene("ready");
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.idle_since = Some(now().at - TimeDelta::seconds(1524));
        assert_eq!(info(&menu(&s))[0], "Auto-stops in 4:36 (idle)");
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        (r.idle_since, r.ends) = (None, now().at + TimeDelta::seconds(250));
        assert_eq!(info(&menu(&s))[0], "Auto-stops in 4:10 (max limit)");
    }
    #[test]
    fn another_gpu_that_is_on_is_never_hidden() {
        for name in ["ready", "stopping", "failed-stop"] {
            let mut s = scene(name);
            s.others = vec![scenes::rental(60)];
            assert_eq!(info(&menu(&s)).last(), Some(&"Also running: Lium, $0.63/hr"), "{name}");
        }
    }
    #[test]
    fn start_says_what_it_rents_and_for_how_much() {
        let s = scene("off");
        let line = |pick: Option<&OfferId>| {
            let view = MenuView::of(&s, pick, now());
            let main = view.main().expect("a row").clone();
            (main.label, main.line, main.does)
        };
        let (label, text, does) = line(None);
        assert_eq!(
            (label.as_str(), does),
            ("Start GPU", Some(Does::Act(Act::Send(Command::Start(None)))))
        );
        assert_eq!(text, "South Korea · $0.45/hr · ~3:30 start");
        // A fee is money, so it stands there too.
        let fee = s.market.offers.iter().find(|o| o.has_download_fee(Ai::Qwen)).expect("one");
        assert!(line(Some(&fee.id)).1.ends_with(" download fee"), "{}", line(Some(&fee.id)).1);
        let gone = OfferId {
            provider: Provider::Vast,
            reference: "gone".into(),
        };
        assert_eq!(line(Some(&gone)).1, "GPU was taken — choose another");
        assert_eq!(line(Some(&gone)).2, None);
    }
    #[test]
    fn the_second_menu_has_the_best_six_that_can_start() {
        let s = scene("off");
        let view = menu(&s);
        let rows = more(&view).expect("a second menu");
        let gpus = items(rows);
        assert_eq!((gpus.len(), gpus[6].label.as_str()), (7, "All GPUs…"));
        assert_eq!(
            (gpus[0].checked, &gpus[0].does),
            (true, &Some(Does::Pick(None))),
            "the best pick, whichever it is at the start"
        );
        assert!(gpus[1..].iter().all(|gpu| !gpu.checked && gpu.does.is_some()));
        // The user takes the third one.
        let Some(Does::Pick(Some(third))) = &gpus[2].does else {
            panic!("an offer")
        };
        let view = MenuView::of(&s, Some(third), now());
        let checked: Vec<_> = items(more(&view).expect("a second menu"))
            .iter()
            .map(|gpu| gpu.checked)
            .collect();
        assert_eq!(checked, [false, false, true, false, false, false, false]);
        assert_eq!(
            view.main().expect("a row").does,
            Some(Does::Act(Act::Send(Command::Start(Some(third.clone())))))
        );
    }
    #[test]
    fn a_choice_is_only_there_when_a_start_uses_it() {
        for scene in scenes::all() {
            let view = menu(&scene.snapshot);
            let phase = &scene.snapshot.phase;
            assert_eq!(more(&view).is_some(), matches!(phase, Phase::Off { .. }), "{}", scene.name);
            let models = view.0.contains(&Row::Heading("Model"));
            assert_eq!(models, rail::model(&scene.snapshot).is_some(), "{}", scene.name);
        }
        let view = menu(&scene("off"));
        let models: Vec<_> = items(&view.0)[1..3]
            .iter()
            .map(|m| (m.label.as_str(), m.checked, m.does.clone()))
            .collect();
        let of = |label, checked, ai| (label, checked, Some(Does::Model(ai)));
        assert_eq!(models, [of("Qwen4", true, Ai::Qwen), of("Muse", false, Ai::Muse)]);
    }
    #[test]
    fn a_lost_session_has_no_old_numbers_as_if_they_were_true() {
        let lost = Lost {
            since: now().at - TimeDelta::minutes(10),
            why: "The keychain said no.".into(),
            trying: false,
            stop_waits: false,
        };
        let view = lost.menu(&scene("ready"), now());
        assert_eq!(
            info(&view),
            [
                "GPU not monitored",
                "RTX 5090 on Lium, South Korea",
                "$1.35 spent at 14:22 · $0.63/hr"
            ]
        );
        assert_eq!(view.main().expect("a row").does, Some(Does::Act(Act::Ask(Ask::Stop))));
        let view = lost.menu(&scene("off"), now());
        assert_eq!(info(&view), ["Session disconnected"]);
        assert_eq!(view.main().expect("a row").does, Some(Does::Act(Act::TakeOver)));
    }
    #[test]
    fn enforced_spending_limit_disables_menu_start_but_warnings_only_allows_it() {
        let mut s = scene("off");
        s.settings.daily_budget = Some(icepick_model::Usd::cents(146));
        s.settings.stop_at_budget = true;
        let blocked = menu(&s);
        let main = blocked.main().expect("main");
        assert_eq!((main.label.as_str(), &main.does), ("Start GPU", &None));
        assert_eq!(main.line, "Daily limit reached ($1.46)");

        s.settings.stop_at_budget = false;
        let allowed = menu(&s);
        assert!(allowed.main().expect("main").does.is_some());
    }
}
