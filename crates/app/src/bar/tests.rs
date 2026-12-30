use super::*;
use crate::{
    frame::Frame,
    program::{Program, begin},
    session::Side,
    world::World,
};
use gpui::{AppContext, TestAppContext};
use icepick_fakes::{FakeBackend, scenes};
use icepick_model::{Ai, Phase, Snapshot};

fn start(scene: &str, cx: &mut TestAppContext) -> Arc<FakeBackend> {
    let backend = FakeBackend::new(scenes::get(scene).unwrap());
    let world = World {
        session: Session::new(Side::guest(backend.clone())),
        now: Arc::new(icepick_fakes::now),
        files: None,
        news: None,
    };
    cx.update(|cx| {
        icepick_ui::init(cx).unwrap();
        begin(world, None, cx);
    });
    cx.run_until_parked();
    backend
}
fn view(cx: &TestAppContext) -> MenuView {
    cx.read(|cx| cx.global::<Program>().menu.view())
}
fn open(cx: &mut TestAppContext) {
    let shown = view(cx);
    cx.update(|cx| opened(&shown, cx));
    cx.run_until_parked();
}
/// Clicks on the row with this label, as the menu shows it now.
fn click(label: &str, cx: &mut TestAppContext) {
    let does = does(label, &view(cx).0).unwrap_or_else(|| panic!("nobody can choose {label:?}"));
    cx.update(|cx| press(does, cx));
    cx.run_until_parked();
}
fn does(label: &str, rows: &[Row]) -> Option<Does> {
    rows.iter().find_map(|row| match row {
        Row::Item(item) if item.label == label => item.does.clone(),
        Row::More(_, rows) => does(label, rows),
        _ => None,
    })
}
fn become_(backend: &FakeBackend, scene: &str, cx: &TestAppContext) {
    backend.set(scenes::get(scene).unwrap());
    cx.run_until_parked();
}
fn wait(ms: u64, cx: &TestAppContext) {
    cx.executor().advance_clock(Duration::from_millis(ms));
    cx.run_until_parked();
}
fn windows(cx: &TestAppContext) -> usize {
    cx.windows().len()
}
fn root<T>(cx: &mut TestAppContext, look: impl FnOnce(&icepick_ui::Root) -> T) -> T {
    let window = cx.windows()[0].downcast::<Frame>().unwrap();
    let root = window.read_with(cx, |frame, _| frame.root.clone()).unwrap();
    root.read_with(cx, |root, _| look(root))
}
fn quit_name() -> String {
    format!("Quit {}", icepick_model::EDITION.name)
}

#[gpui::test]
fn a_start_from_the_menu_goes_out_once(cx: &mut TestAppContext) {
    let backend = start("off", cx);
    open(cx);
    click("Start GPU", cx);
    click("Start GPU", cx);
    assert_eq!(backend.sent(), [Command::Start(None)], "a double click");
    wait(1000, cx);
    click("Start GPU", cx);
    assert_eq!(backend.sent(), [Command::Start(None)], "a new wish a second later");
}
/// The GPU goes off while the menu is open, and "Start GPU" comes to the place of "Stop GPU…" below the mouse.
#[gpui::test]
fn a_click_that_was_meant_for_stop_starts_nothing(cx: &mut TestAppContext) {
    let backend = start("ready", cx);
    open(cx);
    become_(&backend, "off", cx);
    click("Start GPU", cx);
    assert_eq!(backend.sent(), []);
    wait(1000, cx);
    click("Start GPU", cx);
    assert_eq!(backend.sent(), [Command::Start(None)]);
}
#[gpui::test]
fn a_stop_asks_in_the_window_first(cx: &mut TestAppContext) {
    let backend = start("ready", cx);
    // The window was closed before.
    let window = cx.windows()[0];
    cx.update_window(window, |_, window, _| window.remove_window()).unwrap();
    open(cx);
    assert_eq!(windows(cx), 0);
    click("Stop GPU…", cx);
    assert_eq!((windows(cx), backend.sent()), (1, vec![]));
    assert!(root(cx, icepick_ui::Root::is_covered));
    // The question closes by itself when there is nothing left to stop.
    become_(&backend, "off", cx);
    assert!(!root(cx, icepick_ui::Root::is_covered));
    assert_eq!(backend.sent(), []);
}
#[gpui::test]
fn a_stop_that_was_not_confirmed_goes_out_again_without_a_question(cx: &mut TestAppContext) {
    let backend = start("failed-stop", cx);
    open(cx);
    click("Stop Again", cx);
    click("Stop Again", cx);
    assert_eq!(backend.sent(), [Command::Stop]);
    assert!(!root(cx, icepick_ui::Root::is_covered));
}
#[gpui::test]
fn the_menu_and_the_window_have_one_pick(cx: &mut TestAppContext) {
    let backend = start("off", cx);
    let taiwan = backend
        .snapshot()
        .market
        .offers
        .iter()
        .find(|o| o.place.label == "Taiwan")
        .unwrap()
        .id
        .clone();
    click("Taiwan", cx);
    assert_eq!(cx.read(Picked::get), Some(taiwan.clone()));
    click("Start GPU", cx);
    assert_eq!(backend.sent(), [Command::Start(Some(taiwan))]);
    // The best pick is left to the engine again: another one can be the best in a minute.
    click("South Korea", cx);
    assert_eq!(cx.read(Picked::get), None);
    // From the window to the menu.
    let japan = backend
        .snapshot()
        .market
        .offers
        .iter()
        .find(|o| o.place.label == "Japan")
        .unwrap()
        .id
        .clone();
    cx.update(|cx| Picked::set(Some(japan), cx));
    cx.run_until_parked();
    assert!(view(cx).main().unwrap().line.starts_with("Japan · "));
}
#[gpui::test]
fn another_model_leaves_the_other_settings_alone(cx: &mut TestAppContext) {
    let backend = start("off", cx);
    let shown = does("Muse", &view(cx).0).unwrap();
    // Somebody changes the port while the menu is open.
    let mut s = Snapshot::clone(&backend.snapshot());
    s.settings.port = 9000;
    backend.set(s);
    cx.update(|cx| press(shown, cx));
    let [Command::SaveSettings(new)] = &backend.sent()[..] else {
        panic!("one command")
    };
    assert_eq!((new.ai, new.port), (Ai::Muse, 9000));
}
#[gpui::test]
fn the_other_rows(cx: &mut TestAppContext) {
    let backend = start("off", cx);
    click("Copy Base URL", cx);
    let copied = cx.read_from_clipboard().and_then(|item| item.text()).unwrap();
    assert_eq!(copied, backend.snapshot().settings.address());
    click("Settings…", cx);
    assert!(matches!(root(cx, |root| root.local.page), Page::Settings(_)));
    click(&format!("Open {}", icepick_model::EDITION.name), cx);
    assert_eq!(root(cx, |root| root.local.page), Page::Main);
    click("Settings…", cx);
    click("All GPUs…", cx);
    assert_eq!(root(cx, |root| root.local.page), Page::Market);
    assert_eq!(windows(cx), 1);
}
#[gpui::test]
fn quit_asks_only_if_a_gpu_can_cost_money(cx: &mut TestAppContext) {
    start("ready", cx);
    click(&quit_name(), cx);
    assert!(root(cx, icepick_ui::Root::is_covered));
    assert!(!cx.read(Program::is_leaving));
}
#[gpui::test]
fn quit_without_a_gpu_just_quits(cx: &mut TestAppContext) {
    start("off", cx);
    click(&quit_name(), cx);
    assert!(cx.read(Program::is_leaving));
}
#[gpui::test]
fn a_lost_session_can_be_taken_back_and_stopped(cx: &mut TestAppContext) {
    let backend = start("ready", cx);
    cx.read(|cx| cx.global::<Program>().session().lose("The keychain said no."));
    let lost = view(cx);
    assert!(matches!(&lost.0[0], Row::Info(lines) if lines[0] == "GPU not monitored"));
    click("Stop GPU…", cx);
    assert!(root(cx, icepick_ui::Root::is_covered));
    assert_eq!(backend.sent(), []);
}
/// Somebody who reads keeps the offers fresh, so a closed menu does not read.
#[gpui::test]
fn it_follows_only_while_it_is_open(cx: &mut TestAppContext) {
    let backend = start("ready", cx);
    let row = |cx: &TestAppContext| cx.read(|cx| cx.global::<Bar>().guard.row.clone());
    open(cx);
    become_(&backend, "stopping", cx);
    assert_eq!(row(cx), "Stop GPU…");
    become_(&backend, "off", cx);
    assert_eq!(row(cx), "Start GPU");
    cx.update(closed);
    become_(&backend, "starting-download", cx);
    assert_eq!(row(cx), "Start GPU");
}

fn rows(scene: &str) -> Vec<Row> {
    let now = Now {
        at: scenes::now(),
        zone: |_| FixedOffset::east_opt(0).unwrap(),
    };
    MenuView::of(&scenes::get(scene).unwrap(), None, now).0
}
/// What the Mac does with it, on a list.
fn apply(old: &[Row], new: &[Row]) -> Vec<Row> {
    let change = Change::between(old, new);
    let mut now = old.to_vec();
    now.splice(
        change.from..change.from + change.old,
        new[change.from..change.from + change.new].iter().cloned(),
    );
    assert_eq!(now.len(), new.len());
    // The words of the rows that stay.
    now.iter_mut().zip(new).for_each(|(now, new)| {
        assert_eq!(std::mem::discriminant(now), std::mem::discriminant(new));
        *now = new.clone();
    });
    now
}
#[test]
fn every_menu_becomes_every_other_one() {
    let all: Vec<_> = scenes::all().iter().map(|s| rows(s.name)).collect();
    for old in &all {
        for new in &all {
            assert_eq!(&apply(old, new), new);
        }
        assert_eq!(&apply(&[], old), old);
        assert_eq!(apply(old, &[]), []);
    }
}
#[test]
fn a_second_later_no_row_goes_and_the_end_never_moves() {
    let nothing = |change: Change| (change.old, change.new) == (0, 0);
    // Only words are others.
    assert!(nothing(Change::between(&rows("ready"), &rows("ready-soon"))));
    assert!(nothing(Change::between(&rows("starting-image"), &rows("starting-download"))));
    // The row of the big button is another one, and nothing around it.
    let change = Change::between(&rows("starting-download"), &rows("ready"));
    assert_eq!(change, Change { from: 2, old: 1, new: 1 });
    // The choice of the model and the GPUs go, but "Copy Address" and all below it stay.
    let (off, ready) = (rows("off"), rows("ready"));
    let change = Change::between(&off, &ready);
    assert_eq!(off.len() - change.from - change.old, 6);
    assert!(matches!(&off[change.from + change.old], Row::Line));
    assert!(matches!(scenes::get("off").unwrap().phase, Phase::Off { .. }));
}
