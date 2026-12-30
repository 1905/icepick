use super::*;
use crate::session::Session;
use gpui::{AnyWindowHandle, TestAppContext, VisualTestContext};
use icepick_fakes::{FakeBackend, scenes};

fn start(scene: &str, news: Option<&str>, cx: &mut TestAppContext) -> Arc<FakeBackend> {
    start_in(scene, news, None, cx)
}
/// With a folder it is the real program and not a demo.
fn start_in(scene: &str, news: Option<&str>, state: Option<&std::path::Path>, cx: &mut TestAppContext) -> Arc<FakeBackend> {
    let backend = FakeBackend::new(scenes::get(scene).unwrap());
    let world = World {
        session: Session::new(Side::guest(backend.clone())),
        now: Arc::new(icepick_fakes::now),
        files: state.map(|state| world::Files {
            state: state.into(),
            rings: futures::channel::mpsc::unbounded().1,
            updating: Updating::default(),
        }),
        news: news.map(Into::into),
    };
    cx.update(|cx| {
        icepick_ui::init(cx).unwrap();
        begin(world, None, cx);
    });
    cx.run_until_parked();
    backend
}
fn become_(backend: &FakeBackend, scene: &str, cx: &TestAppContext) {
    backend.set(scenes::get(scene).unwrap());
    second(cx);
}
fn second(cx: &TestAppContext) {
    cx.executor().advance_clock(Duration::from_millis(1100));
    cx.run_until_parked();
}
fn only_window(cx: &TestAppContext) -> AnyWindowHandle {
    let windows = cx.windows();
    assert_eq!(windows.len(), 1);
    windows[0]
}
fn is_asked(cx: &mut TestAppContext) -> bool {
    let window = only_window(cx).downcast::<Frame>().unwrap();
    let root = window.read_with(cx, |frame, _| frame.root.clone()).unwrap();
    root.read_with(cx, |root, _| root.is_covered())
}
fn leaving(cx: &TestAppContext) -> Leaving {
    cx.read(|cx| cx.global::<Program>().leaving)
}
fn quit_with_key(cx: &mut TestAppContext) {
    let key = if cfg!(target_os = "macos") { "cmd-q" } else { "ctrl-q" };
    let window = only_window(cx);
    cx.simulate_keystrokes(window, key);
    cx.run_until_parked();
}
/// The answers of the question from left to right, and then the safe one, which has the focus. Tab goes around.
fn answer(tabs: usize, cx: &mut TestAppContext) {
    let window = only_window(cx);
    let mut cx = VisualTestContext::from_window(window, cx);
    for _ in 0..tabs {
        cx.simulate_keystrokes("tab");
    }
    let keystroke = gpui::Keystroke::parse("enter").unwrap();
    cx.simulate_keystrokes("enter");
    cx.simulate_event(gpui::KeyUpEvent { keystroke });
    cx.run_until_parked();
}
const STOP_AND_QUIT: usize = 1;
const ONLY_QUIT: usize = 2;

#[gpui::test]
fn with_nothing_on_quit_just_quits(cx: &mut TestAppContext) {
    start("off", None, cx);
    quit_with_key(cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
#[gpui::test]
fn whoever_pays_is_asked_and_can_stay(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    assert!(is_asked(cx));
    answer(0, cx);
    assert!(!is_asked(cx));
    assert_eq!((leaving(cx), backend.sent()), (Leaving::No, vec![]));
}
#[gpui::test]
fn whoever_quits_during_the_check_is_asked_too(cx: &mut TestAppContext) {
    let backend = start("checking", None, cx);
    quit_with_key(cx);
    assert!(is_asked(cx));
    answer(STOP_AND_QUIT, cx);
    second(cx);
    assert!(
        matches!(leaving(cx), Leaving::WhenGone { .. }),
        "nobody knows yet if a GPU is on"
    );
    backend.sent();
    become_(&backend, "ready", cx);
    assert_eq!(backend.sent(), [Command::Stop]);
    become_(&backend, "stopping", cx);
    become_(&backend, "off", cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
/// A computer that sleeps stops no GPU that is idle.
#[gpui::test]
fn the_computer_stays_awake_while_a_gpu_can_cost_money(cx: &mut TestAppContext) {
    let state = tempfile::tempdir().unwrap();
    let backend = start_in("off", None, Some(state.path()), cx);
    second(cx);
    for (scene, awake) in [
        ("starting-rent", 1),
        ("ready", 1),
        ("ready-quiet", 1),
        ("stopping", 1),
        ("off", 0),
        ("checking", 1),
        ("failed-lost", 1),
        ("failed-gone", 0),
        // Nobody knows when Lium will answer, so the computer may sleep.
        ("off-unsure", 0),
        ("checking-known", 1),
    ] {
        become_(&backend, scene, cx);
        assert_eq!(cx.active_idle_sleep_preventions(), awake, "{scene}");
    }
}
#[gpui::test]
fn a_demo_lets_the_computer_sleep(cx: &mut TestAppContext) {
    start("ready", None, cx);
    second(cx);
    assert_eq!(cx.active_idle_sleep_preventions(), 0);
}
/// The program with the session is gone, and this one cannot go on.
#[gpui::test]
fn a_lost_session_opens_the_window_and_quit_says_the_truth(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    second(cx);
    let window = only_window(cx);
    cx.update_window(window, |_, window, _| window.remove_window()).unwrap();
    let session = cx.read(|cx| cx.global::<Program>().world.session.clone());
    session.lose("The keychain said no.");
    second(cx);
    only_window(cx);
    let said = |ask, cx: &TestAppContext| {
        cx.read(|cx| {
            let program = cx.global::<Program>();
            let session = &program.world.session;
            session
                .lost()
                .unwrap()
                .question(ask, &session.snapshot(), program.now())
                .unwrap()
                .text
        })
    };
    assert!(said(Ask::Quit, cx).starts_with("If you quit now, it may keep running and cost $0.63/hr."));
    quit_with_key(cx);
    assert!(is_asked(cx));
    // "Try to stop it and quit": the wish is kept, and the program stays until somebody has done it.
    answer(STOP_AND_QUIT, cx);
    second(cx);
    second(cx);
    assert!(session.lost().unwrap().stop_waits);
    assert!(matches!(leaving(cx), Leaving::WhenGone { .. }));
    assert_eq!(backend.sent(), []);
    // The next owner.
    let next = FakeBackend::new(scenes::get("ready").unwrap());
    session.change(Side::guest(next.clone()));
    second(cx);
    assert_eq!(next.sent(), [Command::Stop]);
    become_(&next, "off", cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
#[gpui::test]
fn only_quit_leaves_the_gpu_alone(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    answer(ONLY_QUIT, cx);
    assert_eq!((leaving(cx), backend.sent()), (Leaving::Now, vec![]));
}
#[gpui::test]
fn stop_and_quit_waits_for_the_provider(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    assert_eq!(backend.sent(), [Command::Stop]);
    for scene in ["stopping", "stopping"] {
        become_(&backend, scene, cx);
        assert!(matches!(leaving(cx), Leaving::WhenGone { .. }), "{scene}");
    }
    become_(&backend, "off", cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
#[gpui::test]
fn a_stop_without_an_answer_asks_again_instead_of_quitting(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    become_(&backend, "stopping", cx);
    become_(&backend, "failed-stop", cx);
    assert!(is_asked(cx));
    assert_eq!(leaving(cx), Leaving::No);
    // Even if the GPU is gone later: the user did not say it again.
    answer(0, cx);
    become_(&backend, "off", cx);
    assert_eq!(leaving(cx), Leaving::No);
}
#[gpui::test]
fn a_start_that_fails_in_the_same_moment_does_not_change_the_wish_to_quit(cx: &mut TestAppContext) {
    let backend = start("starting-download", None, cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    for scene in ["failed-start", "stopping"] {
        become_(&backend, scene, cx);
        assert!(matches!(leaving(cx), Leaving::WhenGone { .. }), "{scene}");
    }
    become_(&backend, "off", cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
/// The owner ends in the middle of the stop. The next one looks first what is on, and must hear the wish again.
#[gpui::test]
fn stop_and_quit_survives_a_change_of_the_owner(cx: &mut TestAppContext) {
    let first = start("ready", None, cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    become_(&first, "stopping", cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    first.sent();
    let next = FakeBackend::new(scenes::get("checking").unwrap());
    cx.read(|cx| cx.global::<Program>().world.session.change(Side::guest(next.clone())));
    second(cx);
    assert!(
        matches!(leaving(cx), Leaving::WhenGone { .. }),
        "nobody knows yet if a GPU is on"
    );
    become_(&next, "ready", cx);
    assert_eq!((first.sent(), next.sent()), (vec![], vec![Command::Stop]));
    become_(&next, "stopping", cx);
    become_(&next, "off", cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
#[gpui::test]
fn a_question_about_the_old_owner_closes(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    assert!(is_asked(cx));
    cx.read(|cx| cx.global::<Program>().world.session.change(Side::guest(backend)));
    second(cx);
    assert!(!is_asked(cx));
    assert_eq!(leaving(cx), Leaving::No);
}
#[gpui::test]
fn stop_and_quit_works_with_the_window_closed(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    let window = only_window(cx);
    cx.update_window(window, |_, window, _| window.remove_window()).unwrap();
    become_(&backend, "stopping", cx);
    assert_eq!(cx.windows().len(), 0);
    // Trouble brings the window back, with the question.
    become_(&backend, "failed-stop", cx);
    assert!(is_asked(cx));
    answer(STOP_AND_QUIT, cx);
    become_(&backend, "stopping", cx);
    become_(&backend, "off", cx);
    assert_eq!(leaving(cx), Leaving::Now);
}
#[gpui::test]
fn whoever_asks_twice_can_take_it_back(cx: &mut TestAppContext) {
    let backend = start("ready", None, cx);
    quit_with_key(cx);
    answer(STOP_AND_QUIT, cx);
    become_(&backend, "stopping", cx);
    quit_with_key(cx);
    assert!(is_asked(cx));
    answer(0, cx);
    become_(&backend, "off", cx);
    assert_eq!(leaving(cx), Leaving::No);
}
#[gpui::test]
fn closing_the_window_is_quit_on_linux_and_nothing_on_a_mac(cx: &mut TestAppContext) {
    start("ready", None, cx);
    let window = only_window(cx);
    let closes = VisualTestContext::from_window(window, cx).simulate_close();
    cx.run_until_parked();
    assert_eq!(closes, cfg!(target_os = "macos"));
    assert_eq!(is_asked(cx), cfg!(not(target_os = "macos")));
}
#[gpui::test]
fn the_window_opens_again_and_shows_the_question(cx: &mut TestAppContext) {
    start("ready", None, cx);
    let window = only_window(cx);
    cx.update_window(window, |_, window, _| window.remove_window()).unwrap();
    cx.run_until_parked();
    assert_eq!(cx.windows().len(), 0);
    // From the Dock and from the menu bar, twice before the window is there.
    cx.update(|cx| {
        ask_to_quit(cx);
        show(None, cx);
    });
    cx.run_until_parked();
    assert!(is_asked(cx));
}
#[gpui::test]
fn a_second_start_does_not_open_a_second_window(cx: &mut TestAppContext) {
    start("off", None, cx);
    cx.update(|cx| show(None, cx));
    cx.run_until_parked();
    only_window(cx);
    assert!(!is_asked(cx));
}
#[gpui::test]
fn the_take_over_is_told_once(cx: &mut TestAppContext) {
    let backend = start("checking", Some("Icepick took over your settings."), cx);
    assert!(is_asked(cx));
    // It stays until the user has read it.
    for scene in ["off-asking", "off"] {
        become_(&backend, scene, cx);
        assert!(is_asked(cx), "{scene}");
    }
    answer(0, cx);
    let window = only_window(cx);
    cx.update_window(window, |_, window, _| window.remove_window()).unwrap();
    cx.update(|cx| show(None, cx));
    cx.run_until_parked();
    assert!(!is_asked(cx));
}
#[test]
fn every_line_of_the_session_is_noted_once() {
    let line = |i: i64| LogLine {
        at: icepick_fakes::now() + chrono::TimeDelta::seconds(i),
        text: format!("line {i}"),
    };
    let lines = |range: std::ops::Range<i64>| range.map(line).collect::<Vec<_>>();
    assert_eq!(fresh(&[], &lines(0..2)), lines(0..2));
    assert_eq!(fresh(&lines(0..2), &lines(0..2)), []);
    assert_eq!(fresh(&lines(0..2), &lines(0..5)), lines(2..5));
    // The engine forgets the oldest lines.
    assert_eq!(fresh(&lines(0..4), &lines(2..6)), lines(4..6));
}
