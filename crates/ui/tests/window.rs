//! The window under the hands of a user: keys, questions, inputs, and how often it draws.
#![allow(clippy::unwrap_used)]
use gpui::{
    AppContext, ClipboardItem, Context, Decorations, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement, KeyUpEvent,
    Keystroke, Modifiers, MouseButton, OperatingSystem, ParentElement, Render, Styled, TestAppContext, VisualTestContext, Window,
    WindowVisibility, div, point, px, size,
};
use icepick_fakes::{FakeBackend, scenes};
use icepick_model::{Command, Snapshot};
use icepick_ui::parts::{InputEvent, Look, TextInput, button, radio_group, select, sheet};
use icepick_ui::{Ask, Hooks, Page, Root, Tab};
use std::{cell::Cell, rc::Rc, sync::Arc, time::Duration};

const OS: OperatingSystem = if cfg!(target_os = "macos") {
    OperatingSystem::Mac
} else {
    OperatingSystem::Linux
};

struct Still;
impl Hooks for Still {
    fn now(&self) -> icepick_model::Time {
        icepick_fakes::now()
    }
    fn quit(&self, _: &mut gpui::App) {}
    fn stop_and_quit(&self, _: &mut gpui::App) {}
    fn open_link(&self, _: &str, _: &mut gpui::App) {}
}
fn open(scene: &str, cx: &mut TestAppContext) -> (Arc<FakeBackend>, Entity<Root>, VisualTestContext) {
    cx.update(icepick_ui::init).unwrap();
    let backend = FakeBackend::new(scenes::get(scene).unwrap());
    let given = backend.clone();
    let window = cx.add_window(|window, cx| Root::new(given, Rc::new(Still), window, cx));
    let root = window.root(cx).unwrap();
    let cx = VisualTestContext::from_window(window.into(), cx);
    cx.run_until_parked();
    (backend, root, cx)
}
/// Presses keys and lets them go. A button acts when Enter or Space goes up.
fn keys(strokes: &str, cx: &mut VisualTestContext) {
    for stroke in strokes.split(' ') {
        cx.simulate_keystrokes(stroke);
        let keystroke = Keystroke::parse_with_os(stroke, OS).unwrap();
        cx.simulate_event(KeyUpEvent { keystroke });
        cx.run_until_parked();
    }
}
fn page(root: &Entity<Root>, cx: &mut VisualTestContext) -> Page {
    root.read_with(cx, |root, _| root.local.page)
}

#[gpui::test]
fn settings_open_with_a_key_and_close_with_escape(cx: &mut TestAppContext) {
    let (backend, root, mut cx) = open("off", cx);
    cx.simulate_resize(size(px(960.0), px(640.0)));
    cx.run_until_parked();
    let key = if cfg!(target_os = "macos") { "cmd-," } else { "ctrl-," };
    keys(key, &mut cx);
    assert_eq!(page(&root, &mut cx), Page::Settings(Tab::General));
    // The balances are asked each time.
    assert_eq!(backend.sent(), [Command::Refresh(None)]);
    keys("escape", &mut cx);
    assert_eq!(page(&root, &mut cx), Page::Main);
    // Sidebar tab order: toggle, Dashboard, Market, Connect, Stats, Settings.
    keys("tab tab tab tab tab enter", &mut cx);
    assert_eq!(page(&root, &mut cx), Page::Stats);
    keys("escape", &mut cx);
    assert_eq!(page(&root, &mut cx), Page::Main);
    keys("tab enter", &mut cx);
    assert_eq!(page(&root, &mut cx), Page::Settings(Tab::General));
    backend.sent();
    keys("escape", &mut cx);
    assert_eq!((page(&root, &mut cx), backend.sent()), (Page::Main, vec![]));
}

fn ask(root: &Entity<Root>, answered: &Rc<Cell<u32>>, cx: &mut VisualTestContext) {
    let answered = answered.clone();
    let ask = Ask::new("Stop the GPU?", "The rented machine is deleted.", "Keep it on").answer(
        "Stop GPU",
        Look::Danger,
        move |root, _, _| {
            answered.set(answered.get() + 1);
            root.send(Command::Stop);
        },
    );
    root.update_in(cx, |root, window, cx| root.ask(ask, window, cx));
    cx.run_until_parked();
}
#[gpui::test]
fn a_question_gives_the_safe_answer_with_escape_and_with_enter(cx: &mut TestAppContext) {
    let (backend, root, mut cx) = open("ready", cx);
    let answered = Rc::new(Cell::new(0));
    for key in ["escape", "enter", "space"] {
        ask(&root, &answered, &mut cx);
        keys(key, &mut cx);
        assert!(
            !root.read_with(&cx, |root, _| root.is_covered()),
            "{key} does not close the question"
        );
    }
    assert_eq!((answered.get(), backend.sent()), (0, vec![]));
}
#[gpui::test]
fn only_the_other_button_answers_yes(cx: &mut TestAppContext) {
    let (backend, root, mut cx) = open("ready", cx);
    let answered = Rc::new(Cell::new(0));
    ask(&root, &answered, &mut cx);
    keys("tab enter", &mut cx);
    assert_eq!((answered.get(), backend.sent()), (1, vec![Command::Stop]));
    assert!(!root.read_with(&cx, |root, _| root.is_covered()));
}
#[gpui::test]
fn the_keyboard_stays_inside_of_a_question(cx: &mut TestAppContext) {
    let (_, root, mut cx) = open("ready", cx);
    ask(&root, &Rc::default(), &mut cx);
    for key in ["tab", "tab", "tab", "shift-tab", "shift-tab", "shift-tab"] {
        keys(key, &mut cx);
        let inside = root.update_in(&mut cx, |root, window, cx| root.over_focus().contains_focused(window, cx));
        assert!(inside, "after {key}");
    }
    let settings = if cfg!(target_os = "macos") { "cmd-," } else { "ctrl-," };
    keys(settings, &mut cx);
    assert_eq!(page(&root, &mut cx), Page::Main);
}
#[gpui::test]
fn after_a_question_the_focus_is_where_it_was(cx: &mut TestAppContext) {
    let (_, root, mut cx) = open("ready", cx);
    keys("tab", &mut cx);
    let before = cx.update(|window, cx| window.focused(cx));
    ask(&root, &Rc::default(), &mut cx);
    keys("escape", &mut cx);
    assert!(before.is_some());
    assert_eq!(cx.update(|window, cx| window.focused(cx)), before);
}

/// A sheet with one input, or with nothing that can have the focus.
struct Sheet {
    over: FocusHandle,
    input: Option<Entity<TextInput>>,
}
impl Render for Sheet {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        sheet(&self.over, "Edit", div().children(self.input.clone()))
    }
}
fn open_sheet(root: &Entity<Root>, input: bool, cx: &mut VisualTestContext) -> FocusHandle {
    let first = root.update_in(cx, |root, window, cx| {
        let over = root.over_focus().clone();
        let input = input.then(|| cx.new(|cx| TextInput::new("Key", cx)));
        let first = input.as_ref().map_or(over.clone(), |i| i.focus_handle(cx));
        let sheet = cx.new(|_| Sheet { over, input });
        root.open_sheet(sheet.into(), &first, window, cx);
        first
    });
    cx.run_until_parked();
    first
}
#[gpui::test]
fn a_question_over_a_sheet_gives_the_focus_back_to_the_sheet(cx: &mut TestAppContext) {
    let (_, root, mut cx) = open("off", cx);
    let input = open_sheet(&root, true, &mut cx);
    ask(&root, &Rc::default(), &mut cx);
    keys("escape", &mut cx);
    assert_eq!(cx.update(|window, cx| window.focused(cx)), Some(input));
    assert!(root.read_with(&cx, |root, _| root.is_covered()));
    keys("escape", &mut cx);
    assert!(!root.read_with(&cx, |root, _| root.is_covered()));
}
#[gpui::test]
fn tab_ends_in_a_sheet_with_nothing_to_press(cx: &mut TestAppContext) {
    let (_, root, mut cx) = open("off", cx);
    let over = open_sheet(&root, false, &mut cx);
    keys("tab shift-tab", &mut cx);
    assert_eq!(cx.update(|window, cx| window.focused(cx)), Some(over));
}
#[gpui::test]
fn a_desktop_without_a_title_bar_gets_our_buttons(cx: &mut TestAppContext) {
    let (_, root, mut cx) = open("off", cx);
    cx.simulate_accessibility_activation();
    let has_close = |cx: &mut VisualTestContext| {
        root.update(cx, |_, cx| cx.notify());
        cx.update(|window, _| window.debug_a11y_tree_json())
            .unwrap_or_default()
            .contains("Minimize")
    };
    assert!(!has_close(&mut cx));
    let ours = Decorations::Client {
        tiling: Default::default(),
    };
    cx.simulate_window_decorations_change(cx.windows()[0], ours);
    assert!(has_close(&mut cx));
}

/// One input, one select and one group.
struct Form {
    input: Entity<TextInput>,
    entered: u32,
    changed: u32,
    region: usize,
    offer: usize,
}
impl Form {
    fn new(input: Entity<TextInput>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.subscribe(&input, |form, _, event, _| match event {
            InputEvent::Changed => form.changed += 1,
            InputEvent::Enter => form.entered += 1,
            InputEvent::Pasted => {}
        })
        .detach();
        window.focus(&input.focus_handle(cx), cx);
        Self {
            input,
            entered: 0,
            changed: 0,
            region: 0,
            offer: 1,
        }
    }
}
impl Render for Form {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let options = ["All", "Asia", "Europe"].map(Into::into).to_vec();
        let (one, two) = (cx.entity(), cx.entity());
        div()
            .size_full()
            .on_action(|_: &icepick_ui::keys::Next, window, cx| window.focus_next(cx))
            .child(
                div()
                    .max_w(px(200.0))
                    .debug_selector(|| "input".into())
                    .child(self.input.clone()),
            )
            .child(select("region", "Region", options, self.region).on_pick(move |i, _, cx| one.update(cx, |f, _| f.region = i)))
            .child(
                radio_group("offers", "Offers", Some(self.offer))
                    .tile("A", true, "A")
                    .tile("B", true, "B")
                    .tile("C", false, "C")
                    .tile("D", true, "D")
                    .on_pick(move |i, _, cx| {
                        two.update(cx, |f, cx| {
                            f.offer = i;
                            cx.notify();
                        })
                    }),
            )
            .child(button("last", "Last").disabled(true))
    }
}
fn form(cx: &mut TestAppContext, build: fn(TextInput) -> TextInput) -> (Entity<Form>, VisualTestContext) {
    cx.update(icepick_ui::init).unwrap();
    let window = cx.add_window(|window, cx| {
        let input = cx.new(|cx| build(TextInput::new("Key", cx)));
        Form::new(input, window, cx)
    });
    let form = window.root(cx).unwrap();
    let cx = VisualTestContext::from_window(window.into(), cx);
    cx.run_until_parked();
    (form, cx)
}
fn text(form: &Entity<Form>, cx: &VisualTestContext) -> String {
    form.read_with(cx, |form, cx| form.input.read(cx).text().to_owned())
}
/// With Cmd on a Mac, with Ctrl elsewhere.
fn main_key(key: &str) -> String {
    format!("{}-{key}", if cfg!(target_os = "macos") { "cmd" } else { "ctrl" })
}

#[gpui::test]
fn an_input_can_be_edited_with_the_keyboard(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i);
    cx.simulate_input("8933");
    keys("backspace left delete", &mut cx);
    assert_eq!(text(&form, &cx), "89");
    keys(&main_key("z"), &mut cx);
    assert_eq!(text(&form, &cx), "893");
    keys(&main_key("shift-z"), &mut cx);
    assert_eq!(text(&form, &cx), "89");
    keys(&main_key("a"), &mut cx);
    keys(&main_key("x"), &mut cx);
    assert_eq!(text(&form, &cx), "");
    keys(&main_key("v"), &mut cx);
    keys(&main_key("v"), &mut cx);
    keys("home shift-right shift-right", &mut cx);
    cx.simulate_input("x");
    assert_eq!(text(&form, &cx), "x89");
    keys("enter", &mut cx);
    assert_eq!(form.read_with(&cx, |f, _| f.entered), 1);
    assert!(form.read_with(&cx, |f, _| f.changed) >= 8);
}
#[gpui::test]
fn an_input_takes_only_what_fits(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i.only(|c| c.is_ascii_digit()));
    cx.simulate_input("8a9");
    cx.write_to_clipboard(ClipboardItem::new_string(" 3 3\n".into()));
    keys(&main_key("v"), &mut cx);
    assert_eq!(text(&form, &cx), "8933");
}
#[gpui::test]
fn a_secret_is_never_copied_or_told(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i.secret());
    cx.simulate_accessibility_activation();
    cx.write_to_clipboard(ClipboardItem::new_string("liu_secret_key\n".into()));
    keys(&main_key("v"), &mut cx);
    assert_eq!(text(&form, &cx), "liu_secret_key");
    cx.write_to_clipboard(ClipboardItem::new_string("before".into()));
    for shown in [false, true] {
        form.update(&mut cx, |form, cx| form.input.update(cx, |i, cx| i.set_shown(shown, cx)));
        keys(&main_key("a"), &mut cx);
        keys(&main_key("c"), &mut cx);
        keys(&main_key("x"), &mut cx);
        assert_eq!(cx.read_from_clipboard().and_then(|i| i.text()), Some("before".into()));
        assert_eq!(text(&form, &cx), "liu_secret_key");
        let tree = cx.update(|window, _| window.debug_a11y_tree_json()).unwrap_or_default();
        assert!(tree.contains("Key") && !tree.contains("liu_secret"), "{tree}");
    }
}
#[gpui::test]
fn the_mouse_sets_the_cursor_and_selects(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i);
    cx.simulate_input("abcdef");
    let at = cx.debug_bounds("input").unwrap();
    let (start, end) = (
        at.origin + point(px(2.0), px(18.0)),
        at.top_right() + point(px(60.0), px(18.0)),
    );
    cx.simulate_mouse_down(start, MouseButton::Left, Modifiers::default());
    cx.simulate_input("x");
    assert_eq!(text(&form, &cx), "xabcdef");
    // The mouse leaves the input on the right, and the selection stays when it moves on without the button.
    cx.simulate_mouse_down(start, MouseButton::Left, Modifiers::default());
    cx.simulate_mouse_move(end, MouseButton::Left, Modifiers::default());
    cx.simulate_mouse_up(end, MouseButton::Left, Modifiers::default());
    cx.simulate_mouse_move(start, None, Modifiers::default());
    cx.simulate_input("y");
    assert_eq!(text(&form, &cx), "y");
}
#[gpui::test]
fn a_long_text_fits_into_any_width(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i);
    cx.simulate_input("docker.io/somebody/a-very-long-name-of-an-image:0.1.0");
    for width in [300.0, 40.0, 5.0, 0.0] {
        cx.simulate_resize(size(px(width), px(200.0)));
        keys("home end left", &mut cx);
    }
    assert!(text(&form, &cx).ends_with("0.1.0"));
}
#[gpui::test]
fn a_select_works_with_the_keyboard(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i);
    let region = |cx: &VisualTestContext| form.read_with(cx, |f, _| f.region);
    keys("tab enter down down enter", &mut cx);
    assert_eq!(region(&cx), 2);
    keys("down up up escape", &mut cx);
    assert_eq!(region(&cx), 2);
    keys("down home enter", &mut cx);
    assert_eq!(region(&cx), 0);
    // Tab closes the list and goes on to the group: the arrows are there now.
    keys("down tab down", &mut cx);
    assert_eq!((region(&cx), form.read_with(&cx, |f, _| f.offer)), (0, 3));
}
#[gpui::test]
fn a_group_is_one_stop_and_its_arrows_skip_disabled_tiles(cx: &mut TestAppContext) {
    let (form, mut cx) = form(cx, |i| i);
    let offer = |cx: &VisualTestContext| form.read_with(cx, |f, _| f.offer);
    keys("tab tab down", &mut cx);
    assert_eq!(offer(&cx), 3);
    keys("down up", &mut cx);
    assert_eq!(offer(&cx), 1);
    // The disabled button is no stop: Tab is back at the input.
    keys("tab", &mut cx);
    cx.simulate_input("z");
    assert_eq!(text(&form, &cx), "z");
}

/// Lies over the window and counts its frames: every frame draws all views again.
struct Counter(Rc<Cell<u32>>);
impl Render for Counter {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.0.set(self.0.get() + 1);
        div()
    }
}
fn open_counted(scene: &str, cx: &mut TestAppContext) -> (Arc<FakeBackend>, Rc<Cell<u32>>, VisualTestContext) {
    let (backend, root, mut cx) = open(scene, cx);
    let frames = Rc::new(Cell::new(0));
    let counter = cx.new(|_| Counter(frames.clone()));
    root.update_in(&mut cx, |root, window, cx| {
        let focus = root.over_focus().clone();
        root.open_sheet(counter.into(), &focus, window, cx);
    });
    (backend, frames, cx)
}
/// How often the window draws in some seconds.
fn draws(frames: &Cell<u32>, cx: &VisualTestContext, seconds: u32) -> u32 {
    frames.set(0);
    for _ in 0..seconds * 100 {
        cx.executor().advance_clock(Duration::from_millis(10));
        cx.run_until_parked();
    }
    frames.get()
}
fn quiet(mut s: Snapshot) -> Snapshot {
    if let icepick_model::Phase::Ready(r) = &mut s.phase {
        r.idle_since = Some(icepick_fakes::now());
    }
    s
}
#[gpui::test]
fn nothing_is_drawn_while_nothing_moves(cx: &mut TestAppContext) {
    for scene in ["off", "setup", "failed-gone"] {
        let (_, frames, cx) = open_counted(scene, cx);
        draws(&frames, &cx, 1);
        assert_eq!(draws(&frames, &cx, 3), 0, "{scene}");
    }
}
#[gpui::test]
fn a_quiet_gpu_draws_only_its_clock(cx: &mut TestAppContext) {
    let (backend, frames, cx) = open_counted("ready", cx);
    backend.set(quiet(scenes::get("ready").unwrap()));
    draws(&frames, &cx, 3);
    assert_eq!(draws(&frames, &cx, 5), 5);
}
#[gpui::test]
fn movement_has_at_most_30_frames_a_second_and_stops_when_nobody_looks(cx: &mut TestAppContext) {
    let (_, frames, cx) = open_counted("starting-download", cx);
    draws(&frames, &cx, 1);
    let drawn = draws(&frames, &cx, 3);
    assert!((60..=96).contains(&drawn), "{drawn} frames in 3 seconds");
    cx.simulate_visibility_change(WindowVisibility::Hidden);
    draws(&frames, &cx, 1);
    assert_eq!(draws(&frames, &cx, 3), 0);
    cx.simulate_visibility_change(WindowVisibility::Visible);
    assert!(draws(&frames, &cx, 1) > 20);
}
#[gpui::test]
fn reduced_motion_stands_still(cx: &mut TestAppContext) {
    cx.update(|cx| cx.set_reduce_motion(true));
    let (_, frames, cx) = open_counted("checking", cx);
    draws(&frames, &cx, 1);
    assert_eq!(draws(&frames, &cx, 3), 0);
}
