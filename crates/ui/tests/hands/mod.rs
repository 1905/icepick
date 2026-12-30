//! A user with a mouse, a keyboard and a screen reader. Parts are found by the name that the screen reader says.
#![allow(dead_code, reason = "each test uses another part of it")]
#[path = "../studio/waiting.rs"]
mod waiting;

use gpui::{
    ClipboardItem, Entity, KeyUpEvent, Keystroke, Modifiers, OperatingSystem, Pixels, Point, TestAppContext, VisualTestContext,
    point, px, size,
};
use icepick_fakes::scenes;
use icepick_model::{Command, Snapshot, Update};
use icepick_ui::{Hooks, OpenCodeApp, Page, Root, Tab};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
    time::Duration,
};
pub use waiting::Waiting;

/// The clock of the scenes, until a test moves it.
struct Clock(Rc<Cell<icepick_model::Time>>, Rc<Newer>);
/// A newer Icepick, and what the user wanted to do about it.
#[derive(Default)]
pub struct Newer {
    pub update: RefCell<Option<Update>>,
    pub wanted: RefCell<Vec<String>>,
    pub opencode_app: RefCell<OpenCodeApp>,
}
impl Newer {
    fn want(&self, what: &str) {
        self.wanted.borrow_mut().push(what.into());
    }
}
impl Hooks for Clock {
    fn now(&self) -> icepick_model::Time {
        self.0.get()
    }
    fn update(&self) -> Option<Update> {
        self.1.update.borrow().clone()
    }
    fn install_update(&self, _: &mut gpui::App) {
        self.1.want("install");
    }
    fn restart_to_update(&self, _: &mut gpui::App) {
        self.1.want("restart");
    }
    fn close_update(&self, _: &mut gpui::App) {
        self.1.want("close");
    }
    fn build(&self) -> icepick_model::Build {
        icepick_model::Build::read("0.3.0", Some("v0.3.0-0-g2b06b1e3a 1798107600"))
    }
    fn quit(&self, _: &mut gpui::App) {}
    fn stop_and_quit(&self, _: &mut gpui::App) {}
    fn open_link(&self, url: &str, _: &mut gpui::App) {
        self.1.want(url);
    }
    fn log_path(&self) -> Option<std::path::PathBuf> {
        Some(std::path::PathBuf::from("/tmp/icepick-logs"))
    }
    fn open_path(&self, path: &std::path::Path, _: &mut gpui::App) {
        self.1.want(&path.to_string_lossy());
    }
    fn opencode_app(&self) -> OpenCodeApp {
        self.1.opencode_app.borrow().clone()
    }
}

pub struct Hands {
    pub backend: Arc<Waiting>,
    pub root: Entity<Root>,
    pub cx: VisualTestContext,
    pub newer: Rc<Newer>,
    clock: Rc<Cell<icepick_model::Time>>,
}
/// One tile of the market.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub name: String,
    pub chosen: bool,
}
impl Hands {
    pub fn open(snapshot: Snapshot, cx: &mut TestAppContext) -> Self {
        cx.update(icepick_ui::init).unwrap();
        let backend = Waiting::new(snapshot);
        let clock = Rc::new(Cell::new(icepick_fakes::now()));
        let newer = Rc::<Newer>::default();
        let (given, hooks) = (backend.clone(), Rc::new(Clock(clock.clone(), newer.clone())));
        let window = cx.add_window(|window, cx| Root::new(given, hooks, window, cx));
        let root = window.root(cx).unwrap();
        let mut cx = VisualTestContext::from_window(window.into(), cx);
        cx.simulate_accessibility_activation();
        cx.update(|window, _| window.activate_window());
        cx.simulate_resize(size(px(960.0), px(640.0)));
        cx.run_until_parked();
        Self {
            backend,
            root,
            cx,
            newer,
            clock,
        }
    }
    pub fn scene(name: &str, cx: &mut TestAppContext) -> Self {
        Self::open(scenes::get(name).unwrap(), cx)
    }
    pub fn market(name: &str, cx: &mut TestAppContext) -> Self {
        let mut hands = Self::scene(name, cx);
        hands.root.update(&mut hands.cx, |root, cx| root.go(Page::Market, cx));
        hands.cx.run_until_parked();
        hands.sent();
        hands
    }
    pub fn connect(name: &str, cx: &mut TestAppContext) -> Self {
        let mut hands = Self::scene(name, cx);
        hands.root.update(&mut hands.cx, |root, cx| root.go(Page::Connect, cx));
        hands.cx.run_until_parked();
        hands.sent();
        hands
    }
    pub fn settings(name: &str, tab: Tab, cx: &mut TestAppContext) -> Self {
        let mut hands = Self::scene(name, cx);
        hands.root.update(&mut hands.cx, |root, cx| root.go(Page::Settings(tab), cx));
        hands.cx.run_until_parked();
        hands.sent();
        hands
    }
    /// The engine has news.
    pub fn show(&mut self, change: impl FnOnce(&mut Snapshot)) {
        use icepick_model::Backend;
        let mut snapshot = (*self.backend.snapshot()).clone();
        change(&mut snapshot);
        self.backend.fake.set(snapshot);
        self.cx.run_until_parked();
    }
    pub fn sent(&self) -> Vec<Command> {
        self.backend.fake.sent()
    }
    pub fn write(&mut self, text: &str) {
        self.cx.simulate_input(text);
        self.cx.run_until_parked();
    }
    pub fn page(&self) -> Page {
        self.root.read_with(&self.cx, |root, _| root.local.page)
    }
    pub fn covered(&self) -> bool {
        self.root.read_with(&self.cx, |root, _| root.is_covered())
    }

    fn middle(&mut self, name: &str) -> Option<Point<Pixels>> {
        // The names of a test live as long as the test.
        let name: &'static str = Box::leak(name.to_owned().into_boxed_str());
        self.cx.debug_bounds(name).map(|b| b.center())
    }
    pub fn sees(&mut self, name: &str) -> bool {
        self.middle(name).is_some()
    }
    pub fn click(&mut self, name: &str) {
        let at = self.middle(name).unwrap_or_else(|| panic!("there is no {name:?}"));
        self.click_at(at);
    }
    pub fn click_at(&mut self, at: Point<Pixels>) {
        self.point_at(at);
        self.cx.simulate_click(at, Modifiers::default());
        self.cx.run_until_parked();
    }
    pub fn point_at(&mut self, at: Point<Pixels>) {
        self.cx.simulate_mouse_move(at, None, Modifiers::default());
        self.cx.run_until_parked();
    }
    /// The middle of a row of the market that is not scrolled.
    pub fn row_at(&mut self, i: usize) -> Point<Pixels> {
        let list = self.cx.debug_bounds("Available GPUs").unwrap();
        point(list.center().x, list.top() + px(48.0 * i as f32 + 24.0))
    }
    /// Presses keys and lets them go. A button acts when Enter or Space goes up.
    pub fn keys(&mut self, strokes: &str) {
        const OS: OperatingSystem = if cfg!(target_os = "macos") {
            OperatingSystem::Mac
        } else {
            OperatingSystem::Linux
        };
        for stroke in strokes.split(' ') {
            self.cx.simulate_keystrokes(stroke);
            let keystroke = Keystroke::parse_with_os(stroke, OS).unwrap();
            self.cx.simulate_event(KeyUpEvent { keystroke });
            self.cx.run_until_parked();
        }
    }
    /// Instead of what the field has now.
    pub fn paste(&mut self, text: &str) {
        self.cx.write_to_clipboard(ClipboardItem::new_string(text.into()));
        self.keys(if cfg!(target_os = "macos") {
            "cmd-a cmd-v"
        } else {
            "ctrl-a ctrl-v"
        });
    }
    pub fn copied(&self) -> String {
        self.cx.read_from_clipboard().and_then(|i| i.text()).unwrap_or_default()
    }
    pub fn wait(&mut self, ms: u64) {
        self.clock.set(self.clock.get() + Duration::from_millis(ms));
        self.cx.executor().advance_clock(Duration::from_millis(ms));
        self.cx.run_until_parked();
        // What a part wants to do with the next frame, for example to scroll.
        self.cx.update(|window, cx| window.simulate_next_frame(cx));
        self.cx.run_until_parked();
    }

    /// Everything that a screen reader knows.
    pub fn spoken(&mut self) -> String {
        self.cx.update(|window, _| window.debug_a11y_tree_json()).unwrap()
    }
    /// The words are somewhere in the window.
    pub fn shows(&mut self, words: &str) -> bool {
        self.spoken().contains(words)
    }
    pub fn nodes(&mut self) -> Vec<serde_json::Value> {
        let tree: serde_json::Value = serde_json::from_str(&self.spoken()).unwrap();
        let nodes = tree["nodes"].as_object().unwrap();
        nodes.values().map(|n| n["aria"].clone()).collect()
    }
    /// Can it be pressed?
    pub fn works(&mut self, name: &str) -> bool {
        let nodes = self.nodes();
        let node = nodes
            .iter()
            .find(|n| n["label"] == name)
            .unwrap_or_else(|| panic!("there is no {name:?}"));
        node["on_action"].to_string().contains("Click")
    }
    /// What a field with this role says, for example the result of a test.
    pub fn status(&mut self) -> String {
        let nodes = self.nodes();
        let of = |n: &serde_json::Value| (n["role"] == "Status").then(|| n["label"].as_str().unwrap_or_default().to_owned());
        nodes.iter().find_map(of).unwrap_or_default()
    }
    /// Everything of which one is chosen. Only a row of a list has a place.
    fn tiles(&mut self) -> Vec<(Option<u64>, Row)> {
        let mut tiles: Vec<_> = self
            .nodes()
            .into_iter()
            .filter(|n| n["role"] == "RadioButton")
            .map(|n| {
                let row = Row {
                    name: n["label"].as_str().unwrap().to_owned(),
                    chosen: n["toggled"] == "True",
                };
                (n["position_in_set"].as_u64(), row)
            })
            .collect();
        tiles.sort_by_key(|(place, _)| *place);
        tiles
    }
    /// The rows of the list that are drawn, in their order.
    pub fn rows(&mut self) -> Vec<Row> {
        let tiles = self.tiles().into_iter();
        tiles.filter(|(place, _)| place.is_some()).map(|(_, row)| row).collect()
    }
    /// The names of the tiles and buttons that are chosen, for a screen reader. The left column and the settings both have the model.
    pub fn chosen(&mut self) -> Vec<String> {
        let mut names: Vec<_> = self
            .tiles()
            .into_iter()
            .filter(|(_, r)| r.chosen)
            .map(|(_, r)| r.name)
            .collect();
        names.dedup();
        names
    }
    /// The places of the first rows, with `>` before the chosen one.
    pub fn places(&mut self, n: usize) -> Vec<String> {
        let rows = self.rows();
        let place = |r: &Row| {
            let place = r.name.split(", ").next().unwrap_or_default();
            format!("{}{place}", if r.chosen { ">" } else { "" })
        };
        rows.iter().take(n).map(place).collect()
    }
}
