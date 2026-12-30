//! The window: collapsible left sidebar, active screen on the right, and modal sheets/questions over them.
use crate::keys::{Cancel, Next, OpenSettings, Previous, StartGpu, StopGpu};
use crate::live::Live;
use crate::parts::{self, Button, Look, button};
use crate::screens::{self, sidebar::Guard};
use crate::theme::*;
use chrono::{FixedOffset, Local as Computer, Offset};
use gpui::{
    AnyView, App, Bounds, ClickEvent, Context, Entity, FocusHandle, Global, InteractiveElement, IntoElement, ParentElement,
    Render, SharedString, Styled, Subscription, TitlebarOptions, Window, WindowBounds, WindowId, WindowOptions, div, point,
    prelude::FluentBuilder, px, size,
};
use icepick_model::{Backend, Build, Command, EDITION, OfferId, Phase, Snapshot, Time, Update};
use icepick_view::{self as view, Act, Choice, Lost, Now, QuestionView, RailView, SidebarView};
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

/// Installed OpenCode Desktop app, CLI binary, and config presence on this computer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpenCodeApp {
    pub desktop: Option<PathBuf>,
    pub cli: bool,
    pub configured: bool,
}
impl OpenCodeApp {
    pub fn detect() -> Self {
        let home = std::env::home_dir().filter(|h| h.is_absolute());
        let path_var = std::env::var_os("PATH");
        Self::detect_in(std::env::consts::OS, home.as_deref(), path_var.as_deref(), |name| {
            std::env::var_os(name).map(PathBuf::from)
        })
    }
    fn detect_in(os: &str, home: Option<&Path>, path_var: Option<&OsStr>, var: impl Fn(&str) -> Option<PathBuf>) -> Self {
        let find_on_path = |binary: &str| {
            path_var.and_then(|paths| {
                std::env::split_paths(paths)
                    .map(|dir| dir.join(binary))
                    .find(|candidate| candidate.is_file())
            })
        };
        let desktop = match os {
            "macos" => {
                let mut candidates = vec![PathBuf::from("/Applications/OpenCode.app")];
                if let Some(home) = home {
                    candidates.push(home.join("Applications").join("OpenCode.app"));
                }
                candidates.into_iter().find(|p| p.exists())
            }
            "windows" => {
                let local = var("LOCALAPPDATA")
                    .filter(|p| p.is_absolute())
                    .or_else(|| home.map(|h| h.join("AppData").join("Local")));
                let program_files = var("ProgramFiles").filter(|p| p.is_absolute());
                let mut candidates = Vec::new();
                if let Some(local) = local {
                    candidates.push(local.join("Programs").join("OpenCode").join("OpenCode.exe"));
                    candidates.push(local.join("OpenCode").join("OpenCode.exe"));
                }
                if let Some(pf) = program_files {
                    candidates.push(pf.join("OpenCode").join("OpenCode.exe"));
                }
                candidates.into_iter().find(|p| p.is_file())
            }
            _ => find_on_path("opencode-desktop")
                .or_else(|| {
                    let opt = PathBuf::from("/opt/OpenCode/opencode");
                    opt.is_file().then_some(opt)
                })
                .or_else(|| {
                    home.map(|h| h.join(".local").join("bin").join("opencode-desktop"))
                        .filter(|p| p.is_file())
                }),
        };
        let cli_bin = if os == "windows" { "opencode.exe" } else { "opencode" };
        let cli =
            find_on_path(cli_bin).is_some() || home.is_some_and(|h| h.join(".opencode").join("bin").join(cli_bin).is_file());
        let config_root = var("XDG_CONFIG_HOME")
            .filter(|p| p.is_absolute())
            .or_else(|| home.map(|h| h.join(".config")));
        let configured = config_root.is_some_and(|c| c.join("opencode").is_dir());
        Self {
            desktop,
            cli,
            configured,
        }
    }
}

/// What the window needs from the program around it.
pub trait Hooks: 'static {
    fn now(&self) -> Time {
        chrono::Utc::now()
    }
    /// The time zone of this computer.
    fn zone(&self) -> fn(Time) -> FixedOffset {
        |at| at.with_timezone(&Computer).offset().fix()
    }
    /// The user wants to end the program, and all questions are answered.
    fn quit(&self, cx: &mut App);
    /// The same, but the GPU has to go first: stops it, and quits when the provider has confirmed. The window may close before.
    fn stop_and_quit(&self, cx: &mut App);
    fn open_link(&self, url: &str, cx: &mut App);
    /// Nobody has the session, so everything that the window knows is old.
    fn lost(&self) -> Option<Lost> {
        None
    }
    /// Tries to get the session.
    fn take_over(&self, _: &mut App) {}
    /// Which Icepick this is.
    fn build(&self) -> Build {
        Build::read(env!("CARGO_PKG_VERSION"), None)
    }
    /// A newer Icepick, if there is one.
    fn update(&self) -> Option<Update> {
        None
    }
    /// The user wants it, also without automatic updates.
    fn install_update(&self, _: &mut App) {}
    /// It is ready and nothing is on: ends the program, installs it and starts it.
    fn restart_to_update(&self, _: &mut App) {}
    /// The user has read the line about it.
    fn close_update(&self, _: &mut App) {}
    /// The file with the licenses of all parts, if this program has one.
    fn licenses(&self) -> Option<PathBuf> {
        None
    }
    /// The folder containing `icepick.log`, if this program writes a log file.
    fn log_path(&self) -> Option<PathBuf> {
        None
    }
    /// Opens a local file or folder in the system handler.
    fn open_path(&self, path: &std::path::Path, cx: &mut App) {
        cx.open_with_system(path);
    }
    /// Installed OpenCode Desktop app, CLI binary, and config presence on this computer.
    fn opencode_app(&self) -> OpenCodeApp {
        OpenCodeApp::default()
    }
    /// The close button that we draw ourselves on some Linux desktops.
    fn close(&self, window: &mut Window, _: &mut App) {
        window.remove_window();
    }
}
pub(crate) fn now(hooks: &dyn Hooks) -> Now {
    Now {
        at: hooks.now(),
        zone: hooks.zone(),
    }
}
/// Canonical rail/action state for keyboard shortcuts, double-click guard, and failed-stop throttling.
pub(crate) fn rail_view(hooks: &dyn Hooks, s: &Snapshot, cx: &App) -> RailView {
    match hooks.lost() {
        Some(lost) => lost.rail(s, now(hooks)),
        None => RailView::of(s, Picked::get(cx).as_ref(), now(hooks)),
    }
}
pub(crate) fn question(hooks: &dyn Hooks, ask: view::Ask, s: &Snapshot, cx: &App) -> Option<QuestionView> {
    match hooks.lost() {
        Some(lost) => lost.question(ask, s, now(hooks)),
        None if ask == view::Ask::Start => view::question::start(s, Picked::get(cx).as_ref(), now(hooks)),
        None => view::question(ask, s, now(hooks)),
    }
}

/// The offer that the user picked, in the market or in the menu bar. The window and the menu start the same one, and it is there
/// again when the window opens the next time.
#[derive(Default)]
pub struct Picked(Option<OfferId>);
impl Global for Picked {}
impl Picked {
    pub fn get(cx: &App) -> Option<OfferId> {
        cx.try_global::<Self>().and_then(|picked| picked.0.clone())
    }
    pub fn set(pick: Option<OfferId>, cx: &mut App) {
        if Self::get(cx) != pick {
            cx.set_global(Self(pick));
        }
    }
    /// A GPU that is on uses the pick up. After this session it would only be "gone".
    pub fn use_up(s: &Snapshot, cx: &mut App) {
        if matches!(s.phase, Phase::Ready(_)) {
            Self::set(None, cx);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    /// Dashboard (Off hero ignition, Ready live telemetry, Starting/Stopping/Failed/Setup/Checking).
    #[default]
    Main,
    Market,
    Connect,
    Stats,
    Settings(Tab),
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tab {
    #[default]
    General,
    Providers,
    Log,
}

type Run = Rc<dyn Fn(&mut Root, &mut Window, &mut Context<Root>)>;
/// A question before something is deleted or ended. The safe answer has the focus, and Esc gives it.
#[derive(Clone)]
pub struct Ask {
    title: SharedString,
    text: SharedString,
    safe: SharedString,
    answers: Vec<(SharedString, Look, Run)>,
    /// It follows the state: its words change with it, and it closes when there is nothing left to ask.
    about: Option<view::Ask>,
}
impl Ask {
    /// `safe` closes the question and does nothing else: "Keep it on".
    pub fn new(title: impl Into<SharedString>, text: impl Into<SharedString>, safe: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            text: text.into(),
            safe: safe.into(),
            answers: vec![],
            about: None,
        }
    }
    fn of(about: view::Ask, q: QuestionView) -> Self {
        let mut ask = Self::new(q.title, q.text, q.no);
        for (label, act) in [q.yes, q.other].into_iter().flatten() {
            let look = match act {
                Act::StopAndQuit => Look::Go,
                Act::Quit | Act::Ask(view::Ask::Stop) => Look::DangerOutline,
                _ => Look::Danger,
            };
            ask = ask.answer(label, look, move |root, window, cx| root.act(act.clone(), window, cx));
        }
        ask.about = Some(about);
        ask
    }
    /// An answer that does something. The first one is usually [`Look::Danger`].
    pub fn answer(
        mut self,
        label: impl Into<SharedString>,
        look: Look,
        run: impl Fn(&mut Root, &mut Window, &mut Context<Root>) + 'static,
    ) -> Self {
        self.answers.push((label.into(), look, Rc::new(run)));
        self
    }
}

/// What only this window knows. Everything else is in the [`Snapshot`].
#[derive(Default)]
pub struct Local {
    pub page: Page,
    /// The picked offer and the filter of the market.
    pub choice: Choice,
    /// User override for sidebar collapse (`None` auto-collapses below `SIDEBAR_COLLAPSE_AT`).
    pub sidebar_collapsed: Option<bool>,
    /// Tracks whether the viewport was below `SIDEBAR_COLLAPSE_AT` on the last render so crossing 820 px resets manual override.
    last_narrow: Option<bool>,
    /// Ephemeral Local API key reveal state on `Page::Connect` (auto-resets on page leave).
    pub reveal_api_key: bool,
    ask: Option<Ask>,
    /// A form over the window, for example to connect a provider. It draws itself with [`parts::sheet`].
    sheet: Option<AnyView>,
    /// True while the active-VPN setup modal is open, so it auto-closes if the GPU stops.
    vpn_sheet: bool,
}

/// The root of the window.
pub struct Root {
    pub backend: Arc<dyn Backend>,
    pub hooks: Rc<dyn Hooks>,
    pub snapshot: Arc<Snapshot>,
    pub local: Local,
    pub(crate) market: screens::market::List,
    pub(crate) settings: screens::settings::Memory,
    pub(crate) stats: screens::stats::Memory,
    /// Keys arrive here when no part has the focus.
    focus: FocusHandle,
    /// The question or the sheet: Tab stays inside.
    over: FocusHandle,
    safe: FocusHandle,
    /// Who had the focus before the sheet, and before the question.
    before: Vec<FocusHandle>,
    guard: Guard,
    /// The rail summary as the last snapshot or second left it.
    seen: RailView,
    window_id: WindowId,
    pub(crate) live: Entity<Live>,
    _subscriptions: [Subscription; 3],
}
impl Root {
    pub fn new(backend: Arc<dyn Backend>, hooks: Rc<dyn Hooks>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let live = Live::new(backend.as_ref(), window, cx);
        let snapshot = live.read(cx).snapshot.clone();
        Picked::use_up(&snapshot, cx);
        let local = Local {
            choice: Choice {
                filter: icepick_model::Filter {
                    gpu: snapshot.settings.gpu,
                    ..icepick_model::Filter::default()
                },
                pick: Picked::get(cx),
            },
            ..Local::default()
        };
        let seen = rail_view(hooks.as_ref(), &snapshot, cx);
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        Self {
            _subscriptions: [
                cx.on_focus_lost(window, |root, window, cx| window.focus(&root.focus, cx)),
                cx.observe_in(&live, window, |root, live, window, cx| {
                    let next = live.read(cx).snapshot.clone();
                    root.refresh(next, window, cx);
                }),
                cx.observe_global_in::<Picked>(window, |root, window, cx| root.picked(window, cx)),
            ],
            market: screens::market::List::new(&snapshot, &local.choice),
            settings: screens::settings::Memory::new(&snapshot.settings, window, cx),
            stats: screens::stats::Memory::new(cx),
            live,
            backend,
            hooks,
            snapshot,
            local,
            focus,
            over: cx.focus_handle(),
            safe: cx.focus_handle(),
            before: vec![],
            guard: Guard::default(),
            seen,
            window_id: window.window_handle().window_id(),
        }
    }
    pub(crate) fn arm_guard(&mut self, cx: &App) {
        self.guard.start(cx);
    }
    pub(crate) fn has_open_picker(&self, cx: &App) -> bool {
        parts::has_open_picker(self.window_id, cx)
    }
    pub(crate) fn close_pickers(&mut self, cx: &mut App) {
        parts::close_all_pickers(self.window_id, cx);
    }
    /// Dismisses a non-paying Failed phase immediately so Market rows activate and stale Retry targets cannot linger.
    pub(crate) fn dismiss_non_paying_failure(&mut self, cx: &mut Context<Self>) {
        if matches!(&self.snapshot.phase, Phase::Failed(f) if f.rental.is_none()) {
            self.send(Command::Dismiss);
            Arc::make_mut(&mut self.snapshot).phase = Phase::Off { last: None };
            // A delayed confirmation of Off must not re-arm the click guard.
            self.seen = self.rail_view(cx);
            let now = self.snapshot.clone();
            self.live.update(cx, |live, _| live.snapshot = now);
            self.update_market();
        }
    }
    /// The moment for everything that is drawn now.
    pub fn now(&self) -> Now {
        now(self.hooks.as_ref())
    }
    pub fn rail_view(&self, cx: &App) -> RailView {
        rail_view(self.hooks.as_ref(), &self.snapshot, cx)
    }
    pub fn sidebar_view(&self, cx: &App) -> SidebarView {
        let on_dashboard = self.local.page == Page::Main;
        match self.hooks.lost() {
            Some(lost) => lost.sidebar(&self.snapshot),
            None => SidebarView::of(&self.snapshot, Picked::get(cx).as_ref(), on_dashboard, self.now()),
        }
    }
    pub fn toggle_sidebar(&mut self, window: &Window, cx: &mut Context<Self>) {
        let collapsed = sidebar_collapsed(window.viewport_size().width, self.local.sidebar_collapsed);
        self.local.sidebar_collapsed = Some(!collapsed);
        cx.notify();
    }
    /// The pick has changed, here or in the menu bar.
    fn picked(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let pick = Picked::get(cx);
        if self.local.choice.pick != pick {
            self.local.choice.pick = pick;
            self.update_market();
        }
        self.refresh(self.snapshot.clone(), window, cx);
    }
    /// The session has another owner, or none. What is asked or typed now was meant for the one before.
    pub fn owner_changed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.close_pickers(cx);
        self.local.reveal_api_key = false;
        self.close_ask(window, cx);
        self.close_sheet(window, cx);
        self.refresh(self.snapshot.clone(), window, cx);
    }
    /// Clears a manual pick if it no longer matches the current filter, GPU preference, or model.
    pub(crate) fn clear_incompatible_pick(&mut self, cx: &mut Context<Self>) {
        let Some(pick) = &self.local.choice.pick else {
            return;
        };
        let filter = icepick_model::Filter {
            gpu: self.snapshot.settings.gpu,
            ..self.local.choice.filter.clone()
        };
        let matches = self
            .snapshot
            .market
            .offers
            .iter()
            .find(|o| o.id == *pick)
            .is_some_and(|o| filter.shows(o, self.snapshot.settings.ai));
        if !matches {
            self.local.choice.pick = None;
            Picked::set(None, cx);
        }
    }
    /// The snapshot is new, or a second has passed.
    fn refresh(&mut self, next: Arc<Snapshot>, window: &mut Window, cx: &mut Context<Self>) {
        let old = std::mem::replace(&mut self.snapshot, next);
        let only_time = Arc::ptr_eq(&old, &self.snapshot);
        if !only_time {
            Picked::use_up(&self.snapshot, cx);
            self.local.choice.pick = Picked::get(cx);
            let gpu_or_ai_changed =
                old.settings.gpu != self.snapshot.settings.gpu || old.settings.ai != self.snapshot.settings.ai;
            if old.settings.gpu != self.snapshot.settings.gpu {
                self.local.choice.filter.gpu = self.snapshot.settings.gpu;
            }
            if gpu_or_ai_changed {
                self.clear_incompatible_pick(cx);
                self.market = screens::market::List::new(&self.snapshot, &self.local.choice);
            } else {
                self.update_market();
            }
            self.update_settings(&old, cx);
        }
        let rail = self.rail_view(cx);
        // Here only the money counts, and a cent takes a while.
        if only_time && rail == self.seen && matches!(self.snapshot.phase, Phase::Failed(_)) {
            return;
        }
        self.guard.watch(&self.seen, &rail, cx);
        self.seen = rail;
        self.follow(window, cx);
        cx.notify();
    }
    /// An open question says what is true now.
    fn follow(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.local.vpn_sheet && !self.vpn_active() {
            self.close_sheet(window, cx);
        }
        let Some(about) = self.local.ask.as_ref().and_then(|ask| ask.about) else {
            return;
        };
        match question(self.hooks.as_ref(), about, &self.snapshot, cx) {
            Some(q) => self.local.ask = Some(Ask::of(about, q)),
            None => self.close_ask(window, cx),
        }
    }
    /// True when the running GPU has a confirmed, forwarded VPN proxy active.
    pub(crate) fn vpn_active(&self) -> bool {
        matches!(&self.snapshot.phase, Phase::Ready(r) if r.vpn && r.rental.vpn_port().is_some())
    }

    pub fn send(&self, command: Command) {
        self.backend.send(command);
    }
    /// Saves the chosen OpenCode display name and writes `opencode.jsonc` immediately.
    pub(crate) fn setup_opencode(&mut self, name: String, cx: &mut Context<Self>) {
        self.send(Command::SetupOpenCode { name: name.clone() });
        if self.snapshot.settings.opencode_name != name {
            Arc::make_mut(&mut self.snapshot).settings.opencode_name = name;
            let now = self.snapshot.clone();
            self.live.update(cx, |live, _| live.snapshot = now);
        }
        cx.notify();
    }
    pub fn go(&mut self, page: Page, cx: &mut Context<Self>) {
        self.close_pickers(cx);
        if page == Page::Market {
            self.dismiss_non_paying_failure(cx);
        }
        if self.local.page != page {
            if !matches!(self.local.page, Page::Settings(_)) && matches!(page, Page::Settings(_)) {
                self.send(Command::Refresh(None));
            }
            if self.local.page == Page::Connect && page != Page::Connect {
                self.local.reveal_api_key = false;
            }
            if let Page::Settings(tab) = page {
                self.settings.tab = tab;
            }
            self.leave_settings(cx);
            self.hold_market(false, cx);
            self.local.page = page;
            cx.notify();
        }
    }
    /// The page that was open last time.
    pub fn open_settings(&mut self, cx: &mut Context<Self>) {
        self.go(Page::Settings(self.settings.tab), cx);
    }
    pub(crate) fn back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let restore_focus = if self.local.page == Page::Stats {
            self.stats.return_focus.take()
        } else {
            None
        };
        let to = match self.local.page {
            Page::Stats => match self.stats.return_to {
                Page::Stats => Page::Main,
                other => other,
            },
            Page::Main | Page::Market | Page::Connect | Page::Settings(_) => Page::Main,
        };
        self.go(to, cx);
        if let Some(handle) = restore_focus {
            window.focus(&handle, cx);
        }
    }
    /// What a button of a view does.
    pub fn act(&mut self, act: Act, window: &mut Window, cx: &mut Context<Self>) {
        match act {
            Act::Ask(ask) => self.question(ask, window, cx),
            Act::Send(Command::Dismiss) if matches!(&self.snapshot.phase, Phase::Failed(f) if f.rental.is_none()) => {
                self.dismiss_non_paying_failure(cx);
                self.go(Page::Market, cx);
            }
            Act::Send(command) => {
                if let Command::Start(_) | Command::StartWith(..) | Command::StartOptions { .. } | Command::Stop = command {
                    self.guard.start(cx);
                    self.go(Page::Main, cx);
                }
                self.send(command);
            }
            Act::StopAndQuit => {
                self.guard.start(cx);
                self.go(Page::Main, cx);
                self.hooks.stop_and_quit(cx);
            }
            Act::Quit => self.hooks.quit(cx),
            Act::TakeOver => self.hooks.take_over(cx),
        }
    }
    /// Guarded main action execution for mouse/keyboard clicks: ignores double-clicks on paid Start commands.
    pub(crate) fn press_click(&mut self, act: Option<Act>, event: &ClickEvent, window: &mut Window, cx: &mut Context<Self>) {
        let is_paid_start = matches!(
            act,
            Some(
                Act::Ask(view::Ask::Start) | Act::Send(Command::Start(_) | Command::StartWith(..) | Command::StartOptions { .. })
            )
        );
        if is_paid_start && event.click_count() > 1 {
            return;
        }
        self.press_action(act, window, cx);
    }
    /// Guarded main action execution for Start/Stop/Cancel/Retry/Reconnect buttons.
    pub(crate) fn press_action(&mut self, act: Option<Act>, window: &mut Window, cx: &mut Context<Self>) {
        if self.guard.holds(cx) {
            return;
        }
        if let Some(act) = act {
            self.act(act, window, cx);
        }
    }
    /// The big action shortcut. It does nothing for a moment after the state changes.
    pub(crate) fn press(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let act = self.rail_view(cx).button.act;
        self.press_action(act, window, cx);
    }
    /// The keys for the big button: one can only start, the other can only stop.
    fn press_key(&mut self, starts: bool, window: &mut Window, cx: &mut Context<Self>) {
        if starts && self.has_open_picker(cx) {
            return;
        }
        let is_start = self.rail_view(cx).button.look == view::rail::Look::Start;
        if !self.is_covered() && is_start == starts {
            self.press(window, cx);
        }
    }
    /// Asks before something is deleted or ended. If there is nothing to ask, Quit just quits.
    pub fn question(&mut self, about: view::Ask, window: &mut Window, cx: &mut Context<Self>) {
        match question(self.hooks.as_ref(), about, &self.snapshot, cx) {
            Some(q) => self.ask(Ask::of(about, q), window, cx),
            None if matches!(about, view::Ask::Quit | view::Ask::Leave) => self.hooks.quit(cx),
            None => {}
        }
    }
    pub fn ask(&mut self, ask: Ask, window: &mut Window, cx: &mut Context<Self>) {
        self.close_pickers(cx);
        if self.local.ask.replace(ask).is_none() {
            self.before.extend(window.focused(cx));
        }
        window.focus(&self.safe, cx);
        cx.notify();
    }
    /// `first` gets the focus: usually the input of the form.
    pub fn open_sheet(&mut self, sheet: AnyView, first: &FocusHandle, window: &mut Window, cx: &mut Context<Self>) {
        self.close_pickers(cx);
        self.local.vpn_sheet = false;
        if self.local.sheet.replace(sheet).is_none() {
            self.before.extend(window.focused(cx));
        }
        window.focus(first, cx);
        cx.notify();
    }
    /// Opens the VPN modal sheet, marking it to auto-close if the GPU stops.
    pub(crate) fn open_vpn_modal(&mut self, sheet: AnyView, first: &FocusHandle, window: &mut Window, cx: &mut Context<Self>) {
        self.open_sheet(sheet, first, window, cx);
        self.local.vpn_sheet = true;
    }
    pub fn close_sheet(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.local.vpn_sheet = false;
        if self.local.sheet.take().is_some() {
            self.uncover(window, cx);
        }
    }
    /// A sheet passes it to [`parts::sheet`].
    pub fn over_focus(&self) -> &FocusHandle {
        &self.over
    }
    /// The focus goes back to where it was.
    fn uncover(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let before = self.before.pop().unwrap_or_else(|| self.focus.clone());
        window.focus(&before, cx);
        cx.notify();
    }
    /// Also for a question that a new state has answered.
    pub fn close_ask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.local.ask.take().is_some() {
            self.uncover(window, cx);
        }
    }
    /// A question or a sheet is open.
    pub fn is_covered(&self) -> bool {
        self.local.ask.is_some() || self.local.sheet.is_some()
    }

    fn cancel(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.local.ask.is_some() {
            self.close_ask(window, cx);
        } else if self.local.sheet.is_some() {
            self.close_sheet(window, cx);
        } else {
            self.back(window, cx);
        }
    }
    /// Tab goes to the next part. Below a question or a sheet nothing gets the focus.
    fn walk(&mut self, step: fn(&mut Window, &mut App), window: &mut Window, cx: &mut Context<Self>) {
        let start = window.focused(cx);
        let mut first = None;
        loop {
            step(window, cx);
            if !self.is_covered() || self.over.contains_focused(window, cx) {
                return;
            }
            let here = window.focused(cx);
            if first == Some(here.clone()) {
                break;
            }
            first.get_or_insert(here);
        }
        // Once around, and nothing in the sheet can have the focus.
        if let Some(start) = start {
            window.focus(&start, cx);
        }
    }
    fn draw_ask(&self, ask: &Ask, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let answer = |(i, (label, look, run)): (usize, &(SharedString, Look, Run))| -> Button {
            let run = run.clone();
            let answered = cx.listener(move |root, _, window, cx| {
                root.close_ask(window, cx);
                run(root, window, cx);
            });
            button(("answer", i), label.clone()).look(*look).tall().on_click(answered)
        };
        let safe = button("safe", ask.safe.clone())
            .tall()
            .focus(&self.safe)
            .ring()
            .on_click(cx.listener(|root, _, window, cx| root.close_ask(window, cx)));
        let buttons: Vec<Button> = ask.answers.iter().enumerate().map(answer).chain([safe]).collect();
        parts::ask(&self.over, ask.title.clone(), ask.text.clone(), buttons)
    }
}
impl Render for Root {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let vp_w = window.viewport_size().width;
        let narrow_band = vp_w < SIDEBAR_COLLAPSE_AT;
        if let Some(prev) = self.local.last_narrow
            && prev != narrow_band
        {
            self.local.sidebar_collapsed = None;
        }
        self.local.last_narrow = Some(narrow_band);
        let ask = self.local.ask.clone().map(|ask| self.draw_ask(&ask, cx));
        let sheet = self.local.sheet.clone().filter(|_| ask.is_none());
        let side = sidebar_width(vp_w, self.local.sidebar_collapsed);
        div()
            .id("root")
            .track_focus(&self.focus)
            .on_action(cx.listener(|root, _: &Next, window, cx| root.walk(Window::focus_next, window, cx)))
            .on_action(cx.listener(|root, _: &Previous, window, cx| root.walk(Window::focus_prev, window, cx)))
            .on_action(cx.listener(|root, _: &Cancel, window, cx| root.cancel(window, cx)))
            .on_action(cx.listener(|root, _: &OpenSettings, _, cx| {
                if !root.is_covered() && !matches!(root.local.page, Page::Settings(_)) {
                    root.open_settings(cx);
                }
            }))
            .on_action(cx.listener(|root, _: &StartGpu, window, cx| root.press_key(true, window, cx)))
            .on_action(cx.listener(|root, _: &StopGpu, window, cx| root.press_key(false, window, cx)))
            .relative()
            .size_full()
            .flex()
            .bg(WINDOW)
            .body()
            .child(div().flex_none().h_full().w(side).child(screens::sidebar(self, window, cx)))
            // A wide window gets more space around the page, not longer lines.
            .child(
                div().flex_1().min_w_0().h_full().flex().justify_center().child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .max_w(MAX_WIDTH - side)
                        .child(screens::pane(self, window, cx)),
                ),
            )
            .when_some(sheet, |d, sheet| d.child(sheet))
            .children(ask)
    }
}

/// For `App::open_window`. The title bar is ours: the buttons of the Mac lie on the left sidebar.
pub fn window_options(cx: &App) -> WindowOptions {
    WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(WIDTH, HEIGHT), cx))),
        window_min_size: Some(size(MIN_WIDTH, MIN_HEIGHT)),
        titlebar: Some(TitlebarOptions {
            title: Some(EDITION.name.into()),
            // On Windows the window keeps the bar of the system: its buttons, its menu, its layouts.
            appears_transparent: !cfg!(windows),
            traffic_light_position: Some(point(px(14.0), px(14.0))),
        }),
        app_owns_titlebar_drag: true,
        ..WindowOptions::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detects_opencode_on_linux_macos_and_windows() {
        struct Temp(PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = Temp(std::env::temp_dir().join(format!("icepick-opencode-detect-{}", std::process::id())));
        let _ = fs::remove_dir_all(&dir.0);
        let home = dir.0.join("home");
        let bin = dir.0.join("bin");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&bin).unwrap();
        let path_env = std::env::join_paths([&bin]).unwrap();

        // Empty home & PATH: nothing detected (unless host happens to have /opt/OpenCode/opencode).
        let linux_none = OpenCodeApp::detect_in("linux", Some(&home), Some(&path_env), |_| None);
        assert!(!linux_none.cli && !linux_none.configured);

        // Linux: ~/.local/bin/opencode-desktop, ~/.opencode/bin/opencode, ~/.config/opencode.
        let local_desktop = home.join(".local/bin/opencode-desktop");
        let home_cli = home.join(".opencode/bin/opencode");
        let config_dir = home.join(".config/opencode");
        fs::create_dir_all(local_desktop.parent().unwrap()).unwrap();
        fs::create_dir_all(home_cli.parent().unwrap()).unwrap();
        fs::create_dir_all(&config_dir).unwrap();
        fs::write(&local_desktop, "").unwrap();
        fs::write(&home_cli, "").unwrap();
        let linux = OpenCodeApp::detect_in("linux", Some(&home), Some(&path_env), |_| None);
        assert!(linux.desktop.is_some() && linux.cli && linux.configured);
        if !Path::new("/opt/OpenCode/opencode").is_file() {
            assert_eq!(linux.desktop, Some(local_desktop));
        }

        // Linux PATH takes precedence for opencode-desktop.
        let path_desktop = bin.join("opencode-desktop");
        fs::write(&path_desktop, "").unwrap();
        let linux_path = OpenCodeApp::detect_in("linux", Some(&home), Some(&path_env), |_| None);
        assert_eq!(linux_path.desktop, Some(path_desktop));

        // macOS: ~/Applications/OpenCode.app.
        let mac_app = home.join("Applications/OpenCode.app");
        fs::create_dir_all(&mac_app).unwrap();
        let mac = OpenCodeApp::detect_in("macos", Some(&home), Some(&path_env), |_| None);
        assert!(mac.desktop.is_some() && mac.cli && mac.configured);
        if !Path::new("/Applications/OpenCode.app").exists() {
            assert_eq!(mac.desktop, Some(mac_app));
        }

        // Windows: %LOCALAPPDATA%\Programs\OpenCode\OpenCode.exe + %ProgramFiles% + opencode.exe on PATH.
        let local_app = dir.0.join("localappdata");
        let prog_files = dir.0.join("programfiles");
        let win_exe = local_app.join("Programs/OpenCode/OpenCode.exe");
        let win_cli = bin.join("opencode.exe");
        fs::create_dir_all(win_exe.parent().unwrap()).unwrap();
        fs::create_dir_all(&prog_files).unwrap();
        fs::write(&win_exe, "").unwrap();
        fs::write(&win_cli, "").unwrap();
        let win = OpenCodeApp::detect_in("windows", Some(&home), Some(&path_env), |name| match name {
            "LOCALAPPDATA" => Some(local_app.clone()),
            "ProgramFiles" => Some(prog_files.clone()),
            _ => None,
        });
        assert_eq!(win.desktop, Some(win_exe));
        assert!(win.cli && win.configured);
    }
}
