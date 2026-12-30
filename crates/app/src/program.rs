//! The program around the window: when it is shown, what happens every second, and how all of it ends.
use crate::{
    args,
    frame::Frame,
    leave::{Leaving, Next},
    licenses, menu,
    place::Place,
    session::{Session, Side},
    trouble,
    update::Updating,
    world::{self, World},
};
use futures::StreamExt;
use gpui::{App, AppContext, Context, Entity, Global, QuitMode, Task, Window, WindowHandle};
use icepick_model::{Backend, Build, Command, EDITION, LogLine, Phase, Snapshot, Time, Update};
use icepick_ui::{Hooks, OpenCodeApp, Root};
use icepick_update::Updates;
use icepick_view::{Ask, Lost, Now, question};
use std::{
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};
use tokio::{runtime::Runtime, sync::watch};

/// Something for the window to do as soon as it is there.
pub type Then = Box<dyn FnOnce(&mut Root, &mut Window, &mut Context<Root>)>;

pub struct Program {
    world: World,
    hooks: Rc<Outside>,
    /// `None` in a demo, which has its own.
    runtime: Option<Runtime>,
    shown: Shown,
    todo: Vec<Then>,
    place: Option<Place>,
    leaving: Leaving,
    /// The state of the last second.
    snapshot: Arc<Snapshot>,
    /// Changes when the session gets another owner.
    owners: watch::Receiver<Side>,
    /// Changes when nobody has it.
    losses: watch::Receiver<Option<Lost>>,
    /// While a GPU can cost money, this computer must not fall asleep by itself, and a Mac must not slow down a program whose
    /// window is closed: only an Icepick that is awake stops a GPU that is idle.
    awake: Option<Task<()>>,
    told_lost: bool,
    /// The last thing that this program does is to start again, for a new version.
    restart: bool,
    #[cfg(any(test, target_os = "macos"))]
    pub menu: crate::bar::Source,
    #[cfg(target_os = "macos")]
    item: Option<crate::mac::Item>,
}
impl Global for Program {}
/// The question before the end, if a GPU can cost money. What happens after "Only quit" depends on who has the session.
fn quit_question(session: &Session, demo: bool, now: Now) -> Option<Ask> {
    let ask = if demo || session.store().is_some() {
        Ask::Quit
    } else {
        Ask::Leave
    };
    let s = session.snapshot();
    let q = match session.lost() {
        Some(lost) => lost.question(ask, &s, now),
        None => question(ask, &s, now),
    };
    q.map(|_| ask)
}
enum Shown {
    No,
    Opening,
    Yes(WindowHandle<Frame>),
}
impl Program {
    /// `None` in a demo.
    fn updating(&mut self) -> Option<&mut Updating> {
        self.world.files.as_mut().map(|files| &mut files.updating)
    }
    #[cfg(any(test, target_os = "macos"))]
    pub fn session(&self) -> Arc<Session> {
        self.world.session.clone()
    }
    #[cfg(target_os = "macos")]
    pub fn draw_menu(&self, view: icepick_view::MenuView) {
        if let Some(item) = &self.item {
            item.draw_menu(view);
        }
    }
    fn now(&self) -> Now {
        Now {
            at: self.hooks.now(),
            zone: self.hooks.zone(),
        }
    }
    #[cfg(test)]
    pub fn is_leaving(cx: &App) -> bool {
        cx.global::<Self>().leaving != Leaving::No
    }
    fn place_file(&self) -> Option<PathBuf> {
        self.world.files.as_ref().map(|f| f.state.join(Place::FILE))
    }
}

/// Everything is ready: shows the window and starts the clock.
pub fn begin(mut world: World, runtime: Option<Runtime>, cx: &mut App) {
    cx.set_quit_mode(QuitMode::Explicit);
    menu::add(cx);
    let rings = world
        .files
        .as_mut()
        .map(|f| std::mem::replace(&mut f.rings, futures::channel::mpsc::unbounded().1));
    let news = world.news.take();
    let hooks = Outside {
        now: world.now.clone(),
        demo: world.files.is_none(),
        session: world.session.clone(),
        updates: world.files.as_ref().and_then(|files| files.updating.updates()),
        log_path: world.files.as_ref().map(|files| files.state.clone()),
        opencode: Mutex::default(),
        close: |window, cx| {
            if may_close(cx) {
                window.remove_window();
            }
        },
    };
    #[cfg(any(test, target_os = "macos"))]
    let menu = crate::bar::Source::new(world.session.clone(), world.now.clone(), hooks.zone(), cx);
    let mut program = Program {
        snapshot: world.session.snapshot(),
        owners: world.session.owners(),
        losses: world.session.losses(),
        hooks: Rc::new(hooks),
        world,
        runtime,
        shown: Shown::No,
        todo: vec![],
        place: None,
        leaving: Leaving::No,
        awake: None,
        told_lost: false,
        restart: false,
        #[cfg(any(test, target_os = "macos"))]
        menu,
        #[cfg(target_os = "macos")]
        item: None,
    };
    program.place = program.place_file().and_then(|file| Place::read(&file));
    note_new_lines(&[], &program.snapshot.log);
    cx.set_global(program);
    cx.on_window_closed(closed).detach();
    cx.on_app_quit(|cx| {
        end(cx);
        async {}
    })
    .detach();
    #[cfg(target_os = "macos")]
    start_menu_bar(cx);
    show(news.map(greeting), cx);
    let went_back = cx.global_mut::<Program>().updating().and_then(Updating::went_back);
    if let Some((title, text)) = went_back {
        show(Some(notice(title, text)), cx);
    }
    if let Some(mut rings) = rings {
        cx.spawn(async move |cx| {
            while rings.next().await.is_some() {
                cx.update(|cx| show(None, cx));
            }
        })
        .detach();
    }
    cx.spawn(async move |cx| {
        loop {
            cx.background_executor().timer(Duration::from_secs(1)).await;
            cx.update(every_second);
        }
    })
    .detach();
}
fn greeting(news: String) -> Then {
    notice("Welcome to Icepick".into(), news)
}
fn notice(title: String, text: String) -> Then {
    Box::new(|root, window, cx| root.ask(icepick_ui::Ask::new(title, text, "OK"), window, cx))
}

/// Brings the window to the front, or opens it again.
pub fn show(then: Option<Then>, cx: &mut App) {
    // While this program starts there is nothing to show yet, and the window comes by itself.
    if !cx.has_global::<Program>() {
        return;
    }
    cx.activate(true);
    let program = cx.global_mut::<Program>();
    program.todo.extend(then);
    match program.shown {
        Shown::Yes(window) => arrive(window, cx),
        Shown::Opening => {}
        Shown::No => {
            program.shown = Shown::Opening;
            open(cx);
        }
    }
}
fn arrive(window: WindowHandle<Frame>, cx: &mut App) {
    let done = window.update(cx, |frame, window, cx| {
        window.activate_window();
        do_all(&frame.root, window, cx);
    });
    if let Err(e) = done {
        tracing::error!("The window does not answer: {e}");
    }
    // By itself the system leaves the window behind the program that is in front. Showing it tells the window at once, so it
    // must not happen inside of an update.
    #[cfg(target_os = "macos")]
    cx.spawn(async move |_| crate::mac::come_forward()).detach();
}
fn do_all(root: &Entity<Root>, window: &mut Window, cx: &mut App) {
    let todo = std::mem::take(&mut cx.global_mut::<Program>().todo);
    root.update(cx, |root, cx| todo.into_iter().for_each(|then| then(root, window, cx)));
}
fn open(cx: &mut App) {
    let program = cx.global::<Program>();
    let (backend, hooks) = (program.world.session.clone(), program.hooks.clone());
    let demo = hooks.demo;
    let mut options = icepick_ui::window_options(cx);
    options.app_id = Some(EDITION.id.into());
    if let Some((display, bounds)) = program.place.as_ref().and_then(|p| p.bounds(cx)) {
        (options.display_id, options.window_bounds) = (Some(display), Some(bounds));
    }
    if let Some(bar) = options.titlebar.as_mut().filter(|_| demo) {
        bar.title = Some(format!("{} Demo", EDITION.name).into());
    }
    let window = cx.open_window(options, move |window, cx| {
        window.on_window_should_close(cx, |_, cx| may_close(cx));
        let root = cx.new(|cx| Root::new(backend, hooks, window, cx));
        // Already the first picture has the question for which the window opens.
        do_all(&root, window, cx);
        cx.new(|cx| Frame::new(root, demo, window, cx))
    });
    cx.spawn(async move |cx| {
        let window = window.await;
        cx.update(|cx| match window {
            Ok(window) => {
                cx.global_mut::<Program>().shown = Shown::Yes(window);
                arrive(window, cx);
            }
            Err(e) => {
                cx.global_mut::<Program>().shown = Shown::No;
                trouble::no_window(&e, cx);
            }
        })
    })
    .detach();
}
/// The size and the place change while the user moves the window.
pub fn moved(place: Place, cx: &mut App) {
    cx.global_mut::<Program>().place = Some(place);
}
fn closed(cx: &mut App, id: gpui::WindowId) {
    let program = cx.global_mut::<Program>();
    if matches!(&program.shown, Shown::Yes(window) if window.window_id() == id) {
        program.shown = Shown::No;
        save_place(program);
    }
}
fn save_place(program: &Program) {
    if let (Some(place), Some(file)) = (&program.place, program.place_file())
        && let Err(e) = place.write(&file)
    {
        tracing::warn!("The place of the window is not saved: {e}");
    }
}

/// On a Mac Icepick stays in the menu bar. Elsewhere the window is the program, so closing it is the same as Quit.
fn may_close(cx: &mut App) -> bool {
    if cfg!(target_os = "macos") {
        return true;
    }
    ask_to_quit(cx);
    false
}
/// Quit from a menu, the keyboard or the Dock: asks if a GPU can cost money, and ends the program if not.
pub fn ask_to_quit(cx: &mut App) {
    // The caller may be inside of the window that has to show the question.
    cx.defer(|cx| {
        let program = cx.global_mut::<Program>();
        // "Cancel" is also the answer to an earlier "Stop GPU and quit".
        program.leaving = Leaving::No;
        match quit_question(&program.world.session, program.hooks.demo, program.now()) {
            Some(ask) => show(Some(Box::new(move |root, window, cx| root.question(ask, window, cx))), cx),
            None => quit(cx),
        }
    });
}
/// The program ends as soon as the provider has confirmed that the GPU is gone.
fn stop_and_quit(cx: &mut App) {
    let program = cx.global_mut::<Program>();
    tracing::info!("Icepick quits when the GPU is gone");
    program.world.session.send(Command::Stop);
    program.leaving = Leaving::WhenGone { seen: false };
}
/// All questions are answered.
fn quit(cx: &mut App) {
    cx.global_mut::<Program>().leaving = Leaving::Now;
    #[cfg(target_os = "macos")]
    crate::mac::let_go();
    cx.quit();
}
/// The last thing before the program is gone. On a Mac nothing after this runs any more.
fn end(cx: &mut App) {
    let program = cx.global_mut::<Program>();
    save_place(program);
    // On Windows the system ends the program by itself when the user logs off. A Mac asks first.
    if cfg!(windows) && program.leaving != Leaving::Now && !trouble::was_blind() {
        tracing::info!("Windows ends Icepick");
        if icepick_owner::stop_before_log_off(&*program.world.session) {
            tracing::info!("No GPU is on");
        } else {
            tracing::warn!("The provider has not confirmed in time that the GPU is off. The next start of Icepick looks for it");
        }
    }
    program.world.session.close();
    tracing::info!("Icepick ends");
    if let Some(runtime) = program.runtime.take() {
        // Ends the line to the GPU, and lets the files be written to their end.
        runtime.shutdown_timeout(Duration::from_secs(2));
    }
    if program.restart
        && let Some(updating) = program.updating()
    {
        updating.restart();
    }
}
/// The user wants the new version now. Nothing may be on that could cost money, here or in another program.
fn restart_to_update(cx: &mut App) {
    cx.defer(|cx| {
        let program = cx.global_mut::<Program>();
        let free = quit_question(&program.world.session, program.hooks.demo, program.now()).is_none();
        if free && program.updating().is_some_and(|updating| updating.can_restart()) {
            tracing::info!("Icepick starts again for a new version");
            program.restart = true;
            quit(cx);
        }
    });
}

/// Asking for the state does not make this a reader of the engine: only somebody who looks at the market keeps it fresh.
fn every_second(cx: &mut App) {
    #[cfg(target_os = "macos")]
    cx.set_reduce_motion(crate::mac::reduce_motion());
    let program = cx.global_mut::<Program>();
    let new = program.world.session.snapshot();
    let old = std::mem::replace(&mut program.snapshot, new.clone());
    if !Arc::ptr_eq(&old, &new) {
        note_new_lines(&old.log, &new.log);
        icepick_ui::Picked::use_up(&new, cx);
    }
    let program = cx.global::<Program>();
    let needed = new.has_work() && !program.hooks.demo;
    if needed != program.awake.is_some() {
        let awake = needed.then(|| stay_awake(cx));
        cx.global_mut::<Program>().awake = awake;
    }
    #[cfg(target_os = "macos")]
    update_menu_bar(cx);
    #[cfg(any(test, target_os = "macos"))]
    crate::bar::refresh(cx);
    look_at_the_owner(cx);
    look_at_updates(cx);
    let program = cx.global_mut::<Program>();
    match program.leaving.look(&new) {
        Next::Wait => {}
        Next::Stop => program.world.session.send(Command::Stop),
        Next::AskAgain => ask_to_quit(cx),
        Next::Quit => quit_after_notes(&new, cx),
    }
}
/// Runs as long as it is kept. The display may go dark, and a lid that is closed wins.
fn stay_awake(cx: &App) -> Task<()> {
    let asked = cx.prevent_idle_sleep("A rented GPU is on");
    cx.spawn(async move |_| match asked.await {
        Ok(_guard) => std::future::pending().await,
        // Not every Linux desktop has it. The window says that this computer has to be awake.
        Err(e) => tracing::warn!("This computer may fall asleep while a GPU is on: {e}"),
    })
}
fn look_at_updates(cx: &mut App) {
    let program = cx.global_mut::<Program>();
    let Shown::Yes(window) = program.shown else { return };
    let Some(updating) = program.updating() else { return };
    // The window is there, and this program still runs a moment later: this version works.
    updating.works();
    if updating.has_changed()
        && let Err(e) = window.update(cx, |frame, _, cx| frame.root.update(cx, |root, cx| root.update_changed(cx)))
    {
        tracing::error!("The window does not answer: {e}");
    }
}
fn look_at_the_owner(cx: &mut App) {
    let program = cx.global_mut::<Program>();
    let another = program.owners.has_changed().unwrap_or(false);
    let lost = program.losses.has_changed().unwrap_or(false);
    program.owners.mark_unchanged();
    program.losses.mark_unchanged();
    if !another && !lost {
        return;
    }
    if let Shown::Yes(window) = program.shown {
        let told = window.update(cx, |frame, window, cx| {
            frame.root.update(cx, |root, cx| root.owner_changed(window, cx))
        });
        if let Err(e) = told {
            tracing::error!("The window does not answer: {e}");
        }
    }
    // The user has to know at once that nobody stops the GPU. Later news about it can wait for a look.
    let program = cx.global_mut::<Program>();
    let is_lost = program.world.session.lost().is_some();
    if is_lost && !std::mem::replace(&mut program.told_lost, is_lost) && program.snapshot.phase.paying() {
        show(None, cx);
    }
    cx.global_mut::<Program>().told_lost = is_lost;
}
fn quit_after_notes(s: &Snapshot, cx: &mut App) {
    let last = match &s.phase {
        Phase::Off { last } => last.clone(),
        _ => None,
    };
    let program = cx.global::<Program>();
    let notes = program.runtime.as_ref().zip(program.world.session.store());
    let notes = notes.map(|(runtime, store)| runtime.spawn(world::notes_written(store, last)));
    cx.spawn(async move |cx| {
        if let Some(notes) = notes {
            // It fails only together with the runtime.
            let _ = notes.await;
        }
        cx.update(quit)
    })
    .detach();
}
/// What the engine says goes into the log file too.
fn note_new_lines(old: &[LogLine], new: &[LogLine]) {
    for line in fresh(old, new) {
        tracing::info!("{}", line.text);
    }
}
fn fresh<'a>(old: &[LogLine], new: &'a [LogLine]) -> &'a [LogLine] {
    let known = old.last().and_then(|last| new.iter().rposition(|line| line == last));
    &new[known.map_or(0, |i| i + 1)..]
}

/// What the window wants from the program around it.
pub struct Outside {
    now: Arc<dyn Fn() -> Time + Send + Sync>,
    demo: bool,
    session: Arc<Session>,
    updates: Option<Arc<Updates>>,
    log_path: Option<PathBuf>,
    opencode: Mutex<Option<(Instant, OpenCodeApp)>>,
    close: fn(&mut Window, &mut App),
}
impl Hooks for Outside {
    fn now(&self) -> Time {
        (self.now)()
    }
    fn quit(&self, cx: &mut App) {
        quit(cx);
    }
    fn stop_and_quit(&self, cx: &mut App) {
        stop_and_quit(cx);
    }
    fn open_link(&self, url: &str, cx: &mut App) {
        if !self.demo && url.starts_with("https://") {
            cx.open_url(url);
        }
    }
    fn lost(&self) -> Option<Lost> {
        self.session.lost()
    }
    fn take_over(&self, _: &mut App) {
        self.session.try_again();
    }
    fn build(&self) -> Build {
        args::build()
    }
    fn update(&self) -> Option<Update> {
        self.updates.as_ref()?.news().borrow().clone()
    }
    fn install_update(&self, _: &mut App) {
        if let Some(updates) = &self.updates {
            updates.install();
        }
    }
    fn restart_to_update(&self, cx: &mut App) {
        restart_to_update(cx);
    }
    fn close_update(&self, _: &mut App) {
        if let Some(updates) = &self.updates {
            updates.told();
        }
    }
    fn licenses(&self) -> Option<PathBuf> {
        licenses::file()
    }
    fn log_path(&self) -> Option<PathBuf> {
        self.log_path.clone()
    }
    fn open_path(&self, path: &std::path::Path, cx: &mut App) {
        if !self.demo {
            cx.open_with_system(path);
        }
    }
    fn opencode_app(&self) -> OpenCodeApp {
        if self.demo {
            return OpenCodeApp::default();
        }
        let mut cache = self.opencode.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, app)) = cache.as_ref()
            && at.elapsed() < Duration::from_secs(5)
        {
            return app.clone();
        }
        let app = OpenCodeApp::detect();
        *cache = Some((Instant::now(), app.clone()));
        app
    }
    fn close(&self, window: &mut Window, cx: &mut App) {
        (self.close)(window, cx);
    }
}
#[cfg(target_os = "macos")]
fn start_menu_bar(cx: &mut App) {
    use crate::mac::{Event, Item};
    let (events, mut heard) = futures::channel::mpsc::unbounded();
    let program = cx.global::<Program>();
    let (session, now, zone) = (program.world.session.clone(), program.world.now.clone(), program.hooks.zone());
    let demo = program.hooks.demo;
    crate::mac::hold(events.clone(), move || {
        quit_question(&session, demo, Now { at: now(), zone }).is_some()
    });
    cx.global_mut::<Program>().item = Item::new(events, cx.global::<Program>().menu.clone());
    update_menu_bar(cx);
    cx.spawn(async move |cx| {
        while let Some(event) = heard.next().await {
            cx.update(|cx| match event {
                Event::Opened(shown) => crate::bar::opened(&shown, cx),
                Event::Closed => crate::bar::closed(cx),
                Event::Chosen(does) => crate::bar::press(does, cx),
                Event::Quit => ask_to_quit(cx),
            });
        }
    })
    .detach();
}
#[cfg(target_os = "macos")]
fn update_menu_bar(cx: &mut App) {
    let still = cx.reduce_motion();
    let program = cx.global::<Program>();
    let view = match program.world.session.lost() {
        Some(lost) => lost.menu_bar(),
        None => icepick_view::MenuBarView::of(&program.snapshot, program.now()),
    };
    let paying = program.snapshot.phase.paying();
    if let Some(item) = &program.item {
        item.show(&view, paying, still, cx);
    }
}

#[cfg(test)]
mod tests;
