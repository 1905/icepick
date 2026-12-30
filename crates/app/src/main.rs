//! Icepick, the program: puts the real parts together and runs the window.
//!
//! [`world`] opens the session, or [`demo`] one that costs nothing. [`program`] shows the window and ends everything without
//! forgetting a GPU. On a Mac there is also the item in the menu bar with its menu.
#![cfg_attr(test, allow(clippy::unwrap_used))]
// Windows opens no black window behind ours. `icepick` is the program for the terminal.
#![cfg_attr(not(test), windows_subsystem = "windows")]

mod args;
#[cfg(any(test, target_os = "macos"))]
mod bar;
#[cfg(any(test, feature = "demo"))]
mod demo;
mod first;
mod frame;
#[cfg(any(test, target_os = "macos"))]
mod ice;
mod leave;
mod licenses;
mod log;
#[cfg(target_os = "macos")]
#[expect(unsafe_code, reason = "Cocoa has no other door, and GPUI does not go through it for us")]
mod mac;
mod menu;
mod motion;
mod place;
mod program;
mod session;
mod trouble;
mod update;
mod world;

use args::Start;
use futures::{FutureExt, future::LocalBoxFuture};
use gpui::App;
use icepick_store::Dirs;
use std::{
    panic::AssertUnwindSafe,
    process::ExitCode,
    sync::{Arc, Mutex},
};
use tokio::runtime::Runtime;
use world::World;

fn main() -> ExitCode {
    let run = match args::read(std::env::args_os().skip(1)) {
        Ok(Start::Say(text)) => {
            println!("{text}");
            return ExitCode::SUCCESS;
        }
        Ok(Start::Real) => real(),
        Ok(Start::Demo(scene)) => demo(scene),
        #[cfg(any(test, feature = "demo"))]
        Ok(Start::Owner(state)) => demo::owner(state),
        Err(text) => Err(text),
    };
    run.map_or_else(
        |text| {
            eprintln!("{text}");
            ExitCode::FAILURE
        },
        |()| {
            if trouble::was_blind() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        },
    )
}
fn real() -> Result<(), String> {
    // Later this file can have another name.
    let program = std::env::current_exe().ok();
    log::start();
    let dirs = Dirs::of_user().map_err(|e| e.to_string())?;
    let started = match update::begin(program, &dirs) {
        Ok(started) => Arc::new(Mutex::new(Some(started))),
        Err(update::Elsewhere(true)) => return Ok(()),
        Err(update::Elsewhere(false)) => return Err("Icepick could not start again. Start it once more.".into()),
    };
    let runtime = world::runtime().map_err(|e| format!("Icepick cannot start: {e}"))?;
    let on = runtime.handle().clone();
    let open = move || {
        let opened = on.spawn(world::real(dirs.clone(), started.clone()));
        let broke = |_| Err("Icepick broke while it started. The log says where.".into());
        opened.map(move |done| done.unwrap_or_else(broke)).boxed_local()
    };
    show(Opening {
        open: Box::new(open),
        runtime: Some(runtime),
    })
}
#[cfg(any(test, feature = "demo"))]
fn demo(scene: Option<String>) -> Result<(), String> {
    log::start();
    // A scene that does not exist is a word for the terminal.
    if let Some(name) = &scene {
        demo::scene(name)?;
    }
    let open = move || match &scene {
        Some(name) => std::future::ready(demo::scene(name)).boxed_local(),
        None => demo::session().boxed_local(),
    };
    show(Opening {
        open: Box::new(open),
        runtime: None,
    })
}
#[cfg(not(any(test, feature = "demo")))]
fn demo(_: Option<String>) -> Result<(), String> {
    Err("This Icepick has no demo.".into())
}

/// How to get a session. If it does not work, the user can try it again.
struct Opening {
    open: Box<dyn Fn() -> LocalBoxFuture<'static, Result<World, String>>>,
    /// For the program, as soon as it has a session.
    runtime: Option<Runtime>,
}
impl Opening {
    fn start(self, cx: &mut App) {
        let opened = (self.open)();
        cx.spawn(async move |cx| {
            let opened = opened.await;
            cx.update(|cx| match opened {
                Ok(world) => program::begin(world, self.runtime, cx),
                Err(text) => trouble::show(text, Some(Box::new(move |cx| self.start(cx))), cx),
            })
        })
        .detach();
    }
}
/// Runs until the program ends.
fn show(opening: Opening) -> Result<(), String> {
    if cfg!(target_os = "linux")
        && !["WAYLAND_DISPLAY", "DISPLAY"]
            .iter()
            .any(|name| std::env::var_os(name).is_some_and(|v| !v.is_empty()))
    {
        return Err("Icepick needs a desktop: there is no display here.".into());
    }
    #[cfg(target_os = "macos")]
    mac::prepare();
    let run = move || {
        let app = gpui_platform::application();
        app.on_reopen(|cx| program::show(None, cx));
        app.run(move |cx: &mut App| {
            motion::follow_system(cx);
            match icepick_ui::init(cx) {
                Ok(()) => opening.start(cx),
                Err(e) => trouble::show(format!("The fonts of Icepick do not load: {e}"), None, cx),
            }
        });
    };
    // GPUI has no other way to say that the desktop does not answer. The log has the details.
    std::panic::catch_unwind(AssertUnwindSafe(run)).map_err(|_| "Icepick broke and had to end. A GPU that is on stays on.".into())
}
