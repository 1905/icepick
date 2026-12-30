//! The menu of the program and its keys. On Linux there are only the keys.
use crate::program::{ask_to_quit, show};
use gpui::{App, KeyBinding, actions};
use icepick_ui::{Page, Tab, keys::OpenSettings};

actions!(icepick_app, [About, Hide, HideOthers, ShowAll, Minimize, CloseWindow, Quit]);

pub fn add(cx: &mut App) {
    cx.on_action(|_: &Quit, cx| ask_to_quit(cx));
    // The window hears this key itself. Here arrives what nobody has heard: the window is closed.
    cx.on_action(|_: &OpenSettings, cx| {
        cx.defer(|cx| show(Some(Box::new(|root, _, cx| root.go(Page::Settings(Tab::General), cx))), cx));
    });
    if cfg!(target_os = "macos") {
        add_for_mac(cx);
    } else {
        cx.bind_keys([KeyBinding::new("ctrl-q", Quit, None)]);
    }
}
#[cfg(not(target_os = "macos"))]
fn add_for_mac(_: &mut App) {}
#[cfg(target_os = "macos")]
fn add_for_mac(cx: &mut App) {
    use gpui::{Menu, MenuItem, OsAction};
    use icepick_model::EDITION;
    use icepick_ui::keys::{Copy, Cut, Paste, Redo, SelectAll, Undo};

    cx.bind_keys([
        KeyBinding::new("cmd-q", Quit, None),
        KeyBinding::new("cmd-w", CloseWindow, None),
        KeyBinding::new("cmd-m", Minimize, None),
        KeyBinding::new("cmd-h", Hide, None),
        KeyBinding::new("alt-cmd-h", HideOthers, None),
    ]);
    cx.on_action(|_: &About, _| crate::mac::about());
    cx.on_action(|_: &Hide, cx| cx.hide());
    cx.on_action(|_: &HideOthers, cx| cx.hide_other_apps());
    cx.on_action(|_: &ShowAll, cx| cx.unhide_other_apps());
    cx.on_action(|_: &Minimize, cx| in_front(|window| window.minimize_window(), cx));
    cx.on_action(|_: &CloseWindow, cx| in_front(|window| window.remove_window(), cx));
    let name = EDITION.name;
    cx.set_menus([
        Menu::new(name).items([
            MenuItem::action(format!("About {name}"), About),
            MenuItem::separator(),
            MenuItem::action("Settings…", OpenSettings),
            MenuItem::separator(),
            MenuItem::action(format!("Hide {name}"), Hide),
            MenuItem::action("Hide Others", HideOthers),
            MenuItem::action("Show All", ShowAll),
            MenuItem::separator(),
            MenuItem::action(format!("Quit {name}"), Quit),
        ]),
        Menu::new("Edit").items([
            MenuItem::os_action("Undo", Undo, OsAction::Undo),
            MenuItem::os_action("Redo", Redo, OsAction::Redo),
            MenuItem::separator(),
            MenuItem::os_action("Cut", Cut, OsAction::Cut),
            MenuItem::os_action("Copy", Copy, OsAction::Copy),
            MenuItem::os_action("Paste", Paste, OsAction::Paste),
            MenuItem::os_action("Select All", SelectAll, OsAction::SelectAll),
        ]),
        Menu::new("Window").items([MenuItem::action("Minimize", Minimize), MenuItem::action("Close", CloseWindow)]),
    ]);
}
#[cfg(target_os = "macos")]
fn in_front(act: fn(&mut gpui::Window), cx: &mut App) {
    cx.defer(move |cx| {
        if let Some(window) = cx.active_window() {
            // It can close between the key and this moment.
            let _ = window.update(cx, |_, window, _| act(window));
        }
    });
}
