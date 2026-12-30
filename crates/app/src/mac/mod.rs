//! What GPUI does not have on a Mac: the item in the menu bar with its menu, the question before the system ends the program, About, and the
//! wish for less movement. The only place with `unsafe`, and each piece says why it is right.
mod item;
mod list;
mod quit;

pub use item::{Item, come_forward};
pub use quit::{hold, let_go, prepare};

use icepick_view::{MenuView, menu::Does};
use objc2::MainThreadMarker;
use objc2_app_kit::{NSApplication, NSWorkspace};

/// What the system tells the program. It arrives outside of the update of GPUI, so it goes through a channel.
#[derive(Clone, Debug)]
pub enum Event {
    /// The menu in the menu bar is there, with these rows.
    Opened(MenuView),
    Closed,
    /// A click on one of its rows, or its key.
    Chosen(Does),
    /// Quit from the Dock, or the user logs out, and a GPU can cost money.
    Quit,
}
/// The switch in the system settings under "Accessibility, Display".
pub fn reduce_motion() -> bool {
    NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion()
}
/// The window of the system with icon, name and version from the `Info.plist`.
pub fn about() {
    if let Some(main) = MainThreadMarker::new() {
        NSApplication::sharedApplication(main).orderFrontStandardAboutPanel(None);
    }
}
