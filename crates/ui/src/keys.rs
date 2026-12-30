//! What the keyboard can do. A part listens to the action and lets it go on if it does not need it.
use gpui::{App, KeyBinding, actions};

actions!(icepick, [Next, Previous, Cancel, OpenSettings, StartGpu, StopGpu]);
actions!(icepick_menu, [Up, Down, First, Last, Pick]);
actions!(
    icepick_text,
    [
        Backspace,
        Delete,
        DeleteToStart,
        Left,
        Right,
        SelectLeft,
        SelectRight,
        Start,
        End,
        SelectToStart,
        SelectToEnd,
        SelectAll,
        Copy,
        Cut,
        Paste,
        Undo,
        Redo,
        Enter
    ]
);

/// Key contexts of the parts.
pub(crate) const TEXT: &str = "IcepickText";
/// An open menu, or a group in which the arrows choose.
pub(crate) const CHOICE: &str = "IcepickChoice";
/// An open menu: Enter picks. In a group Enter would do nothing.
pub(crate) const MENU: &str = "IcepickMenu";

/// With Cmd on a Mac and with Ctrl elsewhere.
macro_rules! main_key {
    ($key:literal) => {
        if cfg!(target_os = "macos") {
            concat!("cmd-", $key)
        } else {
            concat!("ctrl-", $key)
        }
    };
}
pub(crate) fn bind(cx: &mut App) {
    let (text, choice, menu) = (Some(TEXT), Some(CHOICE), Some(MENU));
    cx.bind_keys([
        KeyBinding::new("tab", Next, None),
        KeyBinding::new("shift-tab", Previous, None),
        KeyBinding::new("escape", Cancel, None),
        KeyBinding::new(main_key!(","), OpenSettings, None),
        KeyBinding::new(main_key!("enter"), StartGpu, None),
        KeyBinding::new(main_key!("."), StopGpu, None),
        KeyBinding::new("up", Up, choice),
        KeyBinding::new("down", Down, choice),
        KeyBinding::new("left", Up, choice),
        KeyBinding::new("right", Down, choice),
        KeyBinding::new("home", First, choice),
        KeyBinding::new("end", Last, choice),
        KeyBinding::new("enter", Pick, menu),
        KeyBinding::new("space", Pick, menu),
        KeyBinding::new("backspace", Backspace, text),
        KeyBinding::new("shift-backspace", Backspace, text),
        KeyBinding::new(main_key!("backspace"), DeleteToStart, text),
        KeyBinding::new("delete", Delete, text),
        KeyBinding::new("left", Left, text),
        KeyBinding::new("right", Right, text),
        KeyBinding::new("shift-left", SelectLeft, text),
        KeyBinding::new("shift-right", SelectRight, text),
        KeyBinding::new("home", Start, text),
        KeyBinding::new("end", End, text),
        KeyBinding::new("shift-home", SelectToStart, text),
        KeyBinding::new("shift-end", SelectToEnd, text),
        KeyBinding::new(main_key!("a"), SelectAll, text),
        KeyBinding::new(main_key!("c"), Copy, text),
        KeyBinding::new(main_key!("x"), Cut, text),
        KeyBinding::new(main_key!("v"), Paste, text),
        KeyBinding::new(main_key!("z"), Undo, text),
        KeyBinding::new(main_key!("shift-z"), Redo, text),
        KeyBinding::new("enter", Enter, text),
    ]);
    #[cfg(target_os = "macos")]
    cx.bind_keys([
        KeyBinding::new("cmd-left", Start, text),
        KeyBinding::new("cmd-right", End, text),
        KeyBinding::new("cmd-shift-left", SelectToStart, text),
        KeyBinding::new("cmd-shift-right", SelectToEnd, text),
    ]);
}
