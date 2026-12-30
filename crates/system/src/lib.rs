//! What Linux and Mac do in one way and Windows in another, behind the same names: private folders and files, the door between
//! programs of the same user, programs in the background, and the terminal. Nothing here knows Icepick.
//!
//! "Private" means that no other user of this computer can read or use it. An administrator always can.
#![cfg_attr(test, allow(clippy::unwrap_used))]

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix as here;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as here;

pub use here::{
    Door, Guest, Hidden, Interrupts, PRIVATE, Visit, ask_now, detach, hide, keep_stdio_to_ourselves, let_go_of_stdout, live_line,
    may_write, mode_of, new_private_folder, new_session, private, private_folder, rename, set_mode, settled, start_again,
    take_place, told_to_end, visit, width,
};

/// Why a program that runs in the background or in a terminal has to end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// Somebody wants it: Ctrl+C, a closed terminal, `kill`.
    Asked,
    /// The user logs off or the computer shuts down, and some seconds are left. Only Windows says so.
    LogOff,
}

#[cfg(test)]
mod tests;
