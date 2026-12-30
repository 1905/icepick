//! The session of the running Icepick, for other programs of the same user.
//!
//! The program that owns the session calls [`serve`]. Every other one calls [`connect`] and gets the same [`Backend`] over a socket.
//! The socket is private to the user. Keys go over it only when somebody asks for one, and never into a log.
//!
//! [`Backend`]: icepick_model::Backend

mod client;
mod server;
mod words;

pub use client::{Remote, Trouble, connect};
pub use server::{Server, serve};
pub use words::VERSION;

use std::path::{Path, PathBuf};

/// Where the running Icepick listens. On Windows the file says the name of a pipe. `state` is the state folder, which only the user can open.
pub fn socket(state: &Path) -> PathBuf {
    state.join("control.sock")
}
