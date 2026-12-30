//! The window. It draws a [`Snapshot`](icepick_model::Snapshot) and sends a [`Command`](icepick_model::Command), nothing else.
//!
//! - [`theme`], [`icon`]: colors, sizes, type, icons.
//! - [`parts`]: buttons, inputs, charts and everything else that the screens are made of. `examples/gallery` shows all of them.
//! - [`mountain`]: the picture in the left column.
//! - [`shell`]: the window with its pages, questions and keys.
//! - [`title_bar`]: moves the window.
//! - [`screens`]: what the pages show.
#![cfg_attr(test, allow(clippy::unwrap_used))]

mod hero;
pub mod icon;
pub mod keys;
mod live;
pub mod mountain;
pub mod parts;
pub mod screens;
pub mod shell;
pub mod theme;
pub mod title_bar;

pub use shell::{Ask, Hooks, Local, OpenCodeApp, Page, Picked, Root, Tab, window_options};

/// Fonts and keys. Call it once before the first window.
pub fn init(cx: &mut gpui::App) -> gpui::Result<()> {
    keys::bind(cx);
    theme::add_fonts(cx)
}
