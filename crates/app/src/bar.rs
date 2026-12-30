//! The menu below the item in the menu bar of a Mac: what it says at each moment, how it changes while it is open, and what a click on a
//! row does. `mac::item` only draws it.
use crate::{
    program::{Program, ask_to_quit, show},
    session::Session,
};
use chrono::FixedOffset;
use futures::StreamExt;
use gpui::{App, ClipboardItem, Global, Task};
use icepick_model::{Backend, Command, OfferId, Time};
use icepick_ui::{Page, Picked};
use icepick_view::{
    Act, Ask, MenuView, Now,
    menu::{Does, Row},
};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

/// Where the menu has its state from. AppKit asks for it in the middle of an event, when GPUI cannot be asked.
#[derive(Clone)]
pub struct Source {
    session: Arc<Session>,
    now: Arc<dyn Fn() -> Time + Send + Sync>,
    zone: fn(Time) -> FixedOffset,
    /// The same as [`Picked`], which only GPUI knows.
    pick: Rc<RefCell<Option<OfferId>>>,
}
impl Source {
    pub fn new(
        session: Arc<Session>,
        now: Arc<dyn Fn() -> Time + Send + Sync>,
        zone: fn(Time) -> FixedOffset,
        cx: &mut App,
    ) -> Self {
        let pick = Rc::new(RefCell::new(Picked::get(cx)));
        let copy = pick.clone();
        cx.observe_global::<Picked>(move |cx| {
            copy.replace(Picked::get(cx));
        })
        .detach();
        Self {
            session,
            now,
            zone,
            pick,
        }
    }
    pub fn view(&self) -> MenuView {
        let (s, zone) = (self.session.snapshot(), self.zone);
        let now = Now { at: (self.now)(), zone };
        match self.session.lost() {
            Some(lost) => lost.menu(&s, now),
            None => MenuView::of(&s, self.pick.borrow().as_ref(), now),
        }
    }
}

/// What the program knows of its menu.
#[derive(Default)]
struct Bar {
    guard: Guard,
    /// While it is open. The engine keeps the offers fresh only for somebody who reads.
    reading: Option<Task<()>>,
}
impl Global for Bar {}
/// Start and Stop share one row, as they share one button in the window. If an open menu changes, a click that was meant for the
/// old row must not do the new thing. And a double click does nothing twice.
#[derive(Default)]
struct Guard {
    row: String,
    until: Option<Instant>,
}
impl Guard {
    const TIME: Duration = Duration::from_millis(900);
    fn watch(&mut self, row: String, now: Instant) {
        if self.row != row {
            self.until = Some(now + Self::TIME);
        }
        self.row = row;
    }
    /// `false`: too early. Otherwise the time begins again.
    fn lets_through(&mut self, now: Instant) -> bool {
        let free = self.until.is_none_or(|until| now >= until);
        if free {
            self.until = Some(now + Self::TIME);
        }
        free
    }
}
fn row(view: &MenuView) -> String {
    view.main().map(|item| item.label.clone()).unwrap_or_default()
}

/// The menu came up and shows this.
pub fn opened(shown: &MenuView, cx: &mut App) {
    let mut updates = cx.global::<Program>().session().updates();
    let reading = cx.spawn(async move |cx| {
        while updates.next().await.is_some() {
            cx.update(refresh);
        }
    });
    let bar = cx.default_global::<Bar>();
    bar.guard.row = row(shown);
    bar.reading = Some(reading);
}
pub fn closed(cx: &mut App) {
    cx.default_global::<Bar>().reading = None;
}
/// With each news and each second: an open menu says what is true now.
pub fn refresh(cx: &mut App) {
    if cx.default_global::<Bar>().reading.is_none() {
        return;
    }
    let view = cx.global::<Program>().menu.view();
    let now = cx.background_executor().now();
    cx.default_global::<Bar>().guard.watch(row(&view), now);
    #[cfg(target_os = "macos")]
    cx.global::<Program>().draw_menu(view);
}
/// A click on a row, or its key.
pub fn press(does: Does, cx: &mut App) {
    let session = cx.global::<Program>().session();
    match does {
        // It asks by itself if a GPU can cost money.
        Does::Act(Act::Ask(Ask::Quit | Ask::Leave) | Act::Quit | Act::StopAndQuit) => ask_to_quit(cx),
        Does::Act(act) => {
            let now = cx.background_executor().now();
            if !cx.default_global::<Bar>().guard.lets_through(now) {
                return;
            }
            match act {
                Act::Send(command) => session.send(command),
                Act::TakeOver => session.try_again(),
                // The question of the window: it follows the state, and closes when there is nothing left to ask.
                Act::Ask(ask) => show(Some(Box::new(move |root, window, cx| root.question(ask, window, cx))), cx),
                Act::Quit | Act::StopAndQuit => {}
            }
        }
        Does::Model(ai) => session.send(Command::SaveSettings(session.snapshot().settings.with_ai(ai))),
        Does::Pick(pick) => Picked::set(pick, cx),
        Does::CopyAddress => cx.write_to_clipboard(ClipboardItem::new_string(session.snapshot().settings.address())),
        Does::Open => show(Some(Box::new(|root, _, cx| root.go(Page::Main, cx))), cx),
        Does::Settings => show(Some(Box::new(|root, _, cx| root.open_settings(cx))), cx),
        Does::AllGpus => show(Some(Box::new(|root, _, cx| root.show_all_offers(cx))), cx),
    }
}

/// From this place on, so many old rows go and so many new ones come. The rows before and behind them stay where they are, only their
/// words change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "only a Mac draws the menu"))]
pub struct Change {
    pub from: usize,
    pub old: usize,
    pub new: usize,
}
impl Change {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "only a Mac draws the menu"))]
    pub fn between(old: &[Row], new: &[Row]) -> Self {
        // A row with another label is another row: whoever clicked on the old one gets nothing.
        let same = |(old, new): &(&Row, &Row)| match (old, new) {
            (Row::Item(old), Row::Item(new)) => old.label == new.label,
            (Row::More(old, _), Row::More(new, _)) | (Row::Heading(old), Row::Heading(new)) => old == new,
            (Row::Info(_), Row::Info(_)) | (Row::Line, Row::Line) => true,
            _ => false,
        };
        let from = old.iter().zip(new).take_while(same).count();
        let rest = old.len().min(new.len()) - from;
        let end = old.iter().rev().zip(new.iter().rev()).take(rest).take_while(same).count();
        Self {
            from,
            old: old.len() - from - end,
            new: new.len() - from - end,
        }
    }
}

#[cfg(test)]
mod tests;
