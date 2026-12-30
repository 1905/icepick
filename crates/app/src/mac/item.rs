//! The item in the menu bar: the sign and the short word. Its menu is a [`List`].
use super::{Event, list::List};
use crate::{
    bar::Source,
    ice::{self, Ice},
};
use futures::channel::mpsc::UnboundedSender;
use gpui::{App, Task};
use icepick_model::EDITION;
use icepick_view::{MenuBarView, MenuView};
use objc2::{AnyThread, MainThreadMarker, rc::Retained};
use objc2_app_kit::{
    NSApplication, NSCellImagePosition, NSFont, NSFontWeightRegular, NSImage, NSStatusBar, NSStatusBarButton, NSStatusItem,
    NSVariableStatusItemLength,
};
use objc2_foundation::{NSData, NSSize, NSString};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, hash_map::Entry},
    rc::Rc,
    time::Duration,
};

pub struct Item {
    face: Rc<Face>,
    item: Retained<NSStatusItem>,
    list: List,
    moving: RefCell<Option<Task<()>>>,
}
/// What is seen.
struct Face {
    button: Retained<NSStatusBarButton>,
    pictures: RefCell<HashMap<Ice, Retained<NSImage>>>,
    ice: Cell<Option<Ice>>,
    text: RefCell<String>,
}
impl Item {
    /// `None`: the system has no menu bar for us. The window works without it.
    pub fn new(events: UnboundedSender<Event>, source: Source) -> Option<Self> {
        let main = MainThreadMarker::new()?;
        let item = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
        let button = item.button(main)?;
        let list = List::new(events, source, main);
        // From here on a click opens it.
        item.setMenu(Some(&list.menu));
        button.setImagePosition(NSCellImagePosition::ImageLeft);
        // Digits of one width: a clock must not push the other items around.
        // SAFETY: a constant of AppKit that never changes.
        let weight = unsafe { NSFontWeightRegular };
        button.setFont(Some(&NSFont::monospacedDigitSystemFontOfSize_weight(0.0, weight)));
        Some(Self {
            face: Rc::new(Face {
                button,
                pictures: RefCell::default(),
                ice: Cell::new(None),
                text: RefCell::default(),
            }),
            item,
            list,
            moving: RefCell::default(),
        })
    }
    /// Only an open menu has something to change.
    pub fn draw_menu(&self, view: MenuView) {
        self.list.draw(view);
    }
    /// `still`: the user wants no movement.
    pub fn show(&self, view: &MenuBarView, paying: bool, still: bool, cx: &App) {
        self.face.write(&view.text);
        let mut moving = self.moving.borrow_mut();
        if !view.moving || still {
            *moving = None;
            self.face.draw(if paying { Ice::Bright } else { Ice::Dim });
        } else if moving.is_none() {
            let face = self.face.clone();
            *moving = Some(cx.spawn(async move |cx| {
                for frame in (0..ice::FRAMES).cycle() {
                    face.draw(Ice::Moving(frame));
                    let pause = Duration::from_millis(ice::ROUND_MS / u64::from(ice::FRAMES));
                    cx.background_executor().timer(pause).await;
                }
            }));
        }
    }
}
impl Drop for Item {
    fn drop(&mut self) {
        NSStatusBar::systemStatusBar().removeStatusItem(&self.item);
    }
}
impl Face {
    fn write(&self, text: &str) {
        if *self.text.borrow() != text {
            self.button.setTitle(&NSString::from_str(&format!(" {text}")));
            self.text.replace(text.into());
        }
    }
    fn draw(&self, ice: Ice) {
        if self.ice.replace(Some(ice)) == Some(ice) {
            return;
        }
        let mut pictures = self.pictures.borrow_mut();
        let picture = match pictures.entry(ice) {
            Entry::Occupied(known) => known.into_mut(),
            Entry::Vacant(place) => match picture(ice) {
                Some(picture) => place.insert(picture),
                None => return,
            },
        };
        self.button.setImage(Some(picture));
    }
}
/// A template: the menu bar gives it the color of its text.
fn picture(ice: Ice) -> Option<Retained<NSImage>> {
    let png = ice::png(ice)
        .inspect_err(|e| tracing::error!("The sign for the menu bar is missing: {e}"))
        .ok()?;
    let picture = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(&png))?;
    picture.setSize(NSSize::new(ice::SIZE.0, ice::SIZE.1));
    picture.setTemplate(true);
    picture.setAccessibilityDescription(Some(&NSString::from_str(EDITION.name)));
    Some(picture)
}

/// The main window comes over the windows of other programs, also after Cmd+H and from the Dock.
pub fn come_forward() {
    let Some(main) = MainThreadMarker::new() else { return };
    let program = NSApplication::sharedApplication(main);
    program.unhide(None);
    program.activate();
    if let Some(window) = program.windows().iter().find(|w| w.class().name() == c"GPUIWindow") {
        if window.isMiniaturized() {
            window.deminiaturize(None);
        }
        window.orderFrontRegardless();
        window.makeKeyWindow();
    }
}
