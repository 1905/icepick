//! The menu below the item in the menu bar, as AppKit draws it. What stands in it and what may change is decided in `bar`.
//!
//! AppKit asks for the rows right before the menu opens, and tells when it is closed. In between it runs a loop of its own on the main thread,
//! in which the news of GPUI arrive too: then the rows that are there get their new words.
use super::Event;
use crate::bar::{Change, Source};
use futures::channel::mpsc::UnboundedSender;
use icepick_view::{
    MenuView,
    menu::{Does, Item, Row},
};
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::{Retained, Weak},
    runtime::{AnyObject, NSObject, NSObjectProtocol, ProtocolObject},
    sel,
};
use objc2_app_kit::{
    NSColor, NSControlStateValueOff, NSControlStateValueOn, NSFont, NSFontAttributeName, NSFontWeightRegular,
    NSFontWeightSemibold, NSForegroundColorAttributeName, NSMenu, NSMenuDelegate, NSMenuItem,
};
use objc2_foundation::{NSInteger, NSMutableAttributedString, NSRange, NSString};
use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::HashMap,
};

/// So that a clock with one more digit does not move the edge.
const WIDTH: f64 = 278.0;

struct Heard {
    events: UnboundedSender<Event>,
    source: Source,
    /// Weak: the menu knows its delegate, and nobody may hold the other one for ever.
    menu: OnceCell<Weak<NSMenu>>,
    /// The rows that the menu has now.
    drawn: RefCell<Vec<Row>>,
    /// By the tag of an item. A number is never used twice, so a click on a row that is gone finds nothing.
    does: RefCell<HashMap<NSInteger, Does>>,
    last_tag: Cell<NSInteger>,
    open: Cell<bool>,
    /// The second menu is open. Nothing may move in it while somebody chooses.
    beside: Cell<bool>,
}
define_class!(
    // SAFETY: NSObject asks nothing of its subclasses, and this one has no `Drop`.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = Heard]
    struct Ear;

    // SAFETY: the protocol asks nothing that a subclass of NSObject does not have.
    unsafe impl NSObjectProtocol for Ear {}

    // SAFETY: the methods have the signatures of the protocol.
    unsafe impl NSMenuDelegate for Ear {
        #[unsafe(method(menuNeedsUpdate:))]
        fn needs_update(&self, menu: &NSMenu) {
            if self.is_first(menu) && !self.ivars().open.get() {
                self.draw(menu, self.ivars().source.view());
            }
        }
        #[unsafe(method(menuWillOpen:))]
        fn will_open(&self, menu: &NSMenu) {
            if self.is_first(menu) {
                self.ivars().open.set(true);
                let shown = MenuView(self.ivars().drawn.borrow().clone());
                self.tell(Event::Opened(shown));
            } else {
                self.ivars().beside.set(true);
            }
        }
        #[unsafe(method(menuDidClose:))]
        fn did_close(&self, menu: &NSMenu) {
            self.ivars().beside.set(false);
            if self.is_first(menu) {
                self.ivars().open.set(false);
                self.tell(Event::Closed);
            }
        }
    }

    impl Ear {
        // SAFETY: an action has this signature: one object, nothing is returned.
        #[unsafe(method(chosen:))]
        fn chosen(&self, item: Option<&AnyObject>) {
            let Some(item) = item.and_then(|item| item.downcast_ref::<NSMenuItem>()) else { return };
            let does = self.ivars().does.borrow().get(&item.tag()).cloned();
            if let Some(does) = does {
                self.tell(Event::Chosen(does));
            }
        }
    }
);

/// The menu, and who hears it. AppKit keeps neither the delegate of a menu nor the target of an item alive.
pub struct List {
    pub menu: Retained<NSMenu>,
    ear: Retained<Ear>,
}
impl List {
    pub fn new(events: UnboundedSender<Event>, source: Source, main: MainThreadMarker) -> Self {
        let ear = Ear::alloc(main).set_ivars(Heard {
            events,
            source,
            menu: OnceCell::new(),
            drawn: RefCell::default(),
            does: RefCell::default(),
            last_tag: Cell::new(0),
            open: Cell::new(false),
            beside: Cell::new(false),
        });
        // SAFETY: `init` of NSObject, on an object with all its variables.
        let ear: Retained<Ear> = unsafe { msg_send![super(ear), init] };
        let menu = ear.menu();
        menu.setMinimumWidth(WIDTH);
        // It is empty until here.
        let _ = ear.ivars().menu.set(Weak::from_retained(&menu));
        Self { menu, ear }
    }
    /// While it is closed nobody has to draw it: it asks before it opens.
    pub fn draw(&self, view: MenuView) {
        if self.ear.ivars().open.get() {
            self.ear.draw(&self.menu, view);
        }
    }
}
/// No borrow is held while AppKit is called: it can call right back.
impl Ear {
    fn tell(&self, event: Event) {
        // Nobody hears it only while the program ends.
        let _ = self.ivars().events.unbounded_send(event);
    }
    fn is_first(&self, menu: &NSMenu) -> bool {
        let first = self.ivars().menu.get().and_then(Weak::load);
        first.is_some_and(|first| std::ptr::eq(&*first, menu))
    }
    fn menu(&self) -> Retained<NSMenu> {
        let menu = NSMenu::new(self.mtm());
        // We say which rows can be chosen.
        menu.setAutoenablesItems(false);
        menu.setDelegate(Some(ProtocolObject::from_ref(self)));
        menu
    }
    fn draw(&self, menu: &NSMenu, view: MenuView) {
        let MenuView(mut new) = view;
        let old = self.ivars().drawn.borrow().clone();
        if self.ivars().beside.get() {
            let change = Change::between(&old, &new);
            let gone = &old[change.from..change.from + change.old];
            if gone.iter().any(|row| matches!(row, Row::More(..))) {
                // Its menu is open, and what it offers makes no sense any more. The next time everything is new.
                return menu.cancelTracking();
            }
            hold(&mut new, &old);
        }
        self.ivars().drawn.replace(new.clone());
        self.rows(menu, &old, &new);
    }
    fn rows(&self, menu: &NSMenu, old: &[Row], new: &[Row]) {
        let Change {
            from,
            old: gone,
            new: more,
        } = Change::between(old, new);
        for _ in 0..gone {
            if let Some(item) = menu.itemAtIndex(from as NSInteger) {
                self.forget(&item);
                menu.removeItem(&item);
            }
        }
        for (i, row) in new.iter().enumerate().skip(from).take(more) {
            let item = self.item(row);
            self.write(&item, None, row);
            menu.insertItem_atIndex(&item, i as NSInteger);
        }
        // The rows around them have only other words.
        let before = 0..from;
        let behind = (from + more)..new.len();
        for i in before.chain(behind) {
            let was = &old[if i < from { i } else { i + gone - more }];
            if *was != new[i]
                && let Some(item) = menu.itemAtIndex(i as NSInteger)
            {
                self.write(&item, Some(was), &new[i]);
            }
        }
    }
    fn forget(&self, item: &NSMenuItem) {
        let mut tags = vec![item.tag()];
        if let Some(beside) = item.submenu() {
            tags.extend(beside.itemArray().iter().map(|item| item.tag()));
        }
        let mut does = self.ivars().does.borrow_mut();
        tags.iter().for_each(|tag| {
            does.remove(tag);
        });
    }
    /// Without any words.
    fn item(&self, row: &Row) -> Retained<NSMenuItem> {
        let main = self.mtm();
        match row {
            Row::Line => return NSMenuItem::separatorItem(main),
            Row::Heading(text) => return NSMenuItem::sectionHeaderWithTitle(&NSString::from_str(text), main),
            Row::Info(_) | Row::Item(_) | Row::More(..) => {}
        }
        let item = NSMenuItem::new(main);
        let tag = self.ivars().last_tag.get() + 1;
        self.ivars().last_tag.set(tag);
        item.setTag(tag);
        match row {
            Row::More(..) => item.setSubmenu(Some(&self.menu())),
            Row::Item(_) => {
                // SAFETY: the target has the method `chosen:` with the signature of an action, see above.
                unsafe {
                    item.setTarget(Some(self));
                    item.setAction(Some(sel!(chosen:)));
                }
            }
            _ => {}
        }
        item
    }
    fn write(&self, item: &NSMenuItem, was: Option<&Row>, row: &Row) {
        match row {
            Row::Line | Row::Heading(_) => {}
            Row::Info(lines) => {
                item.setEnabled(false);
                item.setTitle(&NSString::from_str(&lines.join(", ")));
                item.setAttributedTitle(Some(&words(lines)));
            }
            Row::More(label, rows) => {
                item.setTitle(&NSString::from_str(label));
                if let Some(beside) = item.submenu() {
                    let old = match was {
                        Some(Row::More(_, old)) => &old[..],
                        _ => &[],
                    };
                    self.rows(&beside, old, rows);
                }
            }
            Row::Item(new) => {
                match &new.does {
                    Some(does) => self.ivars().does.borrow_mut().insert(item.tag(), does.clone()),
                    None => self.ivars().does.borrow_mut().remove(&item.tag()),
                };
                write_item(item, new);
            }
        }
    }
}
/// The second menu keeps what it has.
fn hold(new: &mut [Row], old: &[Row]) {
    let kept = old.iter().find_map(|row| match row {
        Row::More(_, rows) => Some(rows.clone()),
        _ => None,
    });
    let place = new.iter_mut().find_map(|row| match row {
        Row::More(_, rows) => Some(rows),
        _ => None,
    });
    if let (Some(kept), Some(place)) = (kept, place) {
        *place = kept;
    }
}
fn write_item(item: &NSMenuItem, new: &Item) {
    let line = (!new.line.is_empty()).then(|| NSString::from_str(&new.line));
    item.setTitle(&NSString::from_str(&new.label));
    // It came with macOS 14.4, and Icepick runs on 14.0.
    if item.respondsToSelector(sel!(setSubtitle:)) {
        item.setSubtitle(line.as_deref());
    } else {
        let both = line.is_some().then(|| Retained::into_super(two_lines(&new.label, &new.line)));
        item.setAttributedTitle(both.as_deref());
    }
    item.setState(if new.checked {
        NSControlStateValueOn
    } else {
        NSControlStateValueOff
    });
    item.setEnabled(new.does.is_some());
    let key = new.key.map(String::from).unwrap_or_default();
    item.setKeyEquivalent(&NSString::from_str(&key));
}

/// The first line is strong, and the others are smaller and quieter. Digits have one width: a clock must not shake the line.
fn words(lines: &[String]) -> Retained<NSMutableAttributedString> {
    let size = NSFont::menuFontOfSize(0.0).pointSize();
    // SAFETY: constants of AppKit that never change.
    let (strong, plain) = unsafe { (NSFontWeightSemibold, NSFontWeightRegular) };
    let text = styled(lines);
    let first = lines.first().map_or(0, |line| line.encode_utf16().count());
    let whole = text.length();
    let font = |size, weight| NSFont::monospacedDigitSystemFontOfSize_weight(size, weight);
    paint(
        &text,
        NSRange::new(0, first),
        &font(size, strong),
        Some(&NSColor::labelColor()),
    );
    let rest = NSRange::new(first, whole - first);
    paint(&text, rest, &font(size - 1.0, plain), Some(&NSColor::secondaryLabelColor()));
    text
}
/// Without colors: the system chooses them, also below the mouse.
fn two_lines(label: &str, line: &str) -> Retained<NSMutableAttributedString> {
    let text = styled(&[label.to_owned(), line.to_owned()]);
    let (first, whole) = (label.encode_utf16().count(), text.length());
    let size = NSFont::menuFontOfSize(0.0).pointSize();
    paint(&text, NSRange::new(0, first), &NSFont::menuFontOfSize(size), None);
    paint(
        &text,
        NSRange::new(first, whole - first),
        &NSFont::menuFontOfSize(size - 2.0),
        None,
    );
    text
}
fn styled(lines: &[String]) -> Retained<NSMutableAttributedString> {
    NSMutableAttributedString::initWithString(NSMutableAttributedString::alloc(), &NSString::from_str(&lines.join("\n")))
}
fn paint(text: &NSMutableAttributedString, range: NSRange, font: &NSFont, color: Option<&NSColor>) {
    // SAFETY: the values have the types that these names ask for, and the range lies in the text.
    unsafe {
        text.addAttribute_value_range(NSFontAttributeName, font, range);
        if let Some(color) = color {
            text.addAttribute_value_range(NSForegroundColorAttributeName, color, range);
        }
    }
}
