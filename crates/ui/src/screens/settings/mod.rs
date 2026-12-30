//! The pages behind the Settings button. Every change counts at once.
mod general;
pub(super) mod log;
pub(super) mod providers;
mod sheet;

use crate::icon::icon;
use crate::parts::{InputEvent, TextInput, scroll_area, tab};
use crate::shell::{Page, Root, Tab};
use crate::theme::*;
use gpui::{
    AnyElement, App, AppContext, Context, Div, Entity, Focusable, InteractiveElement, IntoElement, ParentElement, Rgba, Role,
    ScrollHandle, StatefulInteractiveElement, Styled, Subscription, Svg, Task, Window, div, prelude::FluentBuilder, px,
};
use icepick_model::{Check, Command, EDITION, Settings, Snapshot};
use icepick_view::{
    Status, Tone,
    settings::{JUST_S, PAGES, api_port, vpn_port},
};
use std::{sync::Arc, time::Duration};

/// Somebody who stops typing for so long has finished. A port that is only half typed would cut the line to a running GPU.
const TYPED: Duration = Duration::from_millis(600);

/// What the settings keep while the window is open.
pub struct Memory {
    /// The page that opens next.
    pub tab: Tab,
    scrolls: [ScrollHandle; PAGES.len()],
    port: Entity<TextInput>,
    /// Why the typed port does not count.
    wrong_port: Option<&'static str>,
    vpn_port: Entity<TextInput>,
    /// Why the typed VPN proxy port does not count.
    pub(crate) wrong_vpn_port: Option<&'static str>,
    typing: Option<Task<()>>,
    /// Until "The key works" is no news any more.
    news: Option<Task<()>>,
    _subscriptions: [Subscription; 5],
}
impl Memory {
    pub fn new(settings: &Settings, window: &mut Window, cx: &mut Context<Root>) -> Self {
        let port = cx.new(|cx| {
            let input = TextInput::new("Local API port", cx).placeholder(EDITION.port.to_string());
            let mut input = input.only(|c| c.is_ascii_digit());
            input.set_text(settings.port.to_string(), cx);
            input
        });
        let vpn_port = cx.new(|cx| {
            let input = TextInput::new("VPN proxy port", cx).placeholder(EDITION.vpn_port.to_string());
            let mut input = input.only(|c| c.is_ascii_digit());
            input.set_text(settings.vpn_port.to_string(), cx);
            input
        });
        let port_focus = port.focus_handle(cx);
        let vpn_port_focus = vpn_port.focus_handle(cx);
        Self {
            tab: Tab::default(),
            scrolls: Default::default(),
            _subscriptions: [
                cx.subscribe_in(&port, window, Root::typed),
                cx.on_blur(&port_focus, window, |root, _, cx| root.take_fields(cx)),
                cx.subscribe_in(&vpn_port, window, Root::typed),
                cx.on_blur(&vpn_port_focus, window, |root, _, cx| root.take_fields(cx)),
                // The window closes while somebody types.
                cx.on_release(|root, cx| {
                    let (new, _, _) = root.typed_settings(cx);
                    if new != root.snapshot.settings {
                        root.send(Command::SaveSettings(new));
                    }
                }),
            ],
            port,
            wrong_port: None,
            vpn_port,
            wrong_vpn_port: None,
            typing: None,
            news: None,
        }
    }
}
impl Root {
    /// Counts at once, also in the window: a second change must not bring the first one back.
    pub(crate) fn save_settings(&mut self, new: Settings, cx: &mut Context<Self>) {
        if new.vpn && new.vpn_port == new.port {
            self.show_vpn_port_error(Some("Must differ from Local API port"), cx);
            return;
        }
        if new != self.snapshot.settings {
            if self.settings.wrong_vpn_port == Some("Must differ from Local API port") {
                self.show_vpn_port_error(None, cx);
            }
            let gpu_changed = self.snapshot.settings.gpu != new.gpu;
            let ai_changed = self.snapshot.settings.ai != new.ai;
            if gpu_changed || ai_changed {
                self.dismiss_non_paying_failure(cx);
            }
            self.send(Command::SaveSettings(new.clone()));
            if gpu_changed {
                self.local.choice.filter.gpu = new.gpu;
            }
            Arc::make_mut(&mut self.snapshot).settings = new;
            // The clock brings this one until the engine has a newer one.
            let now = self.snapshot.clone();
            self.live.update(cx, |live, _| live.snapshot = now);
            if gpu_changed || ai_changed {
                self.clear_incompatible_pick(cx);
                self.market = crate::screens::market::List::new(&self.snapshot, &self.local.choice);
            } else {
                // Context or other settings can still change what each market row displays.
                self.update_market();
            }
            cx.notify();
        }
    }
    fn typed(&mut self, _: &Entity<TextInput>, event: &InputEvent, _: &mut Window, cx: &mut Context<Self>) {
        match event {
            InputEvent::Enter => self.take_fields(cx),
            InputEvent::Pasted => {}
            InputEvent::Changed => {
                let (_, port_err, vpn_err) = self.typed_settings(cx);
                if port_err.is_none() {
                    self.show_port_error(None, cx);
                }
                if vpn_err.is_none() {
                    self.show_vpn_port_error(None, cx);
                }
                self.settings.typing = Some(cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(TYPED).await;
                    this.update(cx, |root, cx| root.take_fields(cx)).ok();
                }));
            }
        }
    }
    /// The settings with what is typed, and why the typed ports do not count.
    fn typed_settings(&self, cx: &App) -> (Settings, Option<&'static str>, Option<&'static str>) {
        let old = &self.snapshot.settings;
        let parsed_port = api_port(self.settings.port.read(cx).text(), old.vpn, old.vpn_port);
        let effective_port = parsed_port.unwrap_or(old.port);
        let parsed_vpn = vpn_port(self.settings.vpn_port.read(cx).text(), effective_port);
        let new = Settings {
            port: effective_port,
            vpn_port: parsed_vpn.unwrap_or(old.vpn_port),
            ..old.clone()
        };
        (new, parsed_port.err(), parsed_vpn.err())
    }
    /// What is typed counts now, if it can be used.
    fn take_fields(&mut self, cx: &mut Context<Self>) {
        self.settings.typing = None;
        let (new, port_err, vpn_err) = self.typed_settings(cx);
        self.show_port_error(port_err, cx);
        self.show_vpn_port_error(vpn_err, cx);
        self.save_settings(new, cx);
    }
    fn show_port_error(&mut self, error: Option<&'static str>, cx: &mut Context<Self>) {
        if self.settings.wrong_port != error {
            self.settings.wrong_port = error;
            self.settings
                .port
                .update(cx, |input, cx| input.set_wrong(error.is_some(), cx));
            cx.notify();
        }
    }
    fn show_vpn_port_error(&mut self, error: Option<&'static str>, cx: &mut Context<Self>) {
        if self.settings.wrong_vpn_port != error {
            self.settings.wrong_vpn_port = error;
            self.settings
                .vpn_port
                .update(cx, |input, cx| input.set_wrong(error.is_some(), cx));
            cx.notify();
        }
    }
    /// The page closes: what is typed counts, and what cannot be used is forgotten.
    pub(crate) fn leave_settings(&mut self, cx: &mut Context<Self>) {
        self.take_fields(cx);
        if self.settings.wrong_port.is_some() {
            self.show_port_error(None, cx);
            let port = self.snapshot.settings.port.to_string();
            self.settings.port.update(cx, |input, cx| input.set_text(port, cx));
        }
        if self.settings.wrong_vpn_port.is_some() {
            self.show_vpn_port_error(None, cx);
            let vpn_port = self.snapshot.settings.vpn_port.to_string();
            self.settings.vpn_port.update(cx, |input, cx| input.set_text(vpn_port, cx));
        }
    }
    /// The snapshot is new. Somebody else can change a setting too, and a provider can answer.
    pub(crate) fn update_settings(&mut self, old: &Snapshot, cx: &mut Context<Self>) {
        let new = self.snapshot.settings.clone();
        if old.settings.port != new.port {
            self.settings
                .port
                .update(cx, |input, cx| input.set_text(new.port.to_string(), cx));
            self.show_port_error(None, cx);
        }
        if old.settings.vpn_port != new.vpn_port {
            self.settings
                .vpn_port
                .update(cx, |input, cx| input.set_text(new.vpn_port.to_string(), cx));
            self.show_vpn_port_error(None, cx);
        }
        let works = |c: &Check| matches!(c, Check::Works { .. });
        if old.accounts != self.snapshot.accounts && self.snapshot.accounts.iter().any(|a| works(&a.check)) {
            self.settings.news = Some(cx.spawn(async move |this, cx| {
                cx.background_executor().timer(Duration::from_secs(JUST_S as u64)).await;
                this.update(cx, |_, cx| cx.notify()).ok();
            }));
        }
    }
}

const TABS: [Tab; PAGES.len()] = [Tab::General, Tab::Providers, Tab::Log];

/// The names of the pages, beside the Back button.
pub fn tabs(open: Tab, cx: &mut Context<Root>) -> impl IntoElement + use<> {
    let one = |(t, name): (Tab, &'static str)| {
        tab(name, name, t == open).on_click(cx.listener(move |root, _, _, cx| root.go(Page::Settings(t), cx)))
    };
    let all: Vec<_> = TABS.into_iter().zip(PAGES).map(one).collect();
    div().id("tabs").role(Role::TabList).flex().gap(px(4.0)).children(all)
}
/// A name for each page: a new name lets the page come in softly.
pub fn page(root: &Root, open: Tab, window: &Window, cx: &mut Context<Root>) -> (&'static str, AnyElement) {
    let i = TABS.iter().position(|t| *t == open).unwrap_or(0);
    let scroll = &root.settings.scrolls[i];
    let side = pane_side(window.viewport_size().width);
    let content = match open {
        Tab::General => general::page(root, cx),
        Tab::Providers => providers::page(root, cx),
        Tab::Log => return (PAGES[i], log::page(root, scroll)),
    };
    let content = content.pt(px(4.0)).pb(PANE_BOTTOM).px(side);
    // Up to the edges of the window, as far as it scrolls.
    let page = div().flex().flex_col().flex_1().min_h_0().mx(-side).mb(-PANE_BOTTOM);
    (
        PAGES[i],
        page.child(scroll_area(PAGES[i], content).handle(scroll)).into_any_element(),
    )
}
/// Parts of a page, one below the other.
fn sections(all: impl IntoIterator<Item = Div>) -> Div {
    div().flex().flex_col().gap(px(22.0)).children(all)
}
/// `note` stands on the right, and is empty most of the time.
fn section(title: &'static str, note: &'static str, content: impl IntoElement) -> Div {
    let head = div()
        .flex()
        .items_baseline()
        .justify_between()
        .mb(px(10.0))
        .child(div().heading().child(title))
        .when(!note.is_empty(), |d| d.child(div().text_color(FOG).child(note)));
    div().child(head).child(content)
}
/// `plain` is the color if there is nothing to say.
fn color_or(tone: Tone, plain: Rgba) -> Rgba {
    if tone == Tone::Plain { plain } else { color(tone) }
}
/// Good news only colors the icon beside the words, trouble also the words.
fn trouble(tone: Tone, plain: Rgba) -> Rgba {
    match tone {
        Tone::Amber | Tone::Red => color(tone),
        _ => plain,
    }
}
/// Before the words of a status.
fn sign(status: &Status, size: f32, plain: Rgba) -> Option<Svg> {
    Some(icon(status.icon?.into(), size, color_or(status.tone, plain)))
}
