//! Connects a provider, or changes one: paste the key, and one button. Icepick asks the provider by itself.
use super::{color_or, sign, trouble};
use crate::parts::{self, InputEvent, Look, TextInput, button, link, radio_group, stepper, words};
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    App, AppContext, ClickEvent, Context, Div, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement, ParentElement,
    Render, Role, StatefulInteractiveElement, Styled, Subscription, Task, WeakEntity, Window, div, prelude::FluentBuilder, px,
};
use icepick_model::{Command, KeyReport, Provider, Secret, settings::ProviderSettings};
use icepick_view::{
    SheetView, Status,
    settings::{Below, Beside, Fact, Sheet, SheetOption, Test},
};
use std::time::Duration;

/// No key is shorter, so nobody asks about less without the button.
const SHORTEST: usize = 16;
/// Whoever types a key by hand has stopped for so long.
const TYPED: Duration = Duration::from_millis(700);

/// The typed key is only in `key`. It is gone with this form, and its memory is overwritten.
pub struct ProviderSheet {
    root: WeakEntity<Root>,
    over: FocusHandle,
    go: FocusHandle,
    key: Entity<TextInput>,
    sheet: Sheet,
    /// Counts the changes of the key. An answer for an older one does not count.
    version: u32,
    /// The one request that is on its way.
    asking: Option<Task<()>>,
    /// Asks as soon as nobody types any more.
    soon: Option<Task<()>>,
    _typing: Subscription,
}
impl Root {
    /// Opens the form that connects a provider, or changes a connected one.
    pub fn edit_provider(&mut self, provider: Provider, window: &mut Window, cx: &mut Context<Self>) {
        let sheet = Sheet::open(&self.snapshot, provider);
        let view = SheetView::of(&sheet, &self.snapshot);
        let (root, over) = (cx.weak_entity(), self.over_focus().clone());
        let key = cx.new(|cx| {
            TextInput::new(view.key_label, cx)
                .secret()
                .tall()
                .placeholder(view.placeholder)
        });
        let first = key.focus_handle(cx);
        let form = cx.new(|cx| ProviderSheet {
            _typing: cx.subscribe_in(&key, window, ProviderSheet::typed),
            root,
            over,
            go: cx.focus_handle(),
            key,
            sheet,
            version: 0,
            asking: None,
            soon: None,
        });
        self.open_sheet(form.into(), &first, window, cx);
    }
}
impl ProviderSheet {
    fn view(&self, cx: &App) -> Option<SheetView> {
        let root = self.root.upgrade()?;
        Some(SheetView::of(&self.sheet, &root.read(cx).snapshot))
    }
    fn typed(&mut self, _: &Entity<TextInput>, event: &InputEvent, window: &mut Window, cx: &mut Context<Self>) {
        match event {
            InputEvent::Changed => {
                let length = self.key.read(cx).text().trim().chars().count();
                self.version += 1;
                self.sheet.typed = length > 0;
                self.sheet.test = Test::Not;
                self.sheet.wanted = false;
                self.soon = (length >= SHORTEST).then(|| {
                    cx.spawn_in(window, async move |this, cx| {
                        cx.background_executor().timer(TYPED).await;
                        this.update_in(cx, |sheet, window, cx| sheet.test(window, cx)).ok();
                    })
                });
                self.mark(cx);
            }
            // Nothing more comes, so nobody has to wait.
            InputEvent::Pasted => {
                if self.soon.take().is_some() {
                    self.test(window, cx);
                }
            }
            InputEvent::Enter => self.go(window, cx),
        }
    }
    /// The one button: connects or saves. If the provider has not said yes yet, that happens with its answer.
    fn go(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(view) = self.view(cx).filter(|v| v.go.1) else {
            return;
        };
        if view.save {
            return self.save(window, cx);
        }
        self.sheet.wanted = true;
        // The button rests until the answer. Another key can still come.
        window.focus(&self.key.focus_handle(cx), cx);
        self.test(window, cx);
        cx.notify();
    }
    /// The border of the field follows the result.
    fn mark(&mut self, cx: &mut Context<Self>) {
        let wrong = self.view(cx).is_some_and(|v| v.wrong);
        self.key.update(cx, |key, cx| key.set_wrong(wrong, cx));
        cx.notify();
    }
    fn test(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.soon = None;
        if self.view(cx).is_some_and(|v| v.test) {
            self.sheet.test = Test::Running;
            cx.notify();
            // A request for an older key can still be on its way. Its end starts this one.
            if self.asking.is_none() {
                self.ask(window, cx);
            }
        }
    }
    fn ask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(root) = self.root.upgrade() else { return };
        let (backend, provider, version) = (root.read(cx).backend.clone(), self.sheet.provider, self.version);
        let key = Secret::new(self.key.read(cx).text());
        self.asking = Some(cx.spawn_in(window, async move |this, cx| {
            let report = backend.test_key(provider, key).await;
            // Nobody waits for the answer after the sheet is closed.
            this.update_in(cx, |sheet, window, cx| sheet.answered(version, report, window, cx))
                .ok();
        }));
    }
    fn answered(&mut self, version: u32, report: KeyReport, window: &mut Window, cx: &mut Context<Self>) {
        self.asking = None;
        if self.sheet.test != Test::Running {
            return;
        }
        if version != self.version {
            return self.ask(window, cx);
        }
        let works = matches!(report, KeyReport::Works { .. });
        self.sheet.test = Test::Done(report);
        if std::mem::take(&mut self.sheet.wanted) && self.view(cx).is_some_and(|v| v.save) {
            return self.save(window, cx);
        }
        // Enter goes on: to connect with a good key, to correct a bad one. Whoever went to another button stays there.
        let key = self.key.focus_handle(cx);
        let elsewhere = self.over.contains_focused(window, cx) && !key.is_focused(window) && !self.go.is_focused(window);
        if !elsewhere {
            window.focus(if works { &self.go } else { &key }, cx);
        }
        self.mark(cx);
    }
    fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let key = self.sheet.typed.then(|| Secret::new(self.key.read(cx).text()));
        let command = Command::SaveProvider {
            provider: self.sheet.provider,
            key,
            settings: ProviderSettings {
                price_cap: self.sheet.price_cap,
                cloud: self.sheet.cloud,
            },
        };
        self.with_root(window, cx, |root, window, cx| {
            root.send(command);
            root.close_sheet(window, cx);
        });
    }
    fn with_root(&self, window: &mut Window, cx: &mut App, f: impl FnOnce(&mut Root, &mut Window, &mut Context<Root>)) {
        // Without the window there is nothing to close.
        self.root.update(cx, |root, cx| f(root, window, cx)).ok();
    }

    fn option(&self, option: SheetOption, cx: &mut Context<Self>) -> Div {
        match option {
            SheetOption::Cloud(clouds) => {
                let (names, values): (Vec<_>, Vec<_>) = clouds.options.into_iter().unzip();
                let pick = cx.processor(move |form, i: usize, _, cx| {
                    if let Some(&cloud) = values.get(i) {
                        form.sheet.cloud = cloud;
                        cx.notify();
                    }
                });
                let group = radio_group("cloud", clouds.label, Some(clouds.selected)).segments(names);
                field(clouds.label).child(group.on_pick(pick))
            }
            SheetOption::Price { steps, lowest } => {
                let set = |new: Option<_>| {
                    new.map(|new| {
                        cx.listener(move |form, _: &ClickEvent, _, cx| {
                            form.sheet.price_cap = new;
                            cx.notify();
                        })
                    })
                };
                let price = stepper("price", steps.label, steps.value)
                    .small()
                    .less("Lower", set(steps.less))
                    .more("Higher", set(steps.more));
                let lowest = lowest.map(|(text, tone)| div().ml(px(6.0)).text_color(color(tone)).child(text));
                let row = div().flex().items_center().gap(px(8.0)).child(price).children(lowest);
                field(steps.label).child(row)
            }
        }
    }
    fn buttons(&self, view: &SheetView, cx: &mut Context<Self>) -> Div {
        let (label, works) = view.go;
        let go = button("go", label)
            .tall()
            .on_card()
            .look(if works { Look::Go } else { Look::Quiet })
            .disabled(!works)
            .focus(&self.go)
            .on_click(cx.listener(|form, _, window, cx| form.go(window, cx)));
        let close = button("close", "Cancel")
            .tall()
            .on_click(cx.listener(|form, _, window, cx| form.with_root(window, cx, Root::close_sheet)));
        let signup = view.signup.map(|(label, address)| {
            let open = move |form: &mut Self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>| {
                form.with_root(window, cx, |root, _, cx| root.hooks.open_link(address, cx));
            };
            div().ml_auto().child(link("signup", label).on_click(cx.listener(open)))
        });
        div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .mt(px(20.0))
            .child(go)
            .child(close)
            .children(signup)
    }
    /// The label with the state of the key beside it, and the field.
    fn key(&self, view: &SheetView, cx: &mut Context<Self>) -> Div {
        let beside = match &view.beside {
            Beside::Nothing => None,
            Beside::Page(label, address) => {
                let address = *address;
                let open = move |form: &mut Self, _: &ClickEvent, window: &mut Window, cx: &mut Context<Self>| {
                    form.with_root(window, cx, |root, _, cx| root.hooks.open_link(address, cx));
                    // Whoever comes back has the key in the clipboard.
                    window.focus(&form.key.focus_handle(cx), cx);
                };
                Some(link("page", label.clone()).on_click(cx.listener(open)).into_any_element())
            }
            Beside::Says(status) => Some(says(status).into_any_element()),
        };
        let label = div()
            .flex()
            .justify_between()
            .mb(px(7.0))
            .child(div().text_color(SOFT).child(view.key_label))
            .children(beside);
        div().child(label).child(self.key.clone())
    }
}
fn field(label: &'static str) -> Div {
    div().child(div().mb(px(7.0)).text_color(SOFT).child(label))
}
fn says(status: &Status) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(6.0))
        .text_color(trouble(status.tone, SOFT))
        .children(sign(status, 13.0, SOFT))
        // More than one line fits in, too.
        .child(div().min_w_0().child(words(&status.text)))
}
/// As in the card of the provider: how much money, how many GPUs.
fn fact(fact: &Fact) -> Div {
    let value = div()
        .strong()
        .text_size(px(24.0))
        .line_height(px(28.0))
        .text_color(color_or(fact.tone, PAPER))
        .child(fact.value.clone());
    div()
        .flex_1()
        .min_w_0()
        .child(value)
        .child(div().sub().one_line().child(fact.line.clone()))
}
/// `keeps`: as high as its largest content at all times, so that nothing moves when the answer comes.
fn below(view: &SheetView, keeps: bool) -> impl IntoElement {
    let content = match &view.below {
        Below::Nothing => None,
        Below::Trouble(status) => Some(says(status)),
        Below::Found(facts) => Some(div().flex().gap(px(16.0)).children(facts.each_ref().map(fact))),
    };
    div()
        .id("answer")
        .role(Role::Status)
        .aria_label(view.said())
        .when(keeps, |d| d.min_h(px(46.0)))
        .when(keeps || content.is_some(), |d| d.mt(px(14.0)))
        .children(content)
}
impl Render for ProviderSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(view) = self.view(cx) else {
            return div().into_any_element();
        };
        let new = !matches!(view.go.0, "Save");
        let key = self.key(&view, cx);
        let option = view.option.clone().map(|option| self.option(option, cx));
        let form = div().mt(px(18.0));
        // Who changes a connected provider mostly wants the option. A new one needs the key first.
        let form = if new {
            form.child(key)
                .child(below(&view, true))
                .children(option.map(|o| o.mt(px(14.0))))
        } else {
            form.children(option.map(|o| o.mb(px(20.0))))
                .child(key)
                .child(below(&view, false))
        };
        parts::sheet(&self.over, view.title.clone(), form.child(self.buttons(&view, cx)))
    }
}
