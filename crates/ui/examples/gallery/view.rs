//! Every part in every state that does not need the mouse or the keyboard. `tests/gallery.rs` does the rest with real events.
use gpui::{
    AnyElement, App, AppContext, Bounds, Context, Div, Entity, FocusHandle, InteractiveElement, IntoElement, ParentElement,
    Pixels, Render, SharedString, Styled, UniformListScrollHandle, Window, canvas, div, px,
};
use icepick_model::Provider;
use icepick_ui::icon::{Icon, icon, logo};
use icepick_ui::keys::{Next, Previous};
use icepick_ui::mountain::{Look as Light, Mountain};
use icepick_ui::parts::*;
use icepick_ui::theme::{self, Funds, Type};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

pub const SIZE: (f32, f32) = (1520.0, 1290.0);
/// Where each part is, so that a test can point at it.
pub type Places = Rc<RefCell<BTreeMap<&'static str, Bounds<Pixels>>>>;

pub struct Gallery {
    focus: FocusHandle,
    pub places: Places,
    pub key: Entity<TextInput>,
    port: Entity<TextInput>,
    empty: Entity<TextInput>,
    wrong: Entity<TextInput>,
    mountains: Vec<(&'static str, Entity<Mountain>)>,
    pub on: bool,
    pub picked: usize,
    pub cloud: usize,
    pub region: usize,
    pub minutes: u32,
    pub far: usize,
    places_of_many: UniformListScrollHandle,
    pub pressed: Vec<&'static str>,
}
impl Gallery {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut input = |build: fn(TextInput) -> TextInput, text: &'static str| {
            cx.new(|cx| {
                let mut input = build(TextInput::new("Example", cx));
                input.set_text(text, cx);
                input
            })
        };
        let key = input(|i| i.secret().tall().placeholder("Paste your Lium key"), "liu_demo_84dd");
        let port = input(|i| i.only(|c| c.is_ascii_digit()), "8933");
        let empty = input(|i| i.placeholder("Icepick 0.1.0"), "");
        let wrong = input(|i| i, "not a key");
        wrong.update(cx, |i, cx| i.set_wrong(true, cx));
        let lights = [
            ("Off", Light::DARK),
            ("Search", Light::SEARCH),
            ("Start", Light::climb(0.55, true)),
            ("On", Light::on(true)),
            ("Soon", Light::SOON),
            ("Stop", Light::DRAIN),
            ("Failed", Light::failed(true)),
            ("Not sure", Light::failed(false)),
        ];
        let mountains = lights.map(|(name, look)| (name, Mountain::new(look, window, cx))).into();
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        Self {
            focus,
            places: Rc::default(),
            key,
            port,
            empty,
            wrong,
            mountains,
            on: true,
            picked: 1,
            cloud: 0,
            region: 0,
            minutes: 30,
            far: 0,
            places_of_many: UniformListScrollHandle::new(),
            pressed: vec![],
        }
    }
    /// Remembers where a part is.
    fn at(&self, name: &'static str, part: impl IntoElement) -> Div {
        let places = self.places.clone();
        let mark = canvas(
            move |bounds, _, _| {
                places.borrow_mut().insert(name, bounds);
            },
            |_, _, _, _| (),
        );
        div().relative().child(part).child(mark.absolute().inset_0())
    }
    fn press(&self, name: &'static str, button: Button, cx: &mut Context<Self>) -> Div {
        let button = button.on_click(cx.listener(move |this, _, _, cx| {
            this.pressed.push(name);
            cx.notify();
        }));
        self.at(name, button)
    }

    fn buttons(&self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let main = |g: &Self, id, label, look, icon, cx: &mut Context<Self>| {
            g.press(id, main_button(id, label).look(look).icon(icon), cx).w(px(217.0))
        };
        vec![
            row([
                main(self, "main-stop", "Stop GPU", Look::Plain, Icon::Stop, cx),
                main(self, "main-start", "Start GPU", Look::Go, Icon::Play, cx),
                main(self, "main-again", "Stop again", Look::Danger, Icon::Stop, cx),
                div()
                    .w(px(217.0))
                    .child(main_button("main-off", "Stopping…").icon(Icon::Ring).disabled(true)),
            ]),
            row([
                self.press("quiet", button("quiet", "Settings").icon(Icon::Gear), cx),
                self.press("go", button("go", "Connect").look(Look::Go), cx),
                self.press("danger", button("danger", "Remove").look(Look::Danger).tall(), cx),
                div().child(button("off", "Test key").disabled(true)),
                self.press("bin", icon_button("bin", Icon::Bin, "Remove Lium"), cx),
                self.press("link", link("link", "Open log"), cx),
                self.at(
                    "copy",
                    copy_button("copy", "Copy the address", |_| "http://127.0.0.1:8933/v1".into()),
                ),
            ]),
        ]
    }
    fn choices(&self, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let regions = ["All regions", "Asia", "Europe", "Middle East"]
            .map(SharedString::from)
            .to_vec();
        let region = select("region", "Region", regions, self.region).on_pick(set(cx, |this, i| this.region = i));
        let on = switch("switch", "Also ones that can be taken away", self.on)
            .labeled()
            .on_change(set(cx, |this, on| this.on = on));
        let cloud = radio_group("cloud", "Cloud", Some(self.cloud))
            .segments(["Data centers first", "Community first"])
            .on_pick(set(cx, |this, i| this.cloud = i));
        let less = (self.minutes > 5).then(|| cx.listener(|this, _: &_, _, cx| this.set_minutes(-5, cx)));
        let more = (self.minutes < 120).then(|| cx.listener(|this, _: &_, _, cx| this.set_minutes(5, cx)));
        let stop = stepper("idle", "Stops without requests after", self.minutes.to_string())
            .unit("min")
            .foot("Idle time costs up to $0.32")
            .less("Stop earlier", less)
            .more("Stop later", more);
        let price = stepper("price", "Highest price per hour", "$3.00")
            .small()
            .less("Lower", Some(cx.listener(|_, _: &_, _, _| ())))
            .more("Higher", None::<fn(&_, &mut Window, &mut App)>);
        vec![
            row([
                self.at("select", region).w(px(170.0)),
                div()
                    .w(px(170.0))
                    .child(select("off-select", "GPU", vec!["RTX 5090".into()], 0)),
                self.at("switch", on),
            ]),
            row([
                div().child(switch("off-switch", "Off", false)),
                self.at("segments", cloud).w(px(330.0)),
                self.at("price", price),
            ]),
            row([
                self.at("stepper", stop).w(px(270.0)),
                self.at("tiles", self.offers(cx)).w(px(420.0)),
                self.many(cx).w(px(200.0)),
            ]),
        ]
    }
    fn offers(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let offer = |p: Provider, place: &'static str, tag: Option<Div>, price: &'static str| {
            div()
                .flex()
                .items_center()
                .w_full()
                .gap(px(14.0))
                .child(badge(p))
                .child(
                    div()
                        .flex_1()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .strong()
                                .text_size(px(14.0))
                                .child(place)
                                .children(tag),
                        )
                        .child(div().flex().sub().child(provider_name(p)).child(", RTX 5090, 32 GB")),
                )
                .child(div().strong().text_size(px(18.0)).child(price))
        };
        radio_group("tiles", "GPUs for rent", Some(self.picked))
            .tile(
                "South Korea",
                true,
                offer(Provider::Vast, "South Korea", Some(tag("Best pick")), "$0.45"),
            )
            .tile(
                "Japan",
                true,
                offer(Provider::Lium, "Japan", Some(tag_quiet("Can be taken away")), "$0.50"),
            )
            .tile(
                "Any region",
                false,
                offer(Provider::RunPod, "Any region", Some(tag_red("$1.98 download fee")), "$1.39"),
            )
            .on_pick(set(cx, |this, i| this.picked = i))
    }
    fn inputs(&self) -> Vec<AnyElement> {
        vec![row([
            self.at("tab", tab("tab-1", "Providers", false).on_click(|_, _, _| ())),
            div().child(tab("tab-2", "Log", true)),
            self.at("key", self.key.clone()).w(px(300.0)),
            self.at("port", self.port.clone()).w(px(120.0)),
            div().w(px(150.0)).child(self.empty.clone()),
            div().w(px(150.0)).child(self.wrong.clone()),
        ])]
    }
    fn signs(&self, window: &Window) -> Vec<AnyElement> {
        let mark = |state| div().child(step_mark(state));
        let funds = |text: &'static str, funds: Funds| div().text_size(px(24.0)).strong().text_color(funds.color()).child(text);
        vec![
            row([
                div().child(logo(theme::PAPER)),
                div().child(state_word("STOPPING", false, window)),
                funds("$19.22", Funds::Enough),
                funds("$1.70", Funds::Low),
                funds("−$0.05", Funds::Empty),
                div().child(state_dot(true)),
                div().child(state_dot(false)),
            ]),
            row([
                mark(StepState::Done),
                mark(StepState::JustDone),
                mark(StepState::Now { moving: true }),
                mark(StepState::Now { moving: false }),
                mark(StepState::Wait),
            ]
            .into_iter()
            .chain(Icon::ALL.map(|i| div().child(icon(i, 14.0, theme::SOFT))))),
            row([
                div().w(px(170.0)).child(gauge("g1", "Time left").value(0.7)),
                div()
                    .w(px(170.0))
                    .child(gauge("g2", "Time left").value(0.1).color(theme::AMBER)),
                div()
                    .w(px(170.0))
                    .child(gauge("g3", "Start").value(0.6).color(theme::PRISM).running(true)),
                div().w(px(170.0)).child(gauge("g4", "Stop").color(theme::PRISM)),
                div().w(px(170.0)).child(track("t1", "Download").value(0.62).running(true)),
            ]),
        ]
    }
    fn charts(&self) -> Vec<AnyElement> {
        let speeds: Vec<f32> = SPEEDS.iter().map(|v| *v as f32 / 1800.0).collect();
        let speed = columns("speed", "Writing speed", &speeds)
            .lines([
                (0.0, "0".into()),
                (0.2778, "500".into()),
                (0.5556, "1,000".into()),
                (0.8333, "1,500".into()),
            ])
            .ends("5 min ago", "now")
            .live(true)
            .tip(|i| Some(format!("{} tokens/sec · 0:{:02} ago", SPEEDS[i], i).into()));
        let none = columns("none", "Generation speed", &[0.0; 12])
            .lines([(0.0, "0".into()), (0.5556, "1,000".into())])
            .ends("5 min ago", "now")
            .empty("No generation in the last 5 minutes");
        let watts: Vec<Option<f32>> = SPEEDS
            .iter()
            .enumerate()
            .map(|(i, v)| match v {
                // A pause of the reports.
                _ if (20..24).contains(&i) => None,
                0 => Some(0.11),
                1..=1000 => Some(0.78),
                _ => Some(0.93),
            })
            .collect();
        let power = stat("power", "Power", "565", "W")
            .curve(&watts)
            .foot("Limit 575 W")
            .read(|i| Some((SPEEDS[i].to_string().into(), "1:05 ago".into())));
        let unknown = stat("disk", "Disk", "–", "GB").foot("Not reported by this image");
        vec![
            row([
                self.at("columns", div().flex().h(px(190.0)).child(speed)).w(px(546.0)),
                div().w(px(300.0)).flex().h(px(190.0)).child(none),
            ]),
            row([self.at("stat", power).w(px(268.0)), div().w(px(268.0)).child(unknown)]),
        ]
    }
    fn surfaces(&self) -> Vec<AnyElement> {
        let items = item_list([
            item("API key", "Ends in 7e4d")
                .child(copy_button("copy-key", "Copy API key", |_| "key".into()))
                .into_any_element(),
            item("Local API port", "Where tools reach Icepick on this computer").into_any_element(),
        ]);
        let rows = div()
            .child(copy_row(
                "Base URL",
                "http://127.0.0.1:8933/v1",
                copy_button("copy-address", "Copy Base URL", |_| String::new()),
            ))
            .child(line_row("Provider", 72.0, provider_name(Provider::Lium)));
        let steps = div()
            .child(step_row("s1", StepState::Done, "Verify GPU").right("0:03"))
            .child(step_row("s1b", StepState::JustDone, "Connect").right("0:04"))
            .child(
                step_row("s2", StepState::Now { moving: true }, "Download model")
                    .right(div().display(30.0).child("62%"))
                    .more(track("t2", "Download").value(0.62).running(true)),
            )
            .child(step_row("s3", StepState::Wait, "Load into GPU"));
        let lines = div().children((1..=12).map(|i| div().h(px(24.0)).child(format!("Line {i} of a long page"))));
        vec![
            row([div().w(px(420.0)).child(items), div().w(px(420.0)).child(rows)]),
            row([
                div().w(px(420.0)).child(steps),
                div()
                    .w(px(210.0))
                    .child(note("The GPU no longer answers, but it still costs money.")),
                self.at(
                    "scroll",
                    div().flex().flex_col().h(px(130.0)).child(scroll_area("scroll", lines)),
                )
                .w(px(190.0)),
            ]),
        ]
    }
    /// Many offers, of which only the visible ones exist.
    fn many(&self, cx: &mut Context<Self>) -> Div {
        let tile = |i: usize| {
            (
                format!("Offer {i}").into(),
                div().strong().child(format!("Offer {i} of 500")).into_any_element(),
            )
        };
        let list = radio_list("many", "Many", (0..500).map(|i| i != 2), Some(self.far), tile)
            .side(px(8.0))
            .scroll(&self.places_of_many)
            .on_pick(set(cx, |this, i| this.far = i));
        self.at("many", div().flex().flex_col().h(px(200.0)).child(list))
    }
    fn set_minutes(&mut self, by: i32, cx: &mut Context<Self>) {
        self.minutes = self.minutes.saturating_add_signed(by);
        cx.notify();
    }
}
const SPEEDS: [u32; 60] = [
    0, 0, 412, 406, 418, 409, 0, 0, 538, 551, 1664, 1671, 0, 547, 540, 0, 0, 0, 1598, 1690, 1655, 0, 0, 529, 544, 552, 0, 410,
    405, 398, 0, 0, 0, 0, 556, 561, 1702, 1688, 1640, 0, 0, 548, 536, 0, 421, 415, 0, 1611, 1675, 542, 0, 0, 533, 549, 558, 0,
    1660, 1684, 551, 547,
];
/// A closure that changes one value of the gallery.
fn set<T: 'static>(cx: &Context<Gallery>, f: fn(&mut Gallery, T)) -> impl Fn(T, &mut Window, &mut App) + use<T> {
    let gallery = cx.entity();
    move |value, _, cx| {
        gallery.update(cx, |this, cx| {
            f(this, value);
            cx.notify();
        });
    }
}
fn row(parts: impl IntoIterator<Item = Div>) -> AnyElement {
    div()
        .flex()
        .items_center()
        .gap(px(18.0))
        .children(parts.into_iter().map(|p| p.flex_none()))
        .into_any_element()
}
impl Render for Gallery {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let parts = [
            self.buttons(cx),
            self.choices(cx),
            self.inputs(),
            self.signs(window),
            self.charts(),
            self.surfaces(),
        ];
        let mountains = self.mountains.iter().map(|(name, mountain)| {
            div()
                .relative()
                .w(px(260.0))
                .overflow_hidden()
                .child(mountain.clone())
                .child(div().absolute().bottom(px(20.0)).left(px(10.0)).strong().child(*name))
        });
        div()
            .id("gallery")
            .track_focus(&self.focus)
            .on_action(|_: &Next, window, cx| window.focus_next(cx))
            .on_action(|_: &Previous, window, cx| window.focus_prev(cx))
            .size_full()
            .overflow_hidden()
            .bg(theme::WINDOW)
            .body()
            .p(px(16.0))
            .flex()
            .gap(px(16.0))
            .child(div().flex().flex_col().gap(px(12.0)).children(parts.into_iter().flatten()))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .content_start()
                    .gap(px(6.0))
                    .w(px(530.0))
                    .children(mountains),
            )
    }
}
