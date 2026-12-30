//! V3 Market screen (`Page::Market`): provider balance pills, Model & 4-column GPU dropdowns, filter bar, and virtualized offers table.
use crate::icon::{Icon, icon};
use crate::parts::*;
use crate::shell::{Page, Picked, Root, Tab};
use crate::theme::{self, *};
use gpui::{
    AnyElement, ClickEvent, Context, Div, InteractiveElement, IntoElement, MouseButton, ParentElement, Pixels, Role,
    SharedString, StatefulInteractiveElement, Styled, UniformListScrollHandle, Window, div, prelude::FluentBuilder, px,
};
use icepick_model::{Command, Filter, GpuPreference, Provider, Settings, Snapshot};
use icepick_view::{Choice, MarketView, Tone, market::OfferView};
use std::rc::Rc;

/// The offers as they are drawn. They are made again only when something changes, and not for each step of the scrolling.
pub struct List {
    view: Rc<MarketView>,
    scroll: UniformListScrollHandle,
    /// The mouse is on the offers: no row moves.
    held: bool,
}
impl List {
    pub fn new(s: &Snapshot, choice: &Choice) -> Self {
        Self {
            view: MarketView::of(s, choice).into(),
            scroll: UniformListScrollHandle::new(),
            held: false,
        }
    }
    fn update(&mut self, s: &Snapshot, choice: &Choice) {
        let new = MarketView::of(s, choice);
        self.view = new.steady(&self.view.offers, self.held, choice.pick.as_ref()).into();
    }
}
impl Root {
    /// The snapshot is new.
    pub(crate) fn update_market(&mut self) {
        self.market.held &= self.local.page == Page::Market;
        self.market.update(&self.snapshot, &self.local.choice);
    }
    /// Arrow-key highlight inside the Market table: pins the offer without leaving Market or mutating `filter.gpu`.
    fn pick(&mut self, i: usize, cx: &mut Context<Self>) {
        Picked::set(self.market.view.offers.get(i).map(|o| o.id.clone()), cx);
    }
    /// Mouse click / Enter on a Market offer row: pins the offer and jumps to Dashboard WITHOUT mutating `filter.gpu`.
    fn pick_and_open_dashboard(&mut self, i: usize, cx: &mut Context<Self>) {
        if let Some(offer) = self.market.view.offers.get(i) {
            if !offer.active {
                return;
            }
            Picked::set(Some(offer.id.clone()), cx);
            self.arm_guard(cx);
            self.go(Page::Main, cx);
        }
    }
    /// Changes the GPU preference family from the 4-column GPU dropdown (Dashboard or Market) and clears any manual offer pick.
    pub(crate) fn select_gpu(&mut self, pref: GpuPreference, cx: &mut Context<Self>) {
        self.dismiss_non_paying_failure(cx);
        Picked::set(None, cx);
        self.local.choice.pick = None;
        self.local.choice.filter.gpu = pref;
        let new = Settings {
            gpu: pref,
            ..self.snapshot.settings.clone()
        };
        if new != self.snapshot.settings {
            self.save_settings(new, cx);
        } else {
            self.market = List::new(&self.snapshot, &self.local.choice);
            cx.notify();
        }
    }
    /// Another list, from its start.
    fn filter(&mut self, filter: Filter, cx: &mut Context<Self>) {
        let gpu_changed = filter.gpu != self.snapshot.settings.gpu;
        self.local.choice.filter = filter.clone();
        if gpu_changed {
            let new = Settings {
                gpu: filter.gpu,
                ..self.snapshot.settings.clone()
            };
            self.save_settings(new, cx);
        } else {
            self.clear_incompatible_pick(cx);
            self.market = List::new(&self.snapshot, &self.local.choice);
            cx.notify();
        }
    }
    pub(crate) fn hold_market(&mut self, held: bool, cx: &mut Context<Self>) {
        if self.market.held != held {
            self.market.held = held;
            self.market.update(&self.snapshot, &self.local.choice);
            cx.notify();
        }
    }
    /// The offers of one provider that can start now.
    pub(crate) fn show_offers(&mut self, provider: Provider, cx: &mut Context<Self>) {
        let filter = Filter {
            provider: Some(provider),
            zone: None,
            gpu: self.snapshot.settings.gpu,
            ..self.local.choice.filter.clone()
        };
        self.show_filtered(filter, cx);
    }
    /// Everything that can start now, from whichever provider and place.
    pub fn show_all_offers(&mut self, cx: &mut Context<Self>) {
        let mut filter = Filter {
            provider: None,
            zone: None,
            gpu: self.snapshot.settings.gpu,
            ..self.local.choice.filter.clone()
        };
        if filter.gpu != GpuPreference::Any
            && icepick_model::market::rows(
                &self.snapshot.market.offers,
                &self.snapshot.accounts,
                &filter,
                self.snapshot.settings.ai,
            )
            .is_empty()
        {
            filter.gpu = GpuPreference::Any;
        }
        self.show_filtered(filter, cx);
    }
    fn show_filtered(&mut self, filter: Filter, cx: &mut Context<Self>) {
        self.filter(filter, cx);
        self.go(Page::Market, cx);
    }
    pub(crate) fn market_view(&self) -> &MarketView {
        &self.market.view
    }
}

/// Header right-hand balance pills (`• Lium $19.22`, `• Vast $6.10`, `• RunPod −$0.05`) + locked note if paying.
pub fn header_right(root: &Root, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let view = root.market_view();
    let pills: Vec<AnyElement> = view
        .provider_pills
        .iter()
        .map(|(p, amount, tone)| {
            let amount_color = match tone {
                Tone::Red | Tone::Amber => color(*tone),
                _ => PAPER,
            };
            Press {
                id: ("market-pill", *p as usize).into(),
                name: format!("{p} {amount}").into(),
                role: Role::Link,
                radius: px(14.0),
                focus: None,
                ring: false,
                on_click: Some(Box::new(cx.listener(|root, _: &ClickEvent, _, cx| {
                    root.go(Page::Settings(Tab::Providers), cx);
                }))),
            }
            .build(window, cx)
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .flex()
            .flex_none()
            .items_center()
            .gap(px(5.0))
            .px(px(9.0))
            .py(px(4.0))
            .rounded(px(14.0))
            .border_1()
            .border_color(LINE)
            .bg(RAISED)
            .text_size(px(11.0))
            .hover(|s| s.border_color(EDGE).bg(RAISED_2))
            .child(div().flex_none().size(px(6.0)).rounded_full().bg(theme::provider(*p)))
            .child(div().text_color(SOFT).child(p.name()))
            .child(
                div()
                    .mono()
                    .text_size(px(11.0))
                    .text_color(amount_color)
                    .child(SharedString::from(amount.clone())),
            )
            .into_any_element()
        })
        .collect();
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(7.0))
        .when(!view.locked.is_empty(), |d| {
            d.child(
                div()
                    .text_size(px(11.5))
                    .text_color(AMBER)
                    .one_line()
                    .child(said("market-locked", view.locked)),
            )
        })
        .children(pills)
        .into_any_element()
}

pub fn page(root: &Root, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let view = &root.market.view;
    let vp = window.viewport_size().width;
    let side = pane_side(vp);
    let pane_w = vp - sidebar_width(vp, root.local.sidebar_collapsed) - side * 2.0;
    let cols = ColWidths::for_pane(pane_w);

    let top_pickers = {
        let model = model_select("market-model", view.model_selector.clone())
            .compact()
            .lead_icon(Icon::Model)
            .on_pick(cx.processor(|root, settings: Settings, _, cx| {
                root.save_settings(settings, cx);
            }));
        let gpu = gpu_select("market-gpu", view.gpu_picker.clone())
            .compact()
            .lead_icon(Icon::Gpu)
            .on_pick(cx.processor(|root, pref: GpuPreference, _, cx| {
                root.select_gpu(pref, cx);
            }));
        let field = |label: &'static str, control: AnyElement| {
            div()
                .flex()
                .flex_col()
                .min_w_0()
                .gap(px(5.0))
                .child(div().text_size(px(11.5)).medium().text_color(FOG).child(label))
                .child(control)
        };
        div()
            .grid()
            .grid_cols(2)
            .gap(px(12.0))
            .flex_none()
            .mb(px(10.0))
            .child(field("Model", model.into_any_element()))
            .child(field("GPU", gpu.into_any_element()))
    };

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .child(top_pickers)
        .child(secondary_filters(view, cx))
        .child(under(view, cx))
        .child(if view.offers.is_empty() {
            nothing(view, cx).into_any_element()
        } else {
            let header = table_header(side, cols);
            let list = offers(root, side, cols, cx);
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .mx(-side)
                .mb(-PANE_BOTTOM)
                .child(header)
                .child(list)
                .into_any_element()
        })
        .into_any_element()
}

fn secondary_filters(view: &MarketView, cx: &mut Context<Root>) -> impl IntoElement {
    let field = |f: &icepick_view::Selector<Filter>| {
        let (names, values): (Vec<SharedString>, Vec<Filter>) = f
            .options
            .iter()
            .map(|(name, value)| (name.clone().into(), value.clone()))
            .unzip();
        select(f.label, f.label, names, f.selected)
            .compact()
            .on_pick(cx.processor(move |root, i: usize, _, cx| {
                if let Some(value) = values.get(i) {
                    root.filter(value.clone(), cx);
                }
            }))
    };
    let balance = |b: &Option<(String, Tone)>| b.clone().map(|(text, tone)| (text.into(), color(tone)));
    let balances: Vec<_> = view.balances.iter().map(balance).collect();
    let region = field(&view.filters[0]);
    let provider = field(&view.filters[1]).notes(balances);
    let order = field(&view.filters[3]);
    let refresh = button("market-refresh", "Refresh")
        .filter()
        .icon(Icon::Refresh)
        .on_click(cx.listener(|root, _, _, _| root.send(Command::Refresh(None))));

    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(8.0))
        .child(div().flex_1().min_w_0().child(region))
        .child(div().flex_1().min_w_0().child(provider))
        .child(div().flex_1().min_w_0().child(order))
        .child(refresh)
}

/// The spot switch, and on the right how many offers match or any provider trouble.
fn under(view: &MarketView, cx: &mut Context<Root>) -> impl IntoElement {
    let next = view.interruptible.next.clone();
    let taken = switch("interruptible", view.interruptible.label, view.interruptible.on)
        .labeled()
        .on_change(cx.processor(move |root, _: bool, _, cx| root.filter(next.clone(), cx)));
    let status = div()
        .id("status")
        .role(Role::Status)
        .one_line()
        .text_size(px(12.0))
        .text_color(FOG);
    div()
        .flex()
        .flex_none()
        .items_center()
        .justify_between()
        .gap(px(9.0))
        .h(px(36.0))
        .child(taken)
        .child(match &view.news {
            Some((text, tone)) => status
                .text_color(color(*tone))
                .aria_label(text.to_string())
                .tooltip(tooltip(text.to_string()))
                .child(words(text)),
            None => status.aria_label(view.count.clone()).child(SharedString::from(&view.count)),
        })
}

#[derive(Clone, Copy)]
struct ColWidths {
    prov: Pixels,
    loc: Pixels,
    price: Pixels,
    tps: Option<Pixels>,
    perm: Pixels,
}
impl ColWidths {
    fn for_pane(pane_w: Pixels) -> Self {
        if pane_w < px(640.0) {
            Self {
                prov: px(68.0),
                loc: px(114.0),
                price: px(56.0),
                tps: None,
                perm: px(56.0),
            }
        } else if pane_w < px(720.0) {
            Self {
                prov: px(82.0),
                loc: px(114.0),
                price: px(62.0),
                tps: Some(px(76.0)),
                perm: px(64.0),
            }
        } else {
            Self {
                prov: px(92.0),
                loc: px(114.0),
                price: px(68.0),
                tps: Some(px(84.0)),
                perm: px(72.0),
            }
        }
    }
}

fn table_header(side: Pixels, cols: ColWidths) -> Div {
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(8.0))
        .h(px(30.0))
        .px(side)
        .bg(hex(0x0f1526))
        .border_y_1()
        .border_color(LINE)
        .text_size(px(11.0))
        .medium()
        .text_color(FOG)
        .child(div().flex_1().min_w_0().child("GPU"))
        .child(div().flex_none().w(cols.prov).child("Provider"))
        .child(div().flex_none().w(cols.loc).child("Location"))
        .child(div().flex_none().w(cols.price).text_right().child("Price/hr"))
        .when_some(cols.tps, |d, w| {
            d.child(div().flex_none().w(w).text_right().child("Avg tok/s"))
        })
        .child(div().flex_none().w(cols.perm).text_right().child("~$/1M"))
        .child(div().flex_none().w(px(16.0)))
}

fn nothing(view: &MarketView, cx: &mut Context<Root>) -> Div {
    let text = div().mt(px(8.0)).text_size(px(14.0)).line_height(px(21.0)).text_color(SOFT);
    div()
        .child(text.child(said("empty", &view.empty)))
        .children(connect(view, cx.weak_entity()))
}

/// Providers that could show more.
fn connect(view: &MarketView, root: gpui::WeakEntity<Root>) -> Option<Div> {
    let (text, label) = view.connect.as_ref()?;
    let line = div()
        .flex()
        .items_center()
        .gap(px(9.0))
        .h(px(40.0))
        .text_color(FOG)
        .child(words(text));
    Some(line.child(link("connect", *label).on_click(move |_, _, cx| {
        root.update(cx, |root, cx| root.go(Page::Settings(Tab::Providers), cx)).ok();
    })))
}

fn offers(root: &Root, side: Pixels, cols: ColWidths, cx: &mut Context<Root>) -> RadioList {
    let view = root.market.view.clone();
    let enabled: Vec<bool> = view.offers.iter().map(|o| o.active).collect();
    let selected = view.offers.iter().position(|o| o.selected);
    let list = radio_list("offers", "Available GPUs", enabled, selected, {
        let view = view.clone();
        move |i| {
            let o = &view.offers[i];
            (spoken(o), offer_row(o, cols).into_any_element())
        }
    });
    let this = cx.weak_entity();
    list.table()
        .side(side)
        .scroll(&root.market.scroll)
        .when(view.connect.is_some(), |list| {
            list.end(move || div().children(connect(&view, this.clone())).into_any_element())
        })
        .on_pick(cx.processor(|root, i: usize, _, cx| root.pick(i, cx)))
        .on_activate(cx.processor(|root, i: usize, _, cx| root.pick_and_open_dashboard(i, cx)))
        .on_hover(cx.processor(|root, over: bool, _, cx| root.hold_market(over, cx)))
}

fn spoken(o: &OfferView) -> SharedString {
    let badges = [o.best, o.interruptible, o.fee.as_deref()];
    let badges: String = badges.into_iter().flatten().map(|b| format!("{b}, ")).collect();
    let start = if o.start_line.is_empty() {
        o.start.clone()
    } else {
        format!("{}, {}", o.start, o.start_line)
    };
    format!(
        "{}, {badges}{}, {} {}, {start}",
        o.title, o.line, o.price, o.measured_per_million
    )
    .into()
}

fn offer_row(o: &OfferView, cols: ColWidths) -> Div {
    let unmeasured = o.avg_tps == "Unmeasured" || o.avg_tps == "—";

    let gpu_sub = div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .min_w_0()
        .text_size(px(11.0))
        .line_height(px(14.0))
        .text_color(FOG)
        .child(SharedString::from(&o.vram))
        .when_some(o.best, |d, best| d.child("·").child(div().text_color(ICE).child(best)))
        .when_some(o.interruptible, |d, spot| {
            d.child("·").child(div().text_color(AMBER).child(spot))
        })
        .when_some(o.fee.as_ref(), |d, fee| {
            d.child("·").child(div().text_color(AMBER).one_line().child(fee.clone()))
        });

    let gpu_col = div()
        .flex_1()
        .min_w_0()
        .overflow_hidden()
        .child(
            div()
                .strong()
                .text_size(px(12.5))
                .line_height(px(17.0))
                .text_color(PAPER)
                .one_line()
                .child(SharedString::from(&o.gpu_name)),
        )
        .child(gpu_sub);

    let prov_col = div()
        .flex()
        .flex_col()
        .flex_none()
        .w(cols.prov)
        .min_w_0()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .child(div().flex_none().size(px(6.5)).rounded_full().bg(theme::provider(o.provider)))
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(PAPER)
                        .one_line()
                        .child(o.provider.name()),
                ),
        )
        .when_some(o.blocked_note, |d, note| {
            d.child(
                div()
                    .text_size(px(10.5))
                    .line_height(px(13.0))
                    .text_color(AMBER)
                    .one_line()
                    .child(note),
            )
        });

    let loc_col = div()
        .flex_none()
        .w(cols.loc)
        .text_size(px(12.0))
        .text_color(SOFT)
        .one_line()
        .child(SharedString::from(&o.title));

    let price_col = div()
        .flex_none()
        .w(cols.price)
        .text_right()
        .mono()
        .text_size(px(11.5))
        .text_color(PAPER)
        .child(SharedString::from(&o.hourly));

    let tps_col = cols.tps.map(|w| {
        div()
            .flex_none()
            .w(w)
            .text_right()
            .mono()
            .text_size(px(11.5))
            .text_color(if unmeasured { FOG } else { SOFT })
            .child(SharedString::from(&o.avg_tps))
    });

    let perm_col = div()
        .flex_none()
        .w(cols.perm)
        .text_right()
        .mono()
        .text_size(px(11.5))
        .text_color(if o.best.is_some() && o.measured_per_million != "—" {
            ICE
        } else if o.measured_per_million == "—" {
            FOG
        } else {
            SOFT
        })
        .child(SharedString::from(&o.measured_per_million));

    let slot = div().flex().flex_none().w(px(16.0)).justify_end().child(if o.selected {
        icon(Icon::Check, 13.0, ICE)
    } else {
        icon(Icon::Forward, 13.0, FOG)
    });

    div()
        .flex()
        .items_center()
        .size_full()
        .gap(px(8.0))
        .child(gpu_col)
        .child(prov_col)
        .child(loc_col)
        .child(price_col)
        .children(tps_col)
        .child(perm_col)
        .child(slot)
}
