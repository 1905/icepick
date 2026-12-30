use super::{color_or, sign, trouble};
use crate::icon::{Icon, icon};
use crate::parts::{Look, badge, button, icon_button, words};
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    Context, Div, InteractiveElement, ParentElement, Role, SharedString, Stateful, StatefulInteractiveElement, Styled, div,
    prelude::FluentBuilder, px,
};
use icepick_model::{Command, Provider};
use icepick_view::{
    ProvidersView, Status,
    settings::{AccountView, Payment, ProviderCard},
};

pub fn page(root: &Root, cx: &mut Context<Root>) -> Div {
    div().child(cards(ProvidersView::of(&root.snapshot, root.now()).cards, cx))
}
pub fn cards(cards: Vec<ProviderCard>, cx: &mut Context<Root>) -> Div {
    let cards: Vec<_> = cards.into_iter().map(|c| card(c, cx)).collect();
    div().flex().flex_col().gap(px(10.0)).children(cards)
}
fn card(card: ProviderCard, cx: &mut Context<Root>) -> Stateful<Div> {
    let p = card.provider;
    let money = card.account.as_ref().map(|a| format!(", {} {}", a.balance, a.lasts));
    let pay_words = card.payments.iter().map(|m| m.label()).collect::<Vec<_>>().join(", ");
    let spoken = format!("{p}, {}{}, accepts {pay_words}", card.line.text, money.unwrap_or_default());
    let row = || div().flex().items_center();
    let offers = card.offers.map(|text| {
        let show = cx.listener(move |root, _, _, cx| root.show_offers(p, cx));
        button(("offers", p as usize), text)
            .name(format!("Show {p} offers"))
            .on_click(show)
    });
    let title = div()
        .flex()
        .items_center()
        .flex_wrap()
        .gap(px(6.0))
        .child(div().heading().mr(px(2.0)).child(p.name()))
        .children(card.payments.iter().copied().map(payment_pill));
    let head = row()
        .gap(px(13.0))
        .child(badge(p))
        .child(div().flex_1().min_w_0().child(title).child(status(&card.line)));
    let surface = div()
        .id(("card", p as usize))
        .role(Role::Group)
        .aria_label(spoken)
        .flex()
        .flex_col()
        .gap(px(12.0))
        .p(px(14.0))
        .pl(px(16.0))
        .rounded(px(10.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED);
    let Some(account) = card.account else {
        let connect = button(("connect", p as usize), "Connect")
            .name(format!("Connect {p}"))
            .look(Look::Go);
        let connect = connect.on_click(cx.listener(move |root, _, window, cx| root.edit_provider(p, window, cx)));
        return surface.child(head.children(offers).child(connect));
    };
    surface.child(head.child(funds(&account))).child(
        row()
            .gap(px(6.0))
            .children(offers)
            .child(div().flex_1())
            .children(actions(p, &account, cx)),
    )
}
fn payment_pill(payment: Payment) -> Div {
    let (glyph, bg, border, fg, icon_fg) = match payment {
        Payment::Card => (Icon::Card, RAISED_2, LINE, SOFT, FOG),
        Payment::CryptoDirect => (Icon::Usdt, MINT.alpha(0.11), MINT.alpha(0.30), MINT, MINT),
        Payment::Crypto => (Icon::Crypto, RAISED_2, LINE, SOFT, FOG),
        Payment::CryptoKyc => (Icon::Crypto, AMBER.alpha(0.11), AMBER.alpha(0.32), AMBER, AMBER),
    };
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(4.0))
        .px(px(6.0))
        .py(px(1.5))
        .rounded(px(4.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_size(px(11.0))
        .line_height(px(14.0))
        .text_color(fg)
        .child(icon(glyph, 11.0, icon_fg))
        .child(payment.label())
}
fn status(line: &Status) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(6.0))
        .sub()
        .text_color(trouble(line.tone, FOG))
        .children(sign(line, 12.0, FOG))
        .child(div().one_line().child(words(&line.text)))
}
fn funds(account: &AccountView) -> Div {
    div()
        .flex_none()
        .text_right()
        .child(
            div()
                .strong()
                .text_size(px(24.0))
                .line_height(px(26.0))
                .text_color(color_or(account.tone, PAPER))
                .child(SharedString::from(&account.balance)),
        )
        .child(div().sub().child(SharedString::from(&account.lasts)))
}
fn actions(p: Provider, account: &AccountView, cx: &mut Context<Root>) -> [crate::parts::Button; 3] {
    let ask = account.remove;
    [
        button(("test", p as usize), "Test")
            .name(format!("Test {p}"))
            .on_card()
            .disabled(!account.test)
            .on_click(cx.listener(move |root, _, _, _| root.send(Command::Refresh(Some(p))))),
        button(("edit", p as usize), "Edit")
            .name(format!("Edit {p}"))
            .on_click(cx.listener(move |root, _, window, cx| root.edit_provider(p, window, cx))),
        icon_button(("remove", p as usize), Icon::Bin, format!("Remove {p}"))
            .when(!account.locked.is_empty(), |b| b.tip(account.locked))
            // The question also says why it is not possible now.
            .on_click(cx.listener(move |root, _, window, cx| root.question(ask, window, cx))),
    ]
}
