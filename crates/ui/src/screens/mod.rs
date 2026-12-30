//! What the window shows. Each screen draws one struct of `icepick_view` and computes nothing.
mod checking;
mod connect;
mod dashboard;
mod failed;
mod lost;
pub(crate) mod market;
mod opencode;
pub(crate) mod settings;
mod setup;
pub mod sidebar;
pub(crate) mod stats;
mod steps;
mod stopping;
mod update;
mod vpn;

pub use sidebar::sidebar;

use crate::parts::{enter, said};
use crate::shell::{Page, Picked, Root};
use crate::theme::*;
use crate::title_bar::title_bar;
use gpui::{AnyElement, App, Context, Div, IntoElement, ParentElement, Rgba, SharedString, Styled, Window, div, px};
use icepick_model::Backend;
use icepick_view::{ConnectView, DashboardView, speed::Copy};
use std::sync::Arc;

/// The right side: a crisp V3 header bar and the active screen below it.
pub fn pane(root: &Root, window: &mut Window, cx: &mut Context<Root>) -> AnyElement {
    let vp_w = window.viewport_size().width;
    let slim = sidebar_collapsed(vp_w, root.local.sidebar_collapsed);
    let side = if cfg!(target_os = "macos") && slim {
        pane_side(vp_w).max(px(18.0))
    } else {
        pane_side(vp_w)
    };
    let head_h = if vp_w < SIDEBAR_COLLAPSE_AT { px(58.0) } else { px(68.0) };
    if let Some(lost) = root.hooks.lost() {
        let v = lost.page(&root.snapshot, root.now());
        let head = title_bar("head", window, cx)
            .h(head_h)
            .child(div().flex_none().title().child(said("page-title", "Dashboard")))
            .child(div().flex_1())
            .child(dashboard::status_pill(icepick_view::sidebar::LOST));
        return framed(head, None, side, "lost", lost::page(&v, cx).into_any_element());
    }
    let pick = Picked::get(cx);
    let (title, right, (key, page)): (&'static str, Option<AnyElement>, (&'static str, AnyElement)) = match root.local.page {
        Page::Main => {
            let v = DashboardView::of(&root.snapshot, pick.as_ref(), root.now());
            let right = dashboard::header_right(&v, window, cx);
            let page = dashboard::page(&v, root, window, cx);
            let key = match &v.body {
                icepick_view::DashboardBody::Checking(_) => "checking",
                icepick_view::DashboardBody::Setup(_) => "setup",
                icepick_view::DashboardBody::Off(_) => "dash-off",
                icepick_view::DashboardBody::Starting(_) => "starting",
                icepick_view::DashboardBody::Ready(_) => "ready",
                icepick_view::DashboardBody::Stopping(_) => "stopping",
                icepick_view::DashboardBody::Failed(_) => "failed",
            };
            ("Dashboard", right, (key, page))
        }
        Page::Market => (
            "Market",
            Some(market::header_right(root, window, cx)),
            ("market", market::page(root, window, cx)),
        ),
        Page::Connect => {
            let v = ConnectView::of(&root.snapshot, pick.as_ref(), root.now());
            let right = Some(connect::header_right(&v));
            ("Connect", right, ("connect", connect::page(&v, root, window, cx)))
        }
        Page::Stats => (
            "Stats",
            Some(stats::period(root, cx).into_any_element()),
            ("stats", stats::page(root, window, cx)),
        ),
        Page::Settings(tab) => (
            "Settings",
            Some(settings::tabs(tab, cx).into_any_element()),
            settings::page(root, tab, window, cx),
        ),
    };
    let head = title_bar("head", window, cx)
        .h(head_h)
        .gap(px(12.0))
        .child(div().flex_none().title().child(said("page-title", title)))
        .child(div().flex_1().min_w_0().flex().justify_end().children(right));
    framed(head, update::notice(root, cx), side, key, page)
}

fn framed(head: impl IntoElement, notice: Option<Div>, side: gpui::Pixels, key: &'static str, page: AnyElement) -> AnyElement {
    let page = div().relative().flex_1().flex().flex_col().min_h_0().child(page);
    div()
        .size_full()
        .flex()
        .flex_col()
        .px(side)
        .pb(PANE_BOTTOM)
        .child(head)
        .children(notice)
        .child(enter(key, page))
        .into_any_element()
}

/// The largest number of a page, what it counts, and how it is now. All stand on one line.
fn headline(big: &str, color: Rgba, unit: &str, state: impl IntoElement) -> Div {
    div()
        .flex()
        .flex_none()
        .items_end()
        .gap(px(12.0))
        .child(
            div()
                .flex_none()
                .display(58.0)
                .text_color(color)
                .child(SharedString::from(big.to_owned())),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .pb(px(6.0))
                .text_color(SOFT)
                .text_size(px(13.5))
                .line_height(px(19.0))
                .child(SharedString::from(unit.to_owned())),
        )
        .child(div().flex_none().pb(px(6.0)).child(state))
}

/// What goes to the clipboard for Local API address or key.
pub(crate) fn copied(what: Copy, backend: &Arc<dyn Backend>) -> impl Fn(&App) -> String + 'static {
    let backend = backend.clone();
    move |_| match what {
        Copy::Address => backend.snapshot().settings.address(),
        Copy::Key => backend.icepick_key().expose().to_owned(),
    }
}
