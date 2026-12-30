//! Modal sheet for configuring other apps to use the active GPU VPN exit proxy.
use crate::parts::{self, button, copy_button, said, scroll_area};
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    AppContext, ClickEvent, Context, Div, FocusHandle, IntoElement, ParentElement, Render, Styled, WeakEntity, Window, div,
    prelude::FluentBuilder, px,
};
use icepick_model::Phase;
use icepick_view::{VpnCopyRow, VpnSheetView};

pub(super) fn traffic_fees() -> Div {
    div()
        .text_size(px(11.5))
        .line_height(px(16.0))
        .text_color(AMBER)
        .child(said("vpn-fees", icepick_view::vpn::TRAFFIC_FEES))
}

pub struct VpnSheet {
    root: WeakEntity<Root>,
    over: FocusHandle,
    close: FocusHandle,
}

impl Root {
    /// Opens the GPU VPN setup sheet when the active GPU has a running VPN proxy.
    pub fn open_vpn_sheet(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.close_pickers(cx);
        if !self.vpn_active() {
            return;
        }
        let (root, over, close) = (cx.weak_entity(), self.over_focus().clone(), cx.focus_handle());
        let first = close.clone();
        let sheet = cx.new(|_| VpnSheet { root, over, close });
        self.open_vpn_modal(sheet.into(), &first, window, cx);
    }
}

impl VpnSheet {
    fn close(&self, window: &mut Window, cx: &mut Context<Self>) {
        self.root.update(cx, |root, cx| root.close_sheet(window, cx)).ok();
    }

    fn status_bar(&self, view: &VpnSheetView) -> Div {
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .px(px(12.0))
            .py(px(6.0))
            .rounded(px(8.0))
            .bg(CANVAS)
            .border_1()
            .border_color(LINE)
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap(px(7.0))
                    .child(div().flex_none().size(px(7.0)).rounded_full().bg(MINT))
                    .child(
                        div()
                            .strong()
                            .text_size(px(12.5))
                            .text_color(MINT)
                            .child(said("vpn-sheet-status", view.status.clone())),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .text_right()
                    .one_line()
                    .text_size(px(11.0))
                    .text_color(SOFT)
                    .child(said("vpn-sheet-endpoint", view.endpoint_note.clone())),
            )
    }

    fn copy_rows(&self, view: &VpnSheetView) -> Div {
        div()
            .mt(px(6.0))
            .rounded(px(10.0))
            .border_1()
            .border_color(LINE)
            .bg(WINDOW)
            .overflow_hidden()
            .children(view.rows.iter().enumerate().map(|(i, row)| self.copy_row(i, row)))
    }

    fn copy_row(&self, index: usize, row: &VpnCopyRow) -> Div {
        let value = row.value.clone();
        let copy = copy_button(row.id, row.copy_name, move |_| value.clone());
        div()
            .flex()
            .items_center()
            .gap(px(10.0))
            .px(px(12.0))
            .py(px(4.0))
            .when(index > 0, |d| d.border_t_1().border_color(LINE))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .gap(px(8.0))
                            .min_w_0()
                            .child(div().flex_none().strong().text_size(px(12.5)).child(row.label))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .one_line()
                                    .text_size(px(11.5))
                                    .text_color(FOG)
                                    .child(row.apps),
                            ),
                    )
                    .child(
                        div()
                            .mt(px(1.0))
                            .mono()
                            .text_size(px(11.5))
                            .line_height(px(15.5))
                            .text_color(PAPER)
                            .child(said(row.label, row.value.clone())),
                    ),
            )
            .child(div().flex_none().child(copy))
    }

    fn notes_box(&self, view: &VpnSheetView) -> Div {
        div()
            .mt(px(6.0))
            .px(px(12.0))
            .py(px(7.0))
            .rounded(px(9.0))
            .bg(WINDOW)
            .border_1()
            .border_color(LINE)
            .child(
                div()
                    .strong()
                    .text_size(px(12.5))
                    .line_height(px(16.5))
                    .child(said("vpn-sheet-setup-title", view.setup_title)),
            )
            .child(
                div()
                    .mt(px(2.0))
                    .text_size(px(11.5))
                    .line_height(px(15.5))
                    .text_color(SOFT)
                    .child(said("vpn-sheet-setup", view.setup_line.clone())),
            )
            .child(
                div()
                    .mt(px(5.0))
                    .pt(px(5.0))
                    .border_t_1()
                    .border_color(LINE)
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .text_size(px(11.5))
                    .line_height(px(15.0))
                    .text_color(FOG)
                    .children(
                        ["vpn-sheet-caveat-0", "vpn-sheet-caveat-1"]
                            .into_iter()
                            .zip(view.caveats)
                            .map(|(id, text)| div().child(said(id, text))),
                    ),
            )
    }
}

impl Render for VpnSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(root) = self.root.upgrade() else {
            return div().into_any_element();
        };
        let Phase::Ready(ready) = &root.read(cx).snapshot.phase else {
            return div().into_any_element();
        };
        let Some(view) = VpnSheetView::of(ready) else {
            return div().into_any_element();
        };
        let body = div()
            .flex()
            .flex_col()
            .px(px(6.0))
            .py(px(2.0))
            .child(traffic_fees().mb(px(6.0)))
            .child(self.status_bar(&view))
            .child(self.copy_rows(&view))
            .child(self.notes_box(&view));
        let close = button("close-vpn-sheet", view.close)
            .tall()
            .focus(&self.close)
            .on_click(cx.listener(|sheet, _: &ClickEvent, window, cx| sheet.close(window, cx)));
        let content = div()
            .mt(px(8.0))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .mx(px(-6.0))
                    .max_h(px(436.0))
                    .child(scroll_area("vpn-sheet-body", body).fit()),
            )
            .child(div().flex().mt(px(8.0)).child(close));
        parts::wide_sheet(&self.over, view.title, 620.0, content)
    }
}
