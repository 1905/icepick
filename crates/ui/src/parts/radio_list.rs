use super::{
    choice::{LARGE, arrows, large, radio},
    press::{Focus, OnPick, focus_of},
    scroll::paint_edges,
};
use crate::keys::{self, Pick};
use crate::theme::{ICE, LINE, PICKED, RAISED_2};
use gpui::{
    AnyElement, App, ElementId, Hitbox, HitboxBehavior, InteractiveElement, IntoElement, KeyContext, MouseExitEvent,
    MouseMoveEvent, ParentElement, Pixels, RenderOnce, Role, ScrollStrategy, SharedString, StatefulInteractiveElement, Styled,
    UniformListScrollHandle, Window, canvas, div, prelude::FluentBuilder, px, uniform_list,
};
use std::rc::Rc;

/// A tile and the space below it.
const ROW: Pixels = px(64.0);
const TABLE_ROW: Pixels = px(48.0);
/// Space above the first tile for the ring of the focus. The list starts that much higher.
const RING: Pixels = px(4.0);

/// Hundreds of tiles of which one is chosen. Only the visible ones are made. The list is one stop for Tab, the arrows choose
/// inside of it. It fills the rest of a column and scrolls by itself.
#[derive(IntoElement)]
pub struct RadioList {
    id: ElementId,
    name: SharedString,
    /// Which tiles can be chosen. All others are dimmed.
    enabled: Rc<[bool]>,
    selected: Option<usize>,
    tile: Rc<dyn Fn(usize) -> (SharedString, AnyElement)>,
    end: Option<Rc<dyn Fn() -> AnyElement>>,
    side: Pixels,
    table: bool,
    scroll: UniformListScrollHandle,
    on_pick: Option<OnPick<usize>>,
    on_activate: Option<OnPick<usize>>,
    on_hover: Option<OnPick<bool>>,
}
/// `tile` gives the name for screen readers and the content of one tile.
pub fn radio_list(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    enabled: impl IntoIterator<Item = bool>,
    selected: Option<usize>,
    tile: impl Fn(usize) -> (SharedString, AnyElement) + 'static,
) -> RadioList {
    RadioList {
        id: id.into(),
        name: name.into(),
        enabled: enabled.into_iter().collect(),
        selected,
        tile: Rc::new(tile),
        end: None,
        side: px(0.0),
        table: false,
        scroll: UniformListScrollHandle::new(),
        on_pick: None,
        on_activate: None,
        on_hover: None,
    }
}
impl RadioList {
    /// Something behind the last tile.
    pub fn end(mut self, end: impl Fn() -> AnyElement + 'static) -> Self {
        self.end = Some(Rc::new(end));
        self
    }
    /// The space left and right of the tiles, for the scroll bar and the ring of the focus.
    pub fn side(mut self, side: Pixels) -> Self {
        self.side = side;
        self
    }
    /// Compact flush table rows with hairline dividers (V3 Market style).
    pub fn table(mut self) -> Self {
        self.table = true;
        self
    }
    /// Keeps the place of the list.
    pub fn scroll(mut self, handle: &UniformListScrollHandle) -> Self {
        self.scroll = handle.clone();
        self
    }
    /// Without it the whole list is disabled.
    pub fn on_pick(mut self, f: impl Fn(usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_pick = Some(Rc::new(f));
        self
    }
    /// Invoked on mouse click or Enter when distinct from arrow selection (e.g. pick offer & navigate to Dashboard).
    pub fn on_activate(mut self, f: impl Fn(usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_activate = Some(Rc::new(f));
        self
    }
    /// The mouse is on the list, or not any more. It comes with every move, so do nothing if it is not new.
    pub fn on_hover(mut self, f: impl Fn(bool, &mut Window, &mut App) + 'static) -> Self {
        self.on_hover = Some(Rc::new(f));
        self
    }
    fn row(&self, i: usize, focus: &Focus, here: bool) -> AnyElement {
        let row_h = if self.table { TABLE_ROW } else { ROW };
        let Some(enabled) = self.enabled.get(i) else {
            return div()
                .w_full()
                .h(row_h)
                .px(self.side)
                .children(self.end.as_ref().map(|end| end()))
                .into_any_element();
        };
        let (chosen, (name, content)) = (self.selected == Some(i), (self.tile)(i));
        let click_fn = self.on_activate.clone().or_else(|| self.on_pick.clone());
        if self.table {
            let tile = radio(i, name, chosen, here)
                .w_full()
                .flex()
                .flex_none()
                .items_center()
                .h(TABLE_ROW)
                .px(self.side)
                .border_b_1()
                .border_color(LINE.alpha(0.65))
                .when(chosen, |d| d.bg(PICKED))
                .when(!*enabled && !chosen, |d| d.opacity(0.62))
                .when(*enabled && !chosen, |d| d.hover(|s| s.bg(RAISED_2)))
                .aria_position_in_set(i + 1)
                .aria_size_of_set(self.enabled.len())
                .when_some(click_fn.filter(|_| *enabled), |d, pick| {
                    d.cursor_pointer().on_click(move |_, window, cx| pick(i, window, cx))
                })
                .when(self.ringed() == Some(i), |d| d.child(focus.ring(px(0.0), false)))
                .when(chosen, |d| {
                    d.child(div().absolute().left_0().top_0().bottom_0().w(px(2.0)).bg(ICE))
                })
                .child(content);
            return tile.into_any_element();
        }
        let row = div().h(ROW).px(self.side);
        let tile = large(radio(i, name, chosen, here), chosen, *enabled)
            .h(LARGE)
            .aria_position_in_set(i + 1)
            .aria_size_of_set(self.enabled.len())
            .when_some(click_fn.filter(|_| *enabled), |d, pick| {
                d.cursor_pointer().on_click(move |_, window, cx| pick(i, window, cx))
            })
            .when(self.ringed() == Some(i), |d| d.child(focus.ring(px(10.0), false)))
            .child(content);
        row.child(tile).into_any_element()
    }
    /// The ring is around the chosen tile, or around the first one that can be chosen.
    fn ringed(&self) -> Option<usize> {
        self.selected.or_else(|| self.enabled.iter().position(|e| *e))
    }
}
impl RenderOnce for RadioList {
    fn render(mut self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let focus = focus_of(&self.id, None, window, cx);
        self.on_pick = self.on_pick.take().filter(|_| self.enabled.contains(&true));
        // The chosen tile can be far away, and then it does not exist yet.
        if focus.came(window)
            && window.last_input_was_keyboard()
            && let Some(i) = self.ringed()
        {
            self.scroll.scroll_to_item(i, ScrollStrategy::Nearest);
        }
        let (scroll, handle) = (self.scroll.clone(), self.scroll.0.borrow().base_handle.clone());
        let ring = if self.table { px(0.0) } else { RING };
        let group = div()
            .id(self.id.clone())
            .role(Role::RadioGroup)
            .debug_selector(|| self.name.to_string())
            .aria_label(self.name.clone())
            .relative()
            .flex_1()
            .min_h_0()
            .mt(-ring);
        let group = match self.on_pick.clone() {
            Some(on_pick) => {
                let (enabled, selected, scroll) = (self.enabled.clone(), self.selected, scroll.clone());
                let pick: OnPick<usize> = Rc::new(move |i, window, cx| {
                    scroll.scroll_to_item(i, ScrollStrategy::Nearest);
                    on_pick(i, window, cx);
                });
                let base = arrows(group.track_focus(&focus.handle), &enabled, selected, pick);
                match (self.on_activate.clone(), selected) {
                    (Some(act), Some(i)) if self.enabled.get(i).copied().unwrap_or(false) => {
                        let mut both = KeyContext::default();
                        both.add(keys::CHOICE);
                        both.add(keys::MENU);
                        base.key_context(both)
                            .on_action(move |_: &Pick, window, cx| act(i, window, cx))
                    }
                    _ => base,
                }
            }
            None => group,
        };
        let on_hover = self.on_hover.take();
        let here = focus.handle.is_focused(window);
        let rows = self.enabled.len() + usize::from(self.end.is_some());
        let list = uniform_list("tiles", rows, move |range, _, _| {
            range.map(|i| self.row(i, &focus, here)).collect()
        })
        .track_scroll(&scroll)
        .size_full()
        .pt(ring);
        let edges = canvas(
            |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
            move |bounds, area, window, _| {
                paint_edges(&handle, bounds, window);
                if let Some(f) = on_hover {
                    watch_mouse(area, f, window);
                }
            },
        );
        group.child(list).child(edges.absolute().inset_0())
    }
}
/// `on_hover` of GPUI says nothing when the mouse leaves the window, and it ends with the first key.
fn watch_mouse(area: Hitbox, f: OnPick<bool>, window: &mut Window) {
    let left = f.clone();
    window.on_mouse_event(move |_: &MouseMoveEvent, phase, window, cx| {
        if phase.capture() {
            f(area.is_hovered(window), window, cx);
        }
    });
    window.on_mouse_event(move |_: &MouseExitEvent, phase, window, cx| {
        if phase.capture() {
            left(false, window, cx);
        }
    });
}
