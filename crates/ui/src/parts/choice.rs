//! One of several, yes or no, a little more or less.
use super::press::{Click, OnPick, Press, focus_of};
use crate::icon::Icon;
use crate::keys::{self, Down, First, Last, Up};
use crate::theme::*;
use gpui::{
    AnyElement, App, ClickEvent, ElementId, InteractiveElement, IntoElement, ParentElement, Pixels, RenderOnce, Role,
    SharedString, StatefulInteractiveElement, Styled, Toggled, Window, div, prelude::FluentBuilder, px,
};
use std::rc::Rc;

/// On or off. A change counts at once.
#[derive(IntoElement)]
pub struct Switch {
    id: ElementId,
    name: SharedString,
    on: bool,
    /// Beside the switch, also pressed with it.
    label: Option<SharedString>,
    on_change: Option<OnPick<bool>>,
}
pub fn switch(id: impl Into<ElementId>, name: impl Into<SharedString>, on: bool) -> Switch {
    Switch {
        id: id.into(),
        name: name.into(),
        on,
        label: None,
        on_change: None,
    }
}
impl Switch {
    /// Shows the name beside the switch.
    pub fn labeled(mut self) -> Self {
        self.label = Some(self.name.clone());
        self
    }
    /// Without it the switch is disabled.
    pub fn on_change(mut self, f: impl Fn(bool, &mut Window, &mut App) + 'static) -> Self {
        self.on_change = Some(Rc::new(f));
        self
    }
}
impl RenderOnce for Switch {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let (on, enabled) = (self.on, self.on_change.is_some());
        let (surface, edge, knob, left) = if on {
            (ICE, ICE, INK, 16.0)
        } else {
            (RAISED_2, EDGE, PAPER, 2.0)
        };
        let press = Press {
            id: self.id,
            name: self.name,
            role: Role::Switch,
            radius: px(9.0),
            focus: None,
            ring: false,
            on_click: self
                .on_change
                .map(|f| -> Click { Box::new(move |_, window, cx| f(!on, window, cx)) }),
        };
        // The edge is drawn inside of the 32 × 18 px, so the knob counts from there.
        let body = div()
            .relative()
            .flex_none()
            .w(px(32.0))
            .h(px(18.0))
            .rounded(px(9.0))
            .bg(surface)
            .border_1()
            .border_color(edge)
            .child(
                div()
                    .absolute()
                    .top(px(2.0))
                    .left(px(left))
                    .size(px(12.0))
                    .rounded_full()
                    .bg(knob),
            );
        press
            .build(window, cx)
            .aria_toggled(if on { Toggled::True } else { Toggled::False })
            .group(SWITCH)
            .flex()
            .flex_none()
            .items_center()
            .gap(px(9.0))
            .rounded(px(9.0))
            .text_color(SOFT)
            .when(!enabled, |d| d.opacity(0.5))
            .child(body.when(enabled && !on, |b| b.group_hover(SWITCH, |s| s.border_color(PAPER))))
            .children(self.label)
    }
}
const SWITCH: &str = "switch";

/// Tiles of which one is chosen, a few of them: `radio_list` is for many. The group is one stop for Tab, the arrows choose inside of it.
#[derive(IntoElement)]
pub struct RadioGroup {
    id: ElementId,
    name: SharedString,
    tiles: Vec<Tile>,
    selected: Option<usize>,
    shape: Shape,
    on_pick: Option<OnPick<usize>>,
}
#[derive(Clone, Copy, PartialEq)]
enum Shape {
    /// One below the other.
    Tiles,
    /// Short words in one frame.
    Segments,
}
struct Tile {
    name: SharedString,
    enabled: bool,
    content: AnyElement,
}
pub fn radio_group(id: impl Into<ElementId>, name: impl Into<SharedString>, selected: Option<usize>) -> RadioGroup {
    RadioGroup {
        id: id.into(),
        name: name.into(),
        tiles: vec![],
        selected,
        shape: Shape::Tiles,
        on_pick: None,
    }
}
impl RadioGroup {
    /// `name` says to a screen reader what the tile shows.
    pub fn tile(mut self, name: impl Into<SharedString>, enabled: bool, content: impl IntoElement) -> Self {
        self.tiles.push(Tile {
            name: name.into(),
            enabled,
            content: content.into_any_element(),
        });
        self
    }
    /// Short words side by side, all of the same width.
    pub fn segments<S: Into<SharedString>>(mut self, words: impl IntoIterator<Item = S>) -> Self {
        self.shape = Shape::Segments;
        for word in words {
            let word = word.into();
            self = self.tile(word.clone(), true, word);
        }
        self
    }
    /// Without it the whole group is disabled.
    pub fn on_pick(mut self, f: impl Fn(usize, &mut Window, &mut App) + 'static) -> Self {
        self.on_pick = Some(Rc::new(f));
        self
    }
}
/// The next enabled tile in one direction. Without a choice, it is the first one from that side.
fn step(enabled: &[bool], from: Option<usize>, forward: bool) -> Option<usize> {
    let mut before = 0..from.unwrap_or(enabled.len());
    let mut behind = from.map_or(0, |i| i + 1)..enabled.len();
    if forward {
        behind.find(|i| enabled[*i])
    } else {
        before.rfind(|i| enabled[*i])
    }
}
impl RenderOnce for RadioGroup {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let focus = focus_of(&self.id, None, window, cx);
        let enabled: Vec<bool> = self.tiles.iter().map(|t| t.enabled && self.on_pick.is_some()).collect();
        let usable = enabled.contains(&true);
        let here = focus.handle.is_focused(window);
        // The ring is around the chosen tile, or around the first one that can be chosen.
        let ringed = self.selected.or_else(|| enabled.iter().position(|e| *e));
        let (selected, shape) = (self.selected, self.shape);
        let tile = |(i, tile): (usize, Tile)| {
            let (chosen, enabled) = (selected == Some(i), enabled[i]);
            radio(i, tile.name, chosen, here)
                .map(|d| match shape {
                    Shape::Tiles => large(d, chosen, enabled),
                    Shape::Segments => segment(d, chosen),
                })
                .when_some(self.on_pick.clone().filter(|_| enabled), |d, pick| {
                    d.cursor_pointer().on_click(move |_, window, cx| pick(i, window, cx))
                })
                .when(ringed == Some(i), |d| {
                    let radius = match shape {
                        Shape::Tiles => 10.0,
                        Shape::Segments => 5.0,
                    };
                    d.child(focus.ring(px(radius), false))
                })
                .child(tile.content)
        };
        let tiles: Vec<_> = self.tiles.into_iter().enumerate().map(tile).collect();
        let group = div()
            .id(self.id)
            .role(Role::RadioGroup)
            .aria_label(self.name)
            .flex()
            .when(usable, |d| d.track_focus(&focus.handle))
            .map(|d| match shape {
                Shape::Tiles => d.flex_col().gap(px(6.0)),
                // As high as a text field, with the same edge.
                Shape::Segments => d
                    .gap(px(3.0))
                    .p(px(3.0))
                    .rounded(px(8.0))
                    .bg(CANVAS)
                    .border_1()
                    .border_color(EDGE),
            })
            .children(tiles);
        match self.on_pick.filter(|_| usable) {
            Some(on_pick) => arrows(group, &enabled, selected, on_pick),
            None => group,
        }
    }
}
type Element = gpui::Stateful<gpui::Div>;
/// What a tile is for a screen reader. `here`: its group has the focus, and only then the chosen tile stands for it.
pub(super) fn radio(i: usize, name: SharedString, chosen: bool, here: bool) -> Element {
    div()
        .id(i)
        .relative()
        .role(Role::RadioButton)
        .debug_selector(|| name.to_string())
        .aria_label(name.clone())
        .aria_toggled(if chosen { Toggled::True } else { Toggled::False })
        .when(chosen && here, |d| d.aria_active_descendant())
}
/// The arrows, Home and End choose another tile of the group that has the focus.
pub(super) fn arrows(group: Element, enabled: &[bool], selected: Option<usize>, on_pick: OnPick<usize>) -> Element {
    let go = |to: Option<usize>| {
        let on_pick = on_pick.clone();
        move |window: &mut Window, cx: &mut App| {
            if let Some(to) = to {
                on_pick(to, window, cx);
            }
        }
    };
    let (up, down) = (go(step(enabled, selected, false)), go(step(enabled, selected, true)));
    let (first, last) = (go(step(enabled, None, true)), go(step(enabled, None, false)));
    group
        .key_context(keys::CHOICE)
        .on_action(move |_: &Up, window, cx| up(window, cx))
        .on_action(move |_: &Down, window, cx| down(window, cx))
        .on_action(move |_: &First, window, cx| first(window, cx))
        .on_action(move |_: &Last, window, cx| last(window, cx))
}
pub(super) const LARGE: Pixels = px(58.0);
pub(super) fn large(tile: Element, chosen: bool, enabled: bool) -> Element {
    tile.flex()
        .flex_none()
        .items_center()
        .min_h(LARGE)
        .px(px(14.0))
        .py(px(7.0))
        .rounded(px(10.0))
        .border_1()
        .bg(if chosen { PICKED } else { RAISED })
        .border_color(if chosen { ICE } else { LINE })
        .when(!enabled && !chosen, |d| d.opacity(0.62))
        .when(enabled && !chosen, |d| d.hover(|s| s.bg(hex(0x14223d)).border_color(EDGE)))
}
fn segment(tile: Element, chosen: bool) -> Element {
    tile.flex_1()
        .flex()
        .justify_center()
        .whitespace_nowrap()
        .px(px(6.0))
        .py(px(3.0))
        .rounded(px(5.0))
        .border_1()
        .border_color(CLEAR)
        .map(|d| {
            if chosen {
                d.bg(ICE.alpha(0.12)).border_color(ICE.alpha(0.35)).text_color(ICE).strong()
            } else {
                d.text_color(SOFT).hover(|s| s.text_color(PAPER))
            }
        })
}

/// A value between a minus and a plus button.
#[derive(IntoElement)]
pub struct Stepper {
    id: ElementId,
    name: SharedString,
    value: SharedString,
    unit: SharedString,
    foot: Option<SharedString>,
    tile: bool,
    less: (SharedString, Option<Click>),
    more: (SharedString, Option<Click>),
}
/// A tile with a large value. [`Stepper::small`] makes the short form of it for a sheet.
pub fn stepper(id: impl Into<ElementId>, name: impl Into<SharedString>, value: impl Into<SharedString>) -> Stepper {
    Stepper {
        id: id.into(),
        name: name.into(),
        value: value.into(),
        unit: "".into(),
        foot: None,
        tile: true,
        less: ("Less".into(), None),
        more: ("More".into(), None),
    }
}
impl Stepper {
    /// "min", behind the value.
    pub fn unit(mut self, unit: impl Into<SharedString>) -> Self {
        self.unit = unit.into();
        self
    }
    /// What the value means in money.
    pub fn foot(mut self, foot: impl Into<SharedString>) -> Self {
        self.foot = Some(foot.into());
        self
    }
    /// Only the buttons and the value between them.
    pub fn small(mut self) -> Self {
        self.tile = false;
        self
    }
    /// `name` for screen readers: "Stop earlier". Without `f`, the value is at its end.
    pub fn less<F: Fn(&ClickEvent, &mut Window, &mut App) + 'static>(
        mut self,
        name: impl Into<SharedString>,
        f: Option<F>,
    ) -> Self {
        self.less = (name.into(), f.map(|f| Box::new(f) as Click));
        self
    }
    pub fn more<F: Fn(&ClickEvent, &mut Window, &mut App) + 'static>(
        mut self,
        name: impl Into<SharedString>,
        f: Option<F>,
    ) -> Self {
        self.more = (name.into(), f.map(|f| Box::new(f) as Click));
        self
    }
}
fn step_button(
    id: ElementId,
    icon: Icon,
    (name, on_click): (SharedString, Option<Click>),
    window: &mut Window,
    cx: &mut App,
) -> impl IntoElement + use<> {
    let enabled = on_click.is_some();
    let press = Press {
        id,
        name,
        role: Role::Button,
        radius: px(8.0),
        focus: None,
        ring: false,
        on_click,
    };
    press
        .build(window, cx)
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .size(px(36.0))
        .rounded(px(8.0))
        .bg(RAISED_2)
        .map(|d| {
            if enabled {
                d.hover(|s| s.bg(RAISED_HOVER)).active(|s| s.top(px(1.0)))
            } else {
                d.opacity(0.4)
            }
        })
        .child(crate::icon::icon(icon, 14.0, PAPER))
}
impl RenderOnce for Stepper {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let spoken = format!("{} {}", self.value, self.unit);
        // With the name of the stepper: two of them on one page must not share the focus.
        let id = |button: &'static str| ElementId::from((self.id.clone(), button));
        let less = step_button(id("less"), Icon::Minus, self.less, window, cx);
        let more = step_button(id("more"), Icon::Plus, self.more, window, cx);
        let base = div()
            .id(self.id)
            .role(Role::Group)
            .aria_label(self.name.clone())
            .aria_value(spoken)
            .when_some(self.foot.clone(), |d, foot| d.aria_description(foot));
        if !self.tile {
            let value = div()
                .w(px(84.0))
                .flex()
                .justify_center()
                .strong()
                .text_size(px(20.0))
                .line_height(px(26.0));
            return base
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(less)
                .child(value.child(self.value))
                .child(more);
        }
        let value = div()
            .flex_none()
            .h(px(47.0))
            .display(56.0)
            .text_color(PAPER)
            .child(self.value);
        let unit = div()
            .flex_none()
            .self_end()
            .text_size(px(14.0))
            .line_height(px(14.0))
            .text_color(SOFT)
            .child(self.unit);
        let line = div()
            .flex()
            .items_center()
            .my(px(9.0))
            .child(value)
            // Gets smaller first when the tile is narrow.
            .child(div().w(px(8.0)))
            .child(unit)
            .child(div().flex_1())
            .child(less)
            .child(div().flex_none().w(px(6.0)))
            .child(more);
        base.bg(RAISED)
            .border_1()
            .border_color(LINE)
            .rounded(px(10.0))
            .pt(px(13.0))
            .pr(px(14.0))
            .pb(px(12.0))
            .pl(px(16.0))
            .text_color(SOFT)
            .child(div().one_line().child(self.name))
            .child(line)
            .children(self.foot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrows_skip_what_cannot_be_chosen() {
        let tiles = [false, true, false, true];
        assert_eq!(step(&tiles, Some(1), true), Some(3));
        assert_eq!(step(&tiles, Some(3), true), None);
        assert_eq!(step(&tiles, Some(3), false), Some(1));
        assert_eq!((step(&tiles, None, true), step(&tiles, None, false)), (Some(1), Some(3)));
        assert_eq!(step(&[], None, true), None);
    }
}
