//! Five minutes in sixty places: columns for the speed, a curve for everything else.
use super::{overlay::bubble, press::focus_of, progress::paint_line};
use crate::keys::{self, Cancel, Down, First, Last, Up};
use crate::theme::*;
use gpui::{
    AnyElement, App, Bounds, Context, Corners, Div, ElementId, Entity, InteractiveElement, IntoElement, MouseMoveEvent,
    ParentElement, PathBuilder, Pixels, Point, RenderOnce, Rgba, Role, SharedString, Stateful, StatefulInteractiveElement,
    Styled, TextAlign, Window, canvas, div, fill, point, prelude::FluentBuilder, px, size,
};
use icepick_model::Samples;
use std::{cell::Cell, rc::Rc};

/// The number of places. Fewer values stand on the right: the newest is always last.
const PLACES: usize = Samples::MAX;
const LINE_COLOR: Rgba = hex(0x4fc9ec);

/// The value under the mouse or under the arrow keys.
#[derive(Default)]
pub struct Reading {
    at: Option<usize>,
}
/// Where the values of one chart are drawn.
type Plot = Rc<Cell<Bounds<Pixels>>>;
impl Reading {
    fn set(&mut self, at: Option<usize>, cx: &mut Context<Self>) {
        if self.at != at {
            self.at = at;
            cx.notify();
        }
    }
    /// The arrows start at the last value.
    fn go(&mut self, last: Option<usize>, to: fn(usize) -> usize, cx: &mut Context<Self>) {
        self.set(last.map(|last| self.at.map_or(last, |at| to(at).min(last))), cx);
    }
}
/// For tiles that show the same moment: give it to each of them.
pub fn reading(id: impl Into<ElementId>, window: &mut Window, cx: &mut App) -> Entity<Reading> {
    window.use_keyed_state(ElementId::from((id.into(), "reading")), cx, |_, _| Reading::default())
}
fn plot(id: &ElementId, window: &mut Window, cx: &mut App) -> Plot {
    let plot = window.use_keyed_state(ElementId::from((id.clone(), "plot")), cx, |_, _| Plot::default());
    plot.read(cx).clone()
}
/// The mouse chooses a value. `place` maps 0..=1 across the plot to a slot index, offset by `first`.
fn with_mouse(
    area: Stateful<Div>,
    state: &Entity<Reading>,
    plot: Plot,
    first: usize,
    place: impl Fn(f32) -> usize + 'static,
    window: &Window,
) -> Stateful<Div> {
    area.on_mouse_move(window.listener_for(state, move |r, e: &MouseMoveEvent, _, cx| {
        let plot = plot.get();
        let x = (e.position.x - plot.left()) / plot.size.width.max(px(1.0));
        r.set(
            (0.0..=1.0).contains(&x).then(|| place(x)).and_then(|p| p.checked_sub(first)),
            cx,
        );
    }))
    .on_hover({
        let state = state.clone();
        move |inside, _, cx| {
            if !inside {
                state.update(cx, |r, cx| r.set(None, cx));
            }
        }
    })
}
fn column_at(x: f32) -> usize {
    ((x * PLACES as f32) as usize).min(PLACES - 1)
}
fn bucket_at(x: f32, slots: usize) -> usize {
    let slots = slots.max(1);
    ((x * slots as f32) as usize).min(slots - 1)
}
fn point_at(x: f32) -> usize {
    (x * (PLACES - 1) as f32).round() as usize
}

/// Always the same scale, so that slow and fast answers stay comparable. `heights` are parts of it, from 0 to 1.
pub fn columns(id: impl Into<ElementId>, name: impl Into<SharedString>, heights: &[f32]) -> Columns {
    let slice = &heights[heights.len().saturating_sub(PLACES)..];
    columns_sparse(id, name, &slice.iter().copied().map(Some).collect::<Vec<_>>())
}
/// Like [`columns`], preserving `None` gaps so missing samples before session start or during disconnects draw gaps instead of 0.
pub fn columns_sparse(id: impl Into<ElementId>, name: impl Into<SharedString>, heights: &[Option<f32>]) -> Columns {
    Columns {
        id: id.into(),
        name: name.into(),
        heights: heights[heights.len().saturating_sub(PLACES)..].to_vec(),
        lines: vec![],
        ends: Default::default(),
        empty: "".into(),
        live: false,
        buckets: None,
        bar_color: LINE_COLOR,
        active_color: PAPER,
        line_style: false,
        tip: Box::new(|_| None),
    }
}
#[derive(IntoElement)]
pub struct Columns {
    id: ElementId,
    name: SharedString,
    heights: Vec<Option<f32>>,
    lines: Vec<(f32, SharedString)>,
    ends: [SharedString; 2],
    empty: SharedString,
    live: bool,
    /// Opt-in bucket spacing mode: fills plot width with `heights.len()` slots. Non-empty vec renders per-bucket bottom labels.
    buckets: Option<Vec<SharedString>>,
    bar_color: Rgba,
    active_color: Rgba,
    line_style: bool,
    tip: Box<dyn Fn(usize) -> Option<SharedString>>,
}
impl Columns {
    /// Height from 0 to 1, and the number beside it.
    pub fn lines(mut self, lines: impl IntoIterator<Item = (f32, SharedString)>) -> Self {
        self.lines = lines.into_iter().collect();
        self
    }
    /// Below the first and below the last column.
    pub fn ends(mut self, from: impl Into<SharedString>, to: impl Into<SharedString>) -> Self {
        self.ends = [from.into(), to.into()];
        self
    }
    /// Shown when there is no column at all.
    pub fn empty(mut self, text: impl Into<SharedString>) -> Self {
        self.empty = text.into();
        self
    }
    /// The last column is happening now: it is highlighted.
    pub fn live(mut self, live: bool) -> Self {
        self.live = live;
        self
    }
    /// Custom bar and highlight colors (e.g. V3 indigo bars with cyan highlight on Stats).
    pub fn colors(mut self, bar: Rgba, active: Rgba) -> Self {
        self.bar_color = bar;
        self.active_color = active;
        self
    }
    /// Renders a smooth cyan telemetry polyline with translucent area fill (V3 Ready chart).
    pub fn line_style(mut self) -> Self {
        self.line_style = true;
        self
    }
    /// Opt-in bucket mode filling the plot width with `heights.len()` slots.
    /// Pass per-bucket bottom labels (up to 7) or an empty `Vec` to draw `ends(from, to)`.
    pub fn buckets(mut self, labels: Vec<SharedString>) -> Self {
        self.buckets = Some(labels);
        self
    }
    /// What the bubble says about a value. `None`: nothing is known about it.
    pub fn tip(mut self, tip: impl Fn(usize) -> Option<SharedString> + 'static) -> Self {
        self.tip = Box::new(tip);
        self
    }
}
/// Space for the numbers on the left, for the words below, and for a line above.
const LEFT: Pixels = px(42.0);
const FOOT: Pixels = px(20.0);
const HEAD: Pixels = px(6.0);

impl RenderOnce for Columns {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let state = reading(self.id.clone(), window, cx);
        let focus = focus_of(&self.id, None, window, cx);
        let _blur = {
            let handle = focus.handle.clone();
            let reading = state.clone();
            window.use_keyed_state(ElementId::from((self.id.clone(), "blur")), cx, move |window, cx| {
                cx.on_blur(&handle, window, move |_, _, cx| {
                    reading.update(cx, |r, cx| r.set(None, cx));
                })
            })
        };
        let (at, plot, count) = (state.read(cx).at, plot(&self.id, window, cx), self.heights.len());
        let bucket_mode = self.buckets.is_some();
        let (slots, first) = if bucket_mode {
            (count.max(1), 0)
        } else {
            (PLACES, PLACES - count.min(PLACES))
        };
        let at = at.filter(|i| *i < count);
        let tip = at.and_then(|i| (self.tip)(i));
        let bubble = tip.clone().map(|text| {
            let plot = plot.get();
            let place = plot.size.width * (((first + at.unwrap_or(0)) as f32 + 0.5) / slots as f32);
            let total_w = LEFT + plot.size.width;
            let middle = if bucket_mode {
                let half = px((text.len() as f32 * 3.5 + 14.0).clamp(48.0, f32::from(total_w / 2.0).max(48.0)));
                let min_x = half.min(total_w / 2.0);
                let max_x = (total_w - half).max(min_x);
                (LEFT + place).clamp(min_x, max_x)
            } else {
                (LEFT + place).clamp(LEFT + px(60.0), LEFT + plot.size.width - px(74.0))
            };
            const ROOM: Pixels = px(240.0);
            div()
                .absolute()
                .bottom(px(-6.0))
                .left(middle - ROOM / 2.0)
                .w(ROOM)
                .flex()
                .justify_center()
                .child(bubble().child(text))
        });
        let last = count.checked_sub(1);
        let leave = window.listener_for(&state, |r, _: &Cancel, _, cx| {
            if r.at.is_none() {
                cx.propagate();
            }
            r.set(None, cx);
        });
        let area = div()
            .id(self.id)
            .role(Role::Image)
            .aria_label(self.name)
            .when_some(tip, |d, tip| d.aria_value(tip))
            .track_focus(&focus.handle)
            .key_context(keys::CHOICE)
            .on_action(window.listener_for(&state, move |r, _: &Up, _, cx| r.go(last, |at| at.saturating_sub(1), cx)))
            .on_action(window.listener_for(&state, move |r, _: &Down, _, cx| r.go(last, |at| at + 1, cx)))
            .on_action(window.listener_for(&state, move |r, _: &First, _, cx| r.set(last.map(|_| 0), cx)))
            .on_action(window.listener_for(&state, move |r, _: &Last, _, cx| r.set(last, cx)))
            .on_action(leave)
            .relative()
            .flex_1()
            .min_h_0()
            .rounded(px(4.0));
        let picture = Picture {
            heights: self.heights,
            lines: self.lines,
            ends: self.ends,
            empty: self.empty,
            live: self.live,
            buckets: self.buckets,
            bar_color: self.bar_color,
            active_color: self.active_color,
            line_style: self.line_style,
            at,
        };
        let mouse_place = move |x: f32| {
            if bucket_mode { bucket_at(x, slots) } else { column_at(x) }
        };
        with_mouse(area, &state, plot.clone(), first, mouse_place, window)
            .child(
                canvas(
                    move |b, _, _| {
                        let area = Bounds::from_corners(b.origin + point(LEFT, HEAD), b.bottom_right() - point(px(0.0), FOOT));
                        plot.set(area);
                        area
                    },
                    move |_, plot, window, cx| picture.paint(plot, window, cx),
                )
                .size_full(),
            )
            .child(focus.ring(px(4.0), false))
            .children(bubble)
    }
}
struct Picture {
    heights: Vec<Option<f32>>,
    lines: Vec<(f32, SharedString)>,
    ends: [SharedString; 2],
    empty: SharedString,
    live: bool,
    buckets: Option<Vec<SharedString>>,
    bar_color: Rgba,
    active_color: Rgba,
    line_style: bool,
    at: Option<usize>,
}
impl Picture {
    fn paint(self, plot: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
        let y = |v: f32| plot.bottom() - plot.size.height * v.clamp(0.0, 1.0);
        for (height, number) in self.lines {
            let color = if height > 0.0 { LINE } else { EDGE };
            paint_line(point(plot.left(), y(height)), plot.size.width, color, window);
            small_text(
                number,
                point(plot.left() - px(8.0), y(height) + px(4.0)),
                TextAlign::Right,
                11.0,
                window,
                cx,
            );
        }
        let count = self.heights.len();
        let bucket_mode = self.buckets.is_some();
        let (slots, first) = if bucket_mode {
            (count.max(1), 0)
        } else {
            (PLACES, PLACES - count.min(PLACES))
        };
        let pitch = plot.size.width / slots as f32;
        let has_activity = self.heights.iter().flatten().any(|h| *h > 0.0);
        if self.line_style && has_activity {
            let x_of = |i: usize| plot.left() + pitch * ((first + i) as f32 + 0.5);
            for piece in pieces(&self.heights) {
                let points: Vec<Point<Pixels>> = piece.into_iter().map(|(i, h)| point(x_of(i), y(h))).collect();
                if points.len() == 1 {
                    let dot = Bounds::centered_at(points[0], size(px(4.0), px(4.0)));
                    window.paint_quad(fill(dot, ICE).corner_radii(px(2.0)));
                } else if points.len() >= 2 {
                    let mut area = PathBuilder::fill();
                    let mut poly = points.clone();
                    poly.push(point(points.last().unwrap_or(&plot.origin).x, plot.bottom()));
                    poly.push(point(points.first().unwrap_or(&plot.origin).x, plot.bottom()));
                    area.add_polygon(&poly, true);
                    let mut stroke = PathBuilder::stroke(px(2.0));
                    stroke.add_polygon(&points, false);
                    if let Ok(area) = area.build() {
                        window.paint_path(area, ICE.alpha(0.16));
                    }
                    if let Ok(stroke) = stroke.build() {
                        window.paint_path(stroke, ICE);
                    }
                }
            }
            if let Some(i) = self.at
                && let Some(Some(h)) = self.heights.get(i)
            {
                let p = point(x_of(i), y(*h));
                let vline = Bounds::new(point(p.x, plot.top()), size(px(1.0), plot.size.height));
                window.paint_quad(fill(vline, PAPER.alpha(0.45)));
                let dot = Bounds::centered_at(p, size(px(8.0), px(8.0)));
                window.paint_quad(fill(dot, PAPER).corner_radii(px(4.0)));
            } else if self.live
                && let Some(Some(h)) = self.heights.last()
            {
                let last = point(x_of(count - 1), y(*h));
                let halo = Bounds::centered_at(last, size(px(12.0), px(12.0)));
                window.paint_quad(fill(halo, ICE.alpha(0.28)).corner_radii(px(6.0)));
                let dot = Bounds::centered_at(last, size(px(6.5), px(6.5)));
                window.paint_quad(fill(dot, ICE).corner_radii(px(3.25)));
            }
        } else {
            let width = if bucket_mode && slots <= 10 {
                px(36.0).min(pitch * 0.62).max(px(2.0))
            } else {
                (pitch - px(2.0)).max(px(2.0))
            };
            let inset = if bucket_mode { (pitch - width) / 2.0 } else { px(1.0) };
            for (i, height) in self
                .heights
                .iter()
                .enumerate()
                .filter_map(|(i, h)| (*h).filter(|v| *v > 0.0).map(|v| (i, v)))
            {
                let bright = self.at == Some(i) || self.live && i + 1 == count;
                let top_left = point(plot.left() + pitch * (first + i) as f32 + inset, y(height));
                let column = Bounds::from_corners(top_left, point(top_left.x + width, plot.bottom()));
                let round = px(3.0).min(width / 2.0);
                let corners = Corners {
                    top_left: round,
                    top_right: round,
                    ..Corners::default()
                };
                window.paint_quad(fill(column, if bright { self.active_color } else { self.bar_color }).corner_radii(corners));
            }
        }
        let foot = plot.bottom() + FOOT - px(3.0);
        if let Some(labels) = self.buckets.filter(|l| !l.is_empty()) {
            for (i, label) in labels.into_iter().take(slots).enumerate() {
                let cx_pos = plot.left() + pitch * (i as f32 + 0.5);
                small_text(label, point(cx_pos, foot), TextAlign::Center, 11.0, window, cx);
            }
        } else {
            let [from, to] = self.ends;
            small_text(from, point(plot.left(), foot), TextAlign::Left, 11.0, window, cx);
            small_text(to, point(plot.right(), foot), TextAlign::Right, 11.0, window, cx);
        }
        if !has_activity {
            small_text(
                self.empty,
                point(plot.center().x, y(0.417) + px(4.0)),
                TextAlign::Center,
                13.0,
                window,
                cx,
            );
        }
    }
}
/// `at` is the baseline: its start, its middle or its end.
fn small_text(text: SharedString, at: Point<Pixels>, align: TextAlign, size: f32, window: &mut Window, cx: &mut App) {
    if text.is_empty() {
        return;
    }
    let mut run = window.text_style().to_run(text.len());
    run.color = FOG.into();
    let line = window.text_system().shape_line(text, px(size), &[run], None);
    let x = match align {
        TextAlign::Left => at.x,
        TextAlign::Center => at.x - line.width() / 2.0,
        TextAlign::Right => at.x - line.width(),
    };
    // A line of the height of its letters has its baseline at the ascent.
    let origin = point(x, at.y - line.ascent);
    line.paint(origin, line.ascent + line.descent, TextAlign::Left, None, window, cx)
        .ok();
}

/// A tile: what is measured, its value now, and the curve of the last five minutes.
pub fn stat(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    value: impl Into<SharedString>,
    unit: impl Into<SharedString>,
) -> Stat {
    Stat {
        id: id.into(),
        name: name.into(),
        value: value.into(),
        unit: unit.into(),
        heights: vec![],
        foot: "".into(),
        read: Box::new(|_| None),
        reading: None,
    }
}
#[derive(IntoElement)]
pub struct Stat {
    id: ElementId,
    name: SharedString,
    value: SharedString,
    unit: SharedString,
    heights: Vec<Option<f32>>,
    foot: SharedString,
    read: Box<dyn Fn(usize) -> Option<(SharedString, SharedString)>>,
    reading: Option<Entity<Reading>>,
}
impl Stat {
    /// Parts of the scale, from 0 to 1, with a hole where nothing was reported. Empty if the machine never reports it.
    pub fn curve(mut self, heights: &[Option<f32>]) -> Self {
        self.heights = heights[heights.len().saturating_sub(PLACES)..].to_vec();
        self
    }
    /// The value at one moment, and how long ago it was.
    pub fn read(mut self, read: impl Fn(usize) -> Option<(SharedString, SharedString)> + 'static) -> Self {
        self.read = Box::new(read);
        self
    }
    /// Shows the moment that the mouse chooses in any tile with the same [`reading`].
    pub fn together(mut self, reading: &Entity<Reading>) -> Self {
        self.reading = Some(reading.clone());
        self
    }
    /// The limit, or what else there is to know.
    pub fn foot(mut self, foot: impl Into<SharedString>) -> Self {
        self.foot = foot.into();
        self
    }
}
impl RenderOnce for Stat {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let state = self.reading.unwrap_or_else(|| reading(self.id.clone(), window, cx));
        let (count, plot) = (self.heights.len(), plot(&self.id, window, cx));
        let at = state.read(cx).at.filter(|i| i + 1 < count);
        let (value, ago) = at.and_then(|i| (self.read)(i)).unwrap_or((self.value, "".into()));
        let drawn = plot.clone();
        let curve = canvas(
            move |b, _, _| {
                drawn.set(b);
                b
            },
            move |_, b, window, _| paint_curve(&self.heights, at, b, window),
        );
        let area = div().id("curve").w_full().h(px(44.0)).child(curve.size_full());
        let unit_sep = if self.unit == "%" { "" } else { " " };
        let unit_gap = if self.unit == "%" { px(2.0) } else { px(5.0) };
        div()
            .id(self.id)
            .role(Role::Group)
            .aria_label(format!("{}: {value}{unit_sep}{}", self.name, self.unit))
            .min_w_0()
            .bg(RAISED)
            .border_1()
            .border_color(LINE)
            .rounded(px(10.0))
            .px(px(16.0))
            .py(px(12.0))
            .text_color(SOFT)
            .child(two_ends(self.name, div().text_color(FOG).child(ago)))
            .child(
                div()
                    .flex()
                    .items_end()
                    .gap(unit_gap)
                    .mt(px(8.0))
                    .mb(px(12.25))
                    .h(px(34.0))
                    .child(div().h(px(34.0)).display(44.0).text_color(PAPER).child(value))
                    // On the line of the number.
                    .child(div().mb(px(-4.5)).text_size(px(14.0)).line_height(px(16.0)).child(self.unit)),
            )
            .child(with_mouse(area, &state, plot, PLACES - count.min(PLACES), point_at, window))
            .child(
                div()
                    .mt(px(7.0))
                    .text_size(px(12.0))
                    .line_height(px(17.0))
                    .text_color(FOG)
                    .one_line()
                    .child(self.foot),
            )
    }
}
fn two_ends(left: SharedString, right: impl IntoElement) -> AnyElement {
    div().flex().justify_between().child(left).child(right).into_any_element()
}
fn paint_curve(heights: &[Option<f32>], at: Option<usize>, area: Bounds<Pixels>, window: &mut Window) {
    let (first, space) = (PLACES - heights.len(), px(2.0));
    let x = |i: usize| area.left() + area.size.width * ((first + i) as f32 / (PLACES - 1) as f32);
    let y = |v: f32| area.bottom() - space - (area.size.height - space * 2.0) * v.clamp(0.0, 1.0);
    for piece in pieces(heights) {
        let points: Vec<_> = piece.into_iter().map(|(i, v)| point(x(i), y(v))).collect();
        paint_piece(&points, area.bottom(), window);
    }
    if let Some(i) = at {
        let line = Bounds::new(point(x(i), area.top()), size(px(1.0), area.size.height));
        window.paint_quad(fill(line, PAPER));
    }
}
/// The values between the holes, each one with its place.
fn pieces(heights: &[Option<f32>]) -> Vec<Vec<(usize, f32)>> {
    let known: Vec<_> = heights.iter().enumerate().filter_map(|(i, h)| h.map(|h| (i, h))).collect();
    known.chunk_by(|a, b| a.0 + 1 == b.0).map(<[_]>::to_vec).collect()
}
fn paint_piece(points: &[Point<Pixels>], bottom: Pixels, window: &mut Window) {
    const WIDTH: Pixels = px(1.8);
    let (Some(start), Some(end)) = (points.first(), points.last()) else {
        return;
    };
    if points.len() == 1 {
        let dot = Bounds::centered_at(*start, size(WIDTH, WIDTH));
        window.paint_quad(fill(dot, LINE_COLOR));
        return;
    }
    let mut surface = PathBuilder::fill();
    let feet = [point(end.x, bottom), point(start.x, bottom)];
    surface.add_polygon(&[points, &feet].concat(), true);
    let mut line = PathBuilder::stroke(WIDTH);
    line.add_polygon(points, false);
    if let (Ok(surface), Ok(line)) = (surface.build(), line.build()) {
        window.paint_path(surface, ICE.alpha(0.133));
        window.paint_path(line, LINE_COLOR);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mouse_finds_the_value_below_it() {
        assert_eq!(
            (column_at(0.0), column_at(0.0168), column_at(0.999), column_at(1.0)),
            (0, 1, 59, 59)
        );
        assert_eq!(
            (bucket_at(0.0, 7), bucket_at(0.5, 7), bucket_at(0.999, 7), bucket_at(1.0, 7)),
            (0, 3, 6, 6)
        );
        assert_eq!((point_at(0.0), point_at(0.5), point_at(1.0)), (0, 30, 59));
    }
    #[test]
    fn a_curve_has_a_hole_where_nothing_was_reported() {
        let all = [None, Some(0.1), Some(0.2), None, None, Some(0.3)];
        assert_eq!(pieces(&all), [vec![(1, 0.1), (2, 0.2)], vec![(5, 0.3)]]);
        assert!(pieces(&[None, None]).is_empty());
    }
}
