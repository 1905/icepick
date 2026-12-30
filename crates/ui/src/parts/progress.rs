//! What shows that something goes on: bars, steps, the letters of the state. If it moves, the app is in between two states.
use super::words::words;
use crate::icon::{Icon, icon};
use crate::theme::*;
use gpui::{
    Animation, AnimationExt, AnyElement, App, Div, ElementId, InteractiveElement, IntoElement, ParentElement, PathBuilder,
    Pixels, RenderOnce, Rgba, Role, SharedString, StatefulInteractiveElement, Styled, TextRun, Window, canvas, div, ease_in_out,
    fill, font, linear_color_stop, linear_gradient, point, prelude::FluentBuilder, px, relative, size,
};
use icepick_view::Text;
use std::time::{Duration, Instant};

/// Starts together with everything else that repeats, and never draws more than 30 frames a second.
fn repeat(ms: u64) -> Animation {
    Animation::new(Duration::from_millis(ms)).repeat_synced().with_max_fps(30.0)
}
fn once(ms: u64) -> Animation {
    Animation::new(Duration::from_millis(ms))
        .with_max_fps(30.0)
        .with_easing(|t| 1.0 - (1.0 - t) * (1.0 - t))
}

/// The thin bar under the money, 4 px high.
pub fn gauge(id: impl Into<ElementId>, name: impl Into<SharedString>) -> Bar {
    Bar {
        id: id.into(),
        name: name.into(),
        height: px(4.0),
        value: None,
        color: ICE,
        running: false,
    }
}
/// The bar of a download, 8 px high.
pub fn track(id: impl Into<ElementId>, name: impl Into<SharedString>) -> Bar {
    Bar {
        height: px(8.0),
        color: PRISM,
        ..gauge(id, name)
    }
}
/// Without a value nobody knows how long it takes: a piece runs from side to side.
#[derive(IntoElement)]
pub struct Bar {
    id: ElementId,
    name: SharedString,
    height: Pixels,
    value: Option<f32>,
    color: Rgba,
    running: bool,
}
impl Bar {
    /// From 0 to 1.
    pub fn value(mut self, value: f32) -> Self {
        self.value = Some(value.clamp(0.0, 1.0));
        self
    }
    pub fn color(mut self, color: Rgba) -> Self {
        self.color = color;
        self
    }
    /// A light runs over the bar, and a new value is reached slowly.
    pub fn running(mut self, running: bool) -> Self {
        self.running = running;
        self
    }
    fn filled(&self, moves: bool) -> AnyElement {
        const FREE: f32 = 0.34;
        let piece = |width: f32| {
            div()
                .relative()
                .h_full()
                .w(relative(width))
                .rounded(self.height / 2.0)
                .bg(self.color)
        };
        match self.value {
            Some(value) if moves => piece(value).overflow_hidden().child(shine()).into_any_element(),
            Some(value) => piece(value).into_any_element(),
            None if moves => piece(FREE)
                .with_animation("free", repeat(1700).with_easing(ease_in_out), |bar, t| {
                    bar.left(relative(FREE * (-0.92 + 3.78 * t)))
                })
                .into_any_element(),
            None => piece(FREE).left(relative(0.33)).into_any_element(),
        }
    }
}
/// The end of a bar on its way to a new value. It arrives after a second, when the next one comes.
#[derive(Clone, Copy)]
struct Way {
    from: f32,
    to: f32,
    since: Instant,
}
impl Way {
    fn at(self, now: Instant) -> f32 {
        self.from + (self.to - self.from) * (now - self.since).as_secs_f32().min(1.0)
    }
}
fn on_its_way(id: &ElementId, value: f32, window: &mut Window, cx: &mut App) -> f32 {
    let now = cx.background_executor().now();
    let start = Way {
        from: value,
        to: value,
        since: now,
    };
    let way = window.use_keyed_state(ElementId::from((id.clone(), "way")), cx, |_, _| start);
    let (at, to) = (way.read(cx).at(now), way.read(cx).to);
    if to != value {
        way.update(cx, |way, _| *way = Way { from: at, ..start });
    }
    at
}
fn shine() -> impl IntoElement {
    let white = |alpha: f32, at: f32| linear_color_stop(hex(0xffffff).alpha(alpha), at);
    let half = |from: f32, to: f32| {
        div()
            .h_full()
            .w(relative(0.5))
            .bg(linear_gradient(90.0, white(from, 0.0), white(to, 1.0)))
    };
    div()
        .absolute()
        .top_0()
        .h_full()
        .w(relative(0.45))
        .flex()
        .child(half(0.0, 0.7))
        .child(half(0.7, 0.0))
        .with_animation("shine", repeat(1600).with_easing(ease_in_out), |light, t| {
            light.left(relative(0.45 * (-1.1 + 4.4 * t)))
        })
}
impl RenderOnce for Bar {
    fn render(mut self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let known = self.value;
        let moves = window.is_visible() && !cx.reduce_motion() && (self.running || known.is_none());
        if moves {
            self.value = known.map(|value| on_its_way(&self.id, value, window, cx));
        }
        let filled = self.filled(moves);
        div()
            .id(self.id)
            .role(Role::ProgressIndicator)
            .aria_label(self.name)
            .when_some(known, |d, v| {
                d.aria_numeric_value(f64::from(v * 100.0))
                    .aria_min_numeric_value(0.0)
                    .aria_max_numeric_value(100.0)
            })
            .w_full()
            .h(self.height)
            .rounded(self.height / 2.0)
            .bg(LINE)
            .overflow_hidden()
            .child(filled)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepState {
    Done,
    /// Done a moment ago: the check draws itself, the row lights up once.
    JustDone,
    /// `moving`: a ring turns. Otherwise an arrow stands still.
    Now {
        moving: bool,
    },
    Wait,
}
impl StepState {
    const fn spoken(self) -> &'static str {
        match self {
            StepState::Done | StepState::JustDone => "done",
            StepState::Now { .. } => "running",
            StepState::Wait => "not started",
        }
    }
}
/// 13 px: ring, check, arrow or circle.
pub fn step_mark(state: StepState) -> AnyElement {
    match state {
        StepState::Done => icon(Icon::Check, 13.0, PRISM).into_any_element(),
        StepState::JustDone => drawn_check().into_any_element(),
        StepState::Now { moving: true } => icon(Icon::Ring, 13.0, PRISM).into_any_element(),
        StepState::Now { moving: false } => icon(Icon::Now, 13.0, PRISM).into_any_element(),
        StepState::Wait => icon(Icon::Wait, 13.0, FOG).into_any_element(),
    }
}
/// The check appears as if somebody draws it.
fn drawn_check() -> impl IntoElement {
    div().flex_none().size(px(13.0)).with_animation("check", once(450), |d, t| {
        d.child(
            canvas(
                |_, _, _| (),
                move |bounds, _, window, _| {
                    let unit = bounds.size.width / 14.0;
                    let at = |[x, y]: [f32; 2]| bounds.origin + point(unit * x, unit * y);
                    let corners = [[1.0, 7.0], [5.0, 12.0], [13.0, 2.0]];
                    let mut path = PathBuilder::stroke(unit * 2.4);
                    path.move_to(at(corners[0]));
                    for corner in partly(&corners, t) {
                        path.line_to(at(corner));
                    }
                    if let Ok(path) = path.build() {
                        window.paint_path(path, PRISM);
                    }
                },
            )
            .size_full(),
        )
    })
}
/// The corners after the first one, up to a part of the whole length.
fn partly(corners: &[[f32; 2]], part: f32) -> Vec<[f32; 2]> {
    let length = |a: [f32; 2], b: [f32; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
    let mut left = part * corners.windows(2).map(|w| length(w[0], w[1])).sum::<f32>();
    let mut out = vec![];
    for w in corners.windows(2) {
        let share = (left / length(w[0], w[1])).min(1.0);
        if share <= 0.0 {
            break;
        }
        out.push([w[0][0] + (w[1][0] - w[0][0]) * share, w[0][1] + (w[1][1] - w[0][1]) * share]);
        left -= length(w[0], w[1]);
    }
    out
}

/// One step of a start or a stop.
#[derive(IntoElement)]
pub struct StepRow {
    id: ElementId,
    state: StepState,
    name: Text,
    right: Option<AnyElement>,
    more: Option<AnyElement>,
}
pub fn step_row(id: impl Into<ElementId>, state: StepState, name: impl Into<Text>) -> StepRow {
    StepRow {
        id: id.into(),
        state,
        name: name.into(),
        right: None,
        more: None,
    }
}
impl StepRow {
    /// How long it took.
    pub fn right(mut self, right: impl IntoElement) -> Self {
        self.right = Some(right.into_any_element());
        self
    }
    /// Below the name of the running step: a bar with its numbers.
    pub fn more(mut self, more: impl IntoElement) -> Self {
        self.more = Some(more.into_any_element());
        self
    }
}
impl RenderOnce for StepRow {
    fn render(self, _: &mut Window, _: &mut App) -> impl IntoElement {
        let now = matches!(self.state, StepState::Now { .. });
        let color = match self.state {
            StepState::Done | StepState::JustDone => SOFT,
            StepState::Now { .. } => PAPER,
            StepState::Wait => FOG,
        };
        let line = div()
            .flex()
            .items_center()
            .child(div().w(px(22.0)).flex_none().child(step_mark(self.state)))
            .child(
                div()
                    .flex_1()
                    .one_line()
                    .when(now, |d| d.strong().text_size(px(15.0)).line_height(px(22.0)))
                    .child(words(&self.name)),
            )
            .children(self.right.map(|right| {
                div()
                    .when(now, |d| d.strong().text_size(px(15.0)).line_height(px(22.0)))
                    .child(right)
            }));
        let row = div()
            .id(self.id)
            .role(Role::ListItem)
            .aria_label(format!("{}, {}", self.name, self.state.spoken()))
            .flex()
            .flex_col()
            .justify_center()
            .border_t_1()
            .border_color(LINE)
            .text_color(color)
            // The starting list shares its available height across finished and pending rows.
            .map(|d| match self.state {
                StepState::Done | StepState::JustDone => d.h(px(30.0)).min_h(px(24.0)),
                StepState::Wait => d.h(px(36.0)).min_h(px(24.0)),
                StepState::Now { .. } => d.flex_none().min_h(px(36.0)).py(px(8.0)),
            })
            .child(line)
            .children(self.more.map(|m| div().pl(px(22.0)).pt(px(8.0)).child(m)));
        if self.state == StepState::JustDone {
            row.with_animation("lit", once(900), |row, t| row.bg(PRISM.alpha(0.22 * (1.0 - t))))
                .into_any_element()
        } else {
            row.into_any_element()
        }
    }
}

/// The large word of the state. While `moving`, its letters fade one after the other.
pub fn state_word(word: &'static str, moving: bool, window: &Window) -> impl IntoElement {
    let letters = word.char_indices().map(|(i, c)| {
        let letter = SharedString::from(c.to_string());
        // The layout would round each letter up, and the word would get wider.
        let width = letter_width(&letter, window);
        div().w(width).child(letter).id(i)
    });
    let word = div().id("word").role(Role::Label).aria_label(word).flex().display(WORD);
    if !(moving && window.is_visible()) {
        return word.children(letters).into_any_element();
    }
    word.children(letters.enumerate().map(|(i, letter)| {
        let easing = move |t: f32| fading((t - i as f32 * 0.095 / 1.7).rem_euclid(1.0));
        letter.with_animation(("letter", i), repeat(1700).with_easing(easing), |letter, light| {
            letter.opacity(light)
        })
    }))
    .into_any_element()
}
const WORD: f32 = 66.0;
fn letter_width(letter: &SharedString, window: &Window) -> Pixels {
    let run = TextRun {
        len: letter.len(),
        font: font(DISPLAY),
        color: PAPER.into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    window.text_system().layout_line(letter, px(WORD), &[run], None).width
}
/// 1, down to 0.3 at 28 % of the time, back to 1 at 62 %.
fn fading(t: f32) -> f32 {
    let dip = match t {
        t if t < 0.28 => t / 0.28,
        t if t < 0.62 => (0.62 - t) / 0.34,
        _ => 0.0,
    };
    1.0 - 0.7 * ease_in_out(dip)
}

/// A new page comes in softly. Another `id` starts it again.
pub fn enter(id: impl Into<ElementId>, page: Div) -> impl IntoElement {
    page.with_animation(id, once(320), |page, t| page.opacity(t).top(px(5.0 * (1.0 - t))))
}

/// V3 signature skewed-parallelogram segmented progress bar (`skewX(-12deg)`).
pub fn angled_bar(id: impl Into<ElementId>, name: impl Into<SharedString>) -> AngledBar {
    AngledBar {
        id: id.into(),
        name: name.into(),
        segments: 32,
        height: px(12.0),
        value: 0.0,
        color: ICE,
        running: false,
    }
}
#[derive(IntoElement)]
pub struct AngledBar {
    id: ElementId,
    name: SharedString,
    segments: usize,
    height: Pixels,
    value: f32,
    color: Rgba,
    running: bool,
}
impl AngledBar {
    /// Fill ratio from 0 to 1.
    pub fn value(mut self, value: f32) -> Self {
        self.value = value.clamp(0.0, 1.0);
        self
    }
    pub fn segments(mut self, segments: usize) -> Self {
        self.segments = segments.max(4);
        self
    }
    pub fn height(mut self, height: f32) -> Self {
        self.height = px(height);
        self
    }
    pub fn color(mut self, color: Rgba) -> Self {
        self.color = color;
        self
    }
    /// Smooth subtle highlight sweep while active (respects visibility and reduced motion).
    pub fn running(mut self, running: bool) -> Self {
        self.running = running;
        self
    }
}
fn paint_angled_segments(
    bounds: gpui::Bounds<Pixels>,
    segments: usize,
    lit: usize,
    color: Rgba,
    pulse: Option<f32>,
    window: &mut Window,
) {
    let w = f32::from(bounds.size.width);
    let h = f32::from(bounds.size.height);
    if w <= 2.0 || h <= 1.0 || segments == 0 {
        return;
    }
    // skewX(-12deg): top shifts right by h * tan(12deg).
    let skew = (h * 0.2126).min(w * 0.15);
    let usable = (w - skew).max(1.0);
    let gap = if usable / segments as f32 >= 6.0 { 3.0 } else { 2.0 };
    let seg_w = ((usable - gap * (segments.saturating_sub(1)) as f32) / segments as f32).max(1.5);
    let unlit = hex(0x253048);
    let top = bounds.top();
    let bottom = bounds.bottom();
    for i in 0..segments {
        let x0 = f32::from(bounds.left()) + i as f32 * (seg_w + gap);
        let x1 = (x0 + seg_w).min(f32::from(bounds.right()) - skew);
        if x1 <= x0 {
            break;
        }
        let mut fill_color = if i < lit { color } else { unlit };
        if let Some(t) = pulse
            && i < lit
        {
            let head = t * segments as f32;
            let dist = (i as f32 - head).abs();
            if dist < 4.0 {
                let boost = (1.0 - dist / 4.0) * 0.35;
                fill_color = Rgba {
                    r: (fill_color.r + (1.0 - fill_color.r) * boost).min(1.0),
                    g: (fill_color.g + (1.0 - fill_color.g) * boost).min(1.0),
                    b: (fill_color.b + (1.0 - fill_color.b) * boost).min(1.0),
                    a: fill_color.a,
                };
            }
        }
        let mut path = PathBuilder::fill();
        path.add_polygon(
            &[
                point(px(x0 + skew), top),
                point(px(x1 + skew), top),
                point(px(x1), bottom),
                point(px(x0), bottom),
            ],
            true,
        );
        if let Ok(path) = path.build() {
            window.paint_path(path, fill_color);
        }
    }
}
/// Reserves the final segment strictly for `value >= 1.0` so e.g. `$4.99 / $5.00` never looks 100% full.
fn angled_lit(value: f32, segments: usize) -> usize {
    let value = value.clamp(0.0, 1.0);
    if value >= 1.0 {
        return segments;
    }
    if value <= 0.0 {
        return 0;
    }
    let mut lit = (value * segments as f32).round() as usize;
    if value > 0.001 && lit == 0 {
        lit = 1;
    }
    lit.min(segments.saturating_sub(1))
}
/// Reserves `100.0` strictly for `value >= 1.0`, clamping positive values below 1.0 to at most `99.0`.
fn angled_pct(value: f32) -> f64 {
    let value = value.clamp(0.0, 1.0);
    if value >= 1.0 {
        100.0
    } else if value <= 0.0 {
        0.0
    } else {
        f64::from((value * 100.0).floor().min(99.0))
    }
}
impl RenderOnce for AngledBar {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let moves = self.running && window.is_visible() && !cx.reduce_motion();
        let value = if moves {
            on_its_way(&self.id, self.value, window, cx)
        } else {
            self.value
        };
        let lit = angled_lit(value, self.segments);
        let (segments, color) = (self.segments, self.color);
        let pct = angled_pct(self.value);
        let base = div()
            .id(self.id.clone())
            .role(Role::ProgressIndicator)
            .aria_label(self.name)
            .aria_numeric_value(pct)
            .aria_min_numeric_value(0.0)
            .aria_max_numeric_value(100.0)
            .w_full()
            .h(self.height);
        if moves {
            base.with_animation(ElementId::from((self.id, "sweep")), repeat(1700), move |d, t| {
                d.child(
                    canvas(
                        |_, _, _| (),
                        move |bounds, _, window, _| paint_angled_segments(bounds, segments, lit, color, Some(t), window),
                    )
                    .size_full(),
                )
            })
            .into_any_element()
        } else {
            base.child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, window, _| paint_angled_segments(bounds, segments, lit, color, None, window),
                )
                .size_full(),
            )
            .into_any_element()
        }
    }
}

/// Used by the charts too.
pub(super) fn paint_line(from: gpui::Point<Pixels>, width: Pixels, color: Rgba, window: &mut Window) {
    window.paint_quad(fill(gpui::Bounds::new(from, size(width, px(1.0))), color));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_check_is_drawn_from_its_start_to_its_end() {
        let line = [[0.0, 0.0], [3.0, 0.0], [3.0, 1.0]];
        assert_eq!(partly(&line, 0.0), Vec::<[f32; 2]>::new());
        assert_eq!(partly(&line, 0.5), [[2.0, 0.0]]);
        assert_eq!(partly(&line, 1.0), [[3.0, 0.0], [3.0, 1.0]]);
    }
    #[test]
    fn letters_fade_and_come_back() {
        assert_eq!((fading(0.0), fading(0.8)), (1.0, 1.0));
        assert!((fading(0.28) - 0.3).abs() < 1e-6);
    }
    #[test]
    fn angled_bar_reserves_final_segment_and_100_percent_until_cap_reached() {
        let near_cap = 4.99_f32 / 5.00_f32;
        assert_eq!(angled_lit(near_cap, 32), 31);
        assert_eq!(angled_pct(near_cap), 99.0);
        assert_eq!(angled_lit(1.0, 32), 32);
        assert_eq!(angled_pct(1.0), 100.0);
        assert_eq!((angled_lit(0.0, 32), angled_pct(0.0)), (0, 0.0));
        assert_eq!((angled_lit(0.5, 32), angled_pct(0.5)), (16, 50.0));
    }
}
