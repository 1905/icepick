//! The mountain in the left column. It is lit only while a GPU can cost money.
mod scene;

pub use scene::{FACETS, Lit, Look, Mood};

use crate::theme::{RAIL, hex};
use gpui::{
    AppContext, Background, Bounds, Context, Entity, InteractiveElement, IntoElement, ParentElement, Path, PathBuilder, Pixels,
    Point, Render, Rgba, Styled, Subscription, Task, Window, canvas, div, fill, linear_color_stop, linear_gradient, point, px,
    size,
};
use scene::{Color, STARS, Scene};
use std::time::{Duration, Instant};

/// Not more than 30 frames a second. A little longer than the frames of the parts: when they move too, their frame comes first,
/// draws the mountain with it, and the timer of the mountain starts again. Otherwise the window would draw twice as often.
const FRAME: Duration = Duration::from_millis(34);

/// It begins behind the title bar.
pub const HEIGHT: Pixels = px(318.0);
/// Where the picture ends in the color of the column, as parts of its height.
const FADE: (f32, f32) = (0.50, 0.93);

/// Fills its parent in width and is [`HEIGHT`] high. Draws new frames only while the light changes and the window is seen.
pub struct Mountain {
    scene: Scene,
    started: Instant,
    /// The triangles for the last bounds.
    shape: Option<(Bounds<Pixels>, Vec<Option<Path>>)>,
    next: Option<Task<()>>,
    _seen: Subscription,
}
impl Mountain {
    pub fn new(look: Look, window: &mut Window, cx: &mut gpui::App) -> Entity<Self> {
        cx.new(|cx| Self {
            scene: Scene::new(look),
            started: cx.background_executor().now(),
            shape: None,
            next: None,
            _seen: cx.observe_window_visibility(window, |_, _, _, cx| cx.notify()),
        })
    }
    pub fn look(&self) -> Look {
        self.scene.look()
    }
    pub fn set(&mut self, look: Look, cx: &mut Context<Self>) {
        if self.scene.look() != look {
            let now = self.now(cx);
            self.scene.set(look, now);
            cx.notify();
        }
    }
    /// Milliseconds.
    fn now(&self, cx: &Context<Self>) -> f64 {
        (cx.background_executor().now() - self.started).as_secs_f64() * 1000.0
    }
    fn paint(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let more = self.scene.step(self.now(cx), cx.reduce_motion()) && window.is_visible();
        self.next = more.then(|| {
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(FRAME).await;
                this.update(cx, |_, cx| cx.notify()).ok();
            })
        });
        if self.shape.as_ref().is_none_or(|(at, _)| *at != bounds) {
            self.shape = Some((bounds, triangles(&Frame(bounds))));
        }
        let Some((_, shape)) = &self.shape else { return };
        window.with_content_mask(Some(gpui::ContentMask { bounds }), |window| {
            paint(&self.scene, &Frame(bounds), shape, window);
        });
    }
}
impl Render for Mountain {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let this = cx.entity();
        div().id("mountain").w_full().h(HEIGHT).child(
            canvas(
                |_, _, _| (),
                move |bounds, _, window, cx| this.update(cx, |this, cx| this.paint(bounds, window, cx)),
            )
            .size_full(),
        )
    }
}

/// From the 1 × 1 of the scene to the window. Wide places crop the picture instead of stretching it.
struct Frame(Bounds<Pixels>);
impl Frame {
    fn at(&self, [x, y]: [f64; 2]) -> Point<Pixels> {
        let (w, h) = (self.0.size.width, self.0.size.height);
        let unit = w.min(h * 0.92);
        self.0.origin + point((w - unit) * 0.9 + unit * x as f32, h * y as f32)
    }
    /// A band over the whole width.
    fn band(&self, from: f32, to: f32) -> Bounds<Pixels> {
        let (at, whole) = (self.0.origin, self.0.size);
        Bounds::new(
            at + point(px(0.0), whole.height * from),
            size(whole.width, whole.height * (to - from)),
        )
    }
}

/// `None`: a facet without any area.
fn triangles(frame: &Frame) -> Vec<Option<Path>> {
    FACETS
        .iter()
        .map(|f| polygon(&grown(f.corners.map(|c| frame.at(c)))?))
        .collect()
}
fn polygon(corners: &[Point<Pixels>]) -> Option<Path> {
    let mut path = PathBuilder::fill();
    path.add_polygon(corners, true);
    path.build().ok()
}
/// A little larger on each side, so that no gap shows between two neighbors.
fn grown(corners: [Point<Pixels>; 3]) -> Option<[Point<Pixels>; 3]> {
    const MORE: f32 = 0.4;
    /// Sharp corners would become long needles.
    const NEEDLE: f32 = 0.8;
    let c = corners.map(|p| [f32::from(p.x), f32::from(p.y)]);
    let toward = |from: [f32; 2], to: [f32; 2]| {
        let (x, y) = (to[0] - from[0], to[1] - from[1]);
        let length = x.hypot(y);
        (length > 0.01).then(|| [x / length, y / length])
    };
    let mut out = corners;
    for i in 0..3 {
        let (a, b) = (toward(c[i], c[(i + 1) % 3])?, toward(c[i], c[(i + 2) % 3])?);
        let sine = (a[0] * b[1] - a[1] * b[0]).abs();
        if sine < 0.001 {
            return None;
        }
        let push = |axis: usize| -((a[axis] + b[axis]) * MORE / sine).clamp(-NEEDLE, NEEDLE);
        out[i] = corners[i] + point(px(push(0)), px(push(1)));
    }
    Some(out)
}

fn paint(scene: &Scene, frame: &Frame, shape: &[Option<Path>], window: &mut Window) {
    let [top, middle, bottom] = scene.sky.map(solid);
    window.paint_quad(fill(frame.band(0.0, 0.36), down(top, middle)));
    window.paint_quad(fill(frame.band(0.36, 0.8), down(middle, bottom)));
    window.paint_quad(fill(frame.band(0.8, 1.0), bottom));
    for [x, y, r] in STARS.iter().copied() {
        let at = frame.0.origin + point(frame.0.size.width * x as f32, frame.0.size.height * y as f32);
        let light = hex(0xdfefff).alpha((0.16 + 0.3 * r * 0.6) as f32);
        window.paint_quad(fill(Bounds::new(at, size(px(r as f32), px(r as f32))), light));
    }
    let beam = |edges, strength: f64| Ray {
        edges,
        axis: [[0.95, 0.0], [0.35, 0.8]],
        colors: [0xc8e1ff, 0xaad7ff, 0x7896ff],
        strength: strength * scene.beam,
    };
    let search = |strength: f64| Ray {
        edges: [
            [0.93, -0.05],
            [1.0, -0.05],
            [scene.spot + 0.17, 0.92],
            [scene.spot - 0.17, 0.92],
        ],
        axis: [[0.95, 0.0], [scene.spot, 0.8]],
        colors: [0xbeaaff, 0xb29bff, 0x8c6eff],
        strength: strength * scene.search,
    };
    beam([[0.93, -0.05], [1.0, -0.05], [0.66, 0.9], [0.05, 0.9]], 0.30).paint(frame, window);
    search(0.26).paint(frame, window);
    for (path, color) in shape.iter().zip(&scene.facets) {
        if let Some(path) = path {
            window.paint_path(path.clone(), solid(*color));
        }
    }
    beam([[0.965, -0.05], [0.985, -0.05], [0.60, 0.8], [0.40, 0.8]], 0.34).paint(frame, window);
    search(0.13).paint(frame, window);

    let (from, to) = FADE;
    let middle = from + (to - from) * 0.62;
    window.paint_quad(fill(frame.band(from, middle), down(RAIL.alpha(0.0), RAIL.alpha(0.86))));
    window.paint_quad(fill(frame.band(middle, to), down(RAIL.alpha(0.86), RAIL)));
    window.paint_quad(fill(frame.band(to, 1.0), RAIL));
    // The buttons of the window and the logo stay readable.
    let veil = Bounds::new(frame.0.origin, size(frame.0.size.width, px(56.0)));
    let shade = hex(0x040712);
    window.paint_quad(fill(veil, down(shade.alpha(0.6), shade.alpha(0.0))));
}
/// Whole numbers from 0 to 255, like the design.
fn solid(c: Color) -> Rgba {
    let [r, g, b] = c.map(|v| (v + 0.5).floor() as f32 / 255.0);
    Rgba { r, g, b, a: 1.0 }
}
fn down(from: Rgba, to: Rgba) -> Background {
    linear_gradient(180.0, linear_color_stop(from, 0.0), linear_color_stop(to, 1.0))
}

/// A soft light: four edges, bright at 30 % of its way, dark at both ends.
struct Ray {
    edges: [[f64; 2]; 4],
    axis: [[f64; 2]; 2],
    colors: [u32; 3],
    strength: f64,
}
impl Ray {
    const BRIGHT: f32 = 0.3;
    fn paint(&self, frame: &Frame, window: &mut Window) {
        if self.strength < 0.003 {
            return;
        }
        let axis = Axis::new(frame.at(self.axis[0]), frame.at(self.axis[1]));
        let edges = self.edges.map(|e| frame.at(e));
        let [start, bright, end] = self.colors.map(hex);
        let bright = bright.alpha(self.strength as f32);
        // A gradient in GPUI has two colors, so the light is cut in two at its brightest line.
        for (part, from, to, colors) in [
            (
                axis.cut(&edges, Self::BRIGHT, true),
                0.0,
                Self::BRIGHT,
                (start.alpha(0.0), bright),
            ),
            (
                axis.cut(&edges, Self::BRIGHT, false),
                Self::BRIGHT,
                1.0,
                (bright, end.alpha(0.0)),
            ),
        ] {
            let Some(path) = polygon(&part) else { continue };
            window.paint_path(path, axis.gradient(&part, (from, to), colors));
        }
    }
}

/// A line along which a color changes. 0 is its start, 1 its end.
struct Axis {
    start: [f32; 2],
    /// Direction, divided by the length twice: the part of the way for each pixel.
    per_px: [f32; 2],
}
impl Axis {
    fn new(start: Point<Pixels>, end: Point<Pixels>) -> Self {
        let (x, y) = (f32::from(end.x - start.x), f32::from(end.y - start.y));
        let square = (x * x + y * y).max(1.0);
        Self {
            start: [start.x.into(), start.y.into()],
            per_px: [x / square, y / square],
        }
    }
    fn part(&self, p: Point<Pixels>) -> f32 {
        (f32::from(p.x) - self.start[0]) * self.per_px[0] + (f32::from(p.y) - self.start[1]) * self.per_px[1]
    }
    /// The piece of a polygon before or behind one part of the way.
    fn cut(&self, corners: &[Point<Pixels>], at: f32, before: bool) -> Vec<Point<Pixels>> {
        let mut out = Vec::with_capacity(corners.len() + 1);
        for (i, &a) in corners.iter().enumerate() {
            let b = corners[(i + 1) % corners.len()];
            let (pa, pb) = (self.part(a) - at, self.part(b) - at);
            if (pa <= 0.0) == before {
                out.push(a);
            }
            if (pa <= 0.0) != (pb <= 0.0) {
                out.push(a + (b - a) * (pa / (pa - pb)));
            }
        }
        out
    }
    /// The same change of color for a polygon with other bounds. It undoes what the shader does with an angle and the bounds.
    fn gradient(&self, corners: &[Point<Pixels>], (from, to): (f32, f32), colors: (Rgba, Rgba)) -> Background {
        let side = |pick: fn(&Point<Pixels>) -> Pixels| {
            let all = || corners.iter().map(|p| f32::from(pick(p)));
            (all().fold(f32::MAX, f32::min), all().fold(f32::MIN, f32::max))
        };
        let ((left, right), (top, bottom)) = (side(|p| p.x), side(|p| p.y));
        let (w, h) = ((right - left).max(1.0), (bottom - top).max(1.0));
        let [x, y] = self.per_px.map(|v| v / (to - from));
        let length = x.hypot(y);
        // The shader squeezes the direction by the shorter side.
        let (dx, dy) = (x / length / (w / h).min(1.0), y / length / (h / w).min(1.0));
        let angle = dy.atan2(dx).to_degrees() + 90.0;
        let reach = if x.abs() > y.abs() { w } else { h };
        let span = 1.0 / (reach * length);
        let center = point(px((left + right) / 2.0), px((top + bottom) / 2.0));
        let first = 0.5 - span * (self.part(center) - from) / (to - from);
        linear_gradient(
            angle.rem_euclid(360.0),
            linear_color_stop(colors.0, first),
            linear_color_stop(colors.1, first + span),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f32, y: f32) -> Point<Pixels> {
        point(px(x), px(y))
    }
    #[test]
    fn a_triangle_grows_by_the_same_width_on_each_side() {
        let [a, b, c] = grown([p(0.0, 0.0), p(10.0, 0.0), p(0.0, 10.0)]).unwrap();
        let on_edge = |v: Pixels| (f32::from(v) + 0.4).abs() < 1e-5;
        assert!([a.x, a.y, b.y, c.x].into_iter().all(on_edge));
        assert!(b.x > px(10.4) && b.x <= px(10.8) && c.y > px(10.4) && c.y <= px(10.8));
        assert!(grown([p(0.0, 0.0), p(5.0, 5.0), p(9.0, 9.0)]).is_none());
        assert!(grown([p(0.0, 0.0), p(0.0, 0.0), p(9.0, 9.0)]).is_none());
    }
    #[test]
    fn a_light_is_cut_into_two_pieces_without_a_gap() {
        let axis = Axis::new(p(0.0, 0.0), p(10.0, 0.0));
        let square = [p(0.0, 0.0), p(10.0, 0.0), p(10.0, 4.0), p(0.0, 4.0)];
        let (before, behind) = (axis.cut(&square, 0.3, true), axis.cut(&square, 0.3, false));
        assert_eq!(before, [p(0.0, 0.0), p(3.0, 0.0), p(3.0, 4.0), p(0.0, 4.0)]);
        assert_eq!(behind, [p(3.0, 0.0), p(10.0, 0.0), p(10.0, 4.0), p(3.0, 4.0)]);
    }
}
