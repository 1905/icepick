//! The Dashboard background. GPUI keeps this state only while its canvas is mounted.
mod flow;
mod terrain;

use flow::Flow;
use gpui::{
    App, Bounds, Context, Edges, Element, ElementId, Entity, GlobalElementId, InspectorElementId, IntoElement, LayoutId, Pixels,
    Position, Style, Subscription, Task, Window, px, size,
};
use std::time::Duration;
use terrain::Terrain;

const FRAME: Duration = Duration::from_millis(50);
// GPUI rasterizes SVGs at twice the supplied size. Above 512 texels WGPU gives each
// mask its own texture, so filtering rotated edges cannot sample neighboring glyphs.
const MASK_WIDTH: f32 = 264.0;

#[derive(Clone, Copy, PartialEq)]
enum Brush {
    Ridge,
    Slope,
    Glow,
    Dot,
    Trail,
}

enum Scene {
    Off { terrain: Terrain, time: f64 },
    Ready(Flow),
}

pub(crate) struct HeroField {
    scene: Scene,
    covered: bool,
    timer: Option<Task<()>>,
    _subscriptions: [Subscription; 2],
}

impl HeroField {
    fn new(writing: Option<f32>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        Self {
            scene: match writing {
                None => Scene::Off {
                    terrain: Terrain::new(),
                    time: 0.0,
                },
                Some(ratio) => Scene::Ready(Flow::new(ratio)),
            },
            covered: false,
            timer: None,
            _subscriptions: [
                cx.observe_window_visibility(window, |field, _, window, cx| field.sync(window, cx)),
                cx.observe_window_activation(window, |field, window, cx| field.sync(window, cx)),
            ],
        }
    }

    pub(crate) fn canvas(writing: Option<f32>, covered: bool) -> impl IntoElement {
        FieldCanvas { writing, covered }
    }

    fn sync(&mut self, window: &Window, cx: &mut Context<Self>) {
        if cx.reduce_motion() {
            match &mut self.scene {
                Scene::Off { time, .. } => *time = 0.0,
                Scene::Ready(flow) => flow.reset(),
            }
        }
        let resting = matches!(&self.scene, Scene::Ready(flow) if flow.resting());
        if resting || self.covered || cx.reduce_motion() || !window.is_visible() || !window.is_window_active() {
            self.timer = None;
        } else if self.timer.is_none() {
            let clock = cx.background_executor().scheduler_executor();
            self.timer = Some(cx.spawn(async move |this, cx| {
                loop {
                    clock.timer(FRAME).await;
                    if this
                        .update(cx, |field, cx| {
                            if !cx.reduce_motion() {
                                match &mut field.scene {
                                    Scene::Off { time, .. } => *time += FRAME.as_secs_f64(),
                                    Scene::Ready(flow) => flow.advance(),
                                }
                                cx.notify();
                            }
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            }));
        }
    }

    fn paint(&self, bounds: Bounds<Pixels>, window: &mut Window, cx: &App) {
        let scale = window.scale_factor();
        let width = px(MASK_WIDTH / scale);
        let mask = Bounds::new(Default::default(), size(width, width * 0.5));
        window.paint_layer(|window| {
            let paint = |brush, transform, color| {
                let (name, bytes): (_, &[u8]) = match brush {
                    Brush::Ridge => ("icepick.ridge", include_bytes!("ridge.svg")),
                    Brush::Slope => ("icepick.slope", include_bytes!("slope.svg")),
                    Brush::Glow => ("icepick.glow", include_bytes!("glow.svg")),
                    Brush::Dot => ("icepick.dot", include_bytes!("dot.svg")),
                    Brush::Trail => ("icepick.trail", include_bytes!("trail.svg")),
                };
                window.paint_svg(mask, name.into(), Some(bytes), transform, color, cx).ok();
            };
            match &self.scene {
                Scene::Off { terrain, time } => terrain.project(bounds, scale, *time as f32, paint),
                Scene::Ready(flow) => flow.project(bounds, scale, paint),
            }
        });
    }
}

// Keep the two inputs inline instead of boxing a capturing canvas callback on every redraw.
struct FieldCanvas {
    writing: Option<f32>,
    covered: bool,
}

impl Element for FieldCanvas {
    type RequestLayoutState = ();
    type PrepaintState = Entity<HeroField>;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let style = Style {
            position: Position::Absolute,
            inset: Edges::all(px(0.0).into()),
            ..Default::default()
        };
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Entity<HeroField> {
        let key = if self.writing.is_some() {
            "dashboard-flow"
        } else {
            "dashboard-terrain"
        };
        let field = window.use_keyed_state(key, cx, |window, cx| HeroField::new(self.writing, window, cx));
        field.update(cx, |field, cx| {
            field.covered = self.covered || !window.content_mask().bounds.intersects(&bounds);
            if let (Scene::Ready(flow), Some(ratio)) = (&mut field.scene, self.writing) {
                flow.target = ratio;
            }
            field.sync(window, cx);
        });
        field
    }

    fn paint(
        &mut self,
        _: Option<&GlobalElementId>,
        _: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _: &mut (),
        field: &mut Entity<HeroField>,
        window: &mut Window,
        cx: &mut App,
    ) {
        field.read(cx).paint(bounds, window, cx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ask, Hooks, Page, Root};
    use gpui::{AppContext, Empty, TestAppContext, VisualTestContext, WindowVisibility};
    use icepick_fakes::{FakeBackend, scenes};
    use std::{cell::Cell, hint::black_box, rc::Rc, time::Instant};

    struct Still;
    impl Hooks for Still {
        fn now(&self) -> icepick_model::Time {
            icepick_fakes::now()
        }
        fn quit(&self, _: &mut App) {}
        fn stop_and_quit(&self, _: &mut App) {}
        fn open_link(&self, _: &str, _: &mut App) {}
    }

    #[gpui::test]
    fn only_the_active_uncovered_dashboard_ticks(cx: &mut TestAppContext) {
        let frames = Rc::new(Cell::new(0));
        let counter = frames.clone();
        let _watch = cx.update(|cx| {
            cx.observe_new::<HeroField>(move |_, _, cx| {
                let counter = counter.clone();
                cx.observe_self(move |_, _| counter.set(counter.get() + 1)).detach();
            })
        });
        cx.update(crate::init).unwrap();
        let backend = FakeBackend::new(scenes::get("off").unwrap());
        let win = cx.add_window(|window, cx| Root::new(backend.clone(), Rc::new(Still), window, cx));
        let root = win.root(cx).unwrap();
        let mut cx = VisualTestContext::from_window(win.into(), cx);
        let count = |cx: &VisualTestContext| {
            cx.run_until_parked();
            frames.set(0);
            for _ in 0..20 {
                cx.executor().advance_clock(FRAME);
                cx.run_until_parked();
            }
            frames.get()
        };
        root.update_in(&mut cx, |_, window, _| window.activate_window());
        assert_eq!(count(&cx), 20);
        cx.simulate_visibility_change(WindowVisibility::Hidden);
        assert_eq!(count(&cx), 0);
        cx.simulate_visibility_change(WindowVisibility::Visible);
        assert_eq!(count(&cx), 20);
        cx.deactivate_window();
        assert_eq!(count(&cx), 0);
        cx.update(|_, cx| cx.set_reduce_motion(true));
        root.update_in(&mut cx, |_, window, _| window.activate_window());
        assert_eq!(count(&cx), 0);
        cx.update(|_, cx| cx.set_reduce_motion(false));
        assert_eq!(count(&cx), 20);
        root.update_in(&mut cx, |root, window, cx| {
            root.ask(Ask::new("Wait?", "", "Close"), window, cx)
        });
        assert_eq!(count(&cx), 0);
        root.update_in(&mut cx, |root, window, cx| root.close_ask(window, cx));
        assert_eq!(count(&cx), 20);
        let sheet = cx.new(|_| Empty);
        root.update_in(&mut cx, |root, window, cx| {
            let focus = root.over_focus().clone();
            root.open_sheet(sheet.into(), &focus, window, cx);
        });
        assert_eq!(count(&cx), 0);
        root.update_in(&mut cx, |root, window, cx| root.close_sheet(window, cx));
        assert_eq!(count(&cx), 20);
        root.update(&mut cx, |root, cx| root.go(Page::Market, cx));
        assert_eq!(count(&cx), 0);
        root.update(&mut cx, |root, cx| root.go(Page::Main, cx));
        assert_eq!(count(&cx), 20);
        for scene in ["starting-download", "setup", "checking", "failed-gone", "ready"] {
            backend.set(scenes::get(scene).unwrap());
            assert_eq!(count(&cx), if scene == "ready" { 20 } else { 0 }, "{scene}");
        }
        backend.set(scenes::get("ready-quiet").unwrap());
        assert!(count(&cx) > 0, "let the last tokens coast");
        count(&cx);
        assert_eq!(count(&cx), 0, "settled Ready stops ticking");
        backend.set(scenes::get("ready").unwrap());
        assert_eq!(count(&cx), 20, "a new response wakes the field");
        cx.update(|_, cx| cx.set_reduce_motion(true));
        assert_eq!(count(&cx), 0);
        backend.set(scenes::get("ready-silent").unwrap());
        cx.update(|_, cx| cx.set_reduce_motion(false));
        assert_eq!(count(&cx), 0);
    }

    fn bounds() -> Bounds<Pixels> {
        Bounds::new(Default::default(), size(px(716.0), px(399.0)))
    }

    #[test]
    fn moving_crests_stay_within_the_quad_budget() {
        let terrain = Terrain::new();
        let project = |time| {
            let mut positions = vec![];
            terrain.project(bounds(), 2.0, time, |_, matrix, _| positions.push(matrix.translation));
            positions
        };
        let a = project(0.0);
        let b = project(2.0);
        assert!(a.len() <= 900);
        assert_eq!(a.len(), b.len());
        assert_eq!(a, project(0.0));
        assert!(a.iter().zip(b).filter(|(a, b)| (a[1] - b[1]).abs() > 2.0).count() > a.len() / 2);
    }

    #[test]
    fn measure_projection() {
        const FRAMES: usize = 2_000;
        let measure = |name: &str, project: &mut dyn FnMut(usize) -> usize| {
            let start = Instant::now();
            let quads = (0..FRAMES).map(project).sum::<usize>() / FRAMES;
            let us = start.elapsed().as_secs_f64() * 1e6 / FRAMES as f64;
            eprintln!("{name}: {us:.2} µs/frame, {quads} quads/frame over {FRAMES} frames");
            assert!(quads <= 900);
        };

        let terrain = Terrain::new();
        measure("Off", &mut |i| {
            let mut quads = 0;
            terrain.project(bounds(), 2.0, i as f32 * FRAME.as_secs_f32(), |brush, matrix, color| {
                black_box((brush, matrix, color));
                quads += 1;
            });
            quads
        });

        let header = Bounds::new(Default::default(), size(px(716.0), px(112.0)));
        for ratio in [0.0, 0.35, 0.90, 1.0] {
            let mut flow = Flow::new(ratio);
            measure(&format!("Ready {ratio:.2}"), &mut |_| {
                flow.advance();
                let mut quads = 0;
                flow.project(header, 2.0, |brush, matrix, color| {
                    black_box((brush, matrix, color));
                    quads += 1;
                });
                quads
            });
        }
    }
}
