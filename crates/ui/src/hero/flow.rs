//! Ready uses the writing meter as a throttle. A dot keeps its depth and track at every speed.
use super::{Brush, FRAME, MASK_WIDTH};
use crate::theme::{ICE, ICE_HOVER, PRISM, hex};
use gpui::{Bounds, Hsla, Pixels, TransformationMatrix};

const AMBIENT: usize = 18;
const STREAM: usize = 360;
const SPAN: f32 = 0.62;

struct Dot {
    start: f32,
    y: f32,
    bend: f32,
    depth: f32,
    color: Hsla,
}

pub(super) struct Flow {
    dots: Vec<Dot>,
    pub(super) target: f32,
    activity: f32,
    distance: f64,
}

impl Flow {
    pub(super) fn new(ratio: f32) -> Self {
        // Fixed seed so remounting the Dashboard always reveals the same resting sky.
        let mut seed = 1905_u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as f32 / u32::MAX as f32
        };
        let dots = (0..AMBIENT + STREAM)
            .map(|i| {
                let depth = sample();
                let lower = sample() < 0.43;
                let color = match sample() {
                    v if lower && v < 0.43 => PRISM,
                    v if v < 0.25 => hex(0x479cff),
                    v if v > 0.78 => ICE_HOVER,
                    _ => ICE,
                };
                // Fine dust fills the card. The brighter tracks part around the model badge.
                let (y, bend) = if i < AMBIENT || depth < 0.33 {
                    (0.06 + 0.88 * sample(), 0.0)
                } else {
                    let spread = (sample() + sample() - 1.0) * 0.17;
                    if lower {
                        (0.55 + spread, 0.21)
                    } else {
                        (0.48 + spread, -0.245)
                    }
                };
                Dot {
                    start: ((i as f32 + 0.5) * 0.618034).fract(),
                    y,
                    bend,
                    depth,
                    color: color.into(),
                }
            })
            .collect();
        Self {
            dots,
            target: ratio,
            activity: ratio,
            distance: 0.0,
        }
    }

    pub(super) fn resting(&self) -> bool {
        self.target == 0.0 && self.activity == 0.0
    }

    pub(super) fn reset(&mut self) {
        self.activity = 0.0;
        self.distance = 0.0;
    }

    pub(super) fn advance(&mut self) {
        let delta = self.target - self.activity;
        self.activity = if delta.abs() < 0.002 {
            self.target
        } else {
            self.activity + 0.16 * delta
        };
        // Integrate velocity. Multiplying elapsed time by the latest speed would teleport the dots.
        self.distance += FRAME.as_secs_f64() * 0.54 * f64::from(self.activity);
    }

    pub(super) fn project(&self, bounds: Bounds<Pixels>, scale: f32, mut emit: impl FnMut(Brush, TransformationMatrix, Hsla)) {
        let width = f32::from(bounds.size.width) * scale;
        let height = f32::from(bounds.size.height) * scale;
        let left = f32::from(bounds.left()) * scale;
        let top = f32::from(bounds.top()) * scale;
        let a = self.activity;
        let count = a * STREAM as f32;
        for (i, dot) in self.dots.iter().take(AMBIENT + count.ceil() as usize).enumerate() {
            let speed = 0.36 + 0.64 * dot.depth;
            let u = (f64::from(dot.start) + self.distance * f64::from(speed)).fract() as f32;
            let x = left + (1.0 - SPAN + SPAN * u) * width;
            let t = (u * 1.35).min(1.0);
            let y = top + (dot.y + dot.bend * t * t * (3.0 - 2.0 * t)) * height;
            // Feather both ends of the wrap and bring new dots up through a band of thresholds.
            let edge = (u * 4.0).min(1.0).min((1.0 - u) * 16.0);
            let fade = if i < AMBIENT {
                1.0
            } else {
                ((count - (i - AMBIENT) as f32) / 76.0).min(1.0)
            };
            let mut color = dot.color;
            color.a = edge * fade * (0.5 + 0.5 * dot.depth) * (0.52 + 0.48 * a * (2.0 - a));
            let d = (5.6 + 6.6 * dot.depth) * scale;
            if a > 0.0 && dot.depth > 0.33 {
                let length = (4.0 + (48.0 - 14.0 * a) * a * dot.depth * dot.depth) * scale;
                let rise = length * height / (SPAN * width) * dot.bend * 8.1 * t * (1.0 - t);
                let trail = TransformationMatrix {
                    rotation_scale: [[length / MASK_WIDTH, 0.0], [rise / MASK_WIDTH, 2.0 * d / MASK_WIDTH]],
                    translation: [x - length, y - rise - d * 0.5],
                };
                let mut tint = color;
                tint.a *= (1.35 - 0.52 * a) * a;
                emit(Brush::Trail, trail, tint);
            }
            let head = TransformationMatrix {
                rotation_scale: [[d / MASK_WIDTH, 0.0], [0.0, 2.0 * d / MASK_WIDTH]],
                translation: [x - 0.5 * d, y - 0.5 * d],
            };
            emit(Brush::Dot, head, color);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{px, size};

    const WIDTH: f32 = 716.0;

    fn frame(flow: &Flow) -> (usize, Vec<[f32; 2]>) {
        let bounds = Bounds::new(Default::default(), size(px(WIDTH), px(112.0)));
        let mut heads = Vec::new();
        let mut quads = 0;
        flow.project(bounds, 1.0, |brush, matrix, _| {
            if brush == Brush::Dot {
                heads.push(matrix.translation);
            }
            quads += 1;
        });
        (quads, heads)
    }

    #[test]
    fn idle_is_sparse_and_still() {
        let mut flow = Flow::new(0.0);
        let (quads, heads) = frame(&flow);
        assert!((10..=40).contains(&quads));
        assert_eq!(heads.len(), quads, "no trails");
        for _ in 0..40 {
            flow.advance();
        }
        assert_eq!(frame(&flow).1, heads);
    }

    #[test]
    fn faster_tokens_add_dots_and_move_every_layer_right_even_across_wraps() {
        let travel = |ratio| {
            let mut flow = Flow::new(ratio);
            let (quads, mut heads) = frame(&flow);
            assert!(quads <= 900);
            let mut total = vec![0.0; heads.len()];
            for _ in 0..40 {
                flow.advance();
                let (count, next) = frame(&flow);
                assert_eq!(count, quads);
                for ((a, b), distance) in heads.iter().zip(&next).zip(&mut total) {
                    let dx = (b[0] - a[0]).rem_euclid(WIDTH * SPAN);
                    assert!(dx > 0.0 && dx < 15.0, "unexpected displacement {dx}");
                    *distance += dx;
                }
                heads = next;
            }
            (quads, total)
        };
        let (slow, a) = travel(0.25);
        let (fast, b) = travel(0.85);
        assert!(fast > 10 * frame(&Flow::new(0.0)).0 && fast > 2 * slow);
        assert!(b.len() >= 180 && b.len() > a.len());
        assert!(a.iter().zip(b).all(|(a, b)| b > 3.0 * a));
    }

    #[test]
    fn speed_changes_ease_without_restarting_the_stream() {
        let mut flow = Flow::new(0.0);
        flow.target = 1.0;
        flow.advance();
        assert!(flow.activity > 0.0 && flow.activity < 0.2);
        for _ in 0..40 {
            flow.advance();
        }
        assert_eq!(flow.activity, 1.0);
        assert!(frame(&flow).0 <= 900);
        let before = flow.distance;
        flow.target = 0.0;
        flow.advance();
        assert!(flow.activity > 0.8 && flow.activity < 1.0);
        assert!(flow.distance > before);
        for _ in 0..40 {
            flow.advance();
        }
        assert!(flow.resting());
        assert_eq!(frame(&flow).0, AMBIENT);
    }
}
