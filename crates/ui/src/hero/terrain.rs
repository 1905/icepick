//! A tilted view across the field. Each row is a different depth, back to front.
use super::{Brush, MASK_WIDTH};
use crate::theme::hex;
use gpui::{Bounds, Hsla, Pixels, TransformationMatrix};

/// Store both components of each wave so a frame only needs one sin/cos pair per frequency.
#[derive(Clone, Copy)]
struct Wave(f32, f32);

impl Wave {
    fn new(phase: f32) -> Self {
        let (s, c) = phase.sin_cos();
        Self(s, c)
    }

    fn at(self, time: Self) -> f32 {
        self.0 * time.1 + self.1 * time.0
    }
}

struct Point {
    x: f32,
    y: f32,
    z: f32,
    depth: f32,
    swell: Wave,
    ripple: Wave,
    glint: Wave,
    color: Hsla,
    halo: Option<Hsla>,
    speck: Option<(f32, f32)>,
}

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

impl Point {
    fn slope(i: usize, j: usize, crest: bool) -> Self {
        let z = j as f32 / 11.5 - 1.0;
        let depth = 1.0 / (1.0 - z * 0.18);
        // Keep the grid dense at the summit and out of the space reserved for the price.
        let u = 0.26 + (i as f32 + 0.18 * (j % 3) as f32) * 0.0265;
        let x = (u - 0.58) / depth - 0.052 * z;
        let ridge = x + 0.046 * (3.0 * z + 3.7 * x).sin();
        let summit = bell((ridge - 0.315) / 0.135) * bell((z + 0.51) / 0.54);
        let saddle = bell((ridge + 0.015) / 0.105) * bell((z + 0.12) / 0.64);
        let folds = 0.038 * (22.0 * ridge - 2.8 * z + (3.0 * z + 4.0 * x).sin()).sin() + 0.016 * (35.0 * x + 5.0 * z).cos();
        let height = 0.285 * summit + 0.034 * saddle + folds;
        let y = 0.565 + (0.112 * z - height) * depth;
        let light = (0.5 + 0.5 * (i as f32 * 42.7 + j as f32 * 17.6).sin()).powi(3);
        let tint = match (z, crest) {
            (z, true) if z > 0.24 => 0xb39bff,
            (z, false) if z > 0.24 => 0x817cff,
            (_, true) => 0x6effff,
            (z, false) if z > 0.02 => 0x479cff,
            _ => 0x64eaff,
        };
        let fade = ((u - 0.27) * 5.0).clamp(0.0, 1.0);
        let energy = fade * (0.73 + 0.31 * light + 0.24 * summit) * if crest { 1.0 } else { 0.8 };
        let halo = (crest && i % 4 == 1).then(|| hex(tint).alpha(0.116).into());
        let speck = ((i + 9 * j).is_multiple_of(11)).then(|| {
            let seed = i as f32 * 5.87 + j as f32 * 3.61;
            (0.052 * seed.sin(), 0.18 * (seed * 6.7).cos())
        });
        Self {
            x: u,
            y,
            z,
            depth,
            swell: Wave::new(12.0 * x + 3.8 * z),
            ripple: Wave::new(29.0 * x - 4.7 * z),
            glint: Wave::new(-21.0 * x + 2.0 * z + 1.8 * light),
            color: hex(tint).alpha(energy).into(),
            halo,
            speck,
        }
    }

    // The separated component above the saddle fans out towards its lifted tip.
    fn prism(i: usize, j: usize) -> Self {
        let u = i as f32 / 7.0;
        let v = j as f32 / 7.0;
        let x = 0.428 + 0.198 * u - 0.023 * (3.1 * v).sin() * u.powi(3);
        let y = 0.396 - u * (0.064 + u * (0.102 - 0.124 * v.sqrt())) + 0.006 * u * (8.0 * u + 5.0 * v).sin();
        Self {
            x,
            y,
            z: v * 0.2,
            depth: 0.45,
            swell: Wave::new(4.0 * x + 0.4 * v),
            ripple: Wave::new(17.0 * x - 0.5 * v),
            glint: Wave::new(-10.0 * u + 2.3 * v),
            color: hex(if j == 4 { 0xffdcff } else { 0xb39bff }).alpha(0.68 + 0.32 * u).into(),
            halo: matches!(j, 2 | 4 | 6).then(|| hex(0x8f6bff).alpha(0.51 * u).into()),
            speck: None,
        }
    }
}

struct Row {
    points: Vec<Point>,
    brush: Brush,
}

pub(super) struct Terrain(Vec<Row>);

impl Terrain {
    pub(super) fn new() -> Self {
        let mut rows = Vec::with_capacity(32);
        for j in 0..24 {
            let crest = matches!(j, 0 | 3 | 5 | 7 | 12 | 15 | 19 | 23);
            rows.push(Row {
                points: (0..=29).map(|i| Point::slope(i, j, crest)).collect(),
                brush: if crest { Brush::Ridge } else { Brush::Slope },
            });
        }
        for j in 0..8 {
            rows.push(Row {
                points: (0..=7).map(|i| Point::prism(i, j)).collect(),
                brush: if matches!(j, 0 | 4 | 5) { Brush::Ridge } else { Brush::Slope },
            });
        }
        Self(rows)
    }

    /// Project each grid vertex once. One atlas sprite joins each pair, so even steep
    /// contours have subpixel motion and thousands of dots fit in one GPUI layer.
    pub(super) fn project(
        &self,
        bounds: Bounds<Pixels>,
        scale: f32,
        time: f32,
        mut emit: impl FnMut(Brush, TransformationMatrix, Hsla),
    ) {
        let width = f32::from(bounds.size.width) * scale;
        let height = f32::from(bounds.size.height) * scale;
        let left = f32::from(bounds.left()) * scale;
        let top = f32::from(bounds.top()) * scale;
        let swell = Wave::new(time * 0.53);
        let ripple = Wave::new(-time * 0.39);
        let glint = Wave::new(time * 0.92);
        let pan = 0.019 * (time * 0.24).sin();
        let light = 0.92 + 0.085 * (time * 0.42).sin();
        let position = |p: &Point| {
            let lift = (p.swell.at(swell) + 0.55 * p.ripple.at(ripple)) * 0.029 * p.depth;
            (
                left + (p.x + pan * p.z * p.depth + 0.14 * lift) * width,
                top + (p.y - lift) * height,
            )
        };
        for row in &self.0 {
            let mut start = position(&row.points[0]);
            for p in &row.points[1..] {
                let end = position(p);
                let (dx, dy) = (end.0 - start.0, end.1 - start.1);
                let mut color = p.color;
                color.a = (color.a * (light + 0.24 * p.glint.at(glint))).min(1.0);
                // Map the dots along the segment. A unit normal keeps dot thickness
                // independent of slope. The glow extends one segment past each end.
                let k = 5.04 * scale / (dx * dx + dy * dy).sqrt().max(1.0);
                let (nx, ny) = (-dy * k, dx * k);
                let strip = |spread: f32| {
                    let w = spread / MASK_WIDTH;
                    let offset = 0.5 * (1.0 - spread);
                    TransformationMatrix {
                        rotation_scale: [[dx * w, 4.0 * nx * w], [dy * w, 4.0 * ny * w]],
                        translation: [start.0 + offset * dx - nx * spread, start.1 + offset * dy - ny * spread],
                    }
                };
                if let Some(mut tint) = p.halo {
                    tint.a *= color.a;
                    emit(Brush::Glow, strip(3.0), tint);
                }
                if let Some((x, y)) = p.speck {
                    let r = (1.55 + 0.52 * p.glint.1) * scale;
                    let diameter = 2.0 * r / MASK_WIDTH;
                    let speck = TransformationMatrix {
                        rotation_scale: [[diameter, 0.0], [0.0, 2.0 * diameter]],
                        translation: [end.0 + x * width - r, end.1 + y * height - r],
                    };
                    emit(Brush::Glow, speck, color);
                }
                emit(row.brush, strip(1.0), color);
                start = end;
            }
        }
    }
}
