//! The sign in the menu bar: three pieces of ice. The menu bar gives the color, so a picture is only light and dark.
use icepick_model::EDITION;
use image::{ImageFormat, LumaA};
use std::io::Cursor;

/// In points of the menu bar.
pub const SIZE: (f64, f64) = size(EDITION.marked);
/// The menu bar has one color, so the marked edition has another shape: a plate from which the ice is cut out.
const fn size(plate: bool) -> (f64, f64) {
    if plate { (20.0, 16.0) } else { (17.0, 15.0) }
}
/// The pictures of one round while something is under way.
pub const FRAMES: u8 = 8;
/// One round, like in the window.
pub const ROUND_MS: u64 = 1400;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ice {
    /// Nothing costs money.
    Dim,
    Bright,
    /// In between two states: one piece after the other fades. The number counts to [`FRAMES`].
    Moving(u8),
}
impl Ice {
    /// From 0 to 1.
    fn light(self, piece: usize) -> f32 {
        match self {
            Ice::Dim => 0.5,
            Ice::Bright => 1.0,
            Ice::Moving(frame) => {
                let t = f32::from(frame) / f32::from(FRAMES) - piece as f32 * 160.0 / ROUND_MS as f32;
                faded(t.rem_euclid(1.0))
            }
        }
    }
}
/// 1, down to 0.3 at 28 % of the time, back to 1 at 62 %.
fn faded(t: f32) -> f32 {
    let dip = match t {
        t if t < 0.28 => t / 0.28,
        t if t < 0.62 => (0.62 - t) / 0.34,
        _ => 0.0,
    };
    1.0 - 0.7 * dip
}

/// The mark of Icepick, 58 × 51. The first piece has two splinters.
const PIECES: [&[&[[f32; 2]]]; 3] = [
    &[
        &[[0., 36.], [20., 7.], [54., 1.], [39., 14.], [25., 14.]],
        &[[44., 14.], [54., 5.], [58., 19.]],
    ],
    &[&[[2., 41.], [25., 17.], [36., 17.], [19., 51.], [22., 28.]]],
    &[&[[24., 48.], [40., 17.], [47., 17.]]],
];
const MARK: (f32, f32) = (58.0, 51.0);

pub fn png(ice: Ice) -> image::ImageResult<Vec<u8>> {
    let mut out = Cursor::new(vec![]);
    picture(ice, EDITION.marked).write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}
/// Three pixels for each point: black, and as much of it as the ice covers, or the plate around it.
fn picture(ice: Ice, plate: bool) -> image::GrayAlphaImage {
    const SCALE: f64 = 3.0;
    /// Points in each direction to find out how much of a pixel is covered.
    const FINE: u32 = 4;
    let size = size(plate);
    let (width, height) = ((size.0 * SCALE) as u32, (size.1 * SCALE) as u32);
    let whole = if plate { (size.0 as f32, size.1 as f32) } else { MARK };
    let mut picture = image::GrayAlphaImage::new(width, height);
    for (x, y, pixel) in picture.enumerate_pixels_mut() {
        let mut light = 0.0;
        for i in 0..FINE * FINE {
            let part = |at: u32, of: u32, whole: f32| (at as f32 + (of as f32 + 0.5) / FINE as f32) * whole;
            let point = [
                part(x, i % FINE, whole.0 / width as f32),
                part(y, i / FINE, whole.1 / height as f32),
            ];
            light += if plate {
                on_plate(ice, point, whole)
            } else {
                piece(point).map_or(0.0, |piece| ice.light(piece))
            };
        }
        *pixel = LumaA([0, (light / (FINE * FINE) as f32 * 255.0).round() as u8]);
    }
    picture
}
fn piece(point: [f32; 2]) -> Option<usize> {
    PIECES.iter().position(|p| p.iter().any(|corners| inside(corners, point)))
}
/// A piece that fades fills its hole. `point` is in points of the menu bar.
fn on_plate(ice: Ice, [x, y]: [f32; 2], (width, height): (f32, f32)) -> f32 {
    /// Of the mark in one point.
    const UNITS: f32 = 4.0;
    const ROUND: f32 = 4.0;
    let over = |at: f32, whole: f32| (at - whole / 2.0).abs() - (whole / 2.0 - ROUND);
    let (right, down) = (over(x, width).max(0.0), over(y, height).max(0.0));
    if right.hypot(down) > ROUND {
        return 0.0;
    }
    let of_mark = |at: f32, whole: f32, mark: f32| (at - whole / 2.0) * UNITS + mark / 2.0;
    match (piece([of_mark(x, width, MARK.0), of_mark(y, height, MARK.1)]), ice) {
        (Some(piece), Ice::Moving(_)) => 1.0 - ice.light(piece),
        (Some(_), _) => 0.0,
        (None, Ice::Moving(_)) => 1.0,
        (None, _) => ice.light(0),
    }
}
/// How often a line to the right crosses the border.
fn inside(corners: &[[f32; 2]], [x, y]: [f32; 2]) -> bool {
    let mut inside = false;
    for (i, a) in corners.iter().enumerate() {
        let b = corners[(i + 1) % corners.len()];
        if (a[1] > y) != (b[1] > y) && x < a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) {
            inside = !inside;
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    fn save(picture: &image::GrayAlphaImage, name: &str) {
        if let Ok(folder) = std::env::var("SHOTS") {
            std::fs::create_dir_all(&folder).unwrap();
            picture.save(format!("{folder}/{name}.png")).unwrap();
        }
    }
    fn darkest(ice: Ice) -> u8 {
        let picture = picture(ice, false);
        assert_eq!(picture.dimensions(), (51, 45));
        save(&picture, &format!("ice-{ice:?}"));
        let covered = picture.pixels().filter(|p| p[1] > 0).count();
        assert!((600..1300).contains(&covered), "{covered} of 2295 pixels");
        assert_eq!((picture.get_pixel(0, 0)[1], picture.get_pixel(50, 44)[1]), (0, 0));
        picture.pixels().map(|p| p[1]).max().unwrap()
    }
    #[test]
    fn the_program_has_the_sign_of_its_edition() {
        let shown = image::load_from_memory(&png(Ice::Bright).unwrap())
            .unwrap()
            .into_luma_alpha8();
        assert_eq!(shown, picture(Ice::Bright, EDITION.marked));
        assert_eq!(
            (shown.width(), shown.height()),
            ((SIZE.0 * 3.0) as u32, (SIZE.1 * 3.0) as u32)
        );
    }
    #[test]
    fn on_the_plate_the_ice_is_a_hole() {
        // The middle of the large splinter, the plate beside it, and a corner of the picture.
        let of = |ice| {
            let picture = picture(ice, true);
            assert_eq!(picture.dimensions(), (60, 48));
            save(&picture, &format!("plate-{ice:?}"));
            [(28, 14), (8, 10), (0, 0)].map(|(x, y)| picture.get_pixel(x, y)[1])
        };
        assert_eq!(of(Ice::Bright), [0, 255, 0]);
        assert_eq!(of(Ice::Dim), [0, 128, 0]);
        let moving: Vec<_> = (0..FRAMES).map(|frame| of(Ice::Moving(frame))).collect();
        assert!(moving.iter().all(|[_, plate, corner]| (*plate, *corner) == (255, 0)));
        let faded = moving.iter().map(|[ice, ..]| *ice).max().unwrap();
        assert!((100..200).contains(&faded), "the pieces fade here too: {faded}");
    }
    #[test]
    fn bright_only_while_it_matters() {
        assert_eq!((darkest(Ice::Bright), darkest(Ice::Dim)), (255, 128));
    }
    #[test]
    fn the_pieces_fade_one_after_the_other() {
        let faintest = |piece| (0..FRAMES).min_by(|a, b| Ice::Moving(*a).light(piece).total_cmp(&Ice::Moving(*b).light(piece)));
        assert!(faintest(0) < faintest(1) && faintest(1) < faintest(2));
        for frame in 0..FRAMES {
            assert!(darkest(Ice::Moving(frame)) > 120, "the sign never goes away");
        }
    }
}
