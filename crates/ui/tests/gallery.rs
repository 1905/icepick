//! Every part in every state, with real mouse and keyboard events.
#![allow(clippy::unwrap_used)]
mod studio;
#[path = "../examples/gallery/view.rs"]
mod view;

use gpui::{Bounds, Pixels, point, px};
use image::{RgbaImage, imageops};
use studio::{Studio, save};
use view::{Gallery, SIZE};

/// In the order of Tab.
const PARTS: [&str; 23] = [
    "main-stop",
    "main-start",
    "main-again",
    "quiet",
    "go",
    "danger",
    "bin",
    "link",
    "copy",
    "select",
    "switch",
    "segments",
    "price",
    "stepper",
    "stepper",
    "tiles",
    "many",
    "tab",
    "key",
    "port",
    "columns",
    "stat",
    "scroll",
];
/// These have no focus of their own.
const NO_FOCUS: [&str; 2] = ["stat", "scroll"];

fn open() -> Studio<Gallery> {
    let mut studio = Studio::open(SIZE.0, SIZE.1, Gallery::new);
    studio.scale(1.0);
    studio
}
fn place(studio: &mut Studio<Gallery>, name: &str) -> Bounds<Pixels> {
    let window = studio.window;
    studio.cx.update(|cx| window.read(cx).unwrap().places.borrow()[name])
}
/// With some space around it, for the ring of the focus.
fn part(picture: &RgbaImage, at: Bounds<Pixels>) -> RgbaImage {
    let at = at.dilate(px(7.0));
    let whole = |v: Pixels| f32::from(v).max(0.0) as u32;
    imageops::crop_imm(
        picture,
        whole(at.left()),
        whole(at.top()),
        whole(at.size.width),
        whole(at.size.height),
    )
    .to_image()
}

#[test]
fn the_whole_gallery_at_two_scales() {
    let mut studio = open();
    save("gallery-1x", &studio.picture());
    studio.scale(2.0);
    let picture = studio.picture();
    assert_eq!((picture.width(), picture.height()), (SIZE.0 as u32 * 2, SIZE.1 as u32 * 2));
    save("gallery-2x", &picture);
}

/// Every part looks different under the mouse, and a button also while it is pressed. One picture has all of them.
#[test]
fn parts_answer_to_the_mouse() {
    let mut studio = open();
    let nowhere = point(px(1.0), px(1.0));
    studio.point_at(nowhere);
    let calm = studio.picture();
    let mut rows = vec![];
    let mut seen = std::collections::HashSet::new();
    for name in PARTS.into_iter().filter(|n| seen.insert(*n)) {
        let at = place(&mut studio, name);
        // Large parts have something to point at in their corner or in their middle.
        let position = match name {
            "stepper" => at.top_right() + point(px(-30.0), px(55.0)),
            "price" => at.origin + point(px(18.0), px(18.0)),
            "segments" => at.top_right() + point(px(-40.0), px(18.0)),
            "tiles" => at.origin + point(px(200.0), px(20.0)),
            "stat" => at.bottom_left() + point(px(90.0), px(-50.0)),
            "switch" => at.origin + point(px(10.0), px(9.0)),
            _ => at.center(),
        };
        studio.point_at(position);
        let hover = studio.picture();
        let still = matches!(name, "switch" | "scroll");
        assert!(
            still || part(&hover, at) != part(&calm, at),
            "{name} does not answer to the mouse"
        );
        studio.press(position);
        let pressed = studio.picture();
        // Away first, so that nothing is clicked.
        studio.point_at(nowhere);
        studio.release(nowhere);
        rows.push([&calm, &hover, &pressed].map(|p| part(p, at)).to_vec());
    }
    save("states-mouse", &sheet(&rows));
}

/// Tab visits every part once, in the order in which people read, and the ring shows where it is.
#[test]
fn tab_visits_the_parts_in_order() {
    let mut studio = open();
    // The keyboard is in use, but nothing has the focus.
    studio.key("escape");
    let calm = studio.picture();
    let mut visited = vec![];
    let mut rows = vec![];
    // Two inputs without a name in the list have the focus too.
    for _ in 0..PARTS.len() - NO_FOCUS.len() + 2 {
        studio.key("tab");
        let now = studio.picture();
        let mut names = PARTS;
        names.sort_unstable();
        for name in names.into_iter().collect::<std::collections::BTreeSet<_>>() {
            let at = place(&mut studio, name);
            if part(&now, at) != part(&calm, at) {
                visited.push(name);
                rows.push(vec![part(&calm, at), part(&now, at)]);
            }
        }
    }
    let expected: Vec<_> = PARTS.into_iter().filter(|n| !NO_FOCUS.contains(n)).collect();
    save("states-focus", &sheet(&rows));
    assert_eq!(visited, expected);
}

/// What opens over the page.
#[test]
fn an_open_list_and_a_tooltip() {
    let mut studio = open();
    let calm = studio.picture();
    let field = place(&mut studio, "select");
    studio.press(field.center());
    studio.release(field.center());
    studio.point_at(field.center() + point(px(0.0), px(90.0)));
    let list = studio.picture();
    save("over-select", &list);
    assert_ne!(calm, list);
    studio.key("escape");
    let bin = place(&mut studio, "bin");
    studio.point_at(bin.center());
    let before = studio.picture();
    studio.wait(600);
    let tip = studio.picture();
    save("over-tooltip", &tip);
    assert_ne!(before, tip);
}
/// The bars, the ring and the letters in the middle of their way.
#[test]
fn moving_parts_move() {
    let mut studio = open();
    let mut before = studio.picture();
    for (name, ms) in [("moving-0.2", 200), ("moving-0.8", 600)] {
        studio.wait(ms);
        let now = studio.picture();
        assert_ne!(before, now, "{name}");
        save(name, &now);
        before = now;
    }
}

/// The pictures of each row side by side, the rows below each other in two columns.
fn sheet(rows: &[Vec<RgbaImage>]) -> RgbaImage {
    let width = |row: &Vec<RgbaImage>| row.iter().map(|p| p.width() + 10).sum::<u32>();
    let (wide, narrow): (Vec<_>, Vec<_>) = rows.iter().partition(|r| width(r) > 720);
    let height = |rows: &[&Vec<RgbaImage>]| rows.iter().map(|r| r[0].height() + 6).sum::<u32>();
    let left = narrow.iter().map(|r| width(r)).max().unwrap_or(0);
    let right = wide.iter().map(|r| width(r)).max().unwrap_or(0);
    let mut out = RgbaImage::from_pixel(
        left + right,
        height(&wide).max(height(&narrow)),
        image::Rgba([8, 15, 32, 255]),
    );
    for (rows, start) in [(narrow, 0), (wide, left)] {
        let mut y = 0;
        for row in rows {
            let mut x = start;
            for picture in row {
                imageops::replace(&mut out, picture, i64::from(x), i64::from(y));
                x += picture.width() + 10;
            }
            y += row[0].height() + 6;
        }
    }
    out
}
