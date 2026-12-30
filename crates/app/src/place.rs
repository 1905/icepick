//! Size and place of the window, kept for the next start.
use gpui::{App, Bounds, Pixels, Window, WindowBounds, point, px, size};
use icepick_ui::theme::{MIN_HEIGHT, MIN_WIDTH};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Counted from the corner of its display.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Place {
    display: Option<String>,
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    maximized: bool,
}
impl Place {
    pub const FILE: &str = "window.json";

    pub fn of(window: &Window, cx: &App) -> Self {
        let (bounds, maximized) = match window.window_bounds() {
            WindowBounds::Windowed(bounds) => (bounds, false),
            WindowBounds::Maximized(bounds) | WindowBounds::Fullscreen(bounds) => (bounds, true),
        };
        Self {
            display: window.display(cx).and_then(|d| Some(d.uuid().ok()?.to_string())),
            left: bounds.origin.x.into(),
            top: bounds.origin.y.into(),
            width: bounds.size.width.into(),
            height: bounds.size.height.into(),
            maximized,
        }
    }
    /// A file that nobody understands is the same as none.
    pub fn read(file: &Path) -> Option<Self> {
        serde_json::from_slice(&std::fs::read(file).ok()?).ok()
    }
    pub fn write(&self, file: &Path) -> std::io::Result<()> {
        std::fs::write(file, serde_json::to_vec(self)?)
    }
    /// Where the window opens now. The display may be gone or smaller than last time.
    pub fn bounds(&self, cx: &App) -> Option<(gpui::DisplayId, WindowBounds)> {
        let named = |d: &std::rc::Rc<dyn gpui::PlatformDisplay>| d.uuid().ok().map(|id| id.to_string()) == self.display;
        let display = cx.displays().into_iter().find(named).or_else(|| cx.primary_display())?;
        let bounds = fit(self.wanted(), display.visible_bounds());
        let bounds = if self.maximized {
            WindowBounds::Maximized(bounds)
        } else {
            WindowBounds::Windowed(bounds)
        };
        Some((display.id(), bounds))
    }
    fn wanted(&self) -> Bounds<Pixels> {
        Bounds::new(point(px(self.left), px(self.top)), size(px(self.width), px(self.height)))
    }
}
/// Completely on the screen, and never smaller than the window may be.
fn fit(wanted: Bounds<Pixels>, screen: Bounds<Pixels>) -> Bounds<Pixels> {
    let least = size(MIN_WIDTH, MIN_HEIGHT);
    let size = wanted.size.min(&screen.size).max(&least);
    let room = screen.bottom_right() - point(size.width, size.height);
    Bounds::new(wanted.origin.min(&room).max(&screen.origin), size)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }
    #[test]
    fn a_window_comes_back_where_it_was() {
        let screen = bounds(0.0, 25.0, 1440.0, 875.0);
        let place = bounds(300.0, 100.0, 900.0, 600.0);
        assert_eq!(fit(place, screen), place);
    }
    #[test]
    fn a_window_is_never_lost_beside_the_screen() {
        let screen = bounds(0.0, 25.0, 1440.0, 875.0);
        assert_eq!(
            fit(bounds(2500.0, -40.0, 900.0, 600.0), screen),
            bounds(540.0, 25.0, 900.0, 600.0)
        );
        assert_eq!(
            fit(bounds(-3000.0, 3000.0, 900.0, 600.0), screen),
            bounds(0.0, 300.0, 900.0, 600.0)
        );
        // A large window on a display that is small now, and nonsense from a file.
        assert_eq!(fit(bounds(0.0, 0.0, 4000.0, 3000.0), screen), screen);
        assert_eq!(fit(bounds(10.0, 30.0, 1.0, 1.0), screen), bounds(10.0, 30.0, 720.0, 580.0));
    }
    #[test]
    fn a_broken_file_is_no_place() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(Place::FILE);
        assert_eq!(Place::read(&file), None);
        std::fs::write(&file, "{\"left\":").unwrap();
        assert_eq!(Place::read(&file), None);
        let place = Place {
            display: Some("a".into()),
            left: 1.0,
            top: 2.0,
            width: 900.0,
            height: 600.0,
            maximized: false,
        };
        place.write(&file).unwrap();
        assert_eq!(Place::read(&file), Some(place));
    }
}
