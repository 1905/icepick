//! All parts in one window: `cargo run -p icepick-ui --example gallery --features window`.
mod view;

use gpui::{AppContext, Bounds, WindowBounds, WindowOptions, px, size};

fn main() {
    gpui_platform::application().run(|cx| {
        if let Err(e) = icepick_ui::init(cx) {
            eprintln!("The fonts do not load: {e}");
            return cx.quit();
        }
        let bounds = Bounds::centered(None, size(px(view::SIZE.0), px(view::SIZE.1)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            ..WindowOptions::default()
        };
        let window = cx.open_window(options, |window, cx| cx.new(|cx| view::Gallery::new(window, cx)));
        cx.spawn(async move |cx| {
            if let Err(e) = window.await {
                eprintln!("The window does not open: {e}");
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true);
    });
}
