//! Windows without a display. Software Vulkan is enough: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`.
//! `SHOTS=<folder>` keeps the pictures.
#![allow(dead_code, reason = "each test uses another part of it")]
pub mod waiting;

use gpui::{
    App, Context, Entity, HeadlessAppContext, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    Pixels, PlatformInput, Point, Render, ScrollDelta, ScrollEvent, Window, WindowHandle, px, size,
};
use icepick_ui::Hooks;
use image::RgbaImage;
use std::{sync::Arc, time::Duration};

/// The clock of the scenes, and a program around the window that does nothing.
pub struct Still;
impl Hooks for Still {
    fn now(&self) -> icepick_model::Time {
        icepick_fakes::now()
    }
    /// Makassar.
    fn zone(&self) -> fn(icepick_model::Time) -> chrono::FixedOffset {
        |_| chrono::FixedOffset::east_opt(8 * 3600).unwrap()
    }
    fn build(&self) -> icepick_model::Build {
        icepick_model::Build::read("0.3.0", Some("v0.3.0-0-g2b06b1e3a 1798107600"))
    }
    fn licenses(&self) -> Option<std::path::PathBuf> {
        Some("LICENSES.txt".into())
    }
    fn log_path(&self) -> Option<std::path::PathBuf> {
        Some("logs".into())
    }
    fn quit(&self, _: &mut App) {}
    fn stop_and_quit(&self, _: &mut App) {}
    fn open_link(&self, _: &str, _: &mut App) {}
}

/// One window for many pictures: a new one costs a new renderer with all its shaders.
pub struct Studio<V: Render + 'static> {
    pub cx: HeadlessAppContext,
    pub window: WindowHandle<V>,
}
impl<V: Render + 'static> Studio<V> {
    pub fn open(width: f32, height: f32, build: impl FnOnce(&mut Window, &mut Context<V>) -> V) -> Self {
        let text = Arc::new(gpui_renderer_wgpu::CosmicTextSystem::new_without_system_fonts("Inter"));
        let mut cx = HeadlessAppContext::with_platform(text, Arc::new(()), gpui_platform::current_headless_renderer);
        cx.update(icepick_ui::init).unwrap();
        #[cfg(target_os = "macos")]
        cx.update(|cx| {
            let fonts: [&'static [u8]; 4] = [
                include_bytes!("../../assets/fonts/Inter-Regular.ttf"),
                include_bytes!("../../assets/fonts/Inter-Medium.ttf"),
                include_bytes!("../../assets/fonts/Inter-SemiBold.ttf"),
                include_bytes!("../../assets/fonts/JetBrainsMono-Regular.ttf"),
            ];
            cx.text_system().add_fonts(fonts.map(std::borrow::Cow::Borrowed).to_vec())
        })
        .unwrap();
        let window = cx
            .open_window(size(px(width), px(height)), |window, cx| {
                gpui::AppContext::new(cx, |cx| build(window, cx))
            })
            .unwrap();
        cx.run_until_parked();
        Self { cx, window }
    }
    pub fn scale(&mut self, scale: f32) {
        self.cx.simulate_window_scale_factor_change(self.window.into(), scale);
    }
    /// Shows another root in the same window.
    pub fn show(&mut self, build: impl FnOnce(&mut Window, &mut Context<V>) -> V) -> Entity<V> {
        let root = self.with(|window, cx| window.replace_root(cx, build));
        self.cx.run_until_parked();
        root
    }
    pub fn with<R>(&mut self, f: impl FnOnce(&mut Window, &mut App) -> R) -> R {
        self.cx
            .update_window(self.window.into(), |_, window, cx| f(window, cx))
            .unwrap()
    }
    pub fn picture(&mut self) -> RgbaImage {
        self.cx.run_until_parked();
        self.cx.capture_screenshot(self.window.into()).unwrap()
    }
    pub fn wait(&mut self, ms: u64) {
        self.cx.advance_clock(Duration::from_millis(ms));
        self.cx.run_until_parked();
    }
    fn event(&mut self, event: PlatformInput) {
        self.with(|window, cx| window.dispatch_event(event, cx));
        self.cx.run_until_parked();
    }
    pub fn point_at(&mut self, position: Point<Pixels>) {
        self.event(PlatformInput::MouseMove(MouseMoveEvent {
            position,
            pressed_button: None,
            modifiers: Modifiers::default(),
        }));
    }
    pub fn press(&mut self, position: Point<Pixels>) {
        self.event(PlatformInput::MouseDown(MouseDownEvent {
            button: MouseButton::Left,
            position,
            modifiers: Modifiers::default(),
            click_count: 1,
            first_mouse: false,
        }));
    }
    pub fn release(&mut self, position: Point<Pixels>) {
        self.event(PlatformInput::MouseUp(MouseUpEvent {
            button: MouseButton::Left,
            position,
            modifiers: Modifiers::default(),
            click_count: 1,
        }));
    }
    /// Down is negative.
    pub fn scroll(&mut self, position: Point<Pixels>, by: f32) {
        self.event(PlatformInput::Scroll(ScrollEvent {
            position,
            delta: ScrollDelta::Pixels(gpui::point(px(0.0), px(by))),
            ..Default::default()
        }));
    }
    /// Types into the part with the focus.
    pub fn write(&mut self, text: &str) {
        for letter in text.chars() {
            // The letters of a test live as long as the test.
            let letter: &'static str = match letter {
                '\n' => "shift-enter",
                letter => Box::leak(letter.to_string().into_boxed_str()),
            };
            self.key(letter);
        }
        self.cx.run_until_parked();
    }
    /// Down and up again. A button acts when Enter goes up.
    pub fn strike(&mut self, key: &'static str) {
        self.key(key);
        let keystroke = Keystroke::parse(key).unwrap();
        self.event(PlatformInput::KeyUp(gpui::KeyUpEvent { keystroke }));
    }
    pub fn key(&mut self, key: &'static str) {
        let stroke = Keystroke::parse(key).unwrap();
        self.with(|window, cx| window.dispatch_keystroke(stroke, cx));
        self.cx.run_until_parked();
    }
}
pub fn save(name: &str, picture: &RgbaImage) {
    if let Ok(folder) = std::env::var("SHOTS") {
        std::fs::create_dir_all(&folder).unwrap();
        picture.save(format!("{folder}/{name}.png")).unwrap();
    }
}
