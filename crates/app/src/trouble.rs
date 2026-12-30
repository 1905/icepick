//! What the user sees when Icepick cannot start: a small window with the reason, instead of nothing.
use gpui::{
    App, AppContext, Bounds, Context, FocusHandle, InteractiveElement, IntoElement, ParentElement, QuitMode, Render,
    SharedString, Styled, TitlebarOptions, Window, WindowBounds, WindowOptions, div, px, size,
};
use icepick_model::EDITION;
use icepick_ui::{
    keys::{Next, Previous},
    parts::{Button, Look, button},
    theme::*,
};
use std::sync::atomic::{AtomicBool, Ordering};

static BLIND: AtomicBool = AtomicBool::new(false);
/// The program ended because it had no window.
pub fn was_blind() -> bool {
    BLIND.load(Ordering::Relaxed)
}

type Again = Box<dyn FnOnce(&mut App)>;
struct Trouble {
    text: SharedString,
    again: Option<Again>,
    /// The button that Enter presses.
    first: FocusHandle,
}
impl Trouble {
    fn try_again(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(again) = self.again.take() {
            // Without it the program would end with its last window.
            cx.set_quit_mode(QuitMode::Explicit);
            window.remove_window();
            again(cx);
        }
    }
}
impl Render for Trouble {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let first = |b: Button| b.focus(&self.first).ring();
        let again = cx.listener(|this, _: &gpui::ClickEvent, window, cx| this.try_again(window, cx));
        let again = self
            .again
            .is_some()
            .then(|| first(button("again", "Try again").look(Look::Go).tall().on_click(again)));
        let quit = button("quit", "Quit").tall().on_click(|_, _, cx| cx.quit());
        let quit = if again.is_some() { quit } else { first(quit) };
        div()
            .on_action(|_: &Next, window, cx| window.focus_next(cx))
            .on_action(|_: &Previous, window, cx| window.focus_prev(cx))
            .size_full()
            .bg(WINDOW)
            .body()
            .flex()
            .flex_col()
            .justify_between()
            .p(px(24.0))
            .child(
                div()
                    .child(div().title().child("Icepick cannot start"))
                    .child(div().mt(px(8.0)).text_color(SOFT).child(self.text.clone())),
            )
            .child(div().flex().gap(px(8.0)).children(again).child(quit))
    }
}
/// The program ends with this window. `again`: what the user can try once more.
pub fn show(text: String, again: Option<Again>, cx: &mut App) {
    tracing::error!("Icepick cannot start: {text}");
    if crate::update::on_trial() {
        // The version before knows whether it is the fault of this one, and it can come back.
        BLIND.store(true, Ordering::Relaxed);
        return cx.quit();
    }
    cx.set_quit_mode(QuitMode::LastWindowClosed);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(460.0), px(230.0)), cx))),
        titlebar: Some(TitlebarOptions {
            title: Some(EDITION.name.into()),
            ..TitlebarOptions::default()
        }),
        is_resizable: false,
        app_id: Some(EDITION.id.into()),
        ..WindowOptions::default()
    };
    let window = cx.open_window(options, |window, cx| {
        cx.new(|cx| {
            let first = cx.focus_handle();
            window.focus(&first, cx);
            Trouble {
                text: text.into(),
                again,
                first,
            }
        })
    });
    cx.spawn(async move |cx| {
        if let Err(e) = window.await {
            cx.update(|cx| no_window(&e, cx));
        }
    })
    .detach();
    cx.activate(true);
}
/// Without a window only the terminal and the log are left. A program that nobody can see must not go on.
pub fn no_window(why: &dyn std::fmt::Display, cx: &mut App) {
    let help = if cfg!(target_os = "linux") {
        " It needs a graphics driver with Vulkan or OpenGL."
    } else {
        ""
    };
    tracing::error!("Icepick cannot open its window: {why}");
    eprintln!("Icepick cannot open its window.{help} A GPU that is on stays on.\n{why}");
    BLIND.store(true, Ordering::Relaxed);
    cx.quit();
}
