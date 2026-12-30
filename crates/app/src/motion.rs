//! Whoever switched off movement in the settings of the computer gets none here either.
use gpui::App;

/// A Mac is asked every second, see `program`.
#[cfg(target_os = "macos")]
pub fn follow_system(cx: &mut App) {
    cx.set_reduce_motion(crate::mac::reduce_motion());
}
/// GNOME and what builds on it. Other desktops have no common place for it.
#[cfg(not(target_os = "macos"))]
pub fn follow_system(cx: &mut App) {
    let asked = cx.background_executor().spawn(async {
        let mut ask = std::process::Command::new("gsettings");
        ask.args(["get", "org.gnome.desktop.interface", "enable-animations"]);
        ask.output().is_ok_and(|answer| answer.stdout.trim_ascii() == b"false")
    });
    cx.spawn(async move |cx| {
        if asked.await {
            cx.update(|cx| cx.set_reduce_motion(true));
        }
    })
    .detach();
}
