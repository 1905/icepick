//! A picture of every scene. `ONLY=<part of a name>` picks some, `WIDTH=720`, `HEIGHT=900` and `SCALE=1` change the window.
#![allow(clippy::unwrap_used)]
mod studio;

use gpui::{App, px};
use icepick_fakes::{FakeBackend, scenes};
use icepick_model::{Ai, Build, Provider, Stage, Stuck, Update};
use icepick_ui::{Hooks, OpenCodeApp, Page, Root, Tab};
use icepick_view::Ask;
use std::rc::Rc;
use studio::{Still, Studio, save};

fn number(name: &str, usual: f32) -> f32 {
    std::env::var(name).ok().map_or(usual, |v| v.parse().unwrap())
}

#[test]
fn every_scene_can_be_drawn() {
    let only = std::env::var("ONLY").unwrap_or_default();
    let (width, height, scale) = (number("WIDTH", 960.0), number("HEIGHT", 640.0), number("SCALE", 2.0));
    let first = FakeBackend::new(scenes::get("off").unwrap());
    let mut studio = Studio::open(width, height, |window, cx| Root::new(first, Rc::new(Still), window, cx));
    studio.scale(scale);
    for scene in scenes::all().into_iter().filter(|s| s.name.contains(&only)) {
        let backend = FakeBackend::new(scene.snapshot);
        studio.show(|window, cx| Root::new(backend, Rc::new(Still), window, cx));
        // Pages come in softly.
        studio.wait(400);
        let picture = studio.picture();
        assert_eq!(picture.width(), (width * scale) as u32);
        assert!(
            picture.pixels().any(|p| p != picture.get_pixel(0, 0)),
            "{} is empty",
            scene.name
        );
        save(scene.name, &picture);
    }
}

#[test]
fn a_question_lies_over_the_window() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    let mut studio = Studio::open(860.0, 580.0, |window, cx| Root::new(new("ready"), Rc::new(Still), window, cx));
    studio.wait(400);
    let plain = studio.picture();
    let root = studio.window.root(&mut studio.cx).unwrap();
    studio.with(|window, cx| root.update(cx, |root, cx| root.question(Ask::Stop, window, cx)));
    let question = studio.picture();
    save("over-question", &question);
    assert_ne!(plain, question);
}
/// OpenCode Desktop detected hooks for screenshot rendering.
struct WithOpenCode;
impl Hooks for WithOpenCode {
    fn now(&self) -> icepick_model::Time {
        Still.now()
    }
    fn zone(&self) -> fn(icepick_model::Time) -> chrono::FixedOffset {
        Still.zone()
    }
    fn build(&self) -> Build {
        Still.build()
    }
    fn licenses(&self) -> Option<std::path::PathBuf> {
        Still.licenses()
    }
    fn log_path(&self) -> Option<std::path::PathBuf> {
        Still.log_path()
    }
    fn quit(&self, _: &mut App) {}
    fn stop_and_quit(&self, _: &mut App) {}
    fn open_link(&self, _: &str, _: &mut App) {}
    fn opencode_app(&self) -> OpenCodeApp {
        OpenCodeApp {
            desktop: Some("/Applications/OpenCode.app".into()),
            cli: true,
            configured: true,
        }
    }
}
/// The OpenCode setup sheet and Ready-screen Desktop CTA at 860 px and 720 px.
#[test]
fn the_opencode_sheet_can_be_drawn() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    for width in [860.0, 720.0] {
        let mut studio = Studio::open(width, 580.0, |window, cx| Root::new(new("ready"), Rc::new(Still), window, cx));
        studio.scale(2.0);
        // Ready screen with OpenCode Desktop detected (active and waiting).
        for (scene, suffix) in [("ready", "ready-desktop"), ("ready-first", "ready-first-desktop")] {
            studio.show(|window, cx| Root::new(new(scene), Rc::new(WithOpenCode), window, cx));
            studio.wait(400);
            save(&format!("{suffix}-{width}"), &studio.picture());
        }
        // OpenCode sheet without Desktop installed, and with Desktop installed.
        for (name, with_desktop) in [("opencode-sheet", false), ("opencode-sheet-desktop", true)] {
            let hooks: Rc<dyn Hooks> = if with_desktop { Rc::new(WithOpenCode) } else { Rc::new(Still) };
            let root = studio.show(|window, cx| Root::new(new("ready"), hooks, window, cx));
            studio.wait(400);
            let plain = studio.picture();
            studio.with(|window, cx| root.update(cx, |root, cx| root.open_opencode(window, cx)));
            let sheet = studio.picture();
            assert_ne!(plain, sheet, "{name}-{width}");
            save(&format!("{name}-{width}"), &sheet);
        }
    }
}
/// The GPU VPN "Use in apps" setup sheet at 860 px and 720 px.
#[test]
fn the_vpn_sheet_can_be_drawn() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    for width in [860.0, 720.0] {
        let mut studio = Studio::open(width, 580.0, |window, cx| {
            Root::new(new("ready-vpn"), Rc::new(Still), window, cx)
        });
        studio.scale(2.0);
        let root = studio.show(|window, cx| Root::new(new("ready-vpn"), Rc::new(Still), window, cx));
        studio.wait(400);
        let plain = studio.picture();
        studio.with(|window, cx| root.update(cx, |root, cx| root.open_vpn_sheet(window, cx)));
        let sheet = studio.picture();
        assert_ne!(plain, sheet, "vpn-sheet-{width}");
        save(&format!("vpn-sheet-{width}"), &sheet);
    }
}
/// From the empty form to each answer. Nothing may move when it comes.
#[test]
fn the_form_of_a_provider_can_be_drawn() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    let mut studio = Studio::open(860.0, 580.0, |window, cx| Root::new(new("setup"), Rc::new(Still), window, cx));
    studio.scale(2.0);
    for (name, scene, provider, key) in [
        ("new", "setup", Provider::Lium, ""),
        (
            "works",
            "setup",
            Provider::Lium,
            "liu_a_good_key_with_as_many_letters_as_usual_84dd",
        ),
        ("refused", "setup", Provider::Vast, "a_bad_key_with_as_many_letters_as_usual"),
        (
            "silent",
            "setup",
            Provider::RunPod,
            "a_slow_key_with_as_many_letters_as_usual",
        ),
        ("edit", "off", Provider::Lium, ""),
        (
            "edit-works",
            "off",
            Provider::Lium,
            "liu_a_good_key_with_as_many_letters_as_usual_84dd",
        ),
        ("edit-cloud", "off", Provider::RunPod, ""),
        (
            "edit-needed",
            "ready",
            Provider::Lium,
            "liu_a_good_key_with_as_many_letters_as_usual_84dd",
        ),
    ] {
        let root = studio.show(|window, cx| Root::new(new(scene), Rc::new(Still), window, cx));
        studio.wait(400);
        let plain = studio.picture();
        studio.with(|window, cx| root.update(cx, |root, cx| root.edit_provider(provider, window, cx)));
        studio.write(key);
        studio.wait(800);
        let form = studio.picture();
        save(&format!("sheet-{name}"), &form);
        assert_ne!(plain, form);
    }
}

#[test]
fn every_question_can_be_drawn() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    let mut studio = Studio::open(860.0, 580.0, |window, cx| Root::new(new("ready"), Rc::new(Still), window, cx));
    for (scene, ask) in [
        ("off-unsure", Ask::Start),
        ("starting-rent", Ask::Stop),
        ("starting-download", Ask::Stop),
        ("failed-start", Ask::Stop),
        ("ready", Ask::Quit),
        ("stopping", Ask::Quit),
        ("ready", Ask::NewKey),
        ("ready", Ask::Remove(icepick_model::Provider::Lium)),
        ("ready", Ask::Remove(icepick_model::Provider::Vast)),
    ] {
        let root = studio.show(|window, cx| Root::new(new(scene), Rc::new(Still), window, cx));
        studio.wait(400);
        let plain = studio.picture();
        studio.with(|window, cx| root.update(cx, |root, cx| root.question(ask, window, cx)));
        let asked = studio.picture();
        assert_ne!(plain, asked, "{scene} {ask:?}");
        let name = format!("ask-{scene}-{ask:?}").replace(['(', ')'], "-");
        save(name.trim_end_matches('-'), &asked);
    }
}
/// The scenes with a newer Icepick.
struct Newer(Stage);
impl Hooks for Newer {
    fn now(&self) -> icepick_model::Time {
        Still.now()
    }
    fn zone(&self) -> fn(icepick_model::Time) -> chrono::FixedOffset {
        Still.zone()
    }
    fn build(&self) -> Build {
        Still.build()
    }
    fn licenses(&self) -> Option<std::path::PathBuf> {
        Still.licenses()
    }
    fn log_path(&self) -> Option<std::path::PathBuf> {
        Still.log_path()
    }
    fn quit(&self, _: &mut App) {}
    fn stop_and_quit(&self, _: &mut App) {}
    fn open_link(&self, _: &str, _: &mut App) {}
    fn update(&self) -> Option<Update> {
        let line = "Code edits are 13 to 14 % faster, a session with tools 12 to 15 %, long texts are read 6 to 8 % faster.\n";
        Some(Update {
            version: "0.3.1".into(),
            notes: line.repeat(9),
            page: "https://github.com/1905/icepick/releases/latest/download/icepick-0.5.2-linux-x86_64.tar.gz".into(),
            stage: self.0.clone(),
        })
    }
}
#[test]
fn the_line_about_a_newer_icepick() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    let after = |program: Option<&str>| Stage::Ready {
        after: program.map(Into::into),
    };
    for width in [720.0, 860.0, 1200.0] {
        let mut studio = Studio::open(width, 580.0, |window, cx| Root::new(new("off"), Rc::new(Still), window, cx));
        for (scene, stage, page, name) in [
            ("off", after(None), Page::Main, "ready"),
            ("ready", after(None), Page::Main, "ready-gpu-on"),
            ("starting-download", after(None), Page::Main, "ready-starting"),
            ("starting-silent", after(None), Page::Main, "ready-silent"),
            ("failed-stop", after(None), Page::Main, "ready-failed"),
            ("setup", after(None), Page::Main, "ready-setup"),
            (
                "off",
                after(Some("icepick mcp")),
                Page::Settings(Tab::General),
                "ready-other-program",
            ),
            ("off", after(None), Page::Settings(Tab::Log), "ready-log"),
            ("off", Stage::Found { failed: false }, Page::Settings(Tab::Providers), "found"),
            ("off", Stage::Found { failed: true }, Page::Main, "found-failed"),
            ("off", Stage::Loading, Page::Main, "loading"),
            ("off", Stage::Stuck(Stuck::Closed), Page::Main, "stuck"),
            ("off", Stage::Stuck(Stuck::Hidden), Page::Main, "stuck-hidden"),
        ] {
            let root = studio.show(|window, cx| Root::new(new(scene), Rc::new(Still), window, cx));
            studio.with(|_, cx| root.update(cx, |root, cx| root.go(page, cx)));
            studio.wait(400);
            let without = studio.picture();
            let root = studio.show(|window, cx| Root::new(new(scene), Rc::new(Newer(stage)), window, cx));
            studio.with(|_, cx| root.update(cx, |root, cx| root.go(page, cx)));
            studio.wait(400);
            let picture = studio.picture();
            assert_ne!(without, picture, "{name}");
            save(&format!("update-{name}-{width}"), &picture);
            if scene == "starting-silent" {
                studio.scroll(gpui::point(px(width - 200.0), px(400.0)), -500.0);
                let bottom = studio.picture();
                assert_ne!(picture, bottom, "the last steps must remain reachable");
                save(&format!("update-{name}-bottom-{width}"), &bottom);
            }
        }
        studio.show(|window, cx| Root::new(new("off"), Rc::new(Newer(after(None))), window, cx));
        studio.wait(400);
        // "What is new" stands right beside the notice title below the header bar.
        let rail = f32::from(icepick_ui::theme::sidebar_width(px(width), None));
        let pane_w = (width - rail).min(f32::from(icepick_ui::theme::MAX_WIDTH) - rail);
        let pane_x = rail + ((width - rail) - pane_w) / 2.0;
        let side = f32::from(icepick_ui::theme::pane_side(px(width)));
        let head_h = if width < f32::from(icepick_ui::theme::SIDEBAR_COLLAPSE_AT) {
            58.0
        } else {
            68.0
        };
        let news = gpui::point(px(pane_x + side + 188.0), px(head_h + 15.0));
        studio.press(news);
        studio.release(news);
        studio.wait(400);
        save(&format!("update-news-{width}"), &studio.picture());
    }
}
/// The choice of the model and what it changes. What tools are told is the same for both.
#[test]
fn the_settings_with_each_model() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    for width in [720.0, 860.0] {
        let mut studio = Studio::open(width, 800.0, |window, cx| Root::new(new("off"), Rc::new(Still), window, cx));
        let mut seen = vec![];
        for (scene, tab, name) in [
            ("off", Tab::General, "general-qwen"),
            ("off-muse", Tab::General, "general-muse"),
        ] {
            let root = studio.show(|window, cx| Root::new(new(scene), Rc::new(Still), window, cx));
            studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Settings(tab), cx)));
            studio.wait(400);
            let picture = studio.picture();
            assert!(!seen.contains(&picture), "{name} looks like another page");
            save(&format!("settings-{name}-{width}"), &picture);
            seen.push(picture);
        }
    }
}
/// The list below the Provider filter on Market, with the money at each provider.
#[test]
fn the_providers_with_their_money() {
    for width in [720.0, 960.0, 1200.0] {
        let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
        let mut studio = Studio::open(width, 640.0, |window, cx| Root::new(new("off"), Rc::new(Still), window, cx));
        studio.scale(2.0);
        let mut seen = vec![];
        for scene in ["off", "off-trouble"] {
            let root = studio.show(|window, cx| Root::new(new(scene), Rc::new(Still), window, cx));
            studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Market, cx)));
            studio.wait(400);
            let rail = f32::from(icepick_ui::theme::sidebar_width(px(width), None));
            let pane_w = (width - rail).min(f32::from(icepick_ui::theme::MAX_WIDTH) - rail);
            let pane_x = rail + ((width - rail) - pane_w) / 2.0;
            let side = f32::from(icepick_ui::theme::pane_side(px(width)));
            let content_x = pane_x + side;
            let content_w = pane_w - 2.0 * side;
            let head_h = if width < f32::from(icepick_ui::theme::SIDEBAR_COLLAPSE_AT) {
                58.0
            } else {
                68.0
            };
            // Secondary filter bar: [Region] [Provider] [Order] [Refresh (~92px)].
            let provider_x = content_x + (content_w - 92.0 - 24.0) * 0.5 + 8.0;
            let field = gpui::point(px(provider_x), px(head_h + 97.0));
            studio.press(field);
            studio.release(field);
            studio.wait(400);
            let picture = studio.picture();
            assert!(!seen.contains(&picture), "{scene}");
            save(&format!("providers-{scene}-{width}"), &picture);
            seen.push(picture);
        }
    }
}
/// Both names at every width, and what is said while a GPU runs the other one.
#[test]
fn the_two_buttons_for_the_model() {
    for width in [720.0, 860.0, 1100.0] {
        let first = FakeBackend::new(scenes::get("off").unwrap());
        let mut studio = Studio::open(width, 620.0, |window, cx| Root::new(first, Rc::new(Still), window, cx));
        let mut seen = vec![];
        for (scene, ai, name) in [
            ("off", Ai::Qwen, "qwen"),
            ("off", Ai::Muse, "muse"),
            ("ready", Ai::Qwen, "gpu-on-qwen"),
            ("ready", Ai::Muse, "gpu-on-muse-next"),
        ] {
            let mut snapshot = scenes::get(scene).unwrap();
            snapshot.settings = snapshot.settings.with_ai(ai);
            let root = studio.show(|window, cx| Root::new(FakeBackend::new(snapshot), Rc::new(Still), window, cx));
            studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Settings(Tab::General), cx)));
            studio.wait(400);
            let picture = studio.picture();
            assert!(!seen.contains(&picture), "{name}");
            save(&format!("model-{name}-{width}"), &picture);
            seen.push(picture);
        }
        // With the ring of the keyboard.
        (0..12).for_each(|_| studio.key("tab"));
        save(&format!("model-focus-{width}"), &studio.picture());
    }
}
#[test]
fn the_machine_lies_below_the_speed() {
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    let (width, height) = (number("WIDTH", 960.0), number("HEIGHT", 640.0));
    let mut studio = Studio::open(width, height, |window, cx| {
        Root::new(new("ready"), Rc::new(Still), window, cx)
    });
    for name in ["ready", "ready-vpn", "ready-bare"] {
        let root = studio.show(|window, cx| Root::new(new(name), Rc::new(Still), window, cx));
        studio.wait(400);
        let speed = studio.picture();
        studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Connect, cx)));
        studio.wait(400);
        let machine = studio.picture();
        assert_ne!(speed, machine);
        save(&format!("machine-{name}"), &machine);
    }
}
/// Everything that comes from a provider can be longer than its place.
#[test]
fn long_names_push_nothing_away() {
    let normal = scenes::get("ready-quiet").unwrap();
    let mut long = normal.clone();
    let icepick_model::Phase::Ready(r) = &mut long.phase else {
        panic!("ready")
    };
    r.rental.offer.place.label = "Llanfairpwllgwyngyllgogerychwyrndrobwllllantysiliogogogoch, Wales".into();
    r.machine.cpu = "Intel Xeon Platinum 8592+ with a name that does not end so soon, second socket".into();
    r.rental.pod = "pod-".repeat(40);
    for width in [720.0, 960.0] {
        let mut studio = Studio::open(width, 640.0, |window, cx| {
            Root::new(FakeBackend::new(normal.clone()), Rc::new(Still), window, cx)
        });
        studio.scale(1.0);
        studio.wait(3000);
        let expected = studio.picture();
        let root = studio.show(|window, cx| Root::new(FakeBackend::new(long.clone()), Rc::new(Still), window, cx));
        studio.wait(3000);
        let picture = studio.picture();
        save(&format!("long-names-{width}"), &picture);
        let head_h = if width < f32::from(icepick_ui::theme::SIDEBAR_COLLAPSE_AT) {
            58u32
        } else {
            68u32
        };
        // A long location must never push the Dashboard title out of its space.
        let heading_end = if width < 820.0 { 210 } else { 350 };
        for y in 0..head_h {
            for x in 0..heading_end {
                assert_eq!(
                    picture.get_pixel(x, y),
                    expected.get_pixel(x, y),
                    "{width}: header moved at {x}, {y}"
                );
            }
        }
        // Only the header bar place pill changes; everything below the header stays pixel-identical.
        for (x, y, pixel) in picture.enumerate_pixels() {
            assert!(
                y < head_h || pixel == expected.get_pixel(x, y),
                "{width}: layout shifted below header at {x}, {y}"
            );
        }
        studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Connect, cx)));
        studio.wait(400);
        save(&format!("long-names-{width}-machine"), &studio.picture());
    }
}
/// A step that is done now draws its check, and the bar goes to its new value.
#[test]
fn a_step_gets_done() {
    let backend = FakeBackend::new(scenes::get("starting-image").unwrap());
    let given = backend.clone();
    let mut studio = Studio::open(860.0, 580.0, |window, cx| Root::new(given, Rc::new(Still), window, cx));
    studio.scale(2.0);
    studio.wait(400);
    backend.set(scenes::get("starting-download").unwrap());
    studio.cx.run_until_parked();
    let mut before = studio.picture();
    for ms in [100, 300, 1000] {
        studio.wait(ms);
        let now = studio.picture();
        assert_ne!(before, now);
        save(&format!("step-done-{ms}"), &now);
        before = now;
    }
}

/// Five Stats verification scenes covering 860/720 fold, live session, limit reached, and empty state.
#[test]
fn stats_screens_can_be_drawn() {
    use chrono::{TimeDelta, TimeZone, Utc};
    use icepick_model::{Closed, Limits, Phase, Ready, Rental, StopReason, Usd};
    use std::sync::Arc;

    // 7-day history matching SPEC.md preview reference ($14.82 total, $2.40 today, 8.45M tokens, 25h 55m).
    let now = icepick_fakes::now(); // 2026-12-23T14:32:10Z = 22:32 WITA
    let day_ago = |days: i64, hour_wita: i64, min: i64| {
        let base = Utc.with_ymd_and_hms(2026, 12, 23, 0, 0, 0).unwrap() - TimeDelta::days(days);
        base + TimeDelta::hours(hour_wita - 8) + TimeDelta::minutes(min)
    };
    let row = |ended, provider, gpu: &str, ai, cents, secs, written, reason| Closed {
        provider,
        spent: Usd::cents(cents),
        seconds: secs,
        ended,
        at_most: false,
        gpu: Some(gpu.into()),
        ai: Some(ai),
        place: Some("South Korea".into()),
        written,
        read: written * 10,
        reason: Some(reason),
        boot_id: None,
    };
    let history = vec![
        row(
            day_ago(6, 18, 20),
            Provider::Lium,
            "RTX 5090",
            Ai::Qwen,
            125,
            2 * 3600,
            720_000,
            StopReason::Manual,
        ),
        row(
            day_ago(5, 21, 10),
            Provider::RunPod,
            "RTX 5090",
            Ai::Qwen,
            275,
            4 * 3600 + 20 * 60,
            1_550_000,
            StopReason::Idle,
        ),
        row(
            day_ago(4, 15, 45),
            Provider::Vast,
            "RTX PRO 4000",
            Ai::Muse,
            160,
            3 * 3600 + 30 * 60,
            910_000,
            StopReason::TimeLimit,
        ),
        row(
            day_ago(3, 19, 15),
            Provider::Lium,
            "RTX 5090",
            Ai::Qwen,
            310,
            5 * 3600,
            1_820_000,
            StopReason::Manual,
        ),
        row(
            day_ago(2, 14, 0),
            Provider::Vast,
            "RTX 4090",
            Ai::Muse,
            88,
            2 * 3600 + 15 * 60,
            490_000,
            StopReason::Idle,
        ),
        row(
            day_ago(1, 20, 40),
            Provider::RunPod,
            "RTX 5090",
            Ai::Qwen,
            284,
            5 * 3600 + 24 * 60,
            1_610_000,
            StopReason::Manual,
        ),
        row(
            day_ago(0, 16, 12),
            Provider::Lium,
            "RTX 5090",
            Ai::Qwen,
            217,
            3 * 3600 + 4 * 60,
            1_210_000,
            StopReason::Idle,
        ),
        row(
            day_ago(0, 20, 4),
            Provider::Vast,
            "RTX PRO 4000",
            Ai::Qwen,
            23,
            22 * 60,
            140_000,
            StopReason::Failed,
        ),
    ];

    let mut normal = scenes::get("off").unwrap();
    normal.history = Arc::new(history.clone());
    normal.settings.daily_budget = Some(Usd::cents(500));
    normal.settings.monthly_budget = Some(Usd::cents(5_000));
    normal.settings.stop_at_budget = true;

    let mut live = scenes::get("ready").unwrap();
    live.history = Arc::new(history.clone());
    live.settings.daily_budget = Some(Usd::cents(500));
    live.settings.monthly_budget = Some(Usd::cents(5_000));
    live.settings.stop_at_budget = true;
    if let Phase::Ready(Ready { rental, .. }) = &mut live.phase {
        // ~$0.31 spent live at $0.63/hr (~29m 31s).
        rental.since = now - TimeDelta::seconds(1771);
        rental.limits = Some(Limits {
            idle_minutes: 30,
            ends: rental.since + TimeDelta::hours(12),
            context: 65_536,
            ai: Ai::Qwen,
            vpn_port: None,
            gpu: Some(rental.offer.gpu.clone()),
        });
    }

    let mut reached = normal.clone();
    let mut reached_hist = history;
    reached_hist.push(row(
        day_ago(0, 22, 10),
        Provider::Lium,
        "RTX 5090",
        Ai::Qwen,
        260,
        4 * 3600,
        1_400_000,
        StopReason::DailyBudget,
    ));
    reached.history = Arc::new(reached_hist);

    let mut empty = scenes::get("off-first").unwrap();
    empty.history = Arc::default();
    empty.settings.daily_budget = None;
    empty.settings.monthly_budget = None;
    empty.settings.stop_at_budget = false;

    for (name, width, height, snapshot) in [
        ("stats-normal-960", 960.0_f32, 640.0_f32, normal.clone()),
        ("stats-normal-720", 720.0_f32, 580.0_f32, normal),
        ("stats-live-960", 960.0_f32, 640.0_f32, live),
        ("stats-limit-reached-960", 960.0_f32, 640.0_f32, reached),
        ("stats-empty-960", 960.0_f32, 640.0_f32, empty),
    ] {
        let backend = FakeBackend::new(snapshot);
        let mut studio = Studio::open(width, height, |window, cx| Root::new(backend, Rc::new(Still), window, cx));
        studio.scale(2.0);
        let root = studio.window.root(&mut studio.cx).unwrap();
        studio.with(|window, cx| root.update(cx, |root, cx| root.open_stats(None, window, cx)));
        studio.wait(400);
        let picture = studio.picture();
        assert_eq!(picture.width(), (width * 2.0) as u32, "{name}");
        save(name, &picture);
    }
    let _ = Rental::spent;
}

/// Complete V3 Desktop Redesign visual verification screenshots rendered natively in GPUI.
#[test]
fn v3_redesign_screenshots() {
    use chrono::{TimeDelta, TimeZone, Utc};
    use icepick_model::{Closed, Limits, Phase, Ready, StopReason, Usd};
    use std::sync::Arc;

    let now = icepick_fakes::now();
    let day_ago = |days: i64, hour_wita: i64, min: i64| {
        let base = Utc.with_ymd_and_hms(2026, 12, 23, 0, 0, 0).unwrap() - TimeDelta::days(days);
        base + TimeDelta::hours(hour_wita - 8) + TimeDelta::minutes(min)
    };
    let hist_row = |ended, provider, gpu: &str, ai, cents, secs, written, reason| Closed {
        provider,
        spent: Usd::cents(cents),
        seconds: secs,
        ended,
        at_most: false,
        gpu: Some(gpu.into()),
        ai: Some(ai),
        place: Some("Frankfurt".into()),
        written,
        read: written * 10,
        reason: Some(reason),
        boot_id: None,
    };
    let history = Arc::new(vec![
        hist_row(
            day_ago(6, 18, 20),
            Provider::Lium,
            "RTX 5090",
            Ai::Qwen,
            125,
            7200,
            720_000,
            StopReason::Manual,
        ),
        hist_row(
            day_ago(5, 21, 10),
            Provider::RunPod,
            "RTX 5090",
            Ai::Qwen,
            275,
            15600,
            1_550_000,
            StopReason::Idle,
        ),
        hist_row(
            day_ago(4, 15, 45),
            Provider::Vast,
            "RTX PRO 4000",
            Ai::Muse,
            160,
            12600,
            910_000,
            StopReason::TimeLimit,
        ),
        hist_row(
            day_ago(3, 19, 15),
            Provider::Lium,
            "RTX 5090",
            Ai::Qwen,
            310,
            18000,
            1_820_000,
            StopReason::Manual,
        ),
        hist_row(
            day_ago(2, 14, 0),
            Provider::Vast,
            "RTX 4090",
            Ai::Muse,
            88,
            8100,
            490_000,
            StopReason::Idle,
        ),
        hist_row(
            day_ago(1, 20, 40),
            Provider::RunPod,
            "RTX 5090",
            Ai::Qwen,
            284,
            19440,
            1_610_000,
            StopReason::Manual,
        ),
        hist_row(
            day_ago(0, 16, 12),
            Provider::Lium,
            "RTX 5090",
            Ai::Qwen,
            217,
            11040,
            1_210_000,
            StopReason::Idle,
        ),
        hist_row(
            day_ago(0, 20, 4),
            Provider::Vast,
            "RTX PRO 4000",
            Ai::Qwen,
            23,
            1320,
            140_000,
            StopReason::Failed,
        ),
    ]);

    let mut off = scenes::get("off").unwrap();
    off.history = history.clone();
    off.settings.daily_budget = Some(Usd::cents(500));
    off.settings.monthly_budget = Some(Usd::cents(5_000));
    off.settings.stop_at_budget = true;

    // Enrich offers for V3 visual showcase so Market & 4-column GPU dropdown display the 5 measured GPUs
    // (unmeasured cards like RTX PRO 5000 stay hidden).
    let mut offers = (*off.market.offers).clone();
    if let Some(template) = offers.first().cloned() {
        let mk = |ref_id: &str, provider: Provider, gpu: &str, vram_gb: u32, cents: i64, place: &str| {
            let mut o = template.clone();
            o.id = icepick_model::OfferId {
                provider,
                reference: ref_id.into(),
            };
            o.gpu.name = gpu.into();
            o.gpu.vram_gb = vram_gb;
            o.gpu.vram_mib = None;
            o.price = Usd::cents(cents);
            o.place.label = place.into();
            o
        };
        offers.push(mk("v3-pro4500", Provider::Lium, "RTX PRO 4500", 32, 42, "Frankfurt"));
        offers.push(mk("v3-pro4000", Provider::Vast, "RTX PRO 4000", 24, 34, "Netherlands"));
        offers.push(mk("v3-pro5000", Provider::Lium, "RTX PRO 5000", 48, 89, "Finland"));
        offers.push(mk("v3-4090", Provider::Vast, "RTX 4090", 24, 38, "Poland"));
        offers.push(mk("v3-3090", Provider::Vast, "RTX 3090", 24, 22, "Sweden"));
    }
    off.market.offers = Arc::new(offers);

    // 1. Dashboard Off (Best pick + Today angled bar)
    let mut studio = Studio::open(960.0, 640.0, |window, cx| {
        Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx)
    });
    studio.scale(2.0);
    studio.wait(400);
    save("v3-01-dashboard-off", &studio.picture());

    // 2. Dashboard Off with a manually picked secondary offer (RTX PRO 4500 · Lium · Frankfurt + Reset to Best pick)
    let alt_offer = off
        .market
        .offers
        .iter()
        .find(|o| o.id.reference == "v3-pro4500")
        .unwrap()
        .id
        .clone();
    let root = studio.show(|window, cx| Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx));
    studio.with(|_, cx| {
        icepick_ui::Picked::set(Some(alt_offer.clone()), cx);
        root.update(cx, |_, cx| cx.notify());
    });
    studio.wait(400);
    save("v3-01b-dashboard-selected-offer", &studio.picture());
    studio.with(|_, cx| icepick_ui::Picked::set(None, cx));

    // 3. Dashboard Ready (with OpenCode Desktop + VPN link + angled meters + 5m telemetry)
    let mut ready_vpn = scenes::get("ready-vpn").unwrap();
    ready_vpn.history = history.clone();
    ready_vpn.settings.daily_budget = Some(Usd::cents(500));
    ready_vpn.settings.monthly_budget = Some(Usd::cents(5_000));
    if let Phase::Ready(Ready { rental, ends, .. }) = &mut ready_vpn.phase {
        rental.since = now - TimeDelta::seconds(1771);
        *ends = rental.since + TimeDelta::hours(12);
        rental.limits = Some(Limits {
            idle_minutes: 30,
            ends: *ends,
            context: 65_536,
            ai: Ai::Qwen,
            vpn_port: Some(icepick_model::EDITION.vpn_port),
            gpu: Some(rental.offer.gpu.clone()),
        });
    }
    studio.show(|window, cx| Root::new(FakeBackend::new(ready_vpn.clone()), Rc::new(WithOpenCode), window, cx));
    studio.wait(400);
    save("v3-02-dashboard-ready", &studio.picture());

    // 4. Market list
    let root = studio.show(|window, cx| Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx));
    studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Market, cx)));
    studio.wait(400);
    let market_closed = studio.picture();
    save("v3-03-market-list", &market_closed);

    // 5. Market with 4-column rich GPU dropdown OPEN
    let rail = f32::from(icepick_ui::theme::sidebar_width(px(960.0), None));
    let side = f32::from(icepick_ui::theme::pane_side(px(960.0)));
    let content_w = 960.0 - rail - 2.0 * side;
    let gpu_x = rail + side + content_w * 0.75;
    let gpu_y = 68.0 + 21.0 + 24.0;
    let gpu_pt = gpui::point(px(gpu_x), px(gpu_y));
    studio.press(gpu_pt);
    studio.release(gpu_pt);
    studio.wait(400);
    let market_open = studio.picture();
    assert_ne!(market_closed, market_open, "4-column GPU dropdown did not open on Market");
    save("v3-03b-market-gpu-dropdown", &market_open);

    // 6. Connect Ready + VPN (live 3-node circuit + 3-row card + machine strip)
    let root = studio.show(|window, cx| Root::new(FakeBackend::new(ready_vpn.clone()), Rc::new(WithOpenCode), window, cx));
    studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Connect, cx)));
    studio.wait(400);
    save("v3-04-connect-vpn", &studio.picture());

    // 7. Connect Off (standby circuit + editable VPN toggle)
    let root = studio.show(|window, cx| Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx));
    studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Connect, cx)));
    studio.wait(400);
    save("v3-04b-connect-off", &studio.picture());

    // 8. Stats & Spending Limits (angled daily/monthly bars + live sidebar with Stop GPU)
    let stats_h = number("STATS_HEIGHT", 640.0);
    if (stats_h - 640.0).abs() > 0.5 {
        let mut tall = Studio::open(960.0, stats_h, |window, cx| {
            Root::new(FakeBackend::new(ready_vpn.clone()), Rc::new(WithOpenCode), window, cx)
        });
        tall.scale(2.0);
        let root = tall.show(|window, cx| Root::new(FakeBackend::new(ready_vpn.clone()), Rc::new(WithOpenCode), window, cx));
        tall.with(|window, cx| root.update(cx, |root, cx| root.open_stats(None, window, cx)));
        tall.wait(400);
        save("v3-05-stats-limits", &tall.picture());
    } else {
        let root = studio.show(|window, cx| Root::new(FakeBackend::new(ready_vpn.clone()), Rc::new(WithOpenCode), window, cx));
        studio.with(|window, cx| root.update(cx, |root, cx| root.open_stats(None, window, cx)));
        studio.wait(400);
        save("v3-05-stats-limits", &studio.picture());
    }

    // 9. Settings General (V3 sidebar + Model dropdown)
    let root = studio.show(|window, cx| Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx));
    studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Settings(Tab::General), cx)));
    studio.wait(400);
    save("v3-06-settings", &studio.picture());

    // 10. Dashboard Starting (angled progress bar + Cancel start button)
    studio.show(|window, cx| {
        Root::new(
            FakeBackend::new(scenes::get("starting-download").unwrap()),
            Rc::new(WithOpenCode),
            window,
            cx,
        )
    });
    studio.wait(400);
    save("v3-08-starting", &studio.picture());

    // 11. Narrow 760x580 (auto-collapsed 56px slim sidebar on Dashboard Off Selected Offer)
    let mut narrow = Studio::open(760.0, 580.0, |window, cx| {
        Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx)
    });
    narrow.scale(2.0);
    let narrow_root = narrow.window.root(&mut narrow.cx).unwrap();
    narrow.with(|_, cx| {
        icepick_ui::Picked::set(Some(alt_offer), cx);
        narrow_root.update(cx, |_, cx| cx.notify());
    });
    narrow.wait(400);
    save("v3-07-narrow-760", &narrow.picture());
    narrow.with(|_, cx| icepick_ui::Picked::set(None, cx));

    let root = narrow.show(|window, cx| Root::new(FakeBackend::new(ready_vpn.clone()), Rc::new(WithOpenCode), window, cx));
    narrow.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Connect, cx)));
    narrow.wait(400);
    save("hc-connect-760", &narrow.picture());
    let root = narrow.show(|window, cx| Root::new(FakeBackend::new(scenes::get("off").unwrap()), Rc::new(Still), window, cx));
    narrow.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Market, cx)));
    narrow.wait(400);
    save("hc-market-760", &narrow.picture());

    // 12. Lost daemon session with paying GPU and a single Reconnect button.
    struct WithLost(icepick_view::Lost);
    impl Hooks for WithLost {
        fn now(&self) -> icepick_model::Time {
            Still.now()
        }
        fn zone(&self) -> fn(icepick_model::Time) -> chrono::FixedOffset {
            Still.zone()
        }
        fn build(&self) -> Build {
            Still.build()
        }
        fn licenses(&self) -> Option<std::path::PathBuf> {
            Still.licenses()
        }
        fn log_path(&self) -> Option<std::path::PathBuf> {
            Still.log_path()
        }
        fn quit(&self, _: &mut App) {}
        fn stop_and_quit(&self, _: &mut App) {}
        fn open_link(&self, _: &str, _: &mut App) {}
        fn lost(&self) -> Option<icepick_view::Lost> {
            Some(self.0.clone())
        }
    }
    let lost_hooks = Rc::new(WithLost(icepick_view::Lost {
        since: now - TimeDelta::minutes(10),
        why: "The background service exited unexpectedly.".into(),
        trying: false,
        stop_waits: false,
    }));
    let root = studio.show(|window, cx| Root::new(FakeBackend::new(ready_vpn.clone()), lost_hooks, window, cx));
    studio.with(|_, cx| root.update(cx, |root, cx| root.go(Page::Connect, cx)));
    studio.wait(400);
    save("v3-09-lost-daemon", &studio.picture());

    // 13. Failed start with Retry terms (GPU, hourly rate, download fee) + Try again + Choose another GPU.
    let mut failed_retry = off.clone();
    let costly = failed_retry
        .market
        .offers
        .iter()
        .find(|o| o.has_download_fee(failed_retry.settings.ai))
        .cloned()
        .unwrap();
    failed_retry.phase = Phase::Failed(icepick_model::Failed {
        why: icepick_model::Failure::Start("Container boot timed out after 3 attempts.".into()),
        offer: Some(costly),
        rental: None,
    });
    studio.show(|window, cx| Root::new(FakeBackend::new(failed_retry), Rc::new(WithOpenCode), window, cx));
    studio.wait(400);
    save("v3-10-failed-retry", &studio.picture());

    // 14. Narrow 720x580 Ready with OpenCode Desktop + VPN active + ~85% budget warning + "Also running" warning.
    let mut ready_720 = ready_vpn;
    ready_720.others = scenes::get("ready-another").unwrap().others;
    // Today history has $2.40 ($2.17 + $0.23) + ~$0.31 live = ~$2.71; daily_budget = $3.20 -> ~85% used!
    ready_720.settings.daily_budget = Some(Usd::cents(320));
    ready_720.settings.stop_at_budget = true;
    let mut narrow_720 = Studio::open(720.0, 580.0, |window, cx| {
        Root::new(FakeBackend::new(ready_720), Rc::new(WithOpenCode), window, cx)
    });
    narrow_720.scale(2.0);
    narrow_720.wait(400);
    save("v3-11-ready-narrow-720", &narrow_720.picture());

    // 15. Narrow 720x580 starting-silent -> steps scroll cleanly inside card, Cancel start unobstructed.
    let silent = scenes::get("starting-silent").unwrap();
    narrow_720.show(|window, cx| Root::new(FakeBackend::new(silent), Rc::new(WithOpenCode), window, cx));
    narrow_720.wait(400);
    save("v3-12-starting-silent-720", &narrow_720.picture());

    for (scene, page, name) in [
        ("off", Page::Market, "market-720"),
        ("off-asking", Page::Main, "off-asking-720"),
        ("ready-soon", Page::Main, "ready-soon-720"),
        ("checking-known", Page::Main, "checking-known-720"),
        ("stopping", Page::Main, "stopping-720"),
        ("failed-stop", Page::Main, "failed-stop-720"),
        ("failed-stop", Page::Stats, "stats-failed-720"),
    ] {
        let root =
            narrow_720.show(|window, cx| Root::new(FakeBackend::new(scenes::get(scene).unwrap()), Rc::new(Still), window, cx));
        narrow_720.with(|_, cx| root.update(cx, |root, cx| root.go(page, cx)));
        narrow_720.wait(400);
        save(name, &narrow_720.picture());
    }
}

/// `cargo test … -- --ignored --nocapture`: how long the program works for one frame, without the graphics card.
#[test]
#[ignore = "measures time"]
fn time_of_a_frame() {
    const FRAMES: u32 = 200;
    let new = |name: &str| FakeBackend::new(scenes::get(name).unwrap());
    let mut studio = Studio::open(860.0, 580.0, |window, cx| Root::new(new("off"), Rc::new(Still), window, cx));
    for name in ["starting-download", "ready", "checking"] {
        studio.show(|window, cx| Root::new(new(name), Rc::new(Still), window, cx));
        studio.wait(1000);
        let start = std::time::Instant::now();
        for _ in 0..FRAMES {
            studio.wait(34);
        }
        let frame = start.elapsed() / FRAMES;
        let start = std::time::Instant::now();
        for _ in 0..FRAMES {
            studio.with(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
            });
        }
        println!(
            "{name}: {frame:?} for a frame with its timers, {:?} for the drawing alone",
            start.elapsed() / FRAMES
        );
    }
}

#[test]
fn dashboard_ridges_move() {
    use icepick_model::{Phase, Usd};
    use std::sync::Arc;

    let mut off = scenes::get("off-muse").unwrap();
    off.phase = Phase::Off { last: None };
    let mut offer = scenes::offer();
    offer.gpu.name = "RTX 3090".into();
    offer.gpu.vram_gb = 24;
    offer.price = Usd::cents(19);
    offer.place.label = "Ukraine".into();
    off.market.offers = Arc::new(vec![offer]);

    let mut studio = Studio::open(960.0, 640.0, |window, cx| {
        Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx)
    });
    studio.scale(2.0);
    // Let the page entrance finish while inactive. Activate to start the field at zero.
    studio.wait(400);
    studio.with(|window, _| window.activate_window());
    let first = studio.picture();
    save("anim-01-off-t0", &first);
    studio.wait(2000);
    let second = studio.picture();
    save("anim-02-off-t2", &second);
    studio.wait(2000);
    let last = studio.picture();
    save("anim-03-off-t4", &last);
    assert_ne!(first, second);
    assert_ne!(second, last);

    studio.show(|window, cx| {
        Root::new(
            FakeBackend::new(scenes::get("ready").unwrap()),
            Rc::new(WithOpenCode),
            window,
            cx,
        )
    });
    studio.wait(1000);
    save("anim-04-ready", &studio.picture());

    let mut narrow = Studio::open(760.0, 580.0, |window, cx| {
        Root::new(FakeBackend::new(off.clone()), Rc::new(WithOpenCode), window, cx)
    });
    narrow.scale(2.0);
    narrow.wait(400);
    save("anim-05-narrow-760", &narrow.picture());
    let mut mac = Studio::open(860.0, 580.0, |window, cx| {
        Root::new(FakeBackend::new(off), Rc::new(WithOpenCode), window, cx)
    });
    mac.scale(2.0);
    mac.wait(400);
    save("anim-06-compact-860", &mac.picture());
}

#[test]
fn dashboard_token_flow() {
    use icepick_model::{Phase, Samples};

    let open = |scene, rate, width, height| {
        let mut snapshot = scenes::get(scene).unwrap();
        if let (Phase::Ready(ready), Some(speed)) = (&mut snapshot.phase, rate) {
            // The fixture's five-minute peak sets the writing meter's ceiling at 2,000 tok/s.
            let mut samples = Samples::default();
            for mut sample in ready.samples.iter().cloned() {
                if sample.at == ready.samples.last().unwrap().at {
                    sample.writing = speed;
                }
                samples.push(sample);
            }
            ready.samples = samples;
        }
        let mut studio = Studio::open(width, height, |window, cx| {
            Root::new(FakeBackend::new(snapshot), Rc::new(Still), window, cx)
        });
        studio.scale(2.0);
        studio.wait(400);
        studio.with(|window, _| window.activate_window());
        studio
    };

    save("flow-01-off", &open("off", None, 960.0, 640.0).picture());
    save("flow-02-ready-idle-0tps", &open("ready-quiet", None, 960.0, 640.0).picture());
    for (speed, first, second) in [
        (700.0, "flow-03-ready-mid-t0", "flow-04-ready-mid-t2"),
        (1800.0, "flow-05-ready-fast-t0", "flow-06-ready-fast-t2"),
    ] {
        let mut studio = open("ready", Some(speed), 960.0, 640.0);
        let start = studio.picture();
        studio.wait(2000);
        let end = studio.picture();
        assert_ne!(start, end);
        save(first, &start);
        save(second, &end);
    }
    save(
        "flow-07-ready-narrow-760",
        &open("ready-muse", Some(1800.0), 760.0, 580.0).picture(),
    );
}
