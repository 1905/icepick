//! A picture of the market, of first use and of every settings page, in four sizes of the window.
//! The names are the ones of the browser pictures of the design. `ONLY=<part of a name>` picks some.
#![allow(clippy::unwrap_used)]
mod studio;

use gpui::{ClipboardItem, Context, Window, point, px};
use icepick_fakes::scenes;
use icepick_model::{Filter, Provider, Snapshot, Zone};
use icepick_ui::{Page, Root, Tab};
use icepick_view::Ask;
use std::{rc::Rc, sync::Arc};
use studio::{Still, Studio, save, waiting::Waiting};

type Prepare = fn(&mut Root, &mut Window, &mut Context<Root>);
struct Shot {
    name: &'static str,
    scene: &'static str,
    prepare: Prepare,
    /// A key for the open form, and whether the answer comes.
    key: Option<(&'static str, bool)>,
}
fn shot(name: &'static str, scene: &'static str, prepare: Prepare) -> Shot {
    Shot {
        name,
        scene,
        prepare,
        key: None,
    }
}
fn all() -> Vec<Shot> {
    let connect: Prepare = |root, window, cx| root.edit_provider(Provider::Lium, window, cx);
    let typed = |name, key, answers| Shot {
        key: Some((key, answers)),
        ..shot(name, "setup", connect)
    };
    vec![
        shot("off", "off", |_, _, _| ()),
        shot("off-asking", "off-asking", |_, _, _| ()),
        shot("off-trouble", "off-trouble", |_, _, _| ()),
        shot("market-all", "off", |root, _, cx| {
            root.local.choice.filter.interruptible = true;
            root.go(Page::Market, cx);
        }),
        shot("market-none", "off", |root, _, cx| {
            root.local.choice.filter.zone = Some(Zone::Africa);
            root.local.choice.filter.provider = Some(Provider::Vast);
            root.go(Page::Market, cx);
        }),
        shot("market-one", "off-one", |root, _, cx| {
            root.go(Page::Market, cx);
        }),
        shot("market-on", "ready", |root, _, cx| {
            root.local.choice.filter.provider = Some(Provider::Lium);
            root.go(Page::Market, cx);
        }),
        shot("connect", "ready-vpn", |root, _, cx| {
            root.go(Page::Connect, cx);
        }),
        shot("stats", "off", |root, _, cx| {
            root.go(Page::Stats, cx);
        }),
        shot("setup", "setup", |_, _, _| ()),
        shot("general", "off", |root, _, cx| root.go(Page::Settings(Tab::General), cx)),
        shot("general-vpn", "off-vpn", |root, _, cx| {
            root.go(Page::Settings(Tab::General), cx)
        }),
        shot("general-on", "ready", |root, _, cx| root.go(Page::Settings(Tab::General), cx)),
        shot("providers", "off", |root, _, cx| root.go(Page::Settings(Tab::Providers), cx)),
        shot("providers-asking", "off-asking", |root, _, cx| {
            root.go(Page::Settings(Tab::Providers), cx)
        }),
        shot("providers-trouble", "off-trouble", |root, _, cx| {
            root.go(Page::Settings(Tab::Providers), cx)
        }),
        shot("general-muse", "off-muse", |root, _, cx| {
            root.go(Page::Settings(Tab::General), cx)
        }),
        shot("log", "ready", |root, _, cx| root.go(Page::Settings(Tab::Log), cx)),
        shot("log-empty", "setup", |root, _, cx| root.go(Page::Settings(Tab::Log), cx)),
        shot("sheet-new", "setup", connect),
        shot("sheet-edit", "off", |root, window, cx| {
            root.go(Page::Settings(Tab::Providers), cx);
            root.edit_provider(Provider::Lium, window, cx);
        }),
        shot("sheet-runpod", "off", |root, window, cx| {
            root.go(Page::Settings(Tab::Providers), cx);
            root.edit_provider(Provider::RunPod, window, cx);
        }),
        typed("sheet-typed", "liu_demo_84dd", false),
        typed("sheet-busy", "liu_demo_84dd", false),
        typed("sheet-works", "liu_demo_84dd", true),
        typed("sheet-refused", "liu_demo_bad", true),
        typed("sheet-slow", "liu_demo_slow", true),
        shot("ask-remove", "off", |root, window, cx| {
            root.go(Page::Settings(Tab::Providers), cx);
            root.question(Ask::Remove(Provider::Lium), window, cx);
        }),
        shot("ask-inuse", "ready", |root, window, cx| {
            root.go(Page::Settings(Tab::Providers), cx);
            root.question(Ask::Remove(Provider::Lium), window, cx);
        }),
        shot("ask-newkey", "off", |root, window, cx| {
            root.go(Page::Settings(Tab::General), cx);
            root.question(Ask::NewKey, window, cx);
        }),
    ]
}
fn scene(name: &str) -> Snapshot {
    if name == "off-one" {
        let mut one = scenes::get("off").unwrap();
        one.accounts.retain(|a| a.provider == Provider::Lium);
        return one;
    }
    if name == "off-vpn" {
        let mut vpn = scenes::get("off").unwrap();
        vpn.settings.vpn = true;
        return vpn;
    }
    scenes::get(name).unwrap()
}
fn draw(studio: &mut Studio<Root>, shot: &Shot) -> image::RgbaImage {
    // The list is made again with a new snapshot, and with the filter that the test has set before.
    let backend = Waiting::new(Snapshot {
        log: Arc::default(),
        ..scene("off")
    });
    let root = {
        let backend = backend.clone();
        studio.show(|window, cx| Root::new(backend, Rc::new(Still), window, cx))
    };
    studio.point_at(point(px(1.0), px(1.0)));
    studio.with(|window, cx| root.update(cx, |root, cx| root.local.choice.filter = filter_of(shot, root, window, cx)));
    backend.fake.set(scene(shot.scene));
    studio.wait(50);
    studio.with(|window, cx| root.update(cx, |root, cx| (shot.prepare)(root, window, cx)));
    if let Some((key, answers)) = shot.key {
        studio.with(|_, cx| cx.write_to_clipboard(ClipboardItem::new_string(key.into())));
        studio.key(if cfg!(target_os = "macos") { "cmd-v" } else { "ctrl-v" });
        if shot.name != "sheet-typed" {
            studio.key("enter");
        }
        if answers {
            backend.answer();
        }
    }
    // Pages come in softly.
    studio.wait(400);
    studio.picture()
}
/// Only the filter of a shot, without its page.
fn filter_of(shot: &Shot, root: &mut Root, window: &mut Window, cx: &mut Context<Root>) -> Filter {
    if shot.name.starts_with("market") {
        (shot.prepare)(root, window, cx);
    }
    root.local.choice.filter.clone()
}
fn pictures(width: f32, height: f32, end: &str, wanted: &[&str]) {
    let only = std::env::var("ONLY").unwrap_or_default();
    let mut studio = Studio::open(width, height, |window, cx| {
        Root::new(Waiting::new(scene("off")), Rc::new(Still), window, cx)
    });
    studio.scale(1.0);
    let wanted = |s: &Shot| s.name.contains(&only) && (wanted.is_empty() || wanted.contains(&s.name));
    for shot in all().iter().filter(|s| wanted(s)) {
        let picture = draw(&mut studio, shot);
        assert_eq!((picture.width(), picture.height()), (width as u32, height as u32));
        save(&format!("{}-{end}", shot.name), &picture);
        // The same page at its end.
        if ["off", "general", "general-vpn"].contains(&shot.name) {
            studio.scroll(point(px(width - 200.0), px(height - 100.0)), -9999.0);
            save(&format!("{}-end-{end}", shot.name), &studio.picture());
        }
    }
}
#[test]
fn narrow() {
    pictures(720.0, 580.0, "720", &[]);
}
#[test]
fn usual() {
    pictures(960.0, 640.0, "960", &[]);
}
#[test]
fn wide() {
    pictures(1100.0, 640.0, "1100", &[]);
}
#[test]
fn high() {
    pictures(
        960.0,
        900.0,
        "960x900",
        &["off", "connect", "general", "providers", "log", "setup"],
    );
}

/// `cargo test … -- --ignored --nocapture`: how long the program works for one step of scrolling, without the graphics card.
#[test]
#[ignore = "measures time"]
fn time_of_a_scroll_step() {
    const STEPS: u32 = 100;
    for count in [17, 600] {
        let mut many = scene("off");
        let one = many.market.offers[0].clone();
        let offer = |i: usize| icepick_model::Offer {
            id: icepick_model::OfferId {
                reference: format!("{i}"),
                ..one.id.clone()
            },
            ..one.clone()
        };
        many.market.offers = Arc::new((0..count).map(offer).collect());
        let mut studio = Studio::open(860.0, 580.0, |window, cx| {
            Root::new(Waiting::new(many), Rc::new(Still), window, cx)
        });
        studio.wait(400);
        let start = std::time::Instant::now();
        for i in 0..STEPS {
            studio.scroll(point(px(600.0), px(400.0)), if i % 20 < 10 { -37.0 } else { 37.0 });
        }
        println!("{:?} for a step through {count} offers", start.elapsed() / STEPS);
    }
}
