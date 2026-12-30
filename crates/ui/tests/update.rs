//! The line about a newer Icepick under the hands of a user.
#![allow(clippy::unwrap_used)]
mod hands;

use gpui::TestAppContext;
use hands::Hands;
use icepick_model::{Command, Settings, Stage, Stuck, Update};
use icepick_ui::{Page, Tab};

const PAGE: &str = "https://github.com/1905/icepick/releases/latest/download/icepick-0.5.2-linux-x86_64.tar.gz";
fn hear(hands: &mut Hands, stage: Stage) {
    *hands.newer.update.borrow_mut() = Some(Update {
        version: "0.3.1".into(),
        notes: "Long texts are read faster.\nStarts are shorter.".into(),
        page: PAGE.into(),
        stage,
    });
    let root = hands.root.clone();
    root.update(&mut hands.cx, |root, cx| root.update_changed(cx));
    hands.cx.run_until_parked();
}
fn wanted(hands: &Hands) -> Vec<String> {
    std::mem::take(&mut hands.newer.wanted.borrow_mut())
}
const READY: Stage = Stage::Ready { after: None };

#[gpui::test]
fn it_is_on_every_page_and_goes_away_again(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("off", cx);
    assert!(!hands.shows("0.3.1"));
    hear(&mut hands, READY);
    for page in [
        Page::Main,
        Page::Market,
        Page::Connect,
        Page::Stats,
        Page::Settings(Tab::General),
        Page::Settings(Tab::Providers),
        Page::Settings(Tab::Log),
    ] {
        hands.root.update(&mut hands.cx, |root, cx| root.go(page, cx));
        hands.cx.run_until_parked();
        assert!(hands.shows("Version 0.3.1 is ready") && hands.sees("Restart now"), "{page:?}");
    }
    *hands.newer.update.borrow_mut() = None;
    hands.root.update(&mut hands.cx, |root, cx| root.update_changed(cx));
    hands.cx.run_until_parked();
    assert!(!hands.shows("0.3.1"));
}
#[gpui::test]
fn each_button_does_what_it_says(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("off", cx);
    hear(&mut hands, READY);
    hands.click("Restart now");
    assert_eq!(wanted(&hands), ["restart"]);
    hear(&mut hands, Stage::Found { failed: false });
    hands.click("Install");
    assert_eq!(wanted(&hands), ["install"]);
    hear(&mut hands, Stage::Found { failed: true });
    hands.click("Try again");
    assert_eq!(wanted(&hands), ["install"]);
    hear(&mut hands, Stage::Stuck(Stuck::Closed));
    hands.click("Download");
    assert_eq!(wanted(&hands), [PAGE, "close"]);
    hands.click("Close");
    assert_eq!(wanted(&hands), ["close"]);
}
#[gpui::test]
fn a_gpu_that_is_on_comes_first(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("ready", cx);
    hear(&mut hands, READY);
    assert!(hands.shows("once no GPU is running") && !hands.sees("Restart now"));
    // It goes off, and the button is there. It comes on, and the button is gone.
    let off = icepick_fakes::scenes::get("off").unwrap();
    hands.show(|s| *s = off);
    assert!(hands.sees("Restart now"));
    let starting = icepick_fakes::scenes::get("starting-rent").unwrap();
    hands.show(|s| *s = starting);
    assert!(!hands.sees("Restart now"));
    let mut hands = Hands::scene("off", cx);
    hear(
        &mut hands,
        Stage::Ready {
            after: Some("icepick mcp".into()),
        },
    );
    assert!(hands.shows("icepick mcp") && !hands.sees("Restart now"));
}
#[gpui::test]
fn what_is_new_can_be_read(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("off", cx);
    hear(&mut hands, READY);
    hands.click("What's new");
    assert!(hands.covered() && hands.shows("Starts are shorter."));
    hands.keys("escape");
    assert!(!hands.covered());
    hands.click("What's new");
    // The button has the focus.
    hands.keys("enter");
    assert!(!hands.covered());
}
#[gpui::test]
fn automatic_updates_are_on_until_somebody_switches_them_off(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(720.0), gpui::px(1400.0)));
    assert!(Settings::default().auto_update);
    hands.click("Install updates automatically");
    hands.click("Install updates automatically");
    let auto = |c: Command| match c {
        Command::SaveSettings(s) => s.auto_update,
        other => panic!("{other:?}"),
    };
    assert_eq!(hands.sent().into_iter().map(auto).collect::<Vec<_>>(), [false, true]);
}
