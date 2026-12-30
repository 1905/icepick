//! The settings and the form for a provider under the hands of a user.
#![allow(clippy::unwrap_used)]
mod hands;

use gpui::TestAppContext;
use hands::Hands;
use icepick_fakes::{scenes, usual};
use icepick_model::{
    Ai, Backend, Check, Cloud, Command, EDITION, Effort, Provider, Secret, Settings, Usd, settings::ProviderSettings,
};
use icepick_ui::{OpenCodeApp, Page, Tab};

/// The settings that were saved since the last call. Nothing else may be sent.
fn saved(hands: &Hands) -> Vec<Settings> {
    let settings = |c| match c {
        Command::SaveSettings(s) => s,
        other => panic!("{other:?}"),
    };
    hands.sent().into_iter().map(settings).collect()
}
fn ports(hands: &Hands) -> Vec<u16> {
    saved(hands).iter().map(|s| s.port).collect()
}
const WRONG_PORT: &str = "Enter 1024 to 65535";
const TYPED: u64 = 700;

#[gpui::test]
fn the_balances_are_asked_once_and_the_page_is_kept(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("off", cx);
    hands.click("Settings");
    assert_eq!(
        (hands.page(), hands.sent()),
        (Page::Settings(Tab::General), vec![Command::Refresh(None)])
    );
    assert!(!hands.sees("AI Connect"));
    for (name, tab) in [("Providers", Tab::Providers), ("Log", Tab::Log)] {
        hands.click(name);
        assert_eq!(hands.page(), Page::Settings(tab));
    }
    assert_eq!(hands.sent(), []);
    hands.click("Dashboard");
    hands.click("Settings");
    assert_eq!(
        (hands.page(), hands.sent()),
        (Page::Settings(Tab::Log), vec![Command::Refresh(None)])
    );
}
#[gpui::test]
fn a_page_opens_where_it_was_scrolled_to(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(720.0), gpui::px(500.0)));
    let top = |hands: &mut Hands| {
        // The page comes in softly, and moves with the next frame.
        hands.wait(400);
        hands.cx.debug_bounds("Reasoning effort").unwrap().top()
    };
    let before = top(&mut hands);
    hands.click("Reasoning effort");
    hands.keys("tab");
    let after = top(&mut hands);
    assert!(after < before, "the next control came into view");
    hands.click("Log");
    hands.click("General");
    assert_eq!(top(&mut hands), after);
    hands.click("Dashboard");
    hands.click("Settings");
    assert_eq!(top(&mut hands), after);
}
#[gpui::test]
fn two_quick_changes_both_count(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    // The engine has not answered yet.
    hands.click("Stop later");
    hands.click("Stop later");
    hands.click("Shorter");
    let all: Vec<_> = saved(&hands).iter().map(|s| (s.idle_minutes, s.longest_hours)).collect();
    assert_eq!(all, [(45, 12), (60, 12), (60, 8)]);
}
#[gpui::test]
fn a_change_stays_while_the_clock_of_a_gpu_ticks(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("ready", Tab::General, cx);
    hands.click("Stop later");
    assert!(hands.shows("45 min"));
    hands.wait(1_100);
    assert!(hands.shows("45 min"), "the engine has not answered yet");
}
#[gpui::test]
fn the_context_and_opencode_count_at_once(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(860.0), gpui::px(1300.0)));
    hands.click("Context");
    hands.keys("up enter");
    hands.click(EDITION.opencode_words);
    let all: Vec<_> = saved(&hands).iter().map(|s| (s.context, s.opencode_default)).collect();
    assert_eq!(all, [(32_768, false), (32_768, true)]);
}
#[gpui::test]
fn the_model_is_chosen_above_the_context_and_brings_its_own(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    assert!(hands.sees("Model"));
    assert!(hands.shows("Qwen4-35B-A3B · Heretic v3"));
    hands.click("Model");
    hands.keys("down enter");
    assert!(hands.shows("Muse-Glimmer-1.5-30B · Unbound"));
    // Muse has one context more, and this is the last one.
    hands.click("Context");
    hands.keys("down enter");
    // Qwen cannot do that.
    hands.click("Model");
    hands.keys("up enter");
    assert!(hands.shows("Qwen4-35B-A3B · Heretic v3"));
    let all: Vec<_> = saved(&hands).iter().map(|s| (s.ai, s.context)).collect();
    assert_eq!(all, [(Ai::Muse, 131_072), (Ai::Muse, 262_144), (Ai::Qwen, 65_536)]);
}
#[gpui::test]
fn the_model_is_also_chosen_on_dashboard_off(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("off", cx);
    assert!(hands.sees("Model"));
    hands.click("Model");
    hands.keys("down enter");
    let settings = saved(&hands).remove(0);
    assert_eq!(
        (settings.ai, settings.context),
        (Ai::Muse, 131_072),
        "with its own context, like in the settings"
    );
    // The market reflects the new model immediately before the engine answers.
    hands.click("Market");
    let first = hands.rows().remove(0).name;
    assert!(first.contains("~2:20 start"), "{first}");
    // The model of a GPU that is on stays.
    let mut hands = Hands::scene("ready", cx);
    assert!(!hands.sees("Model"));
}
#[gpui::test]
fn the_market_shows_the_start_times_of_a_new_model_at_once(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.click("Model");
    hands.keys("down enter");
    // The answer of the engine is the snapshot that the window has already.
    let settings = saved(&hands).remove(0);
    hands.show(|s| s.settings = settings);
    hands.click("Market");
    let first = hands.rows().remove(0).name;
    assert!(first.starts_with("South Korea") && first.contains("~2:20 start"), "{first}");
}
#[gpui::test]
fn the_window_says_which_model_is_on(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("ready-muse", cx);
    assert!(hands.shows("Muse-Glimmer-1.5-30B"));
    // The settings are for the next start.
    hands.show(|s| s.settings = s.settings.with_ai(Ai::Qwen));
    assert!(hands.shows("Muse-Glimmer-1.5-30B") && !hands.shows("Qwen4-35B-A3B"));
}
#[gpui::test]
fn the_name_of_a_provider_opens_the_settings_of_the_providers(cx: &mut TestAppContext) {
    for scene in ["off-first", "ready"] {
        let mut hands = Hands::scene(scene, cx);
        let name = if scene == "ready" { "Lium settings" } else { "Vast settings" };
        hands.click(name);
        assert_eq!(hands.page(), Page::Settings(Tab::Providers), "{scene}");
    }
}
#[gpui::test]
fn the_version_can_be_copied_for_a_question(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(720.0), gpui::px(1400.0)));
    assert!(hands.shows("Version 0.3.0, built"));
    hands.click("Copy version");
    let copied = hands.copied();
    assert!(
        usual(&copied).starts_with("Icepick 0.3.0, v0.3.0, commit 2b06b1e3a, built 2026-12-24 10:20 UTC, "),
        "{copied}"
    );
}
#[gpui::test]
fn a_port_counts_when_it_is_typed_to_the_end(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.click("Local API port");
    hands.keys("backspace backspace backspace backspace 1 2 3 4");
    hands.wait(300);
    hands.keys("5");
    hands.wait(300);
    assert_eq!(ports(&hands), [0; 0], "1234 would cut the line to a running GPU");
    hands.wait(TYPED);
    assert_eq!(ports(&hands), [12_345]);
    hands.paste("9000");
    hands.keys("enter");
    assert_eq!(ports(&hands), [9000], "Enter does not wait");
    hands.paste("9001");
    hands.keys("tab");
    assert_eq!(ports(&hands), [9001], "neither does the next control");
    // Let focus autoscroll settle before clicking the field again.
    hands.wait(16);
    hands.click("Local API port");
    hands.paste("9002");
    hands.click("Dashboard");
    hands.wait(TYPED);
    assert!(hands.sent().contains(&Command::SaveSettings(Settings {
        port: 9002,
        ..hands.backend.snapshot().settings.clone()
    })));
}
#[gpui::test]
fn closing_the_window_loses_nothing_that_is_typed(cx: &mut TestAppContext) {
    for (typed, saved) in [("9003", vec![9003]), ("90", vec![])] {
        let Hands {
            backend,
            root,
            cx: mut window,
            ..
        } = {
            let mut hands = Hands::settings("off", Tab::General, cx);
            hands.click("Local API port");
            hands.paste(typed);
            hands
        };
        drop(root);
        window.update(|window, _| window.remove_window());
        window.run_until_parked();
        let sent = backend.fake.sent().into_iter();
        let ports = sent.map(|c| match c {
            Command::SaveSettings(s) => s.port,
            other => panic!("{other:?}"),
        });
        assert_eq!(ports.collect::<Vec<_>>(), saved);
    }
}
#[gpui::test]
fn a_wrong_port_says_so_and_sends_nothing(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.click("Local API port");
    for wrong in ["80", "70000"] {
        hands.paste("9000");
        assert!(!hands.shows(WRONG_PORT), "a good one is good at once");
        hands.paste(wrong);
        assert!(!hands.shows(WRONG_PORT), "perhaps there is more to come");
        hands.wait(TYPED);
        assert!(hands.shows(WRONG_PORT), "{wrong}");
    }
    hands.keys("enter");
    assert_eq!(hands.sent(), []);
    // Another setting still counts, with the last good port.
    hands.click("Stop later");
    assert_eq!(ports(&hands), [EDITION.port]);
    // The wrong text is not there any more when the page opens again.
    hands.click("Log");
    hands.click("General");
    assert!(!hands.shows(WRONG_PORT));
    assert!(usual(&hands.spoken()).contains("\"8933\""));
    assert_eq!(hands.sent(), []);
}
#[gpui::test]
fn a_change_from_somewhere_else_is_shown_and_not_undone(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.click("Local API port");
    hands.show(|s| s.settings.port = 9100);
    assert!(hands.spoken().contains("\"9100\""));
    hands.click("Log");
    assert_eq!(hands.sent(), []);
}

#[gpui::test]
fn each_button_of_a_provider_does_its_own_thing(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::Providers, cx);
    hands.click("Test Vast");
    assert_eq!(hands.sent(), [Command::Refresh(Some(Provider::Vast))]);
    hands.click("Remove Lium");
    assert!(hands.covered());
    hands.keys("enter");
    assert_eq!(
        (hands.covered(), hands.sent()),
        (false, vec![]),
        "the safe answer has the focus"
    );
    hands.click("Remove Lium");
    hands.click("Remove");
    assert_eq!(hands.sent(), [Command::RemoveProvider(Provider::Lium)]);
    hands.show(|s| s.accounts[1].check = Check::Asking);
    assert!(!hands.works("Test Vast") && hands.works("Test Lium"));
}
#[gpui::test]
fn the_provider_of_a_running_gpu_stays(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("ready", Tab::Providers, cx);
    hands.click("Remove Lium");
    assert!(hands.covered() && !hands.sees("Remove"));
    hands.click("Stop GPU");
    assert!(hands.covered());
    hands.keys("escape");
    assert_eq!((hands.covered(), hands.sent()), (false, vec![]));
    hands.click("Edit Lium");
    hands.paste("another_key_of_lium");
    hands.keys("enter");
    assert!(hands.backend.asked().is_empty() && !hands.works("Save"));
    assert!(hands.status().starts_with("Stop the GPU first"), "{}", hands.status());
}
#[gpui::test]
fn the_key_works_is_news_for_a_moment(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off-asking", Tab::Providers, cx);
    hands.show(|s| {
        s.accounts[2].check = Check::Works {
            balance: Usd::cents(500),
            at: icepick_fakes::now(),
        }
    });
    hands.wait(2_900);
    assert!(hands.shows("Lium, Key verified, $5.00 balance"));
    hands.wait(200);
    assert!(hands.shows("Lium, Cap $1.20/hr, $5.00 balance"), "nobody moved the mouse");
}

const GOOD: &str = "liu_a_good_key_84dd";
/// Nothing that anybody can read has the key in it.
fn no_key_in(hands: &mut Hands, sent: &[Command]) {
    let snapshot = hands.backend.snapshot();
    let read = format!("{} {sent:?} {snapshot:?}", hands.spoken());
    for key in ["good_key", "bad_key", "slow_key"] {
        assert!(!read.contains(key), "{read}");
    }
}
fn connects(provider: Provider, key: &str) -> Command {
    Command::SaveProvider {
        provider,
        key: Some(Secret::new(key)),
        settings: ProviderSettings {
            price_cap: Usd::cents(120),
            cloud: Cloud::Secure,
        },
    }
}
#[gpui::test]
fn a_pasted_key_is_asked_about_at_once_and_one_button_connects(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect Lium");
    assert!(!hands.works("Connect"));
    hands.keys("enter");
    hands.paste(&format!("{GOOD}\n"));
    assert_eq!(hands.backend.asked(), [(Provider::Lium, GOOD.into())]);
    assert_eq!(hands.status(), "Checking Lium…");
    no_key_in(&mut hands, &[]);
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert!(hands.status().starts_with("Key verified: $19.22 ~"), "{}", hands.status());
    assert!(!hands.sees("Higher"), "the limit is under Edit");
    hands.click("Connect");
    let sent = hands.sent();
    assert_eq!((hands.covered(), &sent[..]), (false, &[connects(Provider::Lium, GOOD)][..]));
    no_key_in(&mut hands, &sent);
}
#[gpui::test]
fn enter_connects_after_the_answer(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect Lium");
    hands.paste(GOOD);
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert_eq!(hands.sent(), [], "nobody has said yes");
    hands.keys("enter");
    assert_eq!((hands.covered(), hands.sent().len()), (false, 1));
}
#[gpui::test]
fn connect_before_the_answer_connects_with_it(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect Lium");
    hands.paste(GOOD);
    assert!(hands.works("Connect"));
    hands.click("Connect");
    assert!(!hands.works("Connect") && hands.covered(), "it waits");
    hands.keys("enter enter");
    assert_eq!(
        (hands.backend.asked().len(), hands.sent()),
        (1, vec![]),
        "one request at a time"
    );
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert_eq!((hands.covered(), hands.sent()), (false, vec![connects(Provider::Lium, GOOD)]));
}
#[gpui::test]
fn a_key_typed_by_hand_is_asked_about_after_a_pause(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect Lium");
    for letter in GOOD.chars() {
        hands.write(&letter.to_string());
        hands.wait(100);
    }
    assert_eq!(hands.backend.asked(), []);
    hands.wait(700);
    assert_eq!(hands.backend.asked(), [(Provider::Lium, GOOD.into())]);
    // Too short to be a key: only the button asks.
    hands.paste("short");
    hands.wait(2_000);
    assert_eq!(hands.status(), "");
    assert!(hands.works("Connect"));
}
#[gpui::test]
fn a_bad_and_a_silent_key_do_not_connect(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect Vast");
    for (key, says) in [
        ("a_bad_key_of_vast_1", "Vast rejected this key."),
        ("a_slow_key_of_vast_1", "Vast didn't respond."),
    ] {
        hands.paste(key);
        // Also when somebody was in a hurry.
        hands.click("Connect");
        hands.backend.answer();
        hands.cx.run_until_parked();
        assert!(hands.status().starts_with(says), "{}", hands.status());
        assert!(hands.covered() && hands.works("Connect"), "to try it again");
        no_key_in(&mut hands, &[]);
    }
    // The focus is in the field again, so the next key can be pasted at once. The hurry was for the old one.
    hands.paste(GOOD);
    assert_eq!(hands.status(), "Checking Vast…");
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert_eq!((hands.covered(), hands.sent()), (true, vec![]));
}
#[gpui::test]
fn an_answer_for_an_older_key_does_not_count(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect Lium");
    hands.paste(GOOD);
    hands.click("Connect");
    hands.paste("a_bad_key_of_lium_1");
    // The new key waits until the request for the old one is over.
    assert_eq!((hands.status().as_str(), hands.backend.asked().len()), ("Checking Lium…", 1));
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert_eq!(hands.status(), "Checking Lium…", "the answer was for the good key");
    assert_eq!(hands.sent(), [], "and so was the button");
    assert_eq!(hands.backend.asked(), [(Provider::Lium, "a_bad_key_of_lium_1".into())]);
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert!(hands.status().starts_with("Lium rejected this key."));
    // Changed, and nobody asks again: the late answer changes nothing.
    hands.keys("enter");
    hands.paste("other");
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert_eq!((hands.status().as_str(), hands.sent()), ("", vec![]));
}
#[gpui::test]
fn who_has_no_key_gets_to_the_page_of_the_provider(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("setup", cx);
    hands.click("Connect RunPod");
    hands.click("Get a RunPod API key");
    assert_eq!(*hands.newer.wanted.borrow(), ["https://console.runpod.io/user/credentials"]);
    hands.paste(GOOD);
    assert!(!hands.sees("Get a RunPod API key"));
}
#[gpui::test]
fn escape_closes_the_form_and_forgets_the_key(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::Providers, cx);
    hands.click("Edit Lium");
    hands.paste(GOOD);
    hands.keys("enter");
    // The field lives as long as its focus.
    let field = hands.cx.update(|window, cx| window.focused(cx).unwrap().downgrade());
    assert!(field.upgrade().is_some());
    hands.keys("escape");
    assert_eq!((hands.covered(), hands.page()), (false, Page::Settings(Tab::Providers)));
    assert!(field.upgrade().is_none(), "the field with the key still exists");
    hands.backend.answer();
    hands.cx.run_until_parked();
    assert_eq!(hands.sent(), []);
    hands.click("Edit Lium");
    assert_eq!(hands.status(), "", "nothing is left of the other key");
}
#[gpui::test]
fn the_price_limit_and_the_cloud_change_without_a_new_key(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::Providers, cx);
    hands.click("Edit Vast");
    hands.click("Lower");
    hands.click("Lower");
    hands.click("Save");
    hands.click("Edit RunPod");
    hands.click("Community");
    hands.click("Save");
    let change = |provider, cents, cloud| Command::SaveProvider {
        provider,
        key: None,
        settings: ProviderSettings {
            price_cap: Usd::cents(cents),
            cloud,
        },
    };
    assert_eq!(
        hands.sent(),
        [
            change(Provider::Vast, 110, Cloud::Secure),
            change(Provider::RunPod, 120, Cloud::Community)
        ]
    );
}

#[gpui::test]
fn general_settings_copies_base_url_and_api_key(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(860.0), gpui::px(1300.0)));
    let key = hands.backend.icepick_key();
    assert!(!hands.sees("Copy skill"));
    hands.click("Copy Base URL");
    assert_eq!(usual(&hands.copied()), "http://127.0.0.1:8933/v1");
    assert!(hands.sees("Copied"));
    hands.click("Copy API key");
    assert_eq!(hands.copied(), key.expose());
    assert!(!hands.spoken().contains(key.expose()));
    hands.wait(1_900);
    assert!(!hands.sees("Copied"));
    assert_eq!(hands.sent(), []);
}
#[gpui::test]
fn a_new_icepick_key_asks_first(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(860.0), gpui::px(1300.0)));
    hands.click("New key");
    hands.keys("escape");
    assert_eq!((hands.covered(), hands.sent()), (false, vec![]));
    hands.click("New key");
    hands.click("Create new key");
    assert_eq!(hands.sent(), [Command::NewIcepickKey]);
}
#[gpui::test]
fn the_log_shows_lines_or_says_that_there_are_none(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("ready", Tab::Log, cx);
    assert!(hands.shows("lm-04169"));
    assert!(hands.sees("Copy all logs") && hands.sees("Open log folder"));
    hands.click("Copy all logs");
    let copied = hands.copied();
    assert!(
        copied.contains("Rented on Lium") && copied.contains("Ready after 2:59"),
        "{copied}"
    );
    hands.click("Open log folder");
    assert_eq!(*hands.newer.wanted.borrow(), ["/tmp/icepick-logs"]);
    hands.newer.wanted.borrow_mut().clear();

    hands.show(|s| *s = scenes::get("setup").unwrap());
    assert!(hands.shows("No session yet. Logs appear once you start a GPU."));
    assert!(!hands.sees("Copy all logs") && hands.sees("Open log folder"));
    hands.click("Open log folder");
    assert_eq!(*hands.newer.wanted.borrow(), ["/tmp/icepick-logs"]);
}
#[gpui::test]
fn setup_and_off_clearly_label_uncensored_abliterated_models(cx: &mut TestAppContext) {
    let mut setup = Hands::scene("setup", cx);
    assert!(setup.shows("Uncensored · abliterated"));
    assert!(setup.shows("Qwen4 Heretic or Muse Glimmer"));
    let mut off = Hands::scene("off", cx);
    assert!(off.shows("Vision · Abliterated"));
}
#[gpui::test]
fn setup_shows_provider_payments_and_lium_signup_link(cx: &mut TestAppContext) {
    let mut setup = Hands::scene("setup", cx);
    assert!(setup.shows("RunPod, Not connected, accepts Card, Crypto / USDT (KYC)"));
    assert!(setup.shows("Vast, Not connected, accepts Card, Crypto / USDT"));
    assert!(setup.shows("Lium, Not connected, accepts Card, Crypto / USDT"));
    setup.click("Connect Lium");
    assert!(setup.sees("Sign up on Lium"));
    setup.click("Sign up on Lium");
    assert_eq!(*setup.newer.wanted.borrow(), ["https://lium.io/register?ref=LIUM-0ACHKZFB"]);
}

#[gpui::test]
fn ready_screen_shows_opencode_cta_without_skill(cx: &mut TestAppContext) {
    let mut hands = Hands::scene("ready-first", cx);
    assert!(hands.sees("Set up OpenCode"));
    assert!(!hands.sees("Copy skill") && !hands.sees("Open in OpenCode") && !hands.sees("OpenCode setup"));

    hands.click("Set up OpenCode");
    assert!(hands.covered() && hands.shows("Use with OpenCode"));
    hands.keys("escape");
    assert!(!hands.covered());

    // When OpenCode Desktop is detected, show Open in OpenCode + OpenCode setup.
    hands.newer.opencode_app.replace(OpenCodeApp {
        desktop: Some("/Applications/OpenCode.app".into()),
        cli: true,
        configured: true,
    });
    hands.root.update(&mut hands.cx, |_, cx| cx.notify());
    hands.cx.run_until_parked();
    assert!(hands.sees("Open in OpenCode") && hands.sees("OpenCode setup"));
    assert!(!hands.sees("Set up OpenCode") && !hands.sees("Copy skill"));

    hands.click("Open in OpenCode");
    assert_eq!(*hands.newer.wanted.borrow(), ["/Applications/OpenCode.app"]);
    hands.click("OpenCode setup");
    assert!(hands.covered() && hands.shows("Use with OpenCode"));
}

#[gpui::test]
fn opencode_sheet_edits_name_saves_copies_cli_and_opens_app(cx: &mut TestAppContext) {
    // Also reachable from Settings -> General.
    let mut hands = Hands::settings("ready", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(860.0), gpui::px(1300.0)));
    hands.click("Set up OpenCode");
    assert!(hands.covered() && hands.shows("Use with OpenCode"));
    assert!(hands.shows(&format!("{} · icepick-01", EDITION.name)));
    assert!(hands.sees("Get OpenCode") && !hands.sees("Open OpenCode"));
    assert!(!hands.sees("Copy setup prompt"));

    hands.click("Get OpenCode");
    assert_eq!(*hands.newer.wanted.borrow(), ["https://opencode.ai"]);
    hands.newer.wanted.borrow_mut().clear();

    // Edit display name, verify live preview & cues update, then save.
    hands.click("Name in OpenCode");
    hands.paste("Private 5090");
    assert!(hands.shows("Private 5090 · icepick-01"));
    assert!(hands.shows("pick Private 5090."));
    hands.click("Save to OpenCode");
    assert_eq!(
        hands.sent(),
        [Command::SetupOpenCode {
            name: "Private 5090".into()
        }]
    );
    assert!(hands.sees("Saved"));

    // Copy OpenCode CLI command.
    hands.click("Copy OpenCode CLI command");
    assert_eq!(hands.copied(), format!("opencode run -m {}/icepick-01", EDITION.id));

    // Close button closes the sheet.
    hands.click("Close");
    assert!(!hands.covered());

    // Reopen with Desktop installed: Open OpenCode button launches the detected path, and typed name persisted.
    hands.newer.opencode_app.replace(OpenCodeApp {
        desktop: Some("/Applications/OpenCode.app".into()),
        cli: false,
        configured: true,
    });
    hands.click("Set up OpenCode");
    assert!(hands.shows("Private 5090 · icepick-01"));
    assert!(hands.sees("Open OpenCode") && !hands.sees("Get OpenCode"));
    hands.click("Open OpenCode");
    assert_eq!(*hands.newer.wanted.borrow(), ["/Applications/OpenCode.app"]);
    hands.keys("escape");
    assert!(!hands.covered());
}

#[gpui::test]
fn ready_screen_switches_reasoning_effort_per_model_on_the_fly(cx: &mut TestAppContext) {
    let mut qwen = Hands::scene("ready", cx);
    assert!(qwen.sees("Off") && qwen.sees("Low") && qwen.sees("High") && qwen.sees("XHigh"));
    assert!(!qwen.sees("Medium"));
    assert_eq!(qwen.chosen(), ["High"]);
    qwen.click("Low");
    assert_eq!(qwen.chosen(), ["Low"]);
    let sent = saved(&qwen);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].effort(Ai::Qwen), Effort::Low);

    let mut muse = Hands::scene("ready-muse", cx);
    assert!(muse.sees("Low") && muse.sees("Medium") && muse.sees("High") && muse.sees("XHigh"));
    assert!(!muse.sees("Off"));
    assert_eq!(muse.chosen(), ["Low"]);
    muse.click("Medium");
    assert_eq!(muse.chosen(), ["Medium"]);
    let sent = saved(&muse);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].effort(Ai::Muse), Effort::Medium);
}

#[gpui::test]
fn settings_reasoning_effort_updates_per_model(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    // Qwen defaults to High -> arrow up picks Low.
    hands.click("Reasoning effort");
    hands.keys("up enter");
    // Switch to Muse -> defaults to Low -> arrow down picks Medium.
    hands.click("Model");
    hands.keys("down enter");
    hands.click("Reasoning effort");
    hands.keys("down enter");
    let all: Vec<_> = saved(&hands)
        .iter()
        .map(|s| (s.ai, s.effort(Ai::Qwen), s.effort(Ai::Muse)))
        .collect();
    assert_eq!(
        all,
        [
            (Ai::Qwen, Effort::Low, Effort::Low),
            (Ai::Muse, Effort::Low, Effort::Low),
            (Ai::Muse, Effort::Low, Effort::Medium),
        ]
    );
}

#[gpui::test]
fn settings_gpu_vpn_toggle_and_port_validation_work_cleanly(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(860.0), gpui::px(1400.0)));
    assert!(hands.shows("GPU VPN proxy") && hands.shows(icepick_view::vpn::TRAFFIC_FEES));
    assert!(hands.shows("Optional SOCKS5 + HTTP exit proxy"));

    // Toggle GPU VPN proxy ON (default is OFF).
    hands.click("GPU VPN proxy");
    let first = saved(&hands);
    assert_eq!(first.len(), 1);
    assert!(first[0].vpn);
    assert_eq!(first[0].vpn_port, EDITION.vpn_port);

    // Invalid VPN port shows error and sends nothing.
    hands.click("VPN proxy port");
    hands.paste("80");
    hands.wait(TYPED);
    assert!(hands.shows(WRONG_PORT));
    assert_eq!(hands.sent(), []);

    // Collision with Local API port shows error and sends nothing.
    hands.paste(&EDITION.port.to_string());
    hands.wait(TYPED);
    assert!(hands.shows("Must differ from Local API port"));
    assert_eq!(hands.sent(), []);

    // Leaving settings discards invalid text and restores last valid VPN port.
    hands.click("Log");
    hands.click("General");
    assert!(!hands.shows("Must differ from Local API port"));
    assert!(usual(&hands.spoken()).contains("\"10808\""));
    assert_eq!(hands.sent(), []);

    // Typing a valid distinct VPN port saves immediately on Enter.
    hands.click("VPN proxy port");
    hands.paste("10900");
    hands.keys("enter");
    let updated = saved(&hands);
    assert_eq!(updated.len(), 1);
    assert_eq!((updated[0].vpn, updated[0].vpn_port), (true, 10_900));

    // External snapshot change updates the field without re-sending.
    hands.show(|s| s.settings.vpn_port = 10_950);
    assert!(hands.spoken().contains("\"10950\""));
    hands.click("Log");
    assert_eq!(hands.sent(), []);
}

#[gpui::test]
fn settings_preferred_gpu_persists_clamps_context_note_and_syncs_market_filter(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::General, cx);
    hands.cx.simulate_resize(gpui::size(gpui::px(860.0), gpui::px(1200.0)));
    assert!(hands.sees("Preferred GPU"));
    assert!(!hands.shows("Max 65,536 on 24 GB"));
    // Options: Any GPU (0), 32 GB+ GPU (1), 24 GB GPU (2), ...
    hands.click("Preferred GPU");
    hands.keys("down down enter");
    let sent = saved(&hands);
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].gpu, icepick_model::GpuPreference::Gb24);
    assert!(hands.shows("Max 65,536 on 24 GB"));
    assert_eq!(
        hands.root.read_with(&hands.cx, |r, _| r.local.choice.filter.gpu),
        icepick_model::GpuPreference::Gb24
    );

    // While a GPU is paying, Preferred GPU notes that changes apply next start.
    let mut ready = Hands::settings("ready", Tab::General, cx);
    assert!(ready.shows("Applies next start"));
}
