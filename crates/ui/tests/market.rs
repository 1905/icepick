//! The V3 market under the hands of a user.
#![allow(clippy::unwrap_used)]
mod hands;

use gpui::{TestAppContext, point, px};
use hands::Hands;
use icepick_fakes::scenes;
use icepick_model::{Ai, Backend, Check, Command, Filter, Gpu, GpuPreference, Offer, OfferId, Order, Provider, Usd, Zone};
use icepick_ui::{Page, Tab};
use std::sync::Arc;

fn filter(hands: &Hands) -> Filter {
    hands.root.read_with(&hands.cx, |root, _| root.local.choice.filter.clone())
}
/// The place of the picked offer.
fn picked(hands: &Hands) -> Option<String> {
    let id = hands.root.read_with(&hands.cx, |root, _| root.local.choice.pick.clone())?;
    let snapshot = hands.backend.snapshot();
    let offer = snapshot.market.offers.iter().find(|o| o.id == id);
    Some(offer.map_or("gone".into(), |o| o.place.label.clone()))
}
fn offers(hands: &mut Hands, change: impl FnOnce(&mut Vec<Offer>)) {
    hands.show(|s| change(Arc::make_mut(&mut s.market.offers)));
}

#[gpui::test]
fn market_row_click_pins_offer_jumps_to_dashboard_without_narrowing_market_gpu_filter(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    let mut r3090 = scenes::offer();
    r3090.id = OfferId {
        provider: Provider::Lium,
        reference: "r3090-seattle".into(),
    };
    r3090.gpu = Gpu {
        name: "RTX 3090".into(),
        vram_gb: 24,
        vram_mib: Some(24_576),
    };
    r3090.place.label = "Seattle".into();
    r3090.price = Usd::cents(22);
    Arc::make_mut(&mut s.market.offers).push(r3090);

    let mut hands = Hands::open(s, cx);
    hands.click("Market");
    assert_eq!(hands.page(), Page::Market);
    let initial_count = hands.status();
    assert_eq!(initial_count, "18 offers");
    assert_eq!(filter(&hands).gpu, GpuPreference::Any);

    // Click the second row (South Korea, behind the faster 0.5.7 RTX 3090 Best pick) ->
    // pins offer, jumps to Dashboard, does NOT mutate filter.gpu.
    let second = hands.row_at(1);
    hands.click_at(second);
    assert_eq!(hands.page(), Page::Main);
    assert_eq!(picked(&hands).as_deref(), Some("South Korea"));
    assert_eq!(filter(&hands).gpu, GpuPreference::Any);
    assert!(hands.shows("Selected offer"));
    assert!(hands.sees("Reset to Best pick"));
    assert_eq!(hands.sent(), [], "clicking a Market row does not start or mutate GPU filter");

    // Returning to Market keeps ALL 18 offers visible with South Korea highlighted.
    hands.click("Market");
    assert_eq!(hands.page(), Page::Market);
    assert_eq!(filter(&hands).gpu, GpuPreference::Any);
    assert_eq!(hands.status(), "18 offers");
    assert_eq!(hands.places(3), ["Seattle", ">South Korea", "Japan"]);
}

#[gpui::test]
fn gpu_dropdown_and_market_hide_unmeasured_and_model_incompatible_cards(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    let mut a5000 = scenes::offer();
    a5000.id = OfferId {
        provider: Provider::Lium,
        reference: "a5000-ashburn".into(),
    };
    a5000.gpu = Gpu {
        name: "RTX A5000".into(),
        vram_gb: 24,
        vram_mib: Some(24_564),
    };
    a5000.place.label = "Ashburn".into();
    a5000.price = Usd::cents(18);

    // ECC-reduced 24 GB RTX 4090: compatible with Muse, incompatible with Qwen4.
    let mut ecc_4090 = scenes::offer();
    ecc_4090.id = OfferId {
        provider: Provider::Lium,
        reference: "ecc-4090-poland".into(),
    };
    ecc_4090.gpu = Gpu {
        name: "RTX 4090".into(),
        vram_gb: 24,
        vram_mib: Some(23_028),
    };
    ecc_4090.place.label = "Poland".into();
    ecc_4090.price = Usd::cents(28);

    Arc::make_mut(&mut s.market.offers).extend([a5000, ecc_4090]);

    let mut hands = Hands::open(s, cx);
    hands.click("Market");
    // Unmeasured RTX A5000 and Qwen-incompatible ECC RTX 4090 are both hidden from Market rows.
    assert!(
        hands
            .rows()
            .iter()
            .all(|r| !r.name.contains("Ashburn") && !r.name.contains("Poland")),
        "{:?}",
        hands.rows()
    );

    // Open 4-column GPU dropdown under Qwen4: only Any GPU + available measured RTX 5090 appear.
    hands.click("GPU");
    let options: Vec<String> = hands
        .nodes()
        .into_iter()
        .filter(|n| n["role"] == "ListBoxOption")
        .map(|n| n["label"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(options.len(), 2, "{options:?}");
    assert!(
        options
            .iter()
            .any(|o| o.contains("RTX 5090") && o.contains("600 tok/s") && o.contains("~$0.21/1M")),
        "{options:?}"
    );
    assert!(
        options
            .iter()
            .all(|o| !o.contains("Unmeasured") && !o.contains("RTX A5000") && !o.contains("RTX 4090")),
        "{options:?}"
    );
    hands.keys("escape");

    // Switching to Muse reveals the ECC RTX 4090 in Market and the GPU dropdown while RTX A5000 stays hidden.
    hands.show(|s| s.settings = s.settings.with_ai(Ai::Muse));
    assert!(hands.rows().iter().any(|r| r.name.contains("Poland")), "{:?}", hands.rows());
    assert!(hands.rows().iter().all(|r| !r.name.contains("Ashburn")));
    hands.click("GPU");
    let muse_options: Vec<String> = hands
        .nodes()
        .into_iter()
        .filter(|n| n["role"] == "ListBoxOption")
        .map(|n| n["label"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(muse_options.len(), 3, "{muse_options:?}");
    assert!(
        muse_options.iter().any(|o| o.contains("RTX 4090") && o.contains("313 tok/s")),
        "{muse_options:?}"
    );
    assert!(
        muse_options
            .iter()
            .all(|o| !o.contains("Unmeasured") && !o.contains("RTX A5000"))
    );
    hands.keys("escape");
}

#[gpui::test]
fn the_arrows_skip_what_cannot_be_rented_and_the_list_follows(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    assert_eq!(hands.places(3), [">South Korea", "Japan", "United States"]);
    assert_eq!(picked(&hands), None, "the best pick may change");
    // Focus the Available GPUs radio list via keyboard and navigate with arrows.
    hands.root.update_in(&mut hands.cx, |_, window, cx| window.focus_next(cx));
    hands.cx.run_until_parked();
    // Click on the list via Tab or directly on row 0, then return to Market and use arrows.
    let first = hands.row_at(0);
    hands.click_at(first);
    assert_eq!(hands.page(), Page::Main);
    assert_eq!(picked(&hands).as_deref(), Some("South Korea"));

    // Navigate back to Market: South Korea is highlighted; Tab to list and use arrows.
    hands.click("Market");
    // Focus directly onto the offers list by tabbing through controls until arrows work.
    for _ in 0..20 {
        hands.keys("tab");
        hands.keys("down");
        if picked(&hands).as_deref() == Some("Japan") {
            break;
        }
    }
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));
    hands.keys("end up up");
    assert_eq!(picked(&hands).as_deref(), Some("Texas, US"));
    hands.keys("up");
    assert_eq!(picked(&hands).as_deref(), Some("Slovakia"));
    let rows = hands.rows();
    assert!(rows.len() < 15, "only the visible rows are made, not {}", rows.len());
    let chosen = rows.iter().find(|r| r.chosen).unwrap();
    assert!(
        chosen.name.starts_with("Slovakia, Lium, $0.80/hr ~$0.37, ~3:50 start"),
        "{}",
        chosen.name
    );
    assert!(hands.sees(&chosen.name));
}

#[gpui::test]
fn a_click_on_a_blocked_offer_does_nothing(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    hands.show(|s| s.accounts.retain(|a| a.provider == Provider::Lium));
    offers(&mut hands, |all| {
        all.retain(|o| o.gpu.name == "RTX 5090" && ["Japan", "Taiwan"].contains(&o.place.label.as_str()))
    });
    assert_eq!(hands.places(9), [">Japan", "Taiwan"]);
    let taiwan = hands.row_at(1);
    hands.click_at(taiwan);
    assert_eq!(hands.page(), Page::Market);
    assert_eq!(
        (hands.places(9), picked(&hands)),
        (vec![">Japan".into(), "Taiwan".into()], None)
    );
    // Vast has the offer, but no key.
    hands.click("Connect");
    // Sidebar has "Connect" too; open Providers via the Connect link at bottom or verify page change.
    assert!(matches!(hands.page(), Page::Connect | Page::Settings(Tab::Providers)));
}

#[gpui::test]
fn filters_change_the_list_and_keep_each_other(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    hands.click("Provider");
    hands.keys("end enter");
    hands.click("Order");
    hands.keys("down enter");
    hands.click("Include spot GPUs");
    let expected = Filter {
        provider: Some(Provider::Lium),
        order: Order::Cheapest,
        interruptible: true,
        ..Filter::default()
    };
    assert_eq!(filter(&hands), expected);
    // The best pick is on Vast, so nothing in this list is chosen.
    assert_eq!(hands.places(4), ["Japan", "Canada", "United States", "Argentina"]);
    assert!(hands.rows().iter().all(|r| r.name.contains("Lium")));
    hands.click("Region");
    hands.keys("down enter");
    assert_eq!(hands.status(), "3 offers");
    assert_eq!(hands.places(3), ["Canada", "United States", "Argentina"]);
    assert_eq!(hands.sent(), []);
}

#[gpui::test]
fn the_list_of_providers_shows_the_money_at_each(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    hands.click("Provider");
    let options = |hands: &mut Hands| -> Vec<String> {
        let options = hands.nodes().into_iter().filter(|n| n["role"] == "ListBoxOption");
        options.map(|n| n["label"].as_str().unwrap().to_owned()).collect()
    };
    let mut before = options(&mut hands);
    before.sort();
    assert_eq!(before, ["All providers", "Lium, $19.22", "RunPod, −$0.05", "Vast, $6.10"]);
    // It counts down while the list is open.
    hands.show(|s| {
        s.accounts.retain(|a| a.provider == Provider::Lium);
        s.accounts[0].check = Check::Works {
            balance: Usd::cents(999),
            at: icepick_fakes::now(),
        };
    });
    let mut after = options(&mut hands);
    after.sort();
    assert_eq!(
        after,
        ["All providers", "Lium, $9.99", "RunPod", "Vast"],
        "what is not connected has none"
    );
}

#[gpui::test]
fn another_filter_begins_at_the_top_and_keeps_the_pick(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    let japan = hands.row_at(1);
    hands.click_at(japan);
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));
    hands.click("Market");
    hands.click("Order");
    hands.keys("down enter");
    assert_eq!(hands.places(1), ["South Korea"], "at the top again");
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));
}

#[gpui::test]
fn no_row_moves_under_the_mouse(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    let second = hands.row_at(1);
    hands.point_at(second);
    offers(&mut hands, |all| {
        all.retain(|o| o.place.label != "South Korea" || o.gpu.name != "RTX 5090");
        all.iter_mut()
            .filter(|o| o.place.label == "Taiwan")
            .for_each(|o| o.price = Usd::cents(30));
    });
    let rows = hands.rows();
    assert!(rows[0].name.starts_with("South Korea, Vast · Gone"), "{}", rows[0].name);
    assert_eq!(hands.places(3), ["South Korea", "Japan", "United States"]);
    assert_eq!(hands.places(5)[4], ">Taiwan", "the new best pick stays at its place too");
    let gone = hands.row_at(0);
    hands.click_at(gone);
    assert_eq!(picked(&hands), None, "a gone one cannot be picked");
    hands.point_at(point(px(1.0), px(1.0)));
    assert_eq!(hands.places(3), [">Taiwan", "Japan", "United States"]);
}

#[gpui::test]
fn the_mouse_can_leave_through_the_edge_of_the_window(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    let second = hands.row_at(1);
    hands.point_at(second);
    hands.cx.simulate_event(gpui::MouseExitEvent {
        position: second,
        ..Default::default()
    });
    offers(&mut hands, |all| all.retain(|o| o.place.label != "South Korea"));
    assert_eq!(hands.places(2), [">Japan", "United States"]);
    // It comes back at the same place.
    hands.point_at(second);
    offers(&mut hands, |all| all.retain(|o| o.place.label != "United States"));
    assert!(hands.rows()[1].name.starts_with("United States, Lium · Gone"));
}

#[gpui::test]
fn a_pick_survives_new_offers_and_shows_when_it_is_gone(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    let japan = hands.row_at(1);
    hands.click_at(japan);
    hands.click("Market");
    hands.point_at(point(px(1.0), px(1.0)));
    offers(&mut hands, |all| {
        all.iter_mut()
            .filter(|o| o.place.label == "Taiwan")
            .for_each(|o| o.price = Usd::cents(30))
    });
    assert_eq!(hands.places(3), ["Taiwan", "South Korea", ">Japan"]);
    for _ in 0..2 {
        offers(&mut hands, |all| {
            all.retain(|o| o.place.label != "Japan");
            all.reverse();
        });
        assert!(hands.rows()[2].name.starts_with("Japan, Lium · Gone"));
    }
    assert_eq!(picked(&hands).as_deref(), Some("gone"), "nothing else is picked for the user");
    let first = hands.row_at(0);
    hands.click_at(first);
    assert_eq!(hands.page(), Page::Main);
    assert_eq!(picked(&hands).as_deref(), Some("Taiwan"));
}

#[gpui::test]
fn the_next_session_begins_with_the_best_pick(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    let japan = hands.row_at(1);
    hands.click_at(japan);
    let phase = |name| scenes::get(name).unwrap().phase;
    hands.show(|s| s.phase = phase("starting-rent"));
    hands.show(|s| s.phase = phase("off"));
    assert_eq!(
        picked(&hands).as_deref(),
        Some("Japan"),
        "a cancelled start can be tried again"
    );
    hands.show(|s| s.phase = phase("ready"));
    hands.show(|s| s.phase = phase("off"));
    hands.click("Market");
    assert_eq!((picked(&hands), hands.places(1)), (None, vec![">South Korea".into()]));
}

#[gpui::test]
fn while_a_gpu_is_on_the_market_is_only_to_look_at(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("ready", Tab::Providers, cx);
    hands.click("Show Lium offers");
    assert_eq!((hands.page(), filter(&hands).provider), (Page::Market, Some(Provider::Lium)));
    let first = hands.row_at(0);
    hands.click_at(first);
    assert_eq!(hands.page(), Page::Market);
    assert_eq!((picked(&hands), hands.rows().iter().any(|r| r.chosen)), (None, false));
    hands.keys("escape");
    assert_eq!(hands.page(), Page::Main);
}

#[gpui::test]
fn show_provider_offers_opens_market_filtered_to_provider(cx: &mut TestAppContext) {
    let mut hands = Hands::settings("off", Tab::Providers, cx);
    hands.click("Show Vast offers");
    assert_eq!((hands.page(), filter(&hands).provider), (Page::Market, Some(Provider::Vast)));
}

#[gpui::test]
fn hundreds_of_offers_make_only_a_few_rows(cx: &mut TestAppContext) {
    let mut many = scenes::get("off").unwrap();
    let one = many.market.offers[0].clone();
    let offer = |i: usize| Offer {
        id: OfferId {
            reference: format!("{i}"),
            ..one.id.clone()
        },
        ..one.clone()
    };
    many.market.offers = Arc::new((0..600).map(offer).collect());
    let mut hands = Hands::open(many, cx);
    hands.click("Market");
    assert_eq!(hands.status(), "600 offers");
    assert!(hands.rows().len() < 20, "{} rows", hands.rows().len());
    assert_eq!(hands.sent(), Vec::<Command>::new());
}

#[gpui::test]
fn gpu_filter_dropdown_syncs_settings_and_start_target(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    let mut pro = scenes::offer();
    pro.id = OfferId {
        provider: Provider::Lium,
        reference: "pro-4000-spain".into(),
    };
    pro.gpu = Gpu {
        name: "RTX PRO 4000".into(),
        vram_gb: 24,
        vram_mib: Some(24_467),
    };
    pro.place.label = "Spain".into();
    pro.place.zone = Some(Zone::Europe);
    pro.price = Usd::cents(23);
    Arc::make_mut(&mut s.market.offers).push(pro);

    let mut hands = Hands::open(s, cx);
    hands.click("Market");
    let rows = hands.rows();
    assert!(
        rows.iter()
            .any(|r| { r.name.contains("Spain") && r.name.contains("Lium · RTX PRO 4000 24 GB · Q3 · 65K, $0.23/hr ~$0.20") }),
        "{rows:?}"
    );
    // Open 4-column GPU dropdown and pick RTX PRO 4000 (best value first -> index 1!).
    hands.click("GPU");
    hands.click("RTX PRO 4000");
    assert_eq!(filter(&hands).gpu, GpuPreference::RtxPro4000);
    assert_eq!(hands.places(5), [">Spain"]);
    assert_eq!(hands.status(), "1 offer");
    let saved = hands.sent();
    assert!(
        matches!(&saved[..], [Command::SaveSettings(set)] if set.gpu == GpuPreference::RtxPro4000),
        "{saved:?}"
    );
    let rail = hands.root.read_with(&hands.cx, |root, cx| root.rail_view(cx));
    assert_eq!(rail.place.to_string(), "RTX PRO 4000 on Lium, Spain");

    // Reset to Any GPU restores the full list.
    hands.click("GPU");
    hands.keys("home enter");
    assert_eq!(filter(&hands).gpu, GpuPreference::Any);
    assert_eq!(hands.status(), "18 offers");
    assert!(matches!(&hands.sent()[..], [Command::SaveSettings(set)] if set.gpu == GpuPreference::Any));
}

#[gpui::test]
fn changing_gpu_model_or_filter_clears_incompatible_manual_pick_without_gone_row(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    let mut r4090_64g = scenes::offer();
    r4090_64g.id = OfferId {
        provider: Provider::Lium,
        reference: "r4090-64g".into(),
    };
    r4090_64g.gpu = Gpu {
        name: "RTX 4090".into(),
        vram_gb: 24,
        vram_mib: Some(24_564),
    };
    r4090_64g.place.label = "Spain".into();
    r4090_64g.place.zone = Some(Zone::Europe);
    r4090_64g.price = Usd::cents(30);
    r4090_64g.host_ram_gb = Some(64);

    let mut r4090_16g = r4090_64g.clone();
    r4090_16g.id.reference = "r4090-16g".into();
    r4090_16g.place.label = "Poland".into();
    r4090_16g.price = Usd::cents(22);
    r4090_16g.host_ram_gb = Some(16);

    Arc::make_mut(&mut s.market.offers).extend([r4090_64g.clone(), r4090_16g.clone()]);

    // 1. Picking a 5090 then changing GPU dropdown to RTX 4090 clears the stale pick with no phantom "Gone" row.
    let mut hands = Hands::open(s.clone(), cx);
    hands.click("Market");
    let japan_idx = hands.rows().iter().position(|r| r.name.starts_with("Japan,")).unwrap();
    let japan_pos = hands.row_at(japan_idx);
    hands.click_at(japan_pos);
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));
    hands.click("Market");
    hands.click("GPU");
    hands.click("RTX 4090");
    assert_eq!(picked(&hands), None);
    assert_eq!(hands.cx.read(icepick_ui::Picked::get), None);
    assert!(!hands.rows().iter().any(|r| r.name.contains("Gone")), "{:?}", hands.rows());
    assert_eq!(hands.places(5), [">Spain"]);

    // 2. Picking a 16 GB RAM card under Muse then switching to Qwen4 via Model dropdown clears the incompatible pick cleanly.
    let mut muse = s.clone();
    muse.settings = muse.settings.with_ai(Ai::Muse);
    let mut hands = Hands::open(muse, cx);
    hands.click("Market");
    let poland_idx = hands.rows().iter().position(|r| r.name.starts_with("Poland,")).unwrap();
    let poland_pos = hands.row_at(poland_idx);
    hands.click_at(poland_pos);
    assert_eq!(picked(&hands).as_deref(), Some("Poland"));
    hands.click("Model");
    hands.keys("home enter");
    assert_eq!(picked(&hands), None);
    assert_eq!(hands.cx.read(icepick_ui::Picked::get), None);

    // 3. Changing Provider filter clears a manual pick from another provider.
    let mut hands = Hands::open(s, cx);
    hands.click("Market");
    let first = hands.row_at(0);
    hands.click_at(first);
    assert_eq!(picked(&hands).as_deref(), Some("South Korea"));
    hands.click("Market");
    hands.click("Provider");
    hands.keys("end enter"); // Lium
    assert_eq!(picked(&hands), None);
    assert!(!hands.rows().iter().any(|r| r.name.contains("Gone")));
}

#[gpui::test]
fn select_dropdown_refuses_enter_when_highlighted_option_disappears(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    // Region dropdown: highlight Middle East (last), remove Qatar offer, press Enter -> refuses instead of picking Europe.
    hands.click("Region");
    hands.keys("end");
    offers(&mut hands, |all| all.retain(|o| o.place.zone != Some(Zone::MiddleEast)));
    hands.keys("enter");
    assert_eq!(
        filter(&hands).zone,
        None,
        "disappeared region must not silently commit another"
    );
}

#[gpui::test]
fn market_row_double_click_guard_prevents_accidental_start_gpu(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    let japan = hands.row_at(1);
    hands.click_at(japan);
    assert_eq!(hands.page(), Page::Main);
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));

    // Immediate click on Start GPU (< 900ms) must be ignored by the navigation guard!
    hands.click("Start GPU");
    assert_eq!(hands.sent(), [], "immediate click after Market row must not start GPU");
    hands.wait(800);
    hands.click("Start GPU");
    assert_eq!(hands.sent(), [], "click at 800ms must still be blocked by 900ms guard");

    // Even after the 900ms guard expires, a double-click (click_count > 1) on Start GPU must be ignored!
    hands.wait(150);
    let start_pos = hands.cx.debug_bounds("Start GPU").unwrap().center();
    hands.cx.simulate_event(gpui::MouseDownEvent {
        button: gpui::MouseButton::Left,
        position: start_pos,
        modifiers: gpui::Modifiers::default(),
        click_count: 2,
        first_mouse: false,
    });
    hands.cx.simulate_event(gpui::MouseUpEvent {
        button: gpui::MouseButton::Left,
        position: start_pos,
        modifiers: gpui::Modifiers::default(),
        click_count: 2,
    });
    hands.cx.run_until_parked();
    assert_eq!(hands.sent(), [], "click_count > 1 on Start GPU must be ignored");

    // Normal single click after guard expires rents the pinned offer.
    hands.click("Start GPU");
    assert!(matches!(&hands.sent()[..], [Command::Start(Some(_))]));
}

#[gpui::test]
fn enter_on_keyboard_selected_market_row_activates_and_opens_dashboard(cx: &mut TestAppContext) {
    let mut hands = Hands::market("off", cx);
    // Tab to the offers list and step down to Japan.
    for _ in 0..20 {
        hands.keys("tab");
        hands.keys("down");
        if picked(&hands).as_deref() == Some("Japan") {
            break;
        }
    }
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));
    assert_eq!(hands.page(), Page::Market);
    hands.keys("enter");
    assert_eq!(hands.page(), Page::Main, "Enter on focused Market row must open Dashboard");
    assert_eq!(picked(&hands).as_deref(), Some("Japan"));
}

#[gpui::test]
fn gpu_select_tracks_gpu_identity_across_live_reorder_and_refuses_vanished_family(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    let mk = |reference: &str, name: &str, vram: u32, cents: i64| {
        let mut o = scenes::offer();
        o.id = OfferId {
            provider: Provider::Lium,
            reference: reference.into(),
        };
        o.gpu = Gpu {
            name: name.into(),
            vram_gb: vram,
            vram_mib: None,
        };
        o.price = Usd::cents(cents);
        o
    };
    Arc::make_mut(&mut s.market.offers).extend([mk("p4500", "RTX PRO 4500", 32, 45), mk("r3090", "RTX 3090", 24, 30)]);
    let mut hands = Hands::open(s, cx);
    hands.click("Market");
    hands.click("GPU");
    // Before refresh: Any GPU (0), RTX 5090 (1, ~$0.21/1M), RTX PRO 4500 (2, ~$0.28/1M), RTX 3090 (3, ~$0.35/1M).
    // Two Downs highlight RTX PRO 4500 at index 2.
    hands.keys("down down");
    // Live refresh makes RTX 3090 cheapest (~$0.12/1M): RTX 5090 shifts into index 2, RTX PRO 4500 shifts to index 3!
    offers(&mut hands, |all| {
        all.iter_mut()
            .filter(|o| o.id.reference == "r3090")
            .for_each(|o| o.price = Usd::cents(10));
    });
    hands.keys("enter");
    assert_eq!(
        filter(&hands).gpu,
        GpuPreference::RtxPro4500,
        "highlight must follow GPU family identity across live reorder instead of committing index 2 (RTX 5090)"
    );

    // Reset to Any GPU, highlight RTX PRO 4500 (now at index 3), remove it completely, press Enter -> refuses!
    hands.click("GPU");
    hands.keys("home enter");
    assert_eq!(filter(&hands).gpu, GpuPreference::Any);
    hands.click("GPU");
    hands.keys("down down down");
    offers(&mut hands, |all| all.retain(|o| o.id.reference != "p4500"));
    hands.keys("enter");
    assert_eq!(
        filter(&hands).gpu,
        GpuPreference::Any,
        "Enter must refuse when the highlighted GPU family disappears"
    );
}

#[gpui::test]
fn show_all_offers_recovers_when_preferred_gpu_has_no_offers(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    s.settings.gpu = GpuPreference::Rtx4090;
    let mut hands = Hands::open(s, cx);
    hands.click("Market");
    assert_eq!(hands.status(), "0 offers");
    hands.root.update(&mut hands.cx, |root, cx| root.show_all_offers(cx));
    hands.cx.run_until_parked();
    assert_eq!(hands.page(), Page::Market);
    assert_eq!(filter(&hands).gpu, GpuPreference::Any);
    assert_eq!(hands.status(), "17 offers");
    assert!(matches!(&hands.sent()[..], [Command::SaveSettings(set)] if set.gpu == GpuPreference::Any));
}
