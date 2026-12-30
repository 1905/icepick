//! V3 Dashboard, Sidebar, Connect, and session lifecycle under the hands of a user.
#![allow(clippy::unwrap_used)]
use chrono::TimeDelta;
use gpui::{
    App, Entity, KeyUpEvent, Keystroke, Modifiers, OperatingSystem, TestAppContext, VisualTestContext, Window, point, px, size,
};
use icepick_fakes::{FakeBackend, scenes, usual};
use icepick_model::{Backend, Command, Provider, Snapshot, Time, Usd};
use icepick_ui::{Hooks, Page, Picked, Root, Tab};
use icepick_view::{Ask, Lost};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::Arc,
    time::Duration,
};

/// Writes down what the window wants from the program.
#[derive(Default)]
struct Program {
    seconds: Cell<i64>,
    quits: Cell<u32>,
    stops: Cell<u32>,
    lost: RefCell<Option<Lost>>,
    tries: Cell<u32>,
    links: RefCell<Vec<String>>,
}
impl Hooks for Program {
    fn now(&self) -> Time {
        icepick_fakes::now() + TimeDelta::seconds(self.seconds.get())
    }
    fn quit(&self, _: &mut App) {
        self.quits.set(self.quits.get() + 1);
    }
    fn stop_and_quit(&self, _: &mut App) {
        self.stops.set(self.stops.get() + 1);
    }
    fn open_link(&self, url: &str, _: &mut App) {
        self.links.borrow_mut().push(url.to_owned());
    }
    fn lost(&self) -> Option<Lost> {
        self.lost.borrow().clone()
    }
    fn take_over(&self, _: &mut App) {
        self.tries.set(self.tries.get() + 1);
    }
}
struct Stage<V: 'static> {
    backend: Arc<FakeBackend>,
    program: Rc<Program>,
    root: Entity<V>,
    cx: VisualTestContext,
}
fn scene(name: &str) -> Snapshot {
    scenes::get(name).unwrap()
}
fn window(name: &str, cx: &mut TestAppContext) -> Stage<Root> {
    stage(name, cx, (960.0, 640.0), Root::new)
}
type Build<V> = fn(Arc<dyn Backend>, Rc<dyn Hooks>, &mut Window, &mut gpui::Context<V>) -> V;
fn stage<V: gpui::Render>(name: &str, cx: &mut TestAppContext, (width, height): (f32, f32), build: Build<V>) -> Stage<V> {
    cx.update(icepick_ui::init).unwrap();
    let (backend, program) = (FakeBackend::new(scene(name)), Rc::new(Program::default()));
    let (given, hooks) = (backend.clone(), program.clone());
    let window = cx.add_window(|window, cx| build(given, hooks, window, cx));
    let root = window.root(cx).unwrap();
    let cx = VisualTestContext::from_window(window.into(), cx);
    cx.simulate_resize(size(px(width), px(height)));
    cx.run_until_parked();
    Stage {
        backend,
        program,
        root,
        cx,
    }
}
impl<V> Stage<V> {
    fn wait(&mut self, ms: u64) {
        for _ in 0..ms / 50 {
            self.cx.executor().advance_clock(Duration::from_millis(50));
            self.cx.run_until_parked();
        }
    }
    fn set(&mut self, name: &str) {
        self.show(scene(name));
    }
    fn show(&mut self, snapshot: Snapshot) {
        self.backend.set(snapshot);
        self.cx.run_until_parked();
    }
    fn click(&mut self, x: f32, y: f32) {
        self.cx.simulate_click(point(px(x), px(y)), Modifiers::default());
        self.cx.run_until_parked();
    }
    fn click_label(&mut self, label: &str) {
        let name: &'static str = Box::leak(label.to_owned().into_boxed_str());
        let p = self
            .cx
            .debug_bounds(name)
            .unwrap_or_else(|| panic!("no element {label:?}"))
            .center();
        self.click(f32::from(p.x), f32::from(p.y));
    }
    fn sees(&mut self, label: &str) -> bool {
        let name: &'static str = Box::leak(label.to_owned().into_boxed_str());
        self.cx.debug_bounds(name).is_some()
    }
    fn keys(&mut self, strokes: &str) {
        let os = if cfg!(target_os = "macos") {
            OperatingSystem::Mac
        } else {
            OperatingSystem::Linux
        };
        for stroke in strokes.split(' ') {
            let stroke = match stroke.strip_prefix("main-") {
                Some(key) => format!("{}-{key}", if cfg!(target_os = "macos") { "cmd" } else { "ctrl" }),
                None => stroke.to_owned(),
            };
            self.cx.simulate_keystrokes(&stroke);
            let keystroke = Keystroke::parse_with_os(&stroke, os).unwrap();
            self.cx.simulate_event(KeyUpEvent { keystroke });
            self.cx.run_until_parked();
        }
    }
    /// Everything that a screen reader finds.
    fn spoken(&mut self) -> String {
        self.cx.simulate_accessibility_activation();
        self.cx.update(|window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
            window.debug_a11y_tree_json().unwrap_or_default()
        })
    }
    fn says(&mut self, text: &str) -> bool {
        self.spoken().contains(text)
    }
    fn sent(&self) -> Vec<Command> {
        self.backend.sent()
    }
    fn clipboard(&mut self) -> String {
        self.cx.read_from_clipboard().and_then(|item| item.text()).unwrap_or_default()
    }
}
impl Stage<Root> {
    /// Clicks the primary Dashboard action button for the current state (`Start GPU`, `Stop GPU`, `Cancel start`, `Stop again`, `Start best pick`, `Try again`).
    fn big(&mut self) {
        let label = self.root.read_with(&self.cx, |root, cx| root.rail_view(cx).button.label);
        if self.sees(label) {
            self.click_label(label);
        }
    }
    fn covered(&self) -> bool {
        self.root.read_with(&self.cx, |root, _| root.is_covered())
    }
    fn page(&self) -> Page {
        self.root.read_with(&self.cx, |root, _| root.local.page)
    }
}

#[gpui::test]
fn v3_sidebar_navigation_collapse_and_no_duplicate_stop_button_on_dashboard(cx: &mut TestAppContext) {
    let mut s = window("ready", cx);
    assert_eq!(s.page(), Page::Main);
    // Sidebar has 5 nav links; on Dashboard, sidebar hides Stop GPU so Dashboard's Stop GPU is the only one.
    for nav in ["Dashboard", "Market", "Connect", "Stats", "Settings"] {
        assert!(s.sees(nav), "missing sidebar item {nav}");
    }
    assert_eq!(
        s.root.read_with(&s.cx, |r, cx| r.sidebar_view(cx).action),
        None,
        "no duplicate Stop button in sidebar on Dashboard"
    );
    assert!(s.sees("Stop GPU"), "Dashboard Ready renders Stop GPU");

    // Navigate to Market, Connect, Stats, Settings via sidebar: sidebar action now appears!
    s.click_label("Market");
    assert_eq!(s.page(), Page::Market);
    assert!(s.root.read_with(&s.cx, |r, cx| r.sidebar_view(cx).action.is_some()));
    assert!(s.sees("Stop GPU"), "sidebar renders Stop GPU off Dashboard");

    // Clicking sidebar Stop GPU triggers the confirmation dialog!
    s.click_label("Stop GPU");
    assert!(s.covered() && s.says("Stop the GPU?"));
    s.keys("escape");
    assert!(!s.covered());

    s.click_label("Connect");
    assert_eq!(s.page(), Page::Connect);
    s.click_label("Stats");
    assert_eq!(s.page(), Page::Stats);
    s.click_label("Settings");
    assert_eq!(s.page(), Page::Settings(Tab::General));
    s.click_label("Dashboard");
    assert_eq!(s.page(), Page::Main);

    // Collapse & expand sidebar manually via toggle button.
    assert!(s.sees("Collapse sidebar"));
    s.click_label("Collapse sidebar");
    assert_eq!(s.root.read_with(&s.cx, |r, _| r.local.sidebar_collapsed), Some(true));
    assert!(s.sees("Expand sidebar"));
    s.click_label("Expand sidebar");
    assert_eq!(s.root.read_with(&s.cx, |r, _| r.local.sidebar_collapsed), Some(false));
    assert!(s.sees("Collapse sidebar"));
}

#[gpui::test]
fn v3_dashboard_off_shows_best_pick_selected_offer_reset_pickers_and_angled_budget_bar(cx: &mut TestAppContext) {
    let mut snap = scene("off");
    snap.settings.daily_budget = Some(Usd::cents(500));
    let mut s = window("off", cx);
    s.show(snap);

    assert!(s.says("Best pick"));
    assert!(s.says("RTX 5090"));
    assert!(s.says("Vast · South Korea"));
    assert!(s.says("Vision · Abliterated"));
    assert!(!s.sees("Reset to Best pick"));
    assert!(s.sees("Model") && s.sees("GPU") && s.sees("Start GPU"));
    assert!(s.says("Today spending"), "angled Today budget bar on Dashboard Off");

    // Pin a specific offer -> Selected offer + Reset to Best pick appears.
    let japan = s
        .backend
        .snapshot()
        .market
        .offers
        .iter()
        .find(|o| o.place.label == "Japan")
        .unwrap()
        .id
        .clone();
    s.cx.update(|_, cx| Picked::set(Some(japan), cx));
    s.cx.run_until_parked();
    assert!(s.says("Selected offer"));
    assert!(s.says("Lium · Japan"));
    assert!(s.sees("Reset to Best pick"));

    // One-click Reset to Best pick clears manual pick cleanly.
    s.click_label("Reset to Best pick");
    assert_eq!(s.cx.read(Picked::get), None);
    assert!(s.says("Best pick") && !s.sees("Reset to Best pick"));

    // Model dropdown switches to Muse via keyboard.
    s.click_label("Model");
    s.keys("down enter");
    let sent = s.sent();
    assert!(matches!(&sent[..], [Command::SaveSettings(set)] if set.ai == icepick_model::Ai::Muse));
}

#[gpui::test]
fn v3_connect_screen_states_api_reveal_copy_vpn_toggle_and_sheet(cx: &mut TestAppContext) {
    // 1. Off state: VPN switch is editable, API Standby, OpenCode Standby, no machine strip.
    let mut s = window("off", cx);
    s.click_label("Connect");
    assert_eq!(s.page(), Page::Connect);
    assert!(s.says("Standby"));
    assert!(s.says("Tunnel (Off)") && s.says(icepick_view::vpn::TRAFFIC_FEES));
    assert!(!s.sees("Use in apps"));
    s.click_label("GPU VPN");
    assert!(matches!(&s.sent()[..], [Command::SaveSettings(set)] if set.vpn));

    // Reveal & hide API key + copy URL and key without leaking key while masked.
    let real_key = s.backend.icepick_key();
    assert!(!s.spoken().contains(real_key.expose()));
    s.click_label("Copy Base URL");
    assert_eq!(usual(&s.clipboard()), "http://127.0.0.1:8933/v1");
    s.click_label("Copy API key");
    assert_eq!(s.clipboard(), real_key.expose());
    assert!(s.sees("Reveal API key"));
    s.click_label("Reveal API key");
    assert!(s.root.read_with(&s.cx, |r, _| r.local.reveal_api_key));
    assert!(s.sees("Hide API key"));
    s.click_label("Hide API key");
    assert!(!s.root.read_with(&s.cx, |r, _| r.local.reveal_api_key));

    // 2. Ready (SSH) state: API Listening, SSH circuit, machine strip shown, VPN locked Off.
    s.set("ready");
    assert!(s.says("Listening") && s.says("Tunnel (SSH)") && s.says("RTX 5090"));
    assert!(!s.sees("Use in apps"));

    // 3. Ready + VPN state: GPU VPN Connected circuit, copy proxy, Use in apps sheet opens and copies all rows.
    s.set("ready-vpn");
    assert!(s.says("GPU VPN (Connected)") && s.says("Connected · South Korea"));
    assert!(s.says(icepick_view::vpn::TRAFFIC_FEES));
    assert!(s.sees("Copy proxy") && s.sees("Use in apps"));
    s.click_label("Copy proxy");
    assert_eq!(usual(&s.clipboard()), "socks5h://127.0.0.1:10808");
    s.click_label("Use in apps");
    assert!(s.covered() && s.says("Use GPU VPN in other apps"));
    for (btn, expected) in [
        ("Copy SOCKS5 URL", "socks5h://127.0.0.1:10808"),
        ("Copy HTTP proxy URL", "http://127.0.0.1:10808"),
        ("Copy Host & port", "127.0.0.1:10808"),
        (
            "Copy Shell export",
            "export ALL_PROXY=socks5h://127.0.0.1:10808 HTTP_PROXY=http://127.0.0.1:10808 HTTPS_PROXY=http://127.0.0.1:10808",
        ),
        (
            "Copy Verify exit IP",
            "curl --proxy socks5h://127.0.0.1:10808 https://api.ipify.org",
        ),
    ] {
        s.click_label(btn);
        assert_eq!(usual(&s.clipboard()), expected, "{btn}");
    }
    s.keys("escape");
    assert!(!s.covered());

    // Stopping auto-closes the VPN sheet.
    s.click_label("Use in apps");
    assert!(s.covered());
    s.set("off");
    assert!(!s.covered());

    // 4. Failed-lost state: circuit reports Lost link.
    s.set("failed-lost");
    assert!(s.says("Lost link") && s.says("Offline"));
}

#[gpui::test]
fn the_big_button_starts_only_when_nothing_is_rented(cx: &mut TestAppContext) {
    big_button_in(|s| !s.phase.paying(), cx);
}
#[gpui::test]
fn the_big_button_stops_whatever_costs_money(cx: &mut TestAppContext) {
    big_button_in(|s| s.phase.paying(), cx);
}
/// In every state Dashboard has the right primary action and every paying GPU can be stopped.
fn big_button_in(states: fn(&Snapshot) -> bool, cx: &mut TestAppContext) {
    for name in scenes::all().iter().filter(|s| states(&s.snapshot)).map(|s| s.name) {
        let mut s = window(name, cx);
        s.big();
        let asks = name.starts_with("ready") || name.starts_with("starting") || name == "off-unsure";
        let asks = asks
            || [
                "failed-start",
                "failed-lost",
                "failed-leftover",
                "failed-strange",
                "checking-known",
            ]
            .contains(&name);
        assert_eq!(s.covered(), asks, "{name}");
        let sent = s.sent();
        match name {
            "failed-stop" => assert_eq!(sent, [Command::Stop], "the answer was already yes"),
            "off" | "off-first" | "off-trouble" => assert_eq!(sent, [Command::Start(None)], "{name}"),
            "failed-gone" => assert_eq!(sent, [Command::Start(None)]),
            _ if asks => assert_eq!(sent, [], "{name}"),
            _ => assert!(
                sent.iter().all(|c| matches!(c, Command::Start(_))) && sent.len() <= 1,
                "{name}: {sent:?}"
            ),
        }
        if asks {
            s.keys("tab enter");
            let expected = if name == "off-unsure" {
                Command::Start(None)
            } else {
                Command::Stop
            };
            assert_eq!(s.sent(), [expected], "{name}");
            assert!(!s.covered(), "{name}");
        }
    }
}

#[gpui::test]
fn nothing_can_be_pressed_while_the_program_works(cx: &mut TestAppContext) {
    for name in ["checking", "setup", "stopping", "off-asking", "off-none"] {
        let mut s = window(name, cx);
        s.big();
        s.keys("main-enter main-.");
        assert_eq!((s.sent(), s.covered()), (vec![], false), "{name}");
    }
}

#[gpui::test]
fn start_rents_the_picked_offer_and_nothing_else(cx: &mut TestAppContext) {
    let mut s = window("off", cx);
    let offer = s.backend.snapshot().market.offers[3].id.clone();
    let pick = |s: &mut Stage<Root>, id| {
        s.cx.update(|_, cx| Picked::set(Some(id), cx));
    };
    pick(&mut s, offer.clone());
    s.big();
    assert_eq!(s.sent(), [Command::Start(Some(offer.clone()))]);
    s.set("ready");
    s.set("off");
    s.wait(1000);
    s.big();
    assert_eq!(s.sent(), [Command::Start(None)]);
    let gone = icepick_model::OfferId {
        reference: "gone".into(),
        ..offer
    };
    pick(&mut s, gone);
    s.wait(1000);
    s.big();
    assert_eq!(s.sent(), []);
}

#[gpui::test]
fn a_double_click_does_one_thing(cx: &mut TestAppContext) {
    let mut s = window("off", cx);
    s.big();
    s.big();
    assert_eq!(s.sent(), [Command::Start(None)]);
    s.set("starting-rent");
    s.wait(850);
    s.big();
    s.keys("main-.");
    assert!(!s.covered(), "too early after the change");
    s.wait(100);
    s.big();
    assert!(s.covered());
}

#[gpui::test]
fn a_button_that_has_just_changed_does_nothing(cx: &mut TestAppContext) {
    let mut s = window("failed-stop", cx);
    s.set("failed-broke");
    s.big();
    assert_eq!(s.sent(), []);
    s.wait(900);
    s.big();
    assert_eq!(s.sent().len(), 1);
}

#[gpui::test]
fn one_key_starts_and_one_stops(cx: &mut TestAppContext) {
    let mut s = window("off", cx);
    s.keys("main-.");
    assert_eq!(s.sent(), []);
    s.root.update(&mut s.cx, |root, cx| root.go(Page::Settings(Tab::Log), cx));
    s.keys("main-enter");
    assert_eq!(s.sent(), [Command::Refresh(None), Command::Start(None)]);
    assert_eq!(s.page(), Page::Main, "the start is to be seen");

    let mut s = window("ready", cx);
    s.keys("main-enter");
    assert!(!s.covered());
    s.keys("main-.");
    assert!(s.covered() && s.says("Stop the GPU?"));
    s.keys("main-.");
    s.keys("escape");
    assert_eq!((s.sent(), s.covered()), (vec![], false));
}

#[gpui::test]
fn starting_after_an_unverified_rental_requires_consent(cx: &mut TestAppContext) {
    let mut s = window("off-unsure", cx);
    assert!(s.says("Unknown") && s.says("A GPU may still be running") && s.sees("Open Lium"));
    s.click_label("Open Lium");
    assert_eq!(*s.program.links.borrow(), ["https://lium.io/your-pods"]);
    s.click_label("Check again");
    assert_eq!(s.sent(), [Command::Refresh(None)]);
    s.big();
    assert!(s.covered() && s.says("Lium may still be billing"));
    s.keys("enter");
    assert!(!s.covered() && s.sent().is_empty());
    s.big();
    s.click_label("Start anyway");
    assert_eq!(s.sent(), [Command::Start(None)]);
}

#[gpui::test]
fn dashboard_recovery_actions_open_the_right_pages(cx: &mut TestAppContext) {
    let mut s = window("off-none", cx);
    assert!(!s.sees("Start GPU") && !s.says("No supported GPU available"));
    s.click_label("Refresh");
    assert_eq!(s.sent(), [Command::Refresh(None)]);
    s.click_label("Open Market");
    assert_eq!(s.page(), Page::Market);
    let mut s = window("off-trouble", cx);
    assert!(s.says("RunPod rejected the key") && s.says("Lium didn't respond"));
    s.click_label("Providers");
    assert_eq!(s.page(), Page::Settings(Tab::Providers));
}

#[gpui::test]
fn an_open_question_follows_the_state(cx: &mut TestAppContext) {
    let mut s = window("starting-download", cx);
    s.big();
    assert!(s.says("Cancel start?"));
    s.set("ready");
    assert!(s.says("Stop the GPU?") && !s.says("Cancel start?"));
    s.set("off");
    assert!(!s.covered());
    s.keys("enter");
    assert_eq!(s.sent(), []);

    let mut s = window("ready", cx);
    let ask = |s: &mut Stage<Root>, ask| s.root.update_in(&mut s.cx, |root, window, cx| root.question(ask, window, cx));
    ask(&mut s, Ask::Remove(Provider::Lium));
    assert!(s.says("Stop the GPU first"));
    s.set("off");
    assert!(s.says("Remove Lium?"));
    s.keys("tab enter");
    assert_eq!(s.sent(), [Command::RemoveProvider(Provider::Lium)]);
    ask(&mut s, Ask::NewKey);
    s.keys("tab enter");
    assert_eq!(s.sent(), [Command::NewIcepickKey]);
}

#[gpui::test]
fn each_answer_to_quit_does_what_it_says(cx: &mut TestAppContext) {
    let answers = |name, keys, cx: &mut TestAppContext| {
        let mut s = window(name, cx);
        s.root
            .update_in(&mut s.cx, |root, window, cx| root.question(Ask::Quit, window, cx));
        s.keys(keys);
        assert!(s.sent().is_empty() && !s.covered());
        (s.program.stops.get(), s.program.quits.get())
    };
    for name in ["ready", "starting-rent", "stopping", "failed-stop"] {
        assert_eq!(answers(name, "enter", cx), (0, 0), "{name}, cancel");
        assert_eq!(answers(name, "tab enter", cx), (1, 0), "{name}, stop and quit");
        assert_eq!(answers(name, "tab tab enter", cx), (0, 1), "{name}, only quit");
    }
    assert_eq!(answers("off", "shift", cx), (0, 1), "nothing to ask");
}

#[gpui::test]
fn recovery_opens_the_affected_provider_and_copies_only_a_known_pod(cx: &mut TestAppContext) {
    for name in ["failed-stop", "failed-strange", "failed-leftover", "failed-money"] {
        let mut s = window(name, cx);
        s.click_label("Open Lium");
        assert_eq!(*s.program.links.borrow(), ["https://lium.io/your-pods"], "{name}");
        if name == "failed-money" {
            assert!(!s.sees("Copy pod ID"));
        } else {
            s.click_label("Copy pod ID");
            assert_eq!(s.clipboard(), "lm-04169", "{name}");
        }
        assert!(s.sent().is_empty());
    }
}

#[gpui::test]
fn trouble_leads_to_the_market_and_to_the_log(cx: &mut TestAppContext) {
    let mut s = window("failed-gone", cx);
    assert!(s.says("Best pick: RTX 5090 on Vast, South Korea · $0.45/hr"));
    s.click_label("Open log");
    assert_eq!(s.page(), Page::Settings(Tab::Log));

    // Clicking "Choose another GPU" dismisses the non-paying failure AND lands directly on Market with active offers.
    let mut s = window("failed-gone", cx);
    s.click_label("Choose another GPU");
    assert_eq!(s.sent(), [Command::Dismiss]);
    assert_eq!(s.page(), Page::Market);
    let offers_bounds = s.cx.debug_bounds("Available GPUs").unwrap();
    let row0 = point(offers_bounds.center().x, offers_bounds.top() + px(24.0));
    s.click(f32::from(row0.x), f32::from(row0.y));
    assert_eq!(
        s.page(),
        Page::Main,
        "clicking an offer after Choose another GPU opens Dashboard"
    );

    // Opening Market directly during non-paying Failed also dismisses & activates rows.
    let mut s = window("failed-money", cx);
    s.click_label("Market");
    assert_eq!(s.page(), Page::Market);
    assert_eq!(s.sent(), [Command::Dismiss]);
    let offers_bounds = s.cx.debug_bounds("Available GPUs").unwrap();
    let row0 = point(offers_bounds.center().x, offers_bounds.top() + px(24.0));
    s.click(f32::from(row0.x), f32::from(row0.y));
    assert_eq!(
        s.page(),
        Page::Main,
        "rows are clickable after opening Market from non-paying Failed"
    );
}

#[gpui::test]
fn delayed_dismiss_confirmation_does_not_block_start(cx: &mut TestAppContext) {
    let mut s = window("failed-gone", cx);
    s.click_label("Choose another GPU");
    assert_eq!(s.sent(), [Command::Dismiss]);
    s.click_label("Dashboard");
    s.wait(950); // Allow the navigation guard to expire.
    s.set("off"); // The backend confirms the state already shown.
    s.click_label("Start GPU");
    assert_eq!(s.sent(), [Command::Start(None)]);
}

#[gpui::test]
fn failed_retry_displays_target_gpu_price_and_download_fee_terms(cx: &mut TestAppContext) {
    let mut snap = scene("off");
    let costly = snap
        .market
        .offers
        .iter()
        .find(|o| o.has_download_fee(snap.settings.ai))
        .cloned()
        .unwrap();
    snap.phase = icepick_model::Phase::Failed(icepick_model::Failed {
        why: icepick_model::Failure::Start("Container failed to start".into()),
        offer: Some(costly.clone()),
        rental: None,
    });
    let mut s = window("off", cx);
    s.show(snap);
    let spoken = s.spoken();
    assert!(
        spoken.contains(&costly.gpu.name) && spoken.contains("download fee") && spoken.contains("Try again"),
        "{spoken}"
    );
}

#[gpui::test]
fn the_chart_reads_one_column(cx: &mut TestAppContext) {
    let mut s = window("ready-quiet", cx);
    let now = "Idle · now";
    assert!(!s.says(now));
    // Focus speed chart by tabbing until arrows produce the "Idle · now" reading.
    for _ in 0..20 {
        s.keys("tab");
        s.keys("left");
        if s.says(now) {
            break;
        }
    }
    assert!(s.says(now), "the arrows start at the newest one");
    s.keys("left left left");
    assert!(s.says("1,660 tokens/sec · 0:15 ago"));
    s.keys("escape");
    assert!(!s.says("ago\""), "Esc closes the bubble and not the page");
}

/// Here only the money counts, and a cent takes 57 seconds.
#[gpui::test]
fn an_unconfirmed_stop_draws_only_a_new_cent(cx: &mut TestAppContext) {
    let mut s = window("failed-stop", cx);
    s.wait(1000);
    let frames = Rc::new(Cell::new(0));
    let (count, root) = (frames.clone(), s.root.clone());
    let _watching = s.cx.update(|_, cx| cx.observe(&root, move |_, _| count.set(count.get() + 1)));
    let mut cents = 0;
    let money = |s: &Stage<Root>| s.root.read_with(&s.cx, |root, cx| root.rail_view(cx).money.unwrap().big);
    let mut shown = money(&s);
    for second in 1..=120 {
        s.program.seconds.set(second);
        s.wait(1000);
        let now = money(&s);
        cents += u32::from(now != shown);
        shown = now;
    }
    assert!((2..=3).contains(&cents), "{cents}");
    assert_eq!(frames.get(), cents);
}

#[gpui::test]
fn a_silent_gpu_stands_still(cx: &mut TestAppContext) {
    let s = window("starting-silent", cx);
    let moving = s.root.read_with(&s.cx, |root, cx| root.rail_view(cx).moving);
    assert!(!moving);
}

fn lost() -> Lost {
    Lost {
        since: icepick_fakes::now() - TimeDelta::minutes(10),
        why: "The keychain said no.".into(),
        trying: false,
        stop_waits: false,
    }
}
#[gpui::test]
fn a_lost_session_is_not_shown_as_on(cx: &mut TestAppContext) {
    let mut s = window("ready", cx);
    s.root.update(&mut s.cx, |root, cx| root.go(Page::Settings(Tab::General), cx));
    s.sent();
    s.program.lost.replace(Some(lost()));
    s.root.update_in(&mut s.cx, |root, window, cx| root.owner_changed(window, cx));
    s.wait(1000);
    let spoken = s.spoken();
    assert!(spoken.contains("GPU not monitored") && spoken.contains("The keychain said no."));
    assert!(!spoken.contains("Copy API key"), "{spoken}");
    assert_eq!(s.root.read_with(&s.cx, |r, cx| r.sidebar_view(cx).action), None);
    s.click_label("Open Lium");
    assert_eq!(*s.program.links.borrow(), ["https://lium.io/your-pods"]);
    s.click_label("Copy pod ID");
    assert_eq!(s.clipboard(), "lm-04169");
    // Visible mouse-accessible Stop GPU button on Lost page works (not only Ctrl+.).
    assert!(s.sees("Stop GPU"), "Lost page renders visible Stop GPU button");
    s.click_label("Stop GPU");
    assert!(s.covered() && s.says("Stop the GPU?"));
    s.keys("tab enter");
    assert_eq!(s.sent(), [Command::Stop]);
    s.wait(1000);
    // Keyboard shortcut also queues Stop when stop isn't already waiting.
    s.keys("main-.");
    assert!(s.covered() && s.says("Stop the GPU?"));
    s.keys("escape");
    assert!(!s.covered());
    s.click_label("Reconnect");
    assert_eq!(s.program.tries.get(), 1);

    // When stop_waits is true, button becomes disabled "Waiting to stop".
    s.program.lost.replace(Some(Lost {
        stop_waits: true,
        ..lost()
    }));
    s.root.update_in(&mut s.cx, |root, window, cx| root.owner_changed(window, cx));
    assert!(s.says("Waiting to stop"));

    s.program.lost.replace(None);
    s.root.update_in(&mut s.cx, |root, window, cx| root.owner_changed(window, cx));
    assert!(!s.says("GPU not monitored"));
}

#[gpui::test]
fn open_picker_blocks_start_shortcut_and_outside_click_never_rents(cx: &mut TestAppContext) {
    let mut s = window("off", cx);
    s.wait(1000);
    // Open Model picker -> Ctrl/Cmd+Enter must do nothing!
    s.click_label("Model");
    assert!(s.says("Choose model"));
    s.keys("main-enter");
    assert_eq!(s.sent(), [], "StartGpu shortcut must not fire while Model picker is open");

    // Clicking directly on Start GPU while Model picker is open ONLY closes the picker and never rents!
    let start_pos = s.cx.debug_bounds("Start GPU").unwrap().center();
    s.click(f32::from(start_pos.x), f32::from(start_pos.y));
    assert_eq!(s.sent(), [], "outside click on Start GPU must close picker without starting");
    assert!(!s.says("Choose model"), "picker closed on outside click");

    // Same for GPU picker!
    s.click_label("GPU");
    assert!(s.says("Choose GPU"));
    s.keys("main-enter");
    assert_eq!(s.sent(), [], "StartGpu shortcut must not fire while GPU picker is open");
    s.click(f32::from(start_pos.x), f32::from(start_pos.y));
    assert_eq!(
        s.sent(),
        [],
        "outside click on Start GPU must close GPU picker without starting"
    );
    assert!(!s.says("Choose GPU"));

    // After picker is closed, clicking Start GPU works normally.
    s.click_label("Start GPU");
    assert_eq!(s.sent(), [Command::Start(None)]);
}

#[gpui::test]
fn stop_shortcut_closes_open_market_dropdown_so_confirmation_is_unobstructed(cx: &mut TestAppContext) {
    let mut s = window("ready", cx);
    s.click_label("Market");
    assert_eq!(s.page(), Page::Market);
    s.wait(1000);
    s.click_label("GPU");
    assert!(s.says("Choose GPU"), "Market GPU dropdown opened");
    // Pressing StopGpu (Ctrl/Cmd+.) closes the dropdown and shows unobstructed Stop confirmation!
    s.keys("main-.");
    assert!(s.covered() && s.says("Stop the GPU?"));
    assert!(!s.says("Choose GPU"), "dropdown must close when Stop confirmation opens");
}

#[gpui::test]
fn sidebar_others_warning_visible_across_pages_and_in_stop_confirmation(cx: &mut TestAppContext) {
    let mut s = window("ready-another", cx);
    assert!(s.says("Hard stop") && s.says("Auto-stop") && s.says("Second GPU running on Vast"));
    s.click_label("Open Vast");
    assert_eq!(*s.program.links.borrow(), ["https://cloud.vast.ai/instances/"]);
    for page_label in ["Market", "Connect", "Stats", "Settings", "Dashboard"] {
        s.click_label(page_label);
        assert!(
            s.says("Also running: Vast, $0.45/hr"),
            "Also running warning missing on {page_label}"
        );
    }
    s.wait(1000);
    s.click_label("Stop Lium GPU");
    assert!(s.covered());
    assert!(
        s.says("Also running: Vast, $0.45/hr will keep running."),
        "Stop confirm must warn about other paid GPU: {}",
        s.spoken()
    );

    // off-unsure reports Unknown in sidebar (matching Connect's May be running).
    let mut unsure = window("off-unsure", cx);
    assert!(unsure.says("Unknown"));
}

#[gpui::test]
fn sidebar_auto_collapse_resets_when_crossing_threshold(cx: &mut TestAppContext) {
    let mut s = window("off", cx);
    s.click_label("Collapse sidebar");
    assert_eq!(s.root.read_with(&s.cx, |r, _| r.local.sidebar_collapsed), Some(true));
    // Cross below 820px -> manual override clears.
    s.cx.simulate_resize(size(px(760.0), px(580.0)));
    s.cx.run_until_parked();
    assert_eq!(s.root.read_with(&s.cx, |r, _| r.local.sidebar_collapsed), None);
    // Cross back above 820px -> stays auto (expanded).
    s.cx.simulate_resize(size(px(960.0), px(640.0)));
    s.cx.run_until_parked();
    assert_eq!(s.root.read_with(&s.cx, |r, _| r.local.sidebar_collapsed), None);
    assert!(s.sees("Collapse sidebar"));
}

#[gpui::test]
fn connect_surfaces_vpn_port_collision_error_inline(cx: &mut TestAppContext) {
    let mut snap = scene("off");
    snap.settings.vpn = false;
    snap.settings.vpn_port = snap.settings.port;
    let mut s = window("off", cx);
    s.show(snap);
    s.click_label("Connect");
    s.click_label("GPU VPN");
    assert_eq!(s.sent(), [], "colliding port must not save");
    assert!(s.says("Must differ from Local API port"));
    assert!(s.sees("Change port"));
    s.click_label("Change port");
    assert_eq!(s.page(), Page::Settings(Tab::General));
}

#[gpui::test]
fn an_empty_key_is_not_copied(cx: &mut TestAppContext) {
    use gpui::{AppContext, ClipboardItem, IntoElement, ParentElement, Styled};
    struct Empty;
    impl gpui::Render for Empty {
        fn render(&mut self, _: &mut Window, _: &mut gpui::Context<Self>) -> impl IntoElement {
            let copy = icepick_ui::parts::copy_button("key", "Copy the key", |_| String::new());
            gpui::div()
                .size_full()
                .child(copy.on_copied(|(), _, _| panic!("there was nothing to copy")))
        }
    }
    let mut s = stage("off", cx, (200.0, 100.0), |_, _, window, cx| {
        window.defer(cx, |window, cx| window.focus_next(cx));
        let _ = cx.new(|_| ());
        Empty
    });
    s.cx.write_to_clipboard(ClipboardItem::new_string("before".into()));
    s.keys("enter");
    assert!(s.says("Not copied"));
    assert_eq!(s.clipboard(), "before");
    s.wait(2000);
    assert!(s.says("Copy the key"));
}

#[gpui::test]
fn the_pick_is_there_again_when_the_window_opens_again(cx: &mut TestAppContext) {
    let taiwan = scene("off")
        .market
        .offers
        .iter()
        .find(|o| o.place.label == "Taiwan")
        .unwrap()
        .id
        .clone();
    cx.update(|cx| Picked::set(Some(taiwan.clone()), cx));
    let mut s = window("off", cx);
    s.keys("main-enter");
    assert_eq!(s.sent(), [Command::Start(Some(taiwan))]);
    s.set("ready");
    assert_eq!(s.cx.read(Picked::get), None);
}

#[gpui::test]
fn a_gpu_of_another_account_is_forgotten_only_after_a_question(cx: &mut TestAppContext) {
    let mut s = window("failed-strange", cx);
    s.click_label("Mark as deleted");
    assert!(s.covered() && s.sent().is_empty());
    s.keys("enter");
    assert!(!s.covered() && s.sent().is_empty());
    s.click_label("Mark as deleted");
    s.keys("tab enter");
    assert_eq!(s.sent(), [Command::Forget]);
}

#[gpui::test]
fn dashboard_ready_shows_vpn_link_only_when_active_and_jumps_to_connect(cx: &mut TestAppContext) {
    let mut off = window("ready", cx);
    assert!(!off.says("VPN ·"));
    assert!(off.sees("Connect"));

    let mut next = window("ready-vpn-next", cx);
    assert!(!next.says("VPN ·"));

    let mut on = window("ready-vpn", cx);
    assert!(on.sees("VPN · South Korea"));
    on.click_label("VPN · South Korea");
    assert_eq!(on.page(), Page::Connect);
    assert!(on.says("GPU VPN (Connected)"));
}
