//! Desktop Stats screen, spending-limit controls, rail warning jump, immediate-stop question and chart tests.
#![allow(clippy::unwrap_used)]
mod hands;

use chrono::TimeDelta;
use gpui::{Modifiers, TestAppContext, point, px, size};
use hands::Hands;
use icepick_fakes::{now, scenes};
use icepick_model::{Ai, Closed, Command, Provider, Settings, StopReason, Usd};
use icepick_ui::{Page, Tab};
use icepick_view::BudgetKind;
use std::sync::Arc;

fn saved(hands: &Hands) -> Vec<Settings> {
    hands
        .sent()
        .into_iter()
        .map(|c| match c {
            Command::SaveSettings(s) => s,
            other => panic!("unexpected command: {other:?}"),
        })
        .collect()
}

fn many_sessions(count: usize, cents_each: i64, spacing_min: i64) -> Vec<Closed> {
    (0..count)
        .map(|i| Closed {
            provider: match i % 3 {
                0 => Provider::Lium,
                1 => Provider::Vast,
                _ => Provider::RunPod,
            },
            spent: Usd::cents(cents_each),
            seconds: 600,
            ended: now() - TimeDelta::minutes(10 + (i as i64) * spacing_min),
            at_most: false,
            gpu: Some(if i % 2 == 0 { "RTX 5090" } else { "RTX PRO 4000" }.into()),
            ai: Some(if i % 2 == 0 { Ai::Qwen } else { Ai::Muse }),
            place: Some("South Korea".into()),
            written: 50_000,
            read: 100_000,
            reason: Some(StopReason::Idle),
            boot_id: None,
        })
        .collect()
}

#[gpui::test]
fn stats_button_is_on_main_and_back_and_escape_return_focus(cx: &mut TestAppContext) {
    for scene_name in ["off", "ready", "starting-download", "failed-gone", "setup"] {
        let mut hands = Hands::scene(scene_name, cx);
        assert!(hands.sees("Stats"), "Stats button missing on {scene_name}");
        assert!(hands.sees("Settings"), "Settings button missing on {scene_name}");
    }

    let mut hands = Hands::scene("off", cx);
    hands.click("Stats");
    assert_eq!(hands.page(), Page::Stats);
    assert!(hands.shows("Spending limits"));
    assert!(hands.shows("Breakdown"));
    assert!(hands.shows("Recent sessions"));

    // Dashboard nav button returns to Main.
    hands.click("Dashboard");
    assert_eq!(hands.page(), Page::Main);

    // Reopen via click, close via Escape.
    hands.click("Stats");
    assert_eq!(hands.page(), Page::Stats);
    hands.keys("escape");
    assert_eq!(hands.page(), Page::Main);
}

#[gpui::test]
fn period_group_show_more_and_chart_keyboard_navigation(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    s.history = Arc::new(many_sessions(14, 25, 20));
    s.settings.daily_budget = Some(Usd::cents(500));
    s.settings.monthly_budget = Some(Usd::cents(5_000));
    s.settings.stop_at_budget = true;

    let mut hands = Hands::open(s, cx);
    hands.cx.simulate_resize(size(px(860.0), px(1500.0)));
    hands.click("Stats");
    assert_eq!(hands.page(), Page::Stats);
    // Initial 7d total = 14 * $0.25 = $3.50, initial shown = 6, Show more visible.
    assert!(hands.shows("$3.50"));
    assert!(hands.sees("Show more"));

    // Clicking Show more appends 6 rows (6 -> 12 -> 14), then disappears.
    hands.click("Show more");
    assert!(hands.sees("Show more"));
    hands.cx.simulate_resize(size(px(860.0), px(2000.0)));
    hands.click("Show more");
    assert!(!hands.sees("Show more"));

    // Group switching keeps period and updates Breakdown rows.
    hands.click("By provider");
    assert!(hands.shows("Lium") && hands.shows("Vast") && hands.shows("RunPod"));
    hands.click("By model");
    assert!(hands.shows("Qwen4") && hands.shows("Muse"));
    hands.click("By GPU");
    assert!(hands.shows("RTX 5090") && hands.shows("RTX PRO 4000"));

    // Period switching resets Show more pagination to 6 while keeping daily/monthly limits intact.
    hands.click("Today");
    assert!(hands.sees("Show more"));
    assert!(hands.shows("Daily limit: $3.50 of $5.00, 70% used"));
    hands.click("30d");
    assert!(hands.shows("Daily limit: $3.50 of $5.00, 70% used"));
    hands.click("All");
    assert!(hands.shows("Monthly limit: $3.50 of $50.00, 7% used"));
    hands.click("7d");

    // Chart keyboard navigation: focus lands on header anchor; Tab -> Spending period -> Chart.
    hands.root.update_in(&mut hands.cx, |root, window, cx| {
        root.open_stats(None, window, cx);
    });
    hands.cx.run_until_parked();
    hands.keys("tab tab left");
    assert!(
        hands.shows("23 Dec · $3.50"),
        "arrow enters at most recent bucket: {}",
        hands.spoken()
    );
    hands.keys("home");
    assert!(hands.shows("17 Dec · $0.00"), "Home jumps to first bucket");
    hands.keys("end");
    assert!(hands.shows("23 Dec · $3.50"), "End jumps to last bucket");
    hands.keys("escape");
    assert_eq!(hands.page(), Page::Stats, "Escape clears chart reading before going Back");
    hands.keys("escape");
    assert_eq!(hands.page(), Page::Main, "second Escape goes Back");
}

#[gpui::test]
fn first_limit_auto_stop_warnings_only_and_last_cap_off(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    s.settings.daily_budget = None;
    s.settings.monthly_budget = None;
    s.settings.stop_at_budget = true; // default in Settings, UI renders Off & disabled until a cap is set

    let mut hands = Hands::open(s, cx);
    hands.click("Stats");
    assert!(hands.shows("Set a limit first"));
    assert!(!hands.works("Auto-stop at limit"));

    // Pick Daily limit = $1 (index 1: Off -> $1). First positive cap enables stop_at_budget = true.
    hands.click("Daily limit");
    hands.keys("down enter");
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert_eq!(
        (updates[0].daily_budget, updates[0].stop_at_budget),
        (Some(Usd::cents(100)), true)
    );
    assert!(hands.works("Auto-stop at limit"));
    // $1.46 spent today >= $1.00 limit -> RED sidebar warning and Start GPU disabled on Dashboard!
    assert!(hands.shows("Daily limit reached ($1.00)"));
    hands.click("Dashboard");
    assert!(!hands.works("Start GPU"));

    // Toggle Auto-stop off -> Warnings only: RED notice remains, Start GPU re-enabled!
    hands.click("Stats");
    hands.click("Auto-stop at limit");
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert!(!updates[0].stop_at_budget);
    assert!(hands.shows("Warnings only"));
    assert!(hands.shows("Daily limit reached ($1.00)"));
    hands.click("Dashboard");
    assert!(hands.works("Start GPU"));

    // Turn Daily limit back Off -> last cap cleared saves stop_at_budget = false and disables switch.
    hands.click("Stats");
    hands.click("Daily limit");
    hands.keys("home enter");
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert_eq!((updates[0].daily_budget, updates[0].stop_at_budget), (None, false));
    assert!(hands.shows("Set a limit first"));
    assert!(!hands.works("Auto-stop at limit"));
}

#[gpui::test]
fn immediate_stop_confirmation_cancel_keeps_gpu_and_confirm_applies(cx: &mut TestAppContext) {
    let mut s = scenes::get("ready").unwrap();
    // Ready scene has $1.46 in history today + $1.46 live (~$2.92 total today).
    s.settings.daily_budget = Some(Usd::cents(1_000)); // $10
    s.settings.stop_at_budget = true;

    let mut hands = Hands::open(s, cx);
    hands.click("Stats");

    // Lower Daily limit to $2 (index 2: Off=0, $1=1, $2=2; currently $10=4 -> up up enter).
    hands.click("Daily limit");
    hands.keys("up up enter");
    assert!(hands.covered(), "confirmation dialog should open");
    assert!(hands.shows("Stop the GPU now?"));
    assert!(hands.shows("Apply and stop"));
    assert_eq!(hands.sent(), [], "nothing saved before confirmation");

    // Safe focus is Cancel: Enter cancels and leaves settings & GPU untouched.
    hands.keys("enter");
    assert!(!hands.covered());
    assert_eq!(hands.sent(), []);
    assert_eq!(
        hands.root.read_with(&hands.cx, |r, _| r.snapshot.settings.daily_budget),
        Some(Usd::cents(1_000))
    );

    // Repeat and confirm with Apply and stop.
    hands.click("Daily limit");
    hands.keys("up up enter");
    assert!(hands.covered());
    hands.click("Apply and stop");
    assert!(!hands.covered());
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert_eq!(
        (updates[0].daily_budget, updates[0].stop_at_budget),
        (Some(Usd::cents(200)), true)
    );
}

#[gpui::test]
fn rail_warning_jump_opens_stats_focuses_matching_limit_and_preserves_return_page(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    // Today history has $1.46; total 7d history is $10.09 (all in Dec). Set monthly cap to $10.00 -> monthly reached!
    s.settings.monthly_budget = Some(Usd::cents(1_000));
    s.settings.stop_at_budget = true;

    let mut hands = Hands::open(s, cx);
    hands.click("Settings");
    hands.click("Providers");
    assert_eq!(hands.page(), Page::Settings(Tab::Providers));
    hands.sent(); // clear Refresh(None)

    // Rail link shows Monthly limit reached ($10.00). Clicking jumps to Stats & focuses Monthly limit.
    hands.click("Monthly limit reached ($10.00). Open spending limits");
    assert_eq!(hands.page(), Page::Stats);
    // Focus landed on Monthly limit select: first Down opens it, second Down moves from $10 to $25, Enter picks it.
    hands.keys("down down enter");
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].monthly_budget, Some(Usd::cents(2_500)));

    // Re-entering via rail link while already on Stats preserves return_to = Settings(Providers) and focuses Daily limit.
    hands.root.update_in(&mut hands.cx, |root, window, cx| {
        root.open_stats(Some(BudgetKind::Daily), window, cx);
    });
    hands.cx.run_until_parked();
    hands.keys("down down enter");
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].daily_budget, Some(Usd::cents(100)));

    hands.keys("escape");
    assert_eq!(hands.page(), Page::Settings(Tab::Providers));
}

#[gpui::test]
fn escape_from_stats_returns_focus_to_dashboard_today_bar_when_opened_there(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    // $1.46 / $5.00 = 29% -> Dashboard Today bar exists, Sidebar warning pill does NOT exist!
    s.settings.daily_budget = Some(Usd::cents(500));
    s.settings.stop_at_budget = true;

    let mut hands = Hands::open(s, cx);
    assert!(hands.sees("Today spending $1.46 of $5.00"));
    hands.click("Today spending $1.46 of $5.00");
    assert_eq!(hands.page(), Page::Stats);
    hands.keys("escape");
    assert_eq!(hands.page(), Page::Main);
    // Focus returned directly to the Dashboard Today link: pressing Enter re-opens Stats focused on Daily limit!
    hands.keys("enter");
    assert_eq!(hands.page(), Page::Stats, "Escape must return focus to Dashboard Today bar");
    // Daily limit select has focus ($5 is index 3): Down opens it, Down moves to $10, Enter saves $10.
    hands.keys("down down enter");
    let updates = saved(&hands);
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].daily_budget, Some(Usd::cents(1_000)));
}

#[gpui::test]
fn stats_handles_widths_large_money_long_names_and_61_session_day(cx: &mut TestAppContext) {
    let mut s = scenes::get("off").unwrap();
    let mut sessions = many_sessions(61, 10_000, 10); // 61 sessions * $100 = $6,100
    sessions[0].gpu = Some("NVIDIA RTX PRO 5000 Blackwell 72 GB Workstation Edition".into());
    s.history = Arc::new(sessions);
    s.settings.daily_budget = Some(Usd::cents(5_000));
    s.settings.stop_at_budget = true;

    let mut hands = Hands::open(s, cx);
    hands.click("Stats");
    hands.click("Today");
    assert!(hands.shows("$6,100.00"));
    assert!(hands.shows("61 · "));

    for width in [720.0_f32, 860.0, 1100.0] {
        hands.cx.simulate_resize(size(px(width), px(580.0)));
        hands.cx.run_until_parked();
        assert!(hands.shows("$6,100.00"), "money never truncated at {width}px");
        assert!(
            hands.sees("Daily limit") && hands.sees("Monthly limit"),
            "limits visible at {width}px"
        );
    }

    // Verify mouse hover across Stats chart fills the full bucket width (first bucket at left edge of plot).
    hands.cx.simulate_resize(size(px(960.0), px(640.0)));
    hands.cx.run_until_parked();
    // Sidebar (186) + pane side (28) + card pad (20) + chart LEFT (42) + 6px inside leftmost bucket.
    let left_bucket = point(px(186.0 + 28.0 + 20.0 + 42.0 + 6.0), px(200.0));
    hands.cx.simulate_mouse_move(left_bucket, None, Modifiers::default());
    hands.cx.run_until_parked();
    assert!(
        hands.shows("$200.00"),
        "leftmost bucket should be interactive across full plot width"
    );

    // Reduced motion renders cleanly without panicking.
    cx.update(|cx| cx.set_reduce_motion(true));
    let mut empty = Hands::scene("off-first", cx);
    empty.click("Stats");
    assert!(empty.shows("No sessions yet.") && empty.shows("$0.00"));
    assert!(!empty.shows("Breakdown"));
}
