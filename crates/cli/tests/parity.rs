//! Integration tests for full CLI-only feature parity with the Desktop app.
#![allow(clippy::unwrap_used)]
mod stage;

use icepick_cli::Code;
use icepick_fakes::{cloud::Mood, scenes};
use icepick_model::{
    Ai, Closed, Cloud, EDITION, Effort, Gpu, GpuPreference, Offer, OfferId, Place, Provider, Settings, Usd, Zone,
};
use serde_json::{Value, json};
use stage::{Desk, Stage};
use std::{fs, time::Duration};

#[tokio::test(start_paused = true)]
async fn providers_lists_all_with_balances_caps_cloud_and_payments() {
    let stage = Stage::with(&[Provider::Lium, Provider::RunPod]);
    stage.cloud.at(Provider::Lium, |s| s.balance = Usd::cents(2345));
    stage.cloud.at(Provider::RunPod, |s| s.balance = Usd::ZERO);

    let text = stage.run("providers").await.ends(Code::Done);
    for expected in [
        "lium",
        "vast",
        "runpod",
        "$23.45",
        "max $1.20/hr",
        "not connected",
        "cloud: secure",
        "Card, Crypto/USDT (KYC required)",
    ] {
        assert!(text.out.contains(expected), "missing {expected:?} in:\n{}", text.out);
    }

    let json = stage.run("providers --json").await.ends(Code::Done).json();
    let list = json["providers"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    assert_eq!(
        (
            &list[0]["provider"],
            &list[0]["connected"],
            &list[0]["balance"],
            &list[0]["max_price_per_hour"],
            &list[0]["kyc_required"]
        ),
        (&json!("lium"), &json!(true), &json!(23.45), &json!(1.2), &json!(false))
    );
    assert_eq!(
        (
            &list[1]["provider"],
            &list[1]["connected"],
            &list[1]["status"],
            &list[1]["balance"]
        ),
        (&json!("vast"), &json!(false), &json!("not_connected"), &Value::Null)
    );
    assert_eq!(
        (
            &list[2]["provider"],
            &list[2]["connected"],
            &list[2]["cloud"],
            &list[2]["max_price_per_hour"],
            &list[2]["kyc_required"]
        ),
        (&json!("runpod"), &json!(true), &json!("secure"), &Value::Null, &json!(true))
    );

    // Rejected key is surfaced cleanly.
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::KeyRefused);
    stage.crash().await;
    let refused = stage.run("providers --json").await.ends(Code::Done).json();
    assert_eq!(refused["providers"][0]["status"], "key_rejected");
}

#[tokio::test(start_paused = true)]
async fn connect_applies_max_price_and_cloud_and_validates_cloud_provider() {
    let stage = Stage::with(&[]);
    // --cloud on non-RunPod fails immediately before prompting for key.
    let bad = stage.run("connect lium --cloud community").await.ends(Code::WrongUse);
    assert!(bad.err.contains("--cloud is only supported for runpod"), "{}", bad.err);

    // A price limit does nothing on RunPod, so it is not accepted there, also before the key is asked for.
    for (line, instead) in [
        ("connect runpod --max-price 0.80", "--cloud secure or community"),
        (
            "connect runpod --max-price 0.80 --cloud secure",
            "--cloud secure or community",
        ),
        ("config --max-price runpod=0.80", "--runpod-cloud secure or community"),
        (
            "config --idle 15 --max-price lium=0.60 --max-price runpod=0.80",
            "--runpod-cloud secure or community",
        ),
    ] {
        let before = stage.store.files().settings;
        let bad = stage.run(line).await.ends(Code::WrongUse);
        let why = format!("--max-price is not supported for runpod. Use {instead} instead.");
        assert!(bad.err.contains(&why), "{line}: {}", bad.err);
        assert_eq!(stage.store.files().settings, before, "{line}");
    }

    // Connect Lium with --max-price 0.80.
    let lium = stage
        .run_at(
            &Desk::typing("made-up-key-of-lium-a1b2"),
            "connect lium --max-price 0.80 --json",
        )
        .await
        .ends(Code::Done)
        .json();
    assert_eq!(lium["provider"], "lium");
    assert_eq!(lium["max_price_per_hour"], 0.8);
    assert_eq!(lium["cloud"], Value::Null);
    assert_eq!(
        stage.store.files().settings.provider(Provider::Lium).price_cap,
        Usd::cents(80)
    );

    // Connect RunPod with --cloud community.
    let rp = stage
        .run_at(
            &Desk::typing("made-up-key-of-runpod-c3d4"),
            "connect runpod --cloud community --json",
        )
        .await
        .ends(Code::Done)
        .json();
    assert_eq!(rp["provider"], "runpod");
    assert_eq!(rp["cloud"], "community");
    assert_eq!(
        stage.store.files().settings.provider(Provider::RunPod).cloud,
        Cloud::Community
    );

    // Positional key is still rejected even when flags are present.
    let leak = stage
        .run("connect vast --max-price 0.70 super-secret-key")
        .await
        .ends(Code::WrongUse);
    assert!(leak.err.contains("Don't pass keys on the command line") && !leak.err.contains("super-secret"));
}

#[tokio::test(start_paused = true)]
async fn effort_reads_validates_saves_and_updates_running_gpu_live() {
    let stage = Stage::new();
    // Read default Qwen4 effort.
    let qwen = stage.run("effort").await.ends(Code::Done);
    assert_eq!(qwen.out.trim(), "qwen4-q4: high (allowed: off, low, high, xhigh)");
    let qwen_json = stage.run("effort --json").await.ends(Code::Done).json();
    assert_eq!(
        (&qwen_json["model"], &qwen_json["effort"], &qwen_json["applied_live"]),
        (&json!("qwen4-q4"), &json!("high"), &json!(false))
    );
    assert_eq!(qwen_json["allowed"], json!(["off", "low", "high", "xhigh"]));

    // Read Muse effort via --model.
    let muse_json = stage.run("effort --model muse-q4 --json").await.ends(Code::Done).json();
    assert_eq!(
        (&muse_json["model"], &muse_json["effort"], &muse_json["allowed"]),
        (&json!("muse-q4"), &json!("low"), &json!(["low", "medium", "high", "xhigh"]))
    );

    // Reject unsupported efforts cleanly.
    let bad_qwen = stage.run("effort medium").await.ends(Code::WrongUse);
    assert!(bad_qwen.err.contains("does not support medium"), "{}", bad_qwen.err);
    let bad_muse = stage.run("effort off --model muse-q4").await.ends(Code::WrongUse);
    assert!(bad_muse.err.contains("does not support off"), "{}", bad_muse.err);
    let bad_muse_none = stage.run("effort none --model muse-q4").await.ends(Code::WrongUse);
    assert!(bad_muse_none.err.contains("does not support off"), "{}", bad_muse_none.err);

    // Set offline and confirm persisted.
    let saved = stage.run("effort low").await.ends(Code::Done);
    assert_eq!(saved.out.trim(), "qwen4-q4: low (saved)");
    assert_eq!(stage.store.files().settings.effort(Ai::Qwen), Effort::Low);

    // Start a GPU and switch reasoning effort live on the fly without restarting the GPU.
    stage.run("up --yes").await.ends(Code::Done);
    let boot_id = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Low));
    assert_eq!((stage.rented(), stage.launcher.lines()), (1, (1, 1)));

    let live = stage.run("effort xhigh --json").await.ends(Code::Done).json();
    assert_eq!(
        (&live["model"], &live["effort"], &live["applied_live"]),
        (&json!("qwen4-q4"), &json!("xhigh"), &json!(true))
    );
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::XHigh));
    assert_eq!(stage.store.files().settings.effort(Ai::Qwen), Effort::XHigh);
    assert_eq!(
        (stage.rented(), stage.launcher.lines()),
        (1, (1, 1)),
        "no GPU restart or reconnect"
    );

    // Switching off also updates live.
    let off = stage.run("effort off").await.ends(Code::Done);
    assert_eq!(off.out.trim(), "qwen4-q4: off (applied live to running GPU)");
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Off));
    assert_eq!((stage.rented(), stage.launcher.lines()), (1, (1, 1)));
}

#[tokio::test(start_paused = true)]
async fn config_shows_updates_atomically_and_validates_all_flags() {
    let stage = Stage::new();
    // Alias `settings` reads defaults cleanly.
    let initial = stage.run("settings").await.ends(Code::Done);
    for line in [
        "Model: qwen4-q4",
        "Context: 65,536 tokens",
        "Idle timeout: 30 min",
        "Max session length: 12 hours",
        "Daily spending limit: off",
        "Monthly spending limit: off",
        "Stop a running GPU at a limit: on",
        "GPU VPN: off",
        "VPN proxy port:",
        "Auto-update: on",
        "OpenCode default: off",
        "lium: max $1.20/hr",
        "runpod: cloud secure",
    ] {
        assert!(initial.out.contains(line), "missing {line:?} in:\n{}", initial.out);
    }

    // Switching model via with_ai automatically adjusts context unless --context is also passed.
    let switched = stage.run("config --model muse-q4 --json").await.ends(Code::Done).json();
    assert_eq!(
        (&switched["model"], &switched["context"]),
        (&json!("muse-q4"), &json!(131_072))
    );

    // Atomic multi-flag update (including repeatable --max-price, custom name, and --runpod-cloud).
    let updated = stage
        .run_args(&[
            "config",
            "--model",
            "muse-q4",
            "--context",
            "262144",
            "--effort",
            "medium",
            "--idle",
            "15",
            "--longest",
            "4",
            "--daily-budget",
            "5",
            "--monthly-budget",
            "$75.50",
            "--stop-at-budget",
            "false",
            "--port",
            "9123",
            "--vpn",
            "on",
            "--vpn-port",
            "10923",
            "--auto-update",
            "off",
            "--opencode-default",
            "on",
            "--opencode-name",
            "Private 5090",
            "--max-price",
            "lium=0.60",
            "--max-price",
            "vast=0.85",
            "--runpod-cloud",
            "community",
            "--json",
        ])
        .await
        .ends(Code::Done)
        .json();
    assert_eq!(updated["model"], "muse-q4");
    assert_eq!(updated["context"], 262_144);
    assert_eq!(updated["effort"]["muse-q4"], "medium");
    assert_eq!(updated["idle_minutes"], 15);
    assert_eq!(updated["longest_hours"], 4);
    assert_eq!(updated["daily_budget"], 5.0);
    assert_eq!(updated["monthly_budget"], 75.5);
    assert_eq!(updated["stop_at_budget"], false);
    assert_eq!(updated["port"], 9123);
    assert_eq!(updated["vpn"], true);
    assert_eq!(updated["vpn_port"], 10_923);
    assert_eq!(updated["auto_update"], false);
    assert_eq!(updated["opencode_default"], true);
    assert_eq!(updated["opencode_name"], "Private 5090");
    assert_eq!(updated["opencode_display_name"], "Private 5090");
    assert_eq!(updated["providers"]["lium"]["max_price_per_hour"], 0.6);
    assert_eq!(updated["providers"]["vast"]["max_price_per_hour"], 0.85);
    assert_eq!(updated["providers"]["runpod"], json!({ "cloud": "community" }));

    // Empty string clears custom OpenCode name back to edition default.
    let cleared = stage
        .run_args(&["config", "--opencode-name", "", "--json"])
        .await
        .ends(Code::Done)
        .json();
    assert_eq!(cleared["opencode_name"], "");
    assert_eq!(cleared["opencode_display_name"], EDITION.name);

    // Validation errors change nothing.
    let before = stage.store.files().settings;
    for (args, expected) in [
        (
            &["config", "--model", "qwen4-q4", "--context", "262144"][..],
            "does not support",
        ),
        (
            &["config", "--model", "qwen4-q4", "--effort", "medium"][..],
            "does not support medium",
        ),
        (
            &["config", "--model", "muse-q4", "--effort", "off"][..],
            "does not support off",
        ),
        (&["config", "--idle", "7"][..], "Unsupported idle timeout"),
        (&["config", "--longest", "5"][..], "Unsupported max session length"),
        (&["config", "--port", "0"][..], "Port must be between 1 and 65535"),
        (&["config", "--vpn-port", "0"][..], "VPN port must be between 1 and 65535"),
        (
            &["config", "--vpn-port", "9123"][..],
            "VPN port (9123) cannot be the same as local API port (9123)",
        ),
        (
            &["config", "--port", "10923"][..],
            "VPN port (10923) cannot be the same as local API port (10923)",
        ),
        (
            &["config", "--idle", "20", "--port", "0"][..],
            "Port must be between 1 and 65535",
        ),
    ] {
        let fail = stage.run_args(args).await.ends(Code::WrongUse);
        assert!(fail.err.contains(expected), "{args:?}: {}", fail.err);
    }
    assert_eq!(stage.store.files().settings, before, "failed validation must save nothing");
}

#[tokio::test(start_paused = true)]
async fn opencode_status_and_setup_work_end_to_end() {
    let stage = Stage::new();
    // Default subcommand is status; initially not configured.
    let initial = stage.run("opencode --json").await.ends(Code::Done).json();
    assert_eq!(initial["configured"], false);
    assert_eq!(initial["config_exists"], false);
    assert_eq!(initial["provider"], EDITION.id);
    assert_eq!(initial["mode"], "provider_only");
    assert_eq!(initial["cli_command"], format!("opencode -m {}/icepick-01", EDITION.id));
    assert_eq!(
        initial["variants"],
        json!({
            "off": { "reasoningEffort": "none" },
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" },
        })
    );

    // `opencode setup --name "My 5090"` creates ~/.config/opencode and writes provider-only config.
    let setup = stage
        .run_args(&["opencode", "setup", "--name", "My 5090", "--json"])
        .await
        .ends(Code::Done)
        .json();
    let config_path = setup["config_path"].as_str().unwrap();
    assert!(config_path.ends_with("opencode.jsonc"), "{config_path}");
    assert_eq!(setup["display_name"], "My 5090");
    assert_eq!(setup["mode"], "provider_only");
    assert_eq!(stage.store.files().settings.opencode_name, "My 5090");
    assert!(!stage.store.files().settings.opencode_default);

    let raw = fs::read_to_string(config_path).unwrap();
    let parsed: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed.get("model"), None, "provider-only by default");
    let entry = &parsed["provider"][EDITION.id];
    assert_eq!(entry["name"], "My 5090");
    assert_eq!(entry["models"]["icepick-01"]["reasoning"], true);
    assert_eq!(
        entry["models"]["icepick-01"]["variants"],
        json!({
            "off": { "reasoningEffort": "none" },
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" },
        })
    );

    // Status now reports configured.
    let after = stage.run("opencode status").await.ends(Code::Done);
    assert!(after.out.contains("(configured)"), "{}", after.out);
    assert!(after.out.contains("Display name: My 5090"), "{}", after.out);
    assert!(
        after.out.contains(&format!("opencode -m {}/icepick-01", EDITION.id)),
        "{}",
        after.out
    );

    // Switch to Muse and run `opencode setup --default`: updates variants and sets default model.
    stage.run("config --model muse-q4").await.ends(Code::Done);
    let default_setup = stage.run("opencode setup --default --json").await.ends(Code::Done).json();
    assert_eq!(default_setup["mode"], "default");
    assert_eq!(default_setup["default_model"], true);
    assert!(stage.store.files().settings.opencode_default);
    let parsed: Value = serde_json::from_str(&fs::read_to_string(config_path).unwrap()).unwrap();
    assert_eq!(parsed["model"], format!("{}/icepick-01", EDITION.id));
    let variants = &parsed["provider"][EDITION.id]["models"]["icepick-01"]["variants"];
    assert_eq!(variants.get("off"), None);
    assert_eq!(variants["medium"]["reasoningEffort"], "medium");
}

#[tokio::test(start_paused = true)]
async fn log_path_and_tail_work_as_expected() {
    let stage = Stage::new();
    // `log --path` works BEFORE any owner has started and does not start one.
    let path_text = stage.run("log --path").await.ends(Code::Done);
    assert_eq!(*stage.starts.lock().unwrap(), 0, "log --path must not start owner");
    assert!(path_text.out.contains("icepick.log"), "{}", path_text.out);
    let path_json = stage.run("log --path --json").await.ends(Code::Done).json();
    assert_eq!(*stage.starts.lock().unwrap(), 0);
    assert_eq!(
        path_json["file"].as_str().unwrap(),
        stage.dirs().state.join("icepick.log").to_string_lossy()
    );
    assert_eq!(path_json["directory"].as_str().unwrap(), stage.dirs().state.to_string_lossy());

    // `log --tail N` returns only the last N session log lines.
    stage.run("up --yes").await.ends(Code::Done);
    let all = stage.run("log --json").await.ends(Code::Done).json();
    let total = all["lines"].as_array().unwrap().len();
    assert!(total >= 4, "expected at least 4 log lines, got {total}");
    let tail2 = stage.run("log --tail 2 --json").await.ends(Code::Done).json();
    let tail_lines = tail2["lines"].as_array().unwrap();
    assert_eq!(tail_lines.len(), 2);
    assert_eq!(tail_lines[0], all["lines"][total - 2]);
    assert_eq!(tail_lines[1], all["lines"][total - 1]);
    let tail2_text = stage.run("log --tail 2").await.ends(Code::Done);
    // Pod header + 2 log lines = 3 lines.
    assert_eq!(tail2_text.out.lines().count(), 3, "{}", tail2_text.out);
}

#[tokio::test(start_paused = true)]
async fn gpu_vpn_cli_config_up_overrides_and_status_work_end_to_end() {
    let stage = Stage::new();
    // Default is strictly OFF.
    let initial = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        initial["vpn"],
        json!({
            "active": false,
            "configured": false,
            "port": null,
            "socks5": null,
            "http": null,
        })
    );

    // One-off `up --vpn` starts with VPN enabled without mutating saved settings.vpn.
    let up_vpn = stage.run("up --yes --vpn").await.ends(Code::Done);
    let expected_port = EDITION.vpn_port;
    assert!(
        up_vpn.out.contains(&format!(
            "GPU VPN: active (socks5h://127.0.0.1:{expected_port}, http://127.0.0.1:{expected_port})"
        )),
        "{}",
        up_vpn.out
    );
    assert!(
        !stage.store.files().settings.vpn,
        "one-off --vpn must not overwrite saved setting"
    );

    let on_json = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        on_json["vpn"],
        json!({
            "active": true,
            "configured": false,
            "port": expected_port,
            "socks5": format!("socks5h://127.0.0.1:{expected_port}"),
            "http": format!("http://127.0.0.1:{expected_port}"),
        })
    );

    // Running `up --vpn` again on an already-VPN GPU succeeds; `up --no-vpn` fails clearly.
    stage.run("up --yes --vpn").await.ends(Code::Done);
    let mismatch = stage.run("up --yes --no-vpn").await.ends(Code::MayCost);
    assert!(
        mismatch.err.contains("GPU is running with GPU VPN") && mismatch.err.contains(&format!("{} down", EDITION.id)),
        "{}",
        mismatch.err
    );
    assert_eq!(stage.rented(), 1);

    // Stop, enable saved VPN with a custom port, then test one-off `--no-vpn`.
    stage.run("down").await.ends(Code::Done);
    let cfg = stage
        .run("config --vpn true --vpn-port 10910 --json")
        .await
        .ends(Code::Done)
        .json();
    assert_eq!((&cfg["vpn"], &cfg["vpn_port"]), (&json!(true), &json!(10_910)));

    let up_no_vpn = stage.run("up --yes --no-vpn").await.ends(Code::Done);
    assert!(!up_no_vpn.out.contains("GPU VPN: active"), "{}", up_no_vpn.out);
    assert!(
        up_no_vpn.out.contains("GPU VPN: activates on next start"),
        "{}",
        up_no_vpn.out
    );
    assert!(stage.store.files().settings.vpn, "one-off --no-vpn must keep saved setting");
    let no_vpn_json = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        no_vpn_json["vpn"],
        json!({
            "active": false,
            "configured": true,
            "port": null,
            "socks5": null,
            "http": null,
        })
    );

    // Passing `--vpn` on a running non-VPN GPU tells the user to stop it first.
    let mismatch = stage.run("up --yes --vpn").await.ends(Code::MayCost);
    assert!(
        mismatch.err.contains("GPU is running without GPU VPN") && mismatch.err.contains(&format!("{} down", EDITION.id)),
        "{}",
        mismatch.err
    );

    // Turning VPN off in config via `false` works cleanly.
    stage.run("down").await.ends(Code::Done);
    let off = stage.run("config --vpn false --json").await.ends(Code::Done).json();
    assert_eq!(off["vpn"], false);
}

#[tokio::test(start_paused = true)]
async fn gpu_preference_cli_offers_config_up_and_status_work_end_to_end() {
    let stage = Stage::new();
    let extra = |provider: Provider, id: &str, name: &str, vram_gb: u32, cents: i64, ram_gb: Option<u32>| Offer {
        id: OfferId {
            provider,
            reference: id.into(),
        },
        gpu: Gpu {
            name: name.into(),
            vram_gb,
            vram_mib: None,
        },
        place: Place {
            label: "Texas, US".into(),
            zone: Some(Zone::America),
        },
        price: Usd::cents(cents),
        traffic_per_gb: Usd::ZERO,
        net_mbps: Some(2400),
        reliability: Some(99.5),
        interruptible: false,
        host_ram_gb: ram_gb,
    };
    stage.cloud.at(Provider::Lium, |s| {
        s.offers
            .push(extra(Provider::Lium, "pro-4000-a", "RTX PRO 4000", 24, 28, Some(56)));
        s.offers
            .push(extra(Provider::Lium, "pro-4500-a", "RTX PRO 4500", 32, 36, Some(64)));
        s.offers
            .push(extra(Provider::Lium, "pro-5000-a", "RTX PRO 5000", 48, 62, Some(128)));
    });

    // `offers --gpu pro-4000` shows only PRO 4000 with VRAM, host RAM, quant/context, and $/1M in both text and JSON.
    let pro4000_text = stage.run("offers --gpu pro-4000").await.ends(Code::Done);
    assert!(
        pro4000_text.out.contains("RTX PRO 4000 (24 GB, 56 GB RAM)"),
        "{}",
        pro4000_text.out
    );
    assert!(pro4000_text.out.contains("Q3 · 65K · ~$0.25/1M"), "{}", pro4000_text.out);
    assert!(!pro4000_text.out.contains("RTX 5090"), "{}", pro4000_text.out);
    let pro4000_json = stage.run("offers --gpu pro-4000 --json").await.ends(Code::Done).json();
    let list = pro4000_json["offers"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(
        (
            &list[0]["gpu"],
            &list[0]["vram_gb"],
            &list[0]["host_ram_gb"],
            &list[0]["quant"],
            &list[0]["context"],
            &list[0]["expected_tok_s"],
            &list[0]["usd_per_million_tokens"],
            &list[0]["best"]
        ),
        (
            &json!("RTX PRO 4000"),
            &json!(24),
            &json!(56),
            &json!("UD-Q3_K_XL"),
            &json!(65_536),
            &json!(314),
            &json!(0.2477),
            &json!(true)
        )
    );

    // `config --gpu pro-4500` persists and filters default `offers`.
    let cfg = stage
        .run("config --gpu pro-4500 --context 131072 --json")
        .await
        .ends(Code::Done)
        .json();
    assert_eq!((&cfg["gpu"], &cfg["gpu_label"]), (&json!("pro-4500"), &json!("RTX PRO 4500")));
    assert_eq!(stage.store.files().settings.gpu, GpuPreference::RtxPro4500);

    let default_offers = stage.run("offers --json").await.ends(Code::Done).json();
    let default_list = default_offers["offers"].as_array().unwrap();
    assert_eq!(default_list.len(), 1);
    assert_eq!(default_list[0]["gpu"], "RTX PRO 4500");

    // One-off `up --yes --gpu pro-4000` rents PRO 4000 without overwriting saved `gpu: pro-4500`,
    // clamps context from 131,072 to 65,536, and reports qwen4-q3 + 24 GB VRAM + 56 GB RAM in status.
    let up = stage.run("up --yes --gpu pro-4000").await.ends(Code::Done);
    assert!(
        up.out.contains("ON: RTX PRO 4000 on Lium, Texas, US (24 GB VRAM, 56 GB RAM)"),
        "{}",
        up.out
    );
    assert!(up.out.contains("qwen4-q3 with 65,536 context"), "{}", up.out);
    assert_eq!(
        stage.store.files().settings.gpu,
        GpuPreference::RtxPro4500,
        "one-off --gpu must not overwrite saved setting"
    );

    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (
            &status["gpu"]["name"],
            &status["gpu"]["vram_gb"],
            &status["gpu"]["host_ram_gb"],
            &status["api"]["runs"],
            &status["api"]["catalog_id"],
            &status["api"]["context"]
        ),
        (
            &json!("RTX PRO 4000"),
            &json!(24),
            &json!(56),
            &json!("qwen4-q4"),
            &json!("qwen4-q3"),
            &json!(65_536)
        )
    );

    // Asking for a conflicting `--gpu` while PRO 4000 is running refuses cleanly.
    let mismatch = stage.run("up --yes --gpu 5090").await.ends(Code::MayCost);
    assert!(
        mismatch.err.contains("GPU is running RTX PRO 4000, not RTX 5090"),
        "{}",
        mismatch.err
    );
    // Asking for a matching `--gpu 24gb` reattaches cleanly.
    stage.run("up --yes --gpu 24gb").await.ends(Code::Done);

    stage.run("down").await.ends(Code::Done);
    stage.run("config --gpu any").await.ends(Code::Done);

    // Wave 2 Ampere/Ada cards: measured RTX 4090 (24 GB -> qwen4-q3 / muse-int4) is shown and rentable;
    // unmeasured cards (RTX A6000, RTX PRO 5000) and 20 GB cards (RTX 4000 Ada) stay hidden.
    stage.cloud.at(Provider::Lium, |s| {
        s.offers
            .push(extra(Provider::Lium, "rtx-4090-a", "RTX 4090", 24, 30, Some(64)));
        s.offers
            .push(extra(Provider::Lium, "rtx-a6000-a", "RTX A6000", 48, 46, Some(128)));
        s.offers
            .push(extra(Provider::Lium, "rtx-4000-ada-a", "RTX 4000 Ada", 20, 18, Some(48)));
    });

    let all_offers = stage.run("offers").await.ends(Code::Done);
    assert!(all_offers.out.contains("RTX 4090"), "{}", all_offers.out);
    assert!(!all_offers.out.contains("RTX A6000"), "{}", all_offers.out);
    assert!(!all_offers.out.contains("RTX PRO 5000"), "{}", all_offers.out);
    assert!(!all_offers.out.contains("RTX 4000 Ada"), "{}", all_offers.out);

    // 32 GB RTX PRO 4500 with Qwen4: resolves qwen4-q4 and keeps full 131,072 context.
    let up_4500_qwen = stage.run("up --yes --gpu pro-4500").await.ends(Code::Done);
    assert!(
        up_4500_qwen
            .out
            .contains("ON: RTX PRO 4500 on Lium, Texas, US (32 GB VRAM, 64 GB RAM)"),
        "{}",
        up_4500_qwen.out
    );
    assert!(
        up_4500_qwen.out.contains("qwen4-q4 with 131,072 context"),
        "{}",
        up_4500_qwen.out
    );
    let st_4500 = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (
            &st_4500["gpu"]["name"],
            &st_4500["gpu"]["vram_gb"],
            &st_4500["api"]["catalog_id"],
            &st_4500["api"]["context"]
        ),
        (&json!("RTX PRO 4500"), &json!(32), &json!("qwen4-q4"), &json!(131_072))
    );
    stage.run("up --yes --gpu 32gb").await.ends(Code::Done);
    stage.run("down").await.ends(Code::Done);

    // 24 GB RTX 4090 with Muse: resolves muse-int4 at 131,072 context.
    let up_4090_muse = stage.run("up --yes --gpu 4090 --model muse-q4").await.ends(Code::Done);
    assert!(
        up_4090_muse.out.contains("muse-int4 with 131,072 context"),
        "{}",
        up_4090_muse.out
    );
    let st_4090_muse = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (
            &st_4090_muse["gpu"]["name"],
            &st_4090_muse["api"]["runs"],
            &st_4090_muse["api"]["catalog_id"],
            &st_4090_muse["api"]["context"]
        ),
        (&json!("RTX 4090"), &json!("muse-q4"), &json!("muse-int4"), &json!(131_072))
    );
    stage.run("down").await.ends(Code::Done);
}

#[tokio::test(start_paused = true)]
async fn stats_show_the_history_and_the_gpu_that_is_on() {
    let stage = Stage::new();
    // Nothing was rented yet, and `usage` is the same command.
    let none = stage.run("usage --json").await.ends(Code::Done).json();
    assert_eq!(
        (&none["period"], &none["spent"], &none["sessions"]),
        (&json!("30d"), &json!(0.0), &json!(0))
    );
    assert_eq!((&none["usd_per_million_tokens"], &none["recent"]), (&Value::Null, &json!([])));
    assert_eq!((&none["daily_budget"], &none["blocked_by"]), (&Value::Null, &Value::Null));
    assert_eq!(none["days"].as_array().unwrap().len(), 30);
    assert!(
        stage
            .run("stats")
            .await
            .ends(Code::Done)
            .out
            .starts_with("Last 30 days: $0.00 for 0:00, 0 sessions\n")
    );

    // An older version wrote the first line, without a card, a model and tokens.
    let old = r#"{"provider":"vast","spent":500000,"seconds":3600,"ended":"2026-12-20T10:00:00Z"}"#;
    let old: Closed = serde_json::from_str(old).unwrap();
    let history = scenes::history();
    let spent = history.iter().map(|c| c.spent).sum::<Usd>().dollars();
    let stage = Stage::new();
    stage.store.edit(|f| f.history = [old].into_iter().chain(history).collect());
    let all = stage.run("stats --period all --json").await.ends(Code::Done).json();
    assert_eq!(
        (all["sessions"].as_u64(), all["spent"].as_f64()),
        (Some(9), Some(spent + 0.5))
    );
    let gpus = all["by_gpu"].as_array().unwrap();
    assert_eq!((&gpus[0]["gpu"], gpus.len()), (&json!("RTX 5090"), 5));
    assert!(gpus.iter().any(|g| g["gpu"] == "Unknown GPU" && g["spent"] == 0.5));
    assert_eq!(
        (&all["by_provider"][0]["provider"], &all["by_provider"][0]["name"]),
        (&json!("lium"), &json!("Lium"))
    );
    assert_eq!(all["by_model"][0]["model"], "qwen4-q4");
    let unknown = all["by_model"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "Unknown model");
    assert_eq!(unknown.unwrap()["model"], Value::Null);
    assert_eq!(
        (&all["recent"][0]["reason"], &all["recent"][0]["model"]),
        (&json!("idle"), &json!("qwen4-q4"))
    );

    // The GPU that is on counts from its first second.
    stage.run("up --yes").await.ends(Code::Done);
    stage.launcher.work(true);
    stage.pass(Duration::from_secs(600)).await;
    let today = stage.run("stats --period today --json").await.ends(Code::Done).json();
    let on = &today["recent"][0];
    assert_eq!(
        (&on["live"], &on["ended"], &on["tokens_written"]),
        (&json!(true), &Value::Null, &json!(1000))
    );
    let (on, sum) = (on["spent"].as_f64().unwrap(), today["spent"].as_f64().unwrap());
    assert!(on > 0.08 && (sum - on - 1.46).abs() < 1e-6, "{sum} {on}");
    let text = stage.run("stats --period today").await.ends(Code::Done);
    assert!(
        text.out.contains("On now") && text.out.contains("By provider:"),
        "{}",
        text.out
    );
    stage.run("down").await.ends(Code::Done);
    let today = stage.run("stats --period today --json").await.ends(Code::Done).json();
    assert_eq!(
        (&today["recent"][0]["live"], &today["recent"][0]["reason"]),
        (&json!(false), &json!("manual"))
    );
}

/// The same rule as in the window: the first limit switches the stop on, the last one that goes switches it off.
#[tokio::test(start_paused = true)]
async fn a_first_limit_stops_the_gpu_unless_the_user_says_no() {
    let stage = Stage::new();
    // What the window leaves behind when somebody clears all limits there.
    let cleared = Settings {
        stop_at_budget: false,
        ..Settings::default()
    };
    for (line, stops) in [
        ("--daily-budget 5", true),
        ("--monthly-budget 50", true),
        ("--daily-budget 5 --stop-at-budget false", false),
        ("--stop-at-budget true --monthly-budget 50", true),
        ("--idle 15", false),
        ("--stop-at-budget true", true),
    ] {
        stage
            .run("config --stop-at-budget false --daily-budget off --monthly-budget off")
            .await;
        assert_eq!(stage.now().settings.stop_at_budget, cleared.stop_at_budget);
        let set = stage.run(&format!("config {line} --json")).await.ends(Code::Done).json();
        assert_eq!(set["stop_at_budget"], stops, "{line}");
    }
    // Between the first and the last one, the choice stays.
    for (line, stops) in [
        ("--daily-budget 5 --stop-at-budget false", false),
        ("--monthly-budget 50", false),
        ("--daily-budget off", false),
        ("--stop-at-budget true", true),
        ("--monthly-budget 60", true),
        ("--monthly-budget off", false),
        ("--daily-budget 5", true),
    ] {
        let set = stage.run(&format!("config {line} --json")).await.ends(Code::Done).json();
        assert_eq!(set["stop_at_budget"], stops, "{line}");
    }
}
#[tokio::test(start_paused = true)]
async fn spending_limits_can_be_set_and_hold() {
    let stage = Stage::new();
    stage.store.edit(|f| f.history = scenes::history());
    let set = stage.run("config --daily-budget 1.46 --json").await.ends(Code::Done).json();
    assert_eq!((&set["daily_budget"], &set["monthly_budget"]), (&json!(1.46), &Value::Null));
    assert_eq!(set["stop_at_budget"], true);
    assert_eq!(stage.store.files().settings.daily_budget, Some(Usd::cents(146)));
    let stats = stage.run("stats --json").await.ends(Code::Done).json();
    assert_eq!(
        stats["daily_budget"],
        json!({ "spent": 1.46, "limit": 1.46, "remaining": 0.0, "ratio": 1.0, "status": "reached" })
    );
    assert_eq!(stats["blocked_by"], "daily");

    let fail = stage.run("up --yes").await.ends(Code::Failed);
    let why = "Daily spending limit reached ($1.46 / $1.46). Raise or clear the limit in Stats.";
    assert!(fail.err.contains(why) && stage.rented() == 0, "{}", fail.err);

    // Off again, and with another limit that is far away.
    let set = stage
        .run("config --daily-budget off --monthly-budget 100 --json")
        .await
        .ends(Code::Done)
        .json();
    assert_eq!((&set["daily_budget"], &set["monthly_budget"]), (&Value::Null, &json!(100.0)));
    let text = stage.run("config").await.ends(Code::Done);
    assert!(text.out.contains("Monthly spending limit: $100.00"), "{}", text.out);
    stage.run("up --yes").await.ends(Code::Done);
    assert_eq!(stage.rented(), 1);
    let stats = stage.run("stats").await.ends(Code::Done);
    assert!(
        stats.out.contains("Daily spending limit: off\nMonthly spending limit: $"),
        "{}",
        stats.out
    );
}
