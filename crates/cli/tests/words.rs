//! All words of the program in one file for people: `words.txt`. `UPDATE=1` writes it again. Read it after every change.
//! The JSON in it is a promise: scripts and agents read it, so nothing in it may change or go away.
#![allow(clippy::unwrap_used)]
mod stage;

use clap::CommandFactory;
use icepick_cli::{Args, Code};
use icepick_fakes::{cloud::Delete, scenes, usual};
use stage::{Desk, Stage};
use std::{fmt::Write, path::Path, time::Duration};

const MINUTE: Duration = Duration::from_secs(60);

fn help(out: &mut String) {
    let mut program = Args::command();
    program.build();
    writeln!(out, "$ icepick --help\n{}", program.render_long_help()).unwrap();
    for command in program.get_subcommands_mut().filter(|c| c.get_name() != "help") {
        let help = command.render_help();
        writeln!(out, "$ icepick {} --help\n{help}", command.get_name()).unwrap();
    }
}
async fn show(out: &mut String, stage: &Stage, line: &str) -> Code {
    let ran = stage.run(line).await;
    writeln!(out, "$ icepick {line}").unwrap();
    for line in ran.err.lines() {
        writeln!(out, "2> {line}").unwrap();
    }
    write!(out, "{}", ran.out).unwrap();
    writeln!(out, "=> {}\n", ran.code as i32).unwrap();
    ran.code
}
async fn both(out: &mut String, stage: &Stage, line: &str) {
    show(out, stage, line).await;
    show(out, stage, &format!("{line} --json")).await;
}

#[tokio::test(start_paused = true)]
async fn all_words() {
    let mut out = String::new();
    help(&mut out);

    let new = Stage::with(&[]);
    both(&mut out, &new, "status").await;
    both(&mut out, &new, "offers").await;
    let key = Desk::typing("made-up-key-of-lium-c3d4");
    writeln!(out, "$ icepick connect lium\n{}", new.run_at(&key, "connect lium").await.out).unwrap();

    let stage = Stage::new();
    both(&mut out, &stage, "log").await;
    both(&mut out, &stage, "status").await;
    both(&mut out, &stage, "providers").await;
    both(&mut out, &stage, "effort").await;
    both(&mut out, &stage, "config").await;
    both(&mut out, &stage, "offers").await;
    show(&mut out, &stage, "up").await;
    let starting = async {
        stage.until("on its way", |p| p.paying()).await;
        stage.pass(MINUTE).await;
        let mut out = String::new();
        both(&mut out, &stage, "status").await;
        out
    };
    let (up, starting) = tokio::join!(stage.run("up --yes"), starting);
    write!(
        out,
        "$ icepick up --yes\n2> {}\n{}\n{starting}",
        up.err.trim().replace('\n', "\n2> "),
        up.out
    )
    .unwrap();
    stage.pass(10 * MINUTE).await;
    both(&mut out, &stage, "status").await;
    both(&mut out, &stage, "key").await;
    show(&mut out, &stage, "key --show --json").await;
    both(&mut out, &stage, "log").await;
    stage.cloud.everywhere(|s| s.delete = Delete::Ignored);
    show(&mut out, &stage, "down").await;
    show(&mut out, &stage, "down --json").await;
    both(&mut out, &stage, "status").await;
    stage.cloud.everywhere(|s| s.delete = Delete::Works);
    show(&mut out, &stage, "down").await;
    both(&mut out, &stage, "status").await;
    both(&mut out, &stage, "down").await;

    let stage = Stage::new();
    stage.run("up --yes").await;
    stage.launcher.restarting(true);
    stage.pass(Duration::from_secs(10)).await;
    both(&mut out, &stage, "status").await;

    both(&mut out, &Stage::new(), "stats").await;
    let stage = Stage::new();
    stage.store.edit(|f| f.history = scenes::history());
    both(&mut out, &stage, "stats").await;
    show(&mut out, &stage, "config --daily-budget 1.75 --monthly-budget 12.50").await;
    stage.run("up --yes").await.ends(Code::Done);
    stage.launcher.work(true);
    stage.pass(10 * MINUTE).await;
    both(&mut out, &stage, "stats --period today").await;
    stage.pass(60 * MINUTE).await;
    show(&mut out, &stage, "usage --period 7d").await;
    show(&mut out, &stage, "log").await;
    show(&mut out, &stage, "up --yes").await;

    // The mark of a rental is by chance.
    let out = usual(&out);
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/words.txt");
    if std::env::var_os("UPDATE").is_some() {
        std::fs::write(&file, &out).unwrap();
    }
    let known = std::fs::read_to_string(&file).unwrap_or_default();
    let different = known.lines().zip(out.lines()).find(|(old, new)| old != new);
    assert!(
        known == out,
        "words.txt is old: UPDATE=1 writes it again. First difference: {different:#?}"
    );
}

/// Core CLI lifecycle commands return clean human and JSON output end to end.
#[tokio::test(start_paused = true)]
async fn core_cli_commands_work_end_to_end() {
    let stage = Stage::new();
    let run = async |line: &str| {
        let text = stage.run(line).await.ends(Code::Done);
        let json = stage.run(&format!("{line} --json")).await.ends(Code::Done).json();
        (text.out, json)
    };
    assert_eq!(run("status").await.1["state"], "off");
    let (offers, json) = run("offers").await;
    let best = json["offers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["best"] == true)
        .unwrap()
        .clone();
    assert!(offers.lines().nth(1).unwrap().contains("Best pick") && best["price_per_hour"].as_f64().unwrap() > 0.0);
    let (_, up) = run("up --yes").await;
    assert_eq!(
        (&up["state"], &up["gpu"]["offer"], stage.rented()),
        (&"on".into(), &best["id"], 1)
    );
    assert_eq!(usual(up["api"]["address"].as_str().unwrap()), "http://127.0.0.1:8933/v1");
    assert_eq!(up["api"]["model"], "icepick-01");
    let (on, json) = run("status").await;
    assert!(
        on.contains("South Korea") && on.contains("qwen4-q4 with 65,536 context"),
        "{on}"
    );
    assert_eq!(
        (&json["api"]["runs"], &json["api"]["context"], &json["gpu"]["place"]),
        (&"qwen4-q4".into(), &65_536.into(), &"South Korea".into())
    );
    assert!(on.contains("/hr") && on.contains("Auto-stops in ") && json["stops"]["at_the_latest"].is_string());
    assert!(run("log").await.0.contains("Rented on Vast"));
    let down = stage.run("down").await.ends(Code::Done);
    assert!(down.out.starts_with("The GPU is off. $"), "{}", down.out);
}
/// If the shell cuts off `up --yes`, running it again reattaches to the same start.
#[tokio::test(start_paused = true)]
async fn a_start_survives_the_shell() {
    let stage = Stage::new();
    assert_eq!(stage.run("status").await.code, Code::Done);
    // The shell kills it without a signal that it could see.
    let cut = tokio::time::timeout(MINUTE, stage.run("up --yes")).await;
    assert!(cut.is_err());
    stage.run("up --yes").await.ends(Code::Done);
    assert_eq!(stage.rented(), 1);
}
