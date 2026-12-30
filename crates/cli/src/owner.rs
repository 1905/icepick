//! The program that owns the session when the app does not run.
use crate::{Code, Fail, Said, World, awake, outcome::at_work, world::Owner};
use async_trait::async_trait;
use icepick_control::Server;
use icepick_model::{Backend, EDITION};
use icepick_owner::Owned;
use icepick_store::Dirs;
use icepick_system::{End, let_go_of_stdout, new_session, told_to_end};
use icepick_view::format::hourly;
use serde_json::{Value, json};
use std::{process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, BufReader},
    process::Command,
    time::{Instant, sleep},
};

/// Owns the session until somebody ends it. `exit_when_off`: or until nobody needs it any more.
pub(crate) async fn serve(world: &World, exit_when_off: bool) -> std::result::Result<(), Fail> {
    if exit_when_off {
        // Closing the terminal must not end it.
        new_session();
    }
    let failed = |e: icepick_model::Error| Fail::new(Code::Failed, e.to_string());
    let dirs = Dirs::of_user().map_err(failed)?;
    let Owned {
        engine, news, server, ..
    } = icepick_owner::own(dirs, world.clock.clone()).await.map_err(failed)?;
    let hello = "Icepick is running. Press Ctrl+C to stop this process (any running GPU stays on).";
    world.say(&Said {
        text: [news.as_deref(), Some(hello)]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("\n"),
        json: json!({ "running": true, "news": news }),
    });
    if exit_when_off {
        // Whoever started it waits for the end of this.
        let_go_of_stdout();
    }
    tokio::select! {
        end = told_to_end() => if end == End::LogOff {
            icepick_owner::stop_before_log_off(&*engine);
        },
        () = unused(&*engine, &server), if exit_when_off => {}
        () = awake::while_needed(&*engine, |trouble| world.terminal.news(trouble)) => {}
    }
    let s = engine.snapshot();
    let Some(rental) = s.phase.rental() else { return Ok(()) };
    let price = hourly(rental.offer.price);
    let text = format!(
        "Icepick exited. The GPU is still on and costs {price}. Run \"{} status\" to reconnect.",
        EDITION.id
    );
    Err(Fail::at(&s, text))
}
/// This session has nothing to do, and nobody has asked for ten minutes.
pub async fn unused(backend: &dyn Backend, server: &Server) {
    const PATIENCE: Duration = Duration::from_secs(600);
    let mut off = Instant::now();
    while off.elapsed() < PATIENCE || server.quiet().is_none_or(|quiet| quiet < PATIENCE) {
        sleep(Duration::from_secs(10)).await;
        if at_work(&backend.snapshot().phase) {
            off = Instant::now();
        }
    }
}

/// `icepick serve` as its own program, which outlives this one.
pub(crate) struct Background;
#[async_trait]
impl Owner for Background {
    async fn start(&self) -> std::result::Result<Option<String>, String> {
        let words = first_words()
            .await
            .map_err(|e| format!("Couldn't start background session: {e}"))?;
        let words: Value = serde_json::from_str(&words).unwrap_or_default();
        match (&words["error"], &words["running"]) {
            (Value::String(why), _) => Err(why.clone()),
            (_, Value::Bool(true)) => Ok(words["news"].as_str().map(String::from)),
            _ => Err("Background session exited immediately.".into()),
        }
    }
}
/// What it says until it listens, or until it ends.
async fn first_words() -> std::io::Result<String> {
    let program = std::env::current_exe()?;
    let mut child = Command::new(&program);
    let mut child = icepick_system::detach(&mut child)
        .args(["serve", "--exit-when-off", "--json"])
        // It must not hold the folder in which the user is now.
        .current_dir(program.ancestors().last().unwrap_or(&program))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let mut words = String::new();
    if let Some(out) = child.stdout.take() {
        // They are one line of JSON.
        BufReader::new(out).read_line(&mut words).await?;
    }
    Ok(words)
}
