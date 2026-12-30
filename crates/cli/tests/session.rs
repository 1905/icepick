//! What people and scripts do with `icepick`, from the first word to the bill.
#![allow(clippy::unwrap_used)]
mod stage;

use icepick_cli::{Code, Terminal, unused};
use icepick_fakes::{
    cloud::{Delete, Health, Mood},
    usual,
};
use icepick_model::{Ai, Backend, Command, EDITION, Effort, Phase, Provider, Step, Usd};
use serde_json::json;
use stage::{Desk, Stage};
use std::{sync::Arc, time::Duration};
use tokio::{io::AsyncWriteExt, join, time::Instant};

const SECOND: Duration = Duration::from_secs(1);

fn is_ready(phase: &Phase) -> bool {
    matches!(phase, Phase::Ready(_))
}
fn is_downloading(phase: &Phase) -> bool {
    matches!(phase, Phase::Starting(s) if s.step == Step::Download)
}

#[tokio::test(start_paused = true)]
async fn a_whole_session() {
    let stage = Stage::new();
    let off = stage.run("status").await.ends(Code::Done);
    assert_eq!(off.out, "OFF: nothing costs money\n");
    let up = stage.run("up --yes").await.ends(Code::Done);
    assert!(up.out.starts_with("ON: RTX 5090 on Vast, "), "{}", up.out);
    assert!(
        usual(&up.out).contains("http://127.0.0.1:8933/v1, model icepick-01: routes to your selected model (currently qwen4-q4")
    );
    // One line for each step, on stderr.
    for step in ["Rent GPU", "Boot container", "Download model", "Load into GPU"] {
        assert_eq!(up.err.matches(&format!("{step}\n")).count(), 1, "{step}: {}", up.err);
    }
    stage.pass(60 * SECOND).await;
    let on = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!((&on["state"], &on["may_cost_money"]), (&json!("on"), &json!(true)));
    assert_eq!(on["api"]["address"], format!("http://127.0.0.1:{}/v1", EDITION.port));
    assert!(on["gpu"]["spent"].as_f64().unwrap() > 0.0);
    let down = stage.run("down").await.ends(Code::Done);
    assert!(
        down.out.starts_with("The GPU is off. $0.0") && down.out.contains(" on Vast."),
        "{}",
        down.out
    );
    assert_eq!((stage.paid(), stage.rented()), (0, 1));
    let again = stage.run("down").await.ends(Code::Done);
    assert_eq!(again.out, "GPU is already off. Nothing costs money.\n");
    assert_eq!(*stage.starts.lock().unwrap(), 1, "one owner for all commands");
}
#[tokio::test(start_paused = true)]
async fn up_with_another_model_is_for_one_start() {
    let stage = Stage::new();
    // The question names the model, and its people with their link.
    let no = stage
        .run_at(&Desk::user(&[Some(false)]), "up --model muse-q4")
        .await
        .ends(Code::Failed);
    assert!(
        no.err
            .contains(" Model: Muse-Glimmer-1.5-30B-Unbound by nokeep (https://nokeep.ai)."),
        "{}",
        no.err
    );
    let up = stage.run("up --yes --model muse-q4").await.ends(Code::Done);
    assert!(
        up.out
            .contains("model icepick-01: routes to your selected model (currently muse-q4 with 131,072 context)"),
        "{}",
        up.out
    );
    let on = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (&on["api"]["model"], &on["api"]["runs"], &on["api"]["context"]),
        (&json!("icepick-01"), &json!("muse-q4"), &json!(131_072))
    );
    let boot_id = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.model(&boot_id), Some((Ai::Muse, 131_072)));
    assert_eq!(stage.store.files().settings.ai, Ai::Qwen, "the settings stay");
    // It keeps its model until it is off.
    stage.run("up --yes").await.ends(Code::Done);
    stage.run("up --yes --model muse-q4").await.ends(Code::Done);
    let other = stage.run("up --yes --model qwen4-q4").await.ends(Code::MayCost);
    assert!(
        other.err.contains("GPU is running muse-q4, not qwen4-q4. Stop it first"),
        "{}",
        other.err
    );
    stage.run("down").await.ends(Code::Done);
    let up = stage.run("up --yes").await.ends(Code::Done);
    assert!(up.out.contains("qwen4-q4 with 65,536 context"), "{}", up.out);
    assert_eq!(stage.rented(), 2);
}
#[tokio::test(start_paused = true)]
async fn a_second_up_waits_for_the_same_gpu() {
    let stage = Stage::new();
    let both = join!(stage.run("up --yes"), stage.run("up --yes"));
    assert_eq!((both.0.code, both.1.code), (Code::Done, Code::Done), "{both:#?}");
    stage.run("up --yes").await.ends(Code::Done);
    assert_eq!((stage.rented(), stage.paid()), (1, 1));
    // Somebody who wants another one does not get this one.
    let other = stage.run("up --yes --offer lium/lium-4102").await.ends(Code::MayCost);
    assert!(other.err.contains("Another GPU is on: RTX 5090 on Vast"), "{}", other.err);
    let two = join!(stage.run("down"), stage.run("down"));
    assert_eq!((two.0.code, two.1.code), (Code::Done, Code::Done), "{two:#?}");
    assert_eq!(stage.paid(), 0);
}

#[tokio::test(start_paused = true)]
async fn asks_with_the_price_and_rents_nothing_without_a_yes() {
    let stage = Stage::new();
    let script = stage.run("up").await.ends(Code::WrongUse);
    assert!(
        script.err.contains("$0.") && script.err.contains("pass --yes"),
        "{}",
        script.err
    );
    let no = stage.run_at(&Desk::user(&[Some(false)]), "up").await.ends(Code::Failed);
    let question = no.err.lines().next().unwrap();
    for part in [
        "? RTX 5090 on Vast, ",
        "/hr. Ready in ~",
        "If unavailable, the next best offer is used, up to $",
        " Rent it?",
    ] {
        assert!(question.contains(part), "{part}: {question}");
    }
    assert_eq!(stage.rented(), 0);
    stage.run_at(&Desk::user(&[Some(true)]), "up").await.ends(Code::Done);
    assert_eq!(stage.rented(), 1);
}
#[tokio::test(start_paused = true)]
async fn a_new_price_is_a_new_question() {
    let stage = Stage::new();
    let desk = Desk::slow_user(90 * SECOND, &[Some(true), Some(false)]);
    let raise = async {
        desk.asked.notified().await;
        stage
            .cloud
            .everywhere(|s| s.offers.iter_mut().for_each(|o| o.price = o.price + Usd::cents(7)));
    };
    let ran = join!(stage.run_at(&desk, "up"), raise).0.ends(Code::Failed);
    assert!(ran.err.contains("Offers changed while waiting."), "{}", ran.err);
    assert!(
        ran.err.contains(", $0.45/hr. ") && ran.err.contains(", $0.52/hr. "),
        "{}",
        ran.err
    );
    assert_eq!(stage.rented(), 0);
}
#[tokio::test(start_paused = true)]
async fn takes_exactly_the_wanted_offer_or_nothing() {
    let stage = Stage::new();
    let up = stage
        .run("up --yes --offer lium/lium-4102 --json")
        .await
        .ends(Code::Done)
        .json();
    assert_eq!(
        (&up["gpu"]["offer"], &up["gpu"]["place"]),
        (&json!("lium/lium-4102"), &json!("Japan"))
    );
    stage.run("down").await.ends(Code::Done);
    stage
        .cloud
        .at(Provider::Lium, |s| s.offers.retain(|o| o.id.reference != "lium-4102"));
    stage.pass(120 * SECOND).await;
    let gone = stage.run("up --yes --offer lium/lium-4102").await.ends(Code::Failed);
    assert!(gone.err.contains("GPU was taken"), "{}", gone.err);
    stage.cloud.at(Provider::Lium, |s| s.balance = Usd::ZERO);
    stage.pass(120 * SECOND).await;
    let poor = stage.run("up --yes --offer lium/lium-4103").await.ends(Code::Failed);
    assert!(poor.err.contains("Add funds to Lium"), "{}", poor.err);
    let small = stage.run("up --yes --offer lium/lium-4132").await.ends(Code::Failed);
    assert!(small.err.contains("Too small for this model"), "{}", small.err);
    assert_eq!(stage.rented(), 1);
}
#[tokio::test(start_paused = true)]
async fn a_failed_start_says_why_and_what_it_costs() {
    let stage = Stage::new();
    stage
        .cloud
        .everywhere(|s| s.machines = std::iter::repeat_n(Health::Fails("The model did not load".into()), 20).collect());
    let failed = stage.run("up --yes").await.ends(Code::Failed);
    assert!(failed.err.contains("Attempt 2 of 10."), "{}", failed.err);
    assert!(
        failed.err.contains("Start failed. ") && failed.err.contains("No GPU is running"),
        "{}",
        failed.err
    );
    assert_eq!(stage.paid(), 0);
    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (&status["state"], &status["may_cost_money"]),
        (&json!("failed"), &json!(false))
    );
    assert!(stage.run("log").await.out.contains("The model did not load"));
    // The next one works, without a word about the last one.
    stage.cloud.everywhere(|s| s.machines.clear());
    stage.run("up --yes").await.ends(Code::Done);
}

#[tokio::test(start_paused = true)]
async fn ctrl_c_asks_whether_to_cancel() {
    let stage = Stage::new();
    let desk = Desk::user(&[Some(true), Some(false), Some(true)]);
    let press = async {
        for _ in 0..2 {
            stage.until("downloading", is_downloading).await;
            stage.pass(5 * SECOND).await;
            desk.ctrl_c.notify_one();
        }
    };
    let ran = join!(stage.run_at(&desk, "up"), press).0.ends(Code::Failed);
    assert_eq!(
        ran.err
            .matches("Cancel start? The rented pod will be deleted. You've spent ")
            .count(),
        2,
        "{}",
        ran.err
    );
    assert!(ran.err.contains("\rDownload model, "), "a line that changes: {}", ran.err);
    let end = ran.err.lines().last().unwrap();
    assert!(end.contains("Start cancelled. The GPU is off. $0.0"), "{end}");
    assert_eq!((stage.rented(), stage.paid()), (1, 0));
}
#[tokio::test(start_paused = true)]
async fn a_command_that_is_cut_off_leaves_the_start_alone() {
    let stage = Stage::new();
    // A script, and a user who presses Ctrl+C again instead of an answer.
    for desk in [Desk::script(), Desk::user(&[None])] {
        let press = async {
            stage.until("downloading", is_downloading).await;
            desk.ctrl_c.notify_one();
            if desk.live() {
                desk.asked.notified().await;
                desk.ctrl_c.notify_one();
            }
        };
        let ran = join!(stage.run_at(&desk, "up --yes"), press).0.ends(Code::MayCost);
        assert!(ran.err.contains("Start continues in the background"), "{}", ran.err);
        stage.run("up --yes").await.ends(Code::Done);
        stage.run("down").await.ends(Code::Done);
    }
    assert_eq!(stage.rented(), 2);
}
#[tokio::test(start_paused = true)]
async fn somebody_else_stops_the_start() {
    let stage = Stage::new();
    let other = async {
        stage.until("downloading", is_downloading).await;
        stage.run("down").await
    };
    let (up, down) = join!(stage.run("up --yes"), other);
    down.ends(Code::Done);
    assert!(up.ends(Code::Failed).err.contains("Start was stopped elsewhere."));
}

#[tokio::test(start_paused = true)]
async fn a_stop_without_confirmation_is_not_a_stop() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    for trouble in [Delete::Fails, Delete::Ignored] {
        stage.cloud.everywhere(|s| s.delete = trouble.clone());
        let down = stage.run("down").await.ends(Code::MayCost);
        assert!(
            down.out.is_empty() && down.err.contains("may still be running and cost $0."),
            "{}",
            down.err
        );
    }
    let json = stage.run("down --json").await.ends(Code::MayCost).json();
    assert_eq!(json["may_cost_money"], true);
    assert!(json["error"].as_str().unwrap().contains("didn't confirm"));
    let up = stage.run("up --yes").await.ends(Code::MayCost);
    assert!(up.err.contains("Stop not confirmed."), "{}", up.err);
    stage.cloud.everywhere(|s| s.delete = Delete::Works);
    let down = stage.run("down").await.ends(Code::Done);
    assert!(down.out.starts_with("The GPU is off. $"), "{}", down.out);
    assert_eq!((stage.paid(), stage.rented()), (0, 1));
}
#[tokio::test(start_paused = true)]
async fn ctrl_c_during_a_stop_says_that_it_goes_on() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    stage.cloud.everywhere(|s| s.lingers = 30 * SECOND);
    let desk = Desk::script();
    let press = async {
        stage.until("stopping", |p| matches!(p, Phase::Stopping(_))).await;
        desk.ctrl_c.notify_one();
    };
    let ran = join!(stage.run_at(&desk, "down"), press).0.ends(Code::MayCost);
    assert!(ran.err.contains("Stop continues in the background"), "{}", ran.err);
    stage.run("down").await.ends(Code::Done);
}

#[tokio::test(start_paused = true)]
async fn when_the_owner_dies_the_gpu_is_not_forgotten() {
    let stage = Stage::new();
    let die = async {
        stage.until("downloading", is_downloading).await;
        stage.crash().await;
    };
    let up = join!(stage.run("up --yes"), die).0.ends(Code::MayCost);
    assert!(
        up.err
            .contains("Background session exited. A GPU may still be on and cost money"),
        "{}",
        up.err
    );
    // The next command starts a new owner, and that one finds the machine.
    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(status["may_cost_money"], true);
    stage.run("up --yes").await.ends(Code::Done);
    assert_eq!((stage.rented(), stage.paid(), *stage.starts.lock().unwrap()), (1, 1, 2));

    stage.cloud.everywhere(|s| s.lingers = 60 * SECOND);
    let die = async {
        stage.until("stopping", |p| matches!(p, Phase::Stopping(_))).await;
        stage.crash().await;
    };
    join!(stage.run("down"), die).0.ends(Code::MayCost);
    stage.run("down").await.ends(Code::Done);
    assert_eq!(stage.paid(), 0);
}
#[tokio::test(start_paused = true)]
async fn an_owner_that_cannot_start_says_why() {
    let stage = Stage::new();
    *stage.refuses.lock().unwrap() = Some("Icepick is already running: icepick-app, process 77.".into());
    assert!(stage.run("status").await.ends(Code::Failed).err.contains("process 77"));
    let down = stage.run("down").await.ends(Code::MayCost);
    assert!(down.err.contains("can't check if a GPU is on"), "{}", down.err);
}
#[tokio::test(start_paused = true)]
async fn an_owner_of_another_version_is_left_alone() {
    let stage = Stage::new();
    let socket = stage.world(&Desk::script(), false).socket;
    let door = icepick_system::Door::open(&socket).unwrap();
    tokio::spawn(async move {
        while let Ok(Some(mut guest)) = door.guest().await {
            guest.write_all(b"{\"icepick\":99,\"message\":\"Hello\"}\n").await.unwrap();
            // Its reader is slower than its last word.
            tokio::time::sleep(SECOND).await;
        }
    });
    let status = stage.run("status").await.ends(Code::Failed);
    assert!(status.err.contains("has another version. Quit it first."), "{}", status.err);
    stage.run("down").await.ends(Code::MayCost);
    assert_eq!(*stage.starts.lock().unwrap(), 0);
}
#[tokio::test(start_paused = true)]
async fn a_provider_that_is_silent_at_launch_leaves_the_question_open() {
    let stage = Stage::new();
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Hangs);
    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!((&status["state"], &status["may_cost_money"]), (&json!("off"), &json!(true)));
    let words = "OFF: Lium didn't respond, and a GPU may still be running";
    assert_eq!(status["message"], words);
    let down = stage.run("down").await.ends(Code::MayCost);
    assert!(down.err.contains("Lium didn't respond"), "{}", down.err);
    // It does not hold up a start, and the price is said all the same. But the user hears it before and after.
    let up = stage.run("up --yes").await.ends(Code::Done);
    let news = "Lium didn't respond, and a GPU may still be running.\nRenting RTX 5090 on Vast, South Korea, $0.45/hr.";
    assert!(up.err.starts_with(news), "{}", up.err);
    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(status["not_answered"], json!(["lium"]));
    let down = stage.run("down").await.ends(Code::MayCost);
    assert!(
        down.err.contains("The GPU is off. $") && down.err.contains("Lium didn't respond"),
        "{}",
        down.err
    );
    assert_eq!((stage.rented(), stage.paid()), (1, 0));
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    stage.pass(60 * SECOND).await;
    stage.run("offers").await.ends(Code::Done);
    assert_eq!(stage.run("status").await.out.lines().next(), Some("OFF: nothing costs money"));
    stage.run("up --yes").await.ends(Code::Done);
}
/// The balance works, the list of pods does not. Or the key is refused. Either way a GPU can be on there.
#[tokio::test(start_paused = true)]
async fn a_gpu_that_the_provider_does_not_tell_us_about_is_not_denied() {
    for (mood, who) in [
        (Mood::NoList, "Lium didn't respond"),
        (Mood::KeyRefused, "Lium rejected the key"),
    ] {
        let stage = Stage::with(&[Provider::Lium]);
        let offer = icepick_fakes::offers()
            .into_iter()
            .find(|o| o.provider() == Provider::Lium)
            .unwrap();
        stage.cloud.add_pod(&offer, "00000000000000aa");
        stage.cloud.at(Provider::Lium, |s| s.mood = mood);
        let status = stage.run("status --json").await.ends(Code::Done).json();
        assert_eq!(
            (&status["may_cost_money"], &status["not_answered"]),
            (&json!(true), &json!(["lium"]))
        );
        let ran = stage.run("down").await.ends(Code::MayCost);
        assert!(
            ran.err.contains(&format!("{who}, and a GPU may still be running")),
            "{}",
            ran.err
        );
        stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
        // Now it is known, and stops.
        stage.run("down").await.ends(Code::Done);
        assert_eq!(stage.paid(), 0);
    }
}
#[tokio::test(start_paused = true)]
async fn a_second_gpu_is_in_the_status() {
    let stage = Stage::new();
    let start = stage.run("up --yes");
    let other = async {
        stage.until("rented", |p| p.paying()).await;
        stage.cloud.add_pod(&icepick_fakes::offers()[2], "00000000000000aa");
    };
    tokio::join!(async { start.await.ends(Code::Done) }, other);
    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (
            &status["other_gpus"][0]["provider"],
            status["other_gpus"].as_array().unwrap().len()
        ),
        (&json!("lium"), 1)
    );
    assert!(
        status["message"]
            .as_str()
            .unwrap()
            .ends_with("Another GPU is running on Lium, $0.50/hr.")
    );
    // It ends the first one, and says that there is one more.
    let down = stage.run("down").await.ends(Code::MayCost);
    assert!(down.err.contains("GPU still running"), "{}", down.err);
    stage.run("down").await.ends(Code::Done);
    assert_eq!(stage.paid(), 0);
}
#[tokio::test(start_paused = true)]
async fn the_first_provider_is_connected_from_the_command_line() {
    let stage = Stage::with(&[]);
    *stage.news.lock().unwrap() = Some("Taken over from the old program: your settings.".into());
    let first = stage.run("status").await.ends(Code::Done);
    assert!(
        first.out.contains("SETUP: no provider connected") && first.err.contains("Taken over"),
        "{first:#?}"
    );
    let connect = &format!("{} connect", EDITION.id);
    assert!(stage.run("offers").await.ends(Code::Failed).err.contains(connect));
    assert!(stage.run("up --yes").await.ends(Code::Failed).err.contains(connect));

    let key = "made-up-key-of-lium-c3d4";
    let done = stage.run_at(&Desk::typing(key), "connect lium").await.ends(Code::Done);
    assert!(done.out.starts_with("Key verified: $20.00 "), "{}", done.out);
    assert!(!format!("{done:?}").contains(key));
    stage.crash().await;
    let offers = stage.run("offers --json").await.ends(Code::Done).json();
    let offers = offers["offers"].as_array().unwrap().clone();
    let lium: Vec<_> = offers
        .iter()
        .filter(|o| o["can_start"] == true)
        .map(|o| &o["provider"])
        .collect();
    assert!(!lium.is_empty() && lium.iter().all(|p| **p == "lium"), "{offers:#?}");
    stage.run("up --yes").await.ends(Code::Done);

    // Only this key can delete the GPU that is on.
    let other = stage
        .run_at(&Desk::typing("another-key-of-lium-e5f6"), "connect lium")
        .await
        .ends(Code::Failed);
    assert!(other.err.contains("Stop the GPU first"), "{}", other.err);
}
#[tokio::test(start_paused = true)]
async fn a_key_that_does_not_work_is_not_saved() {
    let stage = Stage::with(&[]);
    stage.cloud.at(Provider::Vast, |s| s.mood = Mood::KeyRefused);
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Silent);
    let refused = stage
        .run_at(&Desk::typing("made-up-key-of-vast"), "connect vast")
        .await
        .ends(Code::Failed);
    assert!(refused.err.contains("Vast rejected this key."), "{}", refused.err);
    let silent = stage
        .run_at(&Desk::typing("made-up-key-of-lium"), "connect lium")
        .await
        .ends(Code::Failed);
    assert!(silent.err.contains("Lium didn't respond."), "{}", silent.err);
    assert!(stage.now().accounts.is_empty());
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Hangs);
    let desk = Desk::typing("made-up-key-of-lium");
    desk.ctrl_c.notify_one();
    assert!(
        stage
            .run_at(&desk, "connect lium")
            .await
            .ends(Code::Failed)
            .err
            .contains("Interrupted")
    );
    for not_a_key in ["", "two words"] {
        stage
            .run_at(&Desk::typing(not_a_key), "connect vast")
            .await
            .ends(Code::WrongUse);
    }
    let misplaced = stage.run("connect vast made-up-secret").await.ends(Code::WrongUse);
    assert!(misplaced.err.contains("Don't pass keys on the command line") && !misplaced.err.contains("made-up"));
}
#[tokio::test(start_paused = true)]
async fn the_key_for_tools_is_shown_only_when_asked() {
    let stage = Stage::new();
    let hidden = stage.run("key").await.ends(Code::Done);
    assert!(
        hidden.out.contains("Ends in 0000") && !hidden.out.contains("sk-fake"),
        "{}",
        hidden.out
    );
    assert_eq!(stage.run("key --show").await.ends(Code::Done).out, "sk-fake-icepick-0000\n");
    assert_eq!(
        stage.run("key --show --json").await.json(),
        json!({ "key": "sk-fake-icepick-0000" })
    );
}
#[tokio::test(start_paused = true)]
async fn a_log_needs_no_new_owner() {
    let stage = Stage::new();
    assert!(stage.run("log").await.ends(Code::Done).out.contains("isn't running"));
    assert_eq!(*stage.starts.lock().unwrap(), 0);
}

#[tokio::test(start_paused = true)]
async fn an_unused_owner_ends_but_never_one_with_a_gpu() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    stage.pass(25 * 60 * SECOND).await;
    let (engine, server) = stage.owner();
    let (engine, server) = (engine, Arc::new(server));
    let end = tokio::spawn({
        let (engine, server) = (engine.clone(), server.clone());
        async move { unused(&*engine, &server).await }
    });
    stage.launcher.work(true);
    stage.pass(60 * 60 * SECOND).await;
    assert!(is_ready(&engine.snapshot().phase) && !end.is_finished());

    engine.send(Command::Stop);
    stage.pass(60 * SECOND).await;
    let socket = stage.world(&Desk::script(), false).socket;
    let guest = icepick_control::connect(&socket).await.unwrap();
    stage.pass(60 * 60 * SECOND).await;
    assert!(!end.is_finished(), "somebody is still there");
    drop(guest);
    let left = Instant::now();
    end.await.unwrap();
    let minutes = left.elapsed().as_secs() / 60;
    assert!((9..=11).contains(&minutes), "{minutes}");
}

/// The GPU at Lium is on, and the key of Lium is one of another account.
async fn with_a_strange_key() -> Stage {
    let stage = Stage::with(&[Provider::Lium]);
    stage.run("up --yes").await.ends(Code::Done);
    stage.cloud.at(Provider::Lium, |s| {
        (s.other_account, s.mood) = (Some("key-of-another-account-9z9z".into()), Mood::KeyRefused);
    });
    stage.crash().await;
    stage.run("status").await;
    stage.cloud.at(Provider::Lium, |s| s.mood = Mood::Good);
    let desk = Desk::typing("key-of-another-account-9z9z");
    stage.run_at(&desk, "connect lium").await.ends(Code::Done);
    stage
}
#[tokio::test(start_paused = true)]
async fn a_gpu_that_nobody_can_ask_about_is_forgotten_only_by_the_user() {
    let stage = with_a_strange_key().await;
    let down = stage.run("down").await.ends(Code::MayCost);
    assert!(
        down.err.contains("GPU not visible on new key") && usual(&down.err).contains("icepick down --forget"),
        "{}",
        down.err
    );
    // A script has to say that somebody looked.
    let forget = stage.run("down --forget").await.ends(Code::WrongUse);
    assert!(
        forget.err.contains("Check the Lium website first.") && forget.err.contains("pass --yes"),
        "{}",
        forget.err
    );
    let desk = Desk::user(&[Some(false)]);
    let no = stage.run_at(&desk, "down --forget").await.ends(Code::MayCost);
    assert!(
        no.err.contains("Icepick will stop monitoring it") && no.err.contains("Nothing changed."),
        "{}",
        no.err
    );
    let yes = stage
        .run_at(&Desk::user(&[Some(true)]), "down --forget")
        .await
        .ends(Code::Done);
    assert_eq!(yes.out.trim(), "Stopped watching that GPU. No other GPU is on.");
    // Only then, and only once.
    let again = stage.run("down --forget --yes").await.ends(Code::Failed);
    assert!(again.err.contains("Nothing to forget"), "{}", again.err);
    let status = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (&status["state"], &status["last_session"]["at_most"]),
        (&json!("off"), &json!(true))
    );
}
/// Somebody gave the pod another name on the website, so no delete of Icepick may touch it.
#[tokio::test(start_paused = true)]
async fn a_gpu_with_another_name_is_not_off_until_the_user_says_so() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    stage.cloud.rename(&stage.now().phase.rental().unwrap().boot_id);
    let down = stage.run("down").await.ends(Code::MayCost);
    assert!(
        down.err.contains("Stop not confirmed.") && down.err.contains("website"),
        "{}",
        down.err
    );
    stage.run("up --yes").await.ends(Code::MayCost);
    assert_eq!((stage.paid(), stage.rented()), (1, 1));
    stage.run("down --forget").await.ends(Code::WrongUse);
    let yes = stage.run("down --forget --yes").await.ends(Code::Done);
    assert_eq!(yes.out.trim(), "Stopped watching that GPU. No other GPU is on.");
    // A stop that the provider only did not confirm yet is not forgotten.
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    stage.cloud.everywhere(|s| s.delete = Delete::Fails);
    stage.run("down").await.ends(Code::MayCost);
    let no = stage.run("down --forget --yes").await.ends(Code::MayCost);
    assert!(no.err.contains("Nothing to forget"), "{}", no.err);
}
#[tokio::test(start_paused = true)]
async fn a_gpu_that_is_on_is_stopped_and_not_forgotten() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    stage.run("down --forget --yes").await.ends(Code::MayCost);
    assert_eq!(stage.paid(), 1);
}
#[tokio::test(start_paused = true)]
async fn a_provider_is_disconnected_unless_its_gpu_may_be_on() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    let on = stage.now().phase.rental().unwrap().offer.provider();
    assert_eq!(on, Provider::Vast);
    let no = stage.run("disconnect vast --yes").await.ends(Code::MayCost);
    assert!(
        no.err
            .contains("Stop the GPU first. Icepick needs your Vast key to stop the running GPU."),
        "{}",
        no.err
    );
    stage.run("disconnect lium").await.ends(Code::WrongUse);
    stage
        .run_at(&Desk::user(&[Some(false)]), "disconnect lium")
        .await
        .ends(Code::MayCost);
    assert_eq!(stage.now().accounts.len(), 3);
    let yes = stage
        .run_at(&Desk::user(&[Some(true)]), "disconnect lium")
        .await
        .ends(Code::Done);
    assert!(yes.out.contains("Lium disconnected and key removed."), "{}", yes.out);
    let twice = stage.run("disconnect lium --yes").await.ends(Code::MayCost);
    assert!(twice.err.contains("Lium is not connected."), "{}", twice.err);
    stage.run("down").await.ends(Code::Done);
    stage.run("disconnect vast --yes --json").await.ends(Code::Done);
    stage.crash().await;
    stage.run("status").await.ends(Code::Done);
    assert_eq!(stage.now().accounts.len(), 1, "also after a restart");
}
#[tokio::test(start_paused = true)]
async fn a_gpu_is_stopped_before_the_check_has_ended() {
    let stage = Stage::new();
    stage.run("up --yes").await.ends(Code::Done);
    stage.crash().await;
    stage.cloud.at(Provider::RunPod, |s| s.mood = Mood::Hangs);
    // RunPod needs 20 seconds to say nothing, and Vast has the GPU.
    // The GPU is gone long before the command can say that nothing else is on.
    let down = tokio::time::timeout(Duration::from_secs(15), stage.run("down"));
    assert!(down.await.is_err());
    assert_eq!(stage.paid(), 0, "it does not wait for RunPod");
}

#[tokio::test(start_paused = true)]
async fn up_with_effort_validates_per_model_and_switches_live() {
    let stage = Stage::new();
    // Qwen does not accept medium; Muse does not accept off.
    let bad_qwen = stage.run("up --yes --effort medium").await.ends(Code::WrongUse);
    assert!(bad_qwen.err.contains("does not support medium"), "{}", bad_qwen.err);
    let bad_muse = stage.run("up --yes --model muse-q4 --effort off").await.ends(Code::WrongUse);
    assert!(bad_muse.err.contains("does not support off"), "{}", bad_muse.err);
    assert_eq!(stage.rented(), 0);

    // Start Qwen with --effort low.
    let up = stage.run("up --yes --effort low").await.ends(Code::Done);
    assert!(up.out.contains("reasoning: low"), "{}", up.out);
    let boot_id = stage.now().phase.rental().unwrap().boot_id.clone();
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Low));
    let on = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(on["api"]["reasoning"], "low");

    // Change effort live on the running GPU without renting or reconnecting.
    let live = stage.run("up --yes --effort off").await.ends(Code::Done);
    assert!(live.out.contains("reasoning: off"), "{}", live.out);
    assert_eq!(stage.launcher.effort(&boot_id), Some(Effort::Off));
    assert_eq!((stage.rented(), stage.launcher.lines()), (1, (1, 1)));

    // Stop and start Muse with --effort medium.
    stage.run("down").await.ends(Code::Done);
    let muse = stage.run("up --yes --model muse-q4 --effort medium").await.ends(Code::Done);
    assert!(muse.out.contains("reasoning: medium"), "{}", muse.out);
    let on = stage.run("status --json").await.ends(Code::Done).json();
    assert_eq!(
        (&on["api"]["runs"], &on["api"]["reasoning"]),
        (&json!("muse-q4"), &json!("medium"))
    );
}
