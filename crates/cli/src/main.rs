use clap::Parser;
use icepick_cli::{Args, Code, World, run};
use icepick_store::Dirs;
use icepick_system::start_again;
use icepick_update::{Here, enter};
use std::{path::PathBuf, process::exit, time::Duration};

fn main() {
    // Before anything reads the input: `icepick mcp` starts the background program while it waits for the next message.
    icepick_system::keep_stdio_to_ourselves();
    // Later this file can have another name.
    let program = std::env::current_exe();
    let args = Args::parse();
    let here = here(&args.name(), program.ok());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build();
    let runtime = runtime.unwrap_or_else(|e| fail(&format!("Couldn't start Icepick: {e}")));
    let world = World::of_user(args.json).unwrap_or_else(|e| fail(&e.to_string()));
    let code = runtime.block_on(run(args, &world));
    // Ends what still runs, for example `ssh`. A thread that waits for the keyboard must not hold us up.
    runtime.shutdown_timeout(Duration::from_millis(500));
    drop(here);
    exit(code as i32);
}
/// As long as this lives, nobody changes the files of Icepick. If somebody did so just now, this process is of the version before, and the
/// new one does its work.
fn here(name: &str, program: Option<PathBuf>) -> Option<Here> {
    let state = Dirs::of_user().ok()?.state;
    match enter(&state, name, Duration::from_secs(60)) {
        Ok((here, false)) => Some(here),
        Ok((here, true)) => {
            drop(here);
            let program = program.unwrap_or_else(|| "icepick".into());
            fail(&format!("Icepick was updated. Run again: {}", start_again(&program)))
        }
        // The session needs this folder too, and says what is wrong with it.
        Err(_) => None,
    }
}
fn fail(text: &str) -> ! {
    eprintln!("{text}");
    exit(Code::Failed as i32)
}
