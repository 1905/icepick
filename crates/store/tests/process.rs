//! What only real processes can show: the lock, and a program that dies while it writes.
#![allow(clippy::unwrap_used)]
use icepick_model::Settings;
use icepick_store::{Dirs, open};
use std::{
    io::{BufRead, BufReader, Lines},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    time::Duration,
};
use tokio::sync::Mutex;

const CHILD: &str = "ICEPICK_TEST_CHILD";
/// A process that is just being started has a copy of all open files for a moment, also of the lock of another test.
static ONE_AT_A_TIME: Mutex<()> = Mutex::const_new(());

fn dirs(root: &Path) -> Dirs {
    Dirs {
        config: root.join("config"),
        state: root.join("state"),
        opencode: None,
        opencode_state: None,
    }
}
/// This test program once more, but only [`a_program_that_writes`].
struct Writer {
    child: Child,
    says: Lines<BufReader<ChildStdout>>,
}
impl Writer {
    fn start(root: &Path) -> Self {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "a_program_that_writes", "--nocapture"])
            .env(CHILD, root)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let says = BufReader::new(child.stdout.take().unwrap()).lines();
        Self { child, says }
    }
    fn wait_for_save(&mut self, n: u32) {
        let line = format!("saved {n}.");
        assert!(self.says.any(|l| l.unwrap() == line), "the child ended before save {n}");
    }
    /// SIGKILL: no clean-up of any kind.
    fn kill(mut self) {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
    }
}

/// Does nothing in a normal test run.
#[tokio::test]
async fn a_program_that_writes() {
    let Some(root) = std::env::var_os(CHILD).map(PathBuf::from) else {
        return;
    };
    let opened = open(dirs(&root)).unwrap();
    println!();
    for n in 1..=u32::MAX {
        // Two values that belong together, and enough text for more than one block.
        let settings = Settings {
            context: n,
            image: Some(format!("{n}-").repeat(5000)),
            ..Settings::default()
        };
        opened.store.save_settings(&settings).await.unwrap();
        println!("saved {n}.");
    }
}
#[tokio::test]
async fn a_program_that_dies_while_it_writes_leaves_whole_files() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let root = tempfile::tempdir().unwrap();
    for round in 0..20 {
        let mut writer = Writer::start(root.path());
        let confirmed = 1 + round % 3;
        writer.wait_for_save(confirmed);
        // Somewhere in the next saves.
        std::thread::sleep(Duration::from_micros(u64::from(round) * 170));
        writer.kill();
        // The lock is free again. The file is whole and not older than the last confirmed save.
        let settings = open(dirs(root.path())).unwrap().store.settings().await.unwrap();
        assert!(settings.context >= confirmed, "save {confirmed} is lost");
        assert_eq!(settings.image.unwrap(), format!("{}-", settings.context).repeat(5000));
    }
}
#[tokio::test]
async fn a_second_program_is_told_who_was_first() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let root = tempfile::tempdir().unwrap();
    let mut writer = Writer::start(root.path());
    writer.wait_for_save(1);
    let error = open(dirs(root.path())).err().unwrap().to_string();
    let first = format!("process {}", writer.child.id());
    assert!(error.contains("already running") && error.contains(&first), "{error}");
    writer.kill();
    let first = open(dirs(root.path())).unwrap();
    assert!(open(dirs(root.path())).is_err(), "also inside one program");
    drop(first);
    open(dirs(root.path())).unwrap();
}
