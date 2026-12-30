//! The real program with real processes: an empty home, no provider, so nothing here goes to the internet.
#![allow(clippy::unwrap_used)]
use icepick_model::EDITION;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, Command, Output, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};
use tempfile::TempDir;

struct Home(TempDir);
impl Home {
    fn new() -> Self {
        Self(tempfile::tempdir().unwrap())
    }
    fn state(&self) -> PathBuf {
        self.0.path().join(if cfg!(windows) {
            format!("AppData/Local/{}", EDITION.name)
        } else {
            format!(".local/state/{}", EDITION.id)
        })
    }
    fn socket(&self) -> PathBuf {
        self.state().join("control.sock")
    }
    fn icepick(&self, args: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_icepick"));
        command
            .args(args.split_whitespace())
            .env(if cfg!(windows) { "USERPROFILE" } else { "HOME" }, self.0.path())
            .stdin(Stdio::null());
        for name in ["XDG_CONFIG_HOME", "XDG_STATE_HOME", "APPDATA", "LOCALAPPDATA"] {
            command.env_remove(name);
        }
        command
    }
    fn run(&self, args: &str) -> Output {
        self.icepick(args).output().unwrap()
    }
    /// The process that owns the session. It writes its number into the lock, or on Windows beside it.
    fn owner(&self) -> Option<i32> {
        let lock = if cfg!(windows) { "lock.owner" } else { "lock" };
        let lock = fs::read_to_string(self.state().join(lock)).ok()?;
        let pid = lock.rsplit(' ').next()?.parse().ok()?;
        lives(pid).then_some(pid)
    }
    #[cfg(unix)]
    fn signal(&self, name: &str) {
        let pid = self.owner().unwrap().to_string();
        assert!(Command::new("kill").args([name, &pid]).status().unwrap().success());
        until("the owner is gone", || self.owner().is_none());
    }
    fn kill(&self) {
        end(self.owner().unwrap());
        until("the owner is gone", || self.owner().is_none());
    }
}
impl Drop for Home {
    fn drop(&mut self) {
        if let Some(pid) = self.owner() {
            end(pid);
            if cfg!(windows) {
                // Before that its files cannot be deleted.
                until("the owner is gone", || !lives(pid));
            }
        }
    }
}
fn lives(pid: i32) -> bool {
    if cfg!(windows) {
        let list = Command::new("tasklist")
            .args(["/NH", "/FO", "CSV", "/FI", &format!("PID eq {pid}")])
            .output();
        text(&list.unwrap().stdout).contains(&format!("\"{pid}\""))
    } else {
        fs::exists(format!("/proc/{pid}")).unwrap()
    }
}
/// Without a chance to clean up.
fn end(pid: i32) {
    let pid = pid.to_string();
    let mut kill = if cfg!(windows) {
        Command::new("taskkill")
    } else {
        Command::new("kill")
    };
    let args = if cfg!(windows) {
        ["/F", "/PID", &pid]
    } else {
        ["-s", "KILL", &pid]
    };
    let _ = kill.args(args).stdout(Stdio::null()).stderr(Stdio::null()).status();
}
fn until(what: &str, test: impl Fn() -> bool) {
    let begun = Instant::now();
    while !test() {
        assert!(begun.elapsed() < Duration::from_secs(10), "never: {what}");
        sleep(Duration::from_millis(10));
    }
}
fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).unwrap()
}

#[test]
fn a_command_starts_the_owner_and_the_next_one_finds_it() {
    let home = Home::new();
    let first = home.run("status");
    assert_eq!((first.status.code(), text(&first.stderr)), (Some(0), ""));
    assert!(text(&first.stdout).starts_with("SETUP: no provider connected"));
    let owner = home.owner().expect("it runs in the background");
    #[cfg(unix)]
    {
        let session = |pid: i32| rustix::process::getsid(rustix::process::Pid::from_raw(pid)).unwrap();
        assert_eq!(
            session(owner).as_raw_nonzero().get(),
            owner,
            "closing the terminal does not end it"
        );
    }
    let second: Value = serde_json::from_slice(&home.run("status --json").stdout).unwrap();
    assert_eq!((&second["state"], home.owner()), (&json!("setup"), Some(owner)));

    // After a crash the socket is still there, and nobody behind it.
    home.kill();
    assert!(home.socket().exists());
    assert_eq!(home.run("status").status.code(), Some(0));
    assert_ne!(home.owner(), Some(owner));
    // An orderly end takes the socket away.
    #[cfg(unix)]
    {
        home.signal("-TERM");
        assert!(!home.socket().exists());
    }
    #[cfg(windows)]
    home.kill();
    assert!(text(&home.run("log").stdout).contains("isn't running") && home.owner().is_none());
}
#[test]
fn many_commands_at_once_share_one_owner() {
    let home = Home::new();
    let all: Vec<Child> = (0..6)
        .map(|_| {
            home.icepick("status")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in all {
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success() && text(&out.stdout).starts_with("SETUP"), "{out:?}");
    }
    assert!(home.owner().is_some());
}
/// The files change at this moment, so this process may be of the version before. It waits, and then the program in its place does the work.
#[test]
fn a_command_waits_while_a_new_version_is_installed() {
    let home = Home::new();
    let folder = home.state().join("programs");
    fs::create_dir_all(&folder).unwrap();
    let gate = fs::File::create(folder.join("gate")).unwrap();
    gate.lock().unwrap();
    let mut waits = home.icepick("log --json").stdout(Stdio::piped()).spawn().unwrap();
    sleep(Duration::from_millis(700));
    assert!(waits.try_wait().unwrap().is_none(), "it starts nothing in between");
    drop(gate);
    let out = waits.wait_with_output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let said: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(said.is_object(), "{said}");
    // It is not in the list any more.
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
}
#[test]
fn a_server_owns_the_session_in_the_foreground() {
    let home = Home::new();
    let mut serve = home.icepick("serve").stdout(Stdio::piped()).spawn().unwrap();
    let mut hello = String::new();
    BufReader::new(serve.stdout.take().unwrap()).read_line(&mut hello).unwrap();
    assert!(hello.starts_with("Icepick is running."), "{hello}");
    assert_eq!(home.owner(), Some(serve.id() as i32));
    let second = home.run("serve");
    assert_eq!(second.status.code(), Some(1));
    assert!(
        text(&second.stderr).contains(&format!("process {}", serve.id())),
        "{second:?}"
    );
    assert!(home.run("status").status.success());
    #[cfg(windows)]
    {
        serve.kill().unwrap();
        serve.wait().unwrap();
    }
    #[cfg(unix)]
    {
        let kill = Command::new("kill").args(["-INT", &serve.id().to_string()]).status();
        assert!(kill.unwrap().success());
        assert_eq!(serve.wait().unwrap().code(), Some(0));
        assert!(!home.socket().exists());
    }
}
#[test]
fn wrong_use_ends_with_2_and_repeats_no_key() {
    let home = Home::new();
    for args in [
        "",
        "fly",
        "up --offer nonsense",
        "connect moon",
        "connect lium",
        "connect lium made-up-secret",
    ] {
        let out = home.run(args);
        assert_eq!(out.status.code(), Some(2), "{args}: {out:?}");
        assert!(!format!("{out:?}").contains("made-up"), "{args}");
    }
    assert_eq!(home.run("--help").status.code(), Some(0));
    assert_eq!(home.run("up").status.code(), Some(1), "no provider");
    assert_eq!(home.run("connect lium --cloud secure").status.code(), Some(2));
    assert_eq!(home.run("config --max-price moon=0.60").status.code(), Some(2));
    assert_eq!(home.run("log --path --tail 5").status.code(), Some(2));
}
#[test]
fn log_path_works_without_starting_an_owner() {
    let home = Home::new();
    let out = home.run("log --path --json");
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(home.owner(), None, "log --path must not spawn a background owner");
    let json: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        json["file"].as_str().unwrap(),
        home.state().join("icepick.log").to_string_lossy()
    );
    assert_eq!(json["directory"].as_str().unwrap(), home.state().to_string_lossy());
}
#[test]
fn an_unreadable_home_is_an_error_and_not_a_crash() {
    let home = Home::new();
    let way = if cfg!(windows) { "AppData" } else { ".config" };
    fs::write(home.0.path().join(way), "a file is in the way").unwrap();
    let out = home.run("status --json");
    let error: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(
        error["error"].as_str().unwrap().contains("Icepick cannot use the folder"),
        "{error}"
    );
    assert_eq!(home.run("down").status.code(), Some(3), "nobody knows what is on");
}
#[test]
fn the_tools_for_agents_end_with_their_input() {
    let home = Home::new();
    let mut mcp = home
        .icepick("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let (mut says, hears) = (mcp.stdin.take().unwrap(), BufReader::new(mcp.stdout.take().unwrap()));
    let hello = json!({ "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": { "name": "test", "version": "1" } });
    for message in [
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": hello }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": "gpu_status", "arguments": {} } }),
    ] {
        writeln!(says, "{message}").unwrap();
    }
    let mut answers = hears
        .lines()
        .map(|line| serde_json::from_str::<Value>(&line.unwrap()).unwrap());
    assert_eq!(answers.next().unwrap()["result"]["serverInfo"]["name"], EDITION.id);
    assert_eq!(answers.next().unwrap()["result"]["structuredContent"]["state"], "setup");
    drop(says);
    assert_eq!(answers.next(), None);
    assert!(mcp.wait().unwrap().success());
    assert!(home.owner().is_some(), "the session does not end with the agent");
}
