//! Both ends over a real socket.
#![allow(clippy::unwrap_used)]
use futures::StreamExt;
use icepick_control::{Remote, Server, Trouble, VERSION, connect, serve, socket};
use icepick_fakes::{FakeBackend, scenes};
use icepick_model::{Backend, Command, KeyReport, Phase, Provider, Secret, Snapshot, Usd};
use icepick_system::{Door, ask_now};
use std::{path::PathBuf, process, sync::Arc, time::Duration};
use tempfile::TempDir;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    time::{sleep, timeout},
};

struct Owner {
    folder: TempDir,
    backend: Arc<FakeBackend>,
    server: Server,
}
impl Owner {
    fn new(scene: &str) -> Self {
        let folder = tempfile::tempdir().unwrap();
        let backend = FakeBackend::new(scenes::get(scene).unwrap());
        let server = serve(backend.clone(), &socket(folder.path())).unwrap();
        Self { folder, backend, server }
    }
    fn socket(&self) -> PathBuf {
        socket(self.folder.path())
    }
    async fn guest(&self) -> Remote {
        connect(&self.socket()).await.unwrap()
    }
    /// What the owner answers to one raw line.
    fn answer_to(&self, line: &str) -> String {
        // The owner may hang up before it has read all of a line that is too long.
        ask_now(&self.socket(), &format!("{line}\n"), Duration::from_secs(5), 100_000).unwrap_or_default()
    }
}
async fn sees(guest: &Remote, scene: &str) {
    let wanted = scenes::get(scene).unwrap();
    let mut updates = guest.updates();
    let found = async { while updates.next().await.is_some_and(|s| *s != wanted) {} };
    timeout(Duration::from_secs(5), found).await.unwrap();
    assert_eq!(*guest.snapshot(), wanted);
}

#[tokio::test(flavor = "multi_thread")]
async fn two_guests_see_and_command_the_same_session() {
    let owner = Owner::new("off");
    let (one, two) = (owner.guest().await, owner.guest().await);
    assert_eq!(*one.snapshot(), scenes::get("off").unwrap());
    for scene in ["starting-download", "ready", "failed-stop"] {
        owner.backend.set(scenes::get(scene).unwrap());
        sees(&one, scene).await;
        sees(&two, scene).await;
    }
    for _ in 0..50 {
        one.send(Command::Start(None));
        one.send(Command::Stop);
    }
    two.send(Command::Dismiss);
    let mut sent = vec![];
    while sent.len() < 101 {
        sleep(Duration::from_millis(5)).await;
        sent.extend(owner.backend.sent());
    }
    sent.retain(|c| *c != Command::Dismiss);
    assert_eq!(sent.len(), 100);
    assert!(sent.chunks(2).all(|c| c == [Command::Start(None), Command::Stop]), "in order");
}
#[tokio::test(flavor = "multi_thread")]
async fn keys_travel_both_ways() {
    let owner = Owner::new("off");
    let guest = owner.guest().await;
    assert_eq!(guest.icepick_key(), owner.backend.icepick_key());
    let test = |key: &str| guest.test_key(Provider::Lium, Secret::new(key));
    assert_eq!(test("a-bad-key").await, KeyReport::Refused);
    assert!(matches!(test("a-slow-key").await, KeyReport::Silent(_)));
    let KeyReport::Works { balance, .. } = test("a-good-key").await else {
        panic!("it works")
    };
    assert_eq!(balance, Usd::cents(1922));
}
#[tokio::test(flavor = "multi_thread")]
async fn a_command_that_was_sent_last_still_arrives() {
    let owner = Owner::new("ready");
    for _ in 0..20 {
        let guest = owner.guest().await;
        guest.send(Command::Stop);
        drop(guest);
        let arrived = async {
            while owner.backend.sent().is_empty() {
                sleep(Duration::from_millis(2)).await;
            }
        };
        timeout(Duration::from_secs(5), arrived).await.unwrap();
    }
}
#[tokio::test(flavor = "multi_thread")]
async fn when_the_owner_ends_the_updates_end() {
    let owner = Owner::new("ready");
    let (guest, socket) = (owner.guest().await, owner.socket());
    let mut updates = guest.updates();
    updates.next().await.unwrap();
    drop(owner.server);
    assert!(timeout(Duration::from_secs(5), updates.next()).await.unwrap().is_none());
    assert!(matches!(guest.snapshot().phase, Phase::Ready(_)), "the last one stays");
    assert!(guest.icepick_key().is_empty());
    assert!(matches!(
        guest.test_key(Provider::Lium, Secret::new("a-good-key")).await,
        KeyReport::Silent(_)
    ));
    assert!(!socket.exists());
    assert!(matches!(connect(&socket).await, Err(Trouble::NotRunning)));
}
#[tokio::test(flavor = "multi_thread")]
async fn the_socket_of_a_crash_is_replaced() {
    let folder = tempfile::tempdir().unwrap();
    let path = socket(folder.path());
    drop(Door::open(&path).unwrap());
    assert!(path.exists());
    assert!(matches!(connect(&path).await, Err(Trouble::NotRunning)));
    let _server = serve(FakeBackend::new(scenes::get("off").unwrap()), &path).unwrap();
    connect(&path).await.unwrap();
}
#[tokio::test(flavor = "multi_thread")]
async fn knows_how_long_nobody_was_there() {
    let owner = Owner::new("off");
    assert!(owner.server.quiet().is_some());
    let guest = owner.guest().await;
    assert_eq!(owner.server.quiet(), None);
    drop(guest);
    let gone = async {
        while owner.server.quiet().is_none() {
            sleep(Duration::from_millis(2)).await;
        }
    };
    timeout(Duration::from_secs(5), gone).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_guest_of_another_version_does_nothing() {
    let owner = Owner::new("ready");
    let old = VERSION - 1;
    let next = VERSION + 1;
    for line in [
        format!(r#"{{"icepick":{old},"message":{{"Send":"Stop"}}}}"#),
        format!(r#"{{"icepick":{old},"message":"IcepickKey"}}"#),
        format!(r#"{{"icepick":{next},"message":{{"Send":"Stop"}}}}"#),
        "stop".into(),
    ] {
        assert_eq!(
            owner.answer_to(&line).trim(),
            format!(r#"{{"icepick":{VERSION},"message":"NotUnderstood"}}"#),
            "{line}"
        );
    }
    assert_eq!(owner.answer_to(&"x".repeat(100_000)), "", "no question is so long");
    assert!(owner.backend.sent().is_empty());
}
#[tokio::test(flavor = "multi_thread")]
async fn an_owner_of_another_version_is_named() {
    let folder = tempfile::tempdir().unwrap();
    let path = socket(folder.path());
    let door = Door::open(&path).unwrap();
    tokio::spawn(async move {
        let mut guest = BufReader::new(door.guest().await.unwrap().unwrap());
        guest.read_line(&mut String::new()).await.unwrap();
        let answer = "{\"icepick\":7,\"message\":{\"Snapshot\":\"new\"}}\n";
        guest.write_all(answer.as_bytes()).await.unwrap();
        guest.flush().await.unwrap();
    });
    let error = connect(&path).await.err().unwrap();
    let text = error.to_string();
    assert!(matches!(error, Trouble::OtherVersion(_)));
    assert!(
        text.contains(&process::id().to_string()) && text.contains("Quit it first"),
        "{text}"
    );
}

/// Windows has no way to become somebody else without a password: integration test harness has this test for it.
#[cfg(unix)]
mod stranger {
    use super::*;
    use std::{
        fs,
        io::{BufRead, BufReader, Write},
        os::unix::{fs::PermissionsExt, net::UnixStream, process::CommandExt},
        path::Path,
    };

    const STRANGER: &str = "ICEPICK_TEST_STRANGER";
    /// Does nothing in a normal test run. As another user it asks for the key.
    #[test]
    fn a_stranger_asks() {
        let Some(path) = std::env::var_os(STRANGER) else { return };
        let mut stream = UnixStream::connect(Path::new(&path)).unwrap();
        // The owner may close the connection before this is written.
        let _ = writeln!(stream, r#"{{"icepick":{VERSION},"message":"IcepickKey"}}"#);
        let mut answer = String::new();
        let _ = BufReader::new(stream).read_line(&mut answer);
        print!("[{answer}]");
    }
    #[tokio::test(flavor = "multi_thread")]
    async fn another_user_gets_nothing() {
        let owner = Owner::new("ready");
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&owner.socket()), 0o600);
        // Only root can become somebody else, so this part is skipped for normal users.
        if !rustix::process::geteuid().is_root() {
            return;
        }
        // Every other wall is taken down: folder, socket, and the program in a place that all can read.
        let open = |path: &Path| fs::set_permissions(path, fs::Permissions::from_mode(0o777)).unwrap();
        let program = owner.folder.path().join("stranger");
        fs::copy(std::env::current_exe().unwrap(), &program).unwrap();
        for path in [owner.folder.path(), &owner.socket(), &program] {
            open(path);
        }
        let ask_as = |user: u32| {
            let mut command = process::Command::new(&program);
            command.args(["--exact", "stranger::a_stranger_asks", "--nocapture"]);
            let out = command
                .env(STRANGER, owner.socket())
                .current_dir("/")
                .uid(user)
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            String::from_utf8(out.stdout).unwrap()
        };
        assert!(ask_as(0).contains("sk-demo-icepick"), "the test itself works");
        assert!(ask_as(65_534).contains("[]"));
    }
}
#[test]
fn a_snapshot_never_has_a_key_in_it() {
    let wire = |s: &Snapshot| serde_json::to_string(s).unwrap();
    assert!(!wire(&scenes::get("ready").unwrap()).contains("sk-"));
}
