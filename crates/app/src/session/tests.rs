use super::*;
use icepick_fakes::{FakeBackend, scenes};
use std::path::Path;

fn fake(scene: &str) -> Arc<FakeBackend> {
    FakeBackend::new(scenes::get(scene).unwrap())
}
#[tokio::test]
async fn a_window_follows_from_one_owner_to_the_next() {
    let (first, second) = (fake("ready"), fake("off"));
    let session = Session::new(Side::guest(first.clone()));
    let mut updates = session.updates();
    assert!(matches!(updates.next().await.unwrap().phase, Phase::Ready(_)));
    session.send(Command::Stop);
    session.change(Side::guest(second.clone()));
    assert!(matches!(updates.next().await.unwrap().phase, Phase::Off { .. }));
    // What the old one says does not count any more.
    first.set(scenes::get("failed-lost").unwrap());
    second.set(scenes::get("setup").unwrap());
    assert!(matches!(updates.next().await.unwrap().phase, Phase::Setup));
    session.send(Command::Dismiss);
    assert_eq!((first.sent(), second.sent()), (vec![Command::Stop], vec![Command::Dismiss]));
}

/// Folders of a home of its own, with the lock as `icepick serve` has it. A Mac would ask the real keychain.
#[cfg(not(target_os = "macos"))]
fn dirs(home: &Path) -> Dirs {
    Dirs {
        config: home.join("config"),
        state: home.join("state"),
        opencode: None,
        opencode_state: None,
    }
}
#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn a_guest_takes_over_when_the_owner_ends() {
    let home = tempfile::tempdir().unwrap();
    let dirs = dirs(home.path());
    let (lock, owner) = (icepick_store::open(dirs.clone()).unwrap(), fake("ready"));
    let server = icepick_control::serve(owner.clone(), &icepick_control::socket(&dirs.state)).unwrap();

    let (side, news) = enter(&dirs).await.unwrap();
    let session = Session::new(side);
    assert!(session.store().is_none() && news.is_none(), "it is a guest");
    assert!(matches!(session.snapshot().phase, Phase::Ready(_)));
    let mut updates = session.updates();
    updates.next().await.unwrap();
    session.send(Command::Stop);
    tokio::spawn(session.clone().keep(dirs.clone()));
    let received = async {
        loop {
            match owner.sent() {
                none if none.is_empty() => sleep(Duration::from_millis(5)).await,
                sent => return sent,
            }
        }
    };
    assert_eq!(received.await, [Command::Stop]);

    drop(server);
    drop(lock);
    // If the lock is still held at the first look, for example by a program that another test starts, the next look comes after 5 s.
    let next = tokio::time::timeout(Duration::from_secs(20), updates.next()).await;
    assert!(
        matches!(next.unwrap().unwrap().phase, Phase::Setup),
        "no provider is connected in this home"
    );
    assert!(session.store().is_some(), "now it is the owner");
    // And the terminal reaches it at the same place.
    let guest = connect(&icepick_control::socket(&dirs.state)).await.unwrap();
    assert!(matches!(guest.snapshot().phase, Phase::Setup));
    session.close();
    assert!(!icepick_control::socket(&dirs.state).exists());
}
#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn an_owner_without_an_answer_gives_a_text() {
    let home = tempfile::tempdir().unwrap();
    let dirs = dirs(home.path());
    let _lock = icepick_store::open(dirs.clone()).unwrap();
    let Err(refused) = enter(&dirs).await else {
        panic!("two owners")
    };
    assert!(refused.taken && refused.why.contains("already running"), "{refused:?}");
}

#[cfg(not(target_os = "macos"))]
async fn until(what: &str, test: impl Fn() -> bool) {
    let begun = std::time::Instant::now();
    while !test() {
        assert!(begun.elapsed() < Duration::from_secs(15), "never: {what}");
        sleep(Duration::from_millis(10)).await;
    }
}
/// The owner is dead, and its lock is still held: this program cannot take its place.
#[cfg(not(target_os = "macos"))]
#[tokio::test]
async fn a_stop_waits_until_somebody_has_the_session_again() {
    let home = tempfile::tempdir().unwrap();
    let dirs = dirs(home.path());
    let socket = icepick_control::socket(&dirs.state);
    let (_lock, first) = (icepick_store::open(dirs.clone()).unwrap(), fake("ready"));
    let server = icepick_control::serve(first.clone(), &socket).unwrap();
    let session = Session::new(enter(&dirs).await.unwrap().0);
    tokio::spawn(session.clone().keep(dirs.clone()));
    sleep(Duration::from_millis(100)).await;
    assert_eq!(session.lost(), None);

    drop(server);
    until("the window says it", || session.lost().is_some_and(|l| !l.trying)).await;
    let lost = session.lost().unwrap();
    assert!(lost.why.contains("already running") && !lost.stop_waits, "{lost:?}");
    // Nothing that is pressed now is lost without a word.
    session.send(Command::NewIcepickKey);
    session.send(Command::Stop);
    assert!(session.lost().unwrap().stop_waits);
    let asked = session.clone();
    let key = tokio::task::spawn_blocking(move || asked.icepick_key()).await.unwrap();
    assert!(key.is_empty(), "the copy button copies nothing then");
    assert_eq!(first.sent(), []);

    // The next owner looks first what is on.
    let next = fake("checking");
    let _server = icepick_control::serve(next.clone(), &socket).unwrap();
    session.try_again();
    until("the window goes on", || session.lost().is_none()).await;
    next.set(scenes::get("ready").unwrap());
    let sent = Mutex::new(vec![]);
    until("the stop arrives", || {
        sent.lock().unwrap().extend(next.sent());
        sent.lock().unwrap().len() >= 2
    })
    .await;
    assert!(sent.into_inner().unwrap().iter().all(|c| *c == Command::Stop));
    next.set(scenes::get("stopping").unwrap());
    until("it sees that it is heard", || session.snapshot().phase.moving()).await;
    next.sent();
    // Another GPU, later: nobody has asked for its end.
    next.set(scenes::get("off").unwrap());
    next.set(scenes::get("ready").unwrap());
    sleep(Duration::from_millis(200)).await;
    assert_eq!(next.sent(), []);
}
#[test]
fn a_wish_is_only_for_the_gpu_that_was_on() {
    let of = |name| Gpu::of(&scenes::get(name).unwrap());
    let other = {
        let mut s = scenes::get("ready").unwrap();
        if let Phase::Ready(r) = &mut s.phase {
            r.rental.boot_id = "fedcba9876543210".into();
        }
        Gpu::of(&s).unwrap()
    };
    let (ready, renting) = (of("ready").unwrap(), of("starting-rent").unwrap());
    assert!(ready.is(&of("stopping").unwrap()) && !ready.is(&other));
    // It had no mark yet when the user said stop.
    assert!(renting.is(&ready));
    assert_eq!((of("off"), of("setup"), of("failed-gone")), (None, None, None));
}
/// A key store that says no is asked once, and again only when the user wants it. Only on Linux it is a file that a test can break.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn only_the_user_brings_the_question_for_a_key_back() {
    let home = tempfile::tempdir().unwrap();
    let dirs = dirs(home.path());
    let (lock, owner) = (icepick_store::open(dirs.clone()).unwrap(), fake("ready"));
    let server = icepick_control::serve(owner, &icepick_control::socket(&dirs.state)).unwrap();
    let session = Session::new(enter(&dirs).await.unwrap().0);
    let keys = dirs.config.join("keys.vault");
    std::fs::create_dir(&keys).unwrap();
    drop((server, lock));

    let start = std::time::Instant::now();
    let Err(refused) = enter(&dirs).await else {
        panic!("the keys cannot be read")
    };
    assert!(!refused.taken && start.elapsed() < Duration::from_secs(1), "{refused:?}");

    tokio::spawn(session.clone().keep(dirs.clone()));
    until("the window says it", || session.lost().is_some_and(|l| !l.trying)).await;
    assert_eq!(session.lost().unwrap().why, refused.why);
    std::fs::remove_dir(&keys).unwrap();
    // Longer than the pause between two tries at a lock.
    sleep(Duration::from_secs(6)).await;
    assert!(session.lost().is_some(), "it asks again without the user");
    session.try_again();
    until("it is the owner", || session.store().is_some()).await;
    assert_eq!(session.lost(), None);
}
