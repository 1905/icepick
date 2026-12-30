use super::*;
use crate::{
    enter,
    list::testing::{dev_list, signed, signed_by, test_key, value},
    place::testing::write,
};
use async_trait::async_trait;
use chrono::TimeDelta;
use icepick_model::{
    Edition,
    edition::{DEV, ICEPICK},
    ports,
};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::path};

const SYSTEM: &str = "linux-x86_64";
const PACKAGE: &str = "icepick-0.3.1.tar.gz";

/// Goes on by six times of each sleep, so an hour is soon over, and stands still at `end`. The network takes the time that it needs.
#[derive(Default)]
struct Fast {
    now: Mutex<TimeDelta>,
    end: Mutex<TimeDelta>,
    stands: AtomicBool,
}
impl Fast {
    fn hours(&self) -> f64 {
        self.now.lock().unwrap().num_seconds() as f64 / 3600.0
    }
    fn jump(&self, hours: i64) {
        *self.now.lock().unwrap() += TimeDelta::hours(hours);
    }
    fn go_on(&self, time: TimeDelta) {
        *self.end.lock().unwrap() = *self.now.lock().unwrap() + time;
        self.stands.store(false, Relaxed);
    }
}
#[async_trait]
impl ports::Clock for Fast {
    fn now(&self) -> Time {
        icepick_fakes::now() + *self.now.lock().unwrap()
    }
    fn offset(&self, _: Time) -> chrono::FixedOffset {
        chrono::Offset::fix(&chrono::Utc)
    }
    async fn sleep(&self, time: Duration) {
        loop {
            let next = *self.now.lock().unwrap() + TimeDelta::from_std(6 * time).unwrap();
            if next <= *self.end.lock().unwrap() {
                *self.now.lock().unwrap() = next;
                return;
            }
            self.stands.store(true, Relaxed);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}

struct Desk {
    _dir: tempfile::TempDir,
    server: MockServer,
    clock: Arc<Fast>,
    auto: Arc<AtomicBool>,
    updates: Arc<Updates>,
}
impl Desk {
    async fn new(auto: bool) -> Self {
        let server = MockServer::start().await;
        let uri = server.uri();
        Self::at(server, Source(uri), auto)
    }
    fn at(server: MockServer, source: Source, auto: bool) -> Self {
        Self::of(&ICEPICK, "0.3.0", server, source, auto)
    }
    fn of(edition: &'static Edition, version: &str, server: MockServer, source: Source, auto: bool) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let program = if cfg!(windows) { "icepick-app.exe" } else { "bin/icepick-app" };
        let terminal = if cfg!(windows) { "icepick.exe" } else { "bin/icepick" };
        write(&dir.path().join("home"), &[(program, "old"), (terminal, "old")]);
        let me = Me {
            version: version.parse().unwrap(),
            program: dir.path().join("home").join(program),
            state: dir.path().join("state"),
            system: SYSTEM,
            edition,
            key: test_key(),
        };
        let (here, _) = enter(&me.state, "icepick-app", Duration::ZERO).unwrap();
        let (clock, auto) = (Arc::new(Fast::default()), Arc::new(AtomicBool::new(auto)));
        let setting = auto.clone();
        let updates = Updates::new(me, source, clock.clone(), move || setting.load(Relaxed), Some(here));
        Self {
            _dir: dir,
            server,
            clock,
            auto,
            updates,
        }
    }
    async fn give(&self, at: &str, answer: ResponseTemplate) {
        Mock::given(path(at)).respond_with(answer).mount(&self.server).await;
    }
    async fn release(&self, list: Vec<u8>, package: &[u8]) {
        self.server.reset().await;
        self.give("/latest.json", ResponseTemplate::new(200).set_body_bytes(list))
            .await;
        self.give(&format!("/{PACKAGE}"), ResponseTemplate::new(200).set_body_bytes(package))
            .await;
    }
    fn run(&self) {
        tokio::spawn(self.updates.clone().run());
    }
    /// Everything that happens in this time has happened when it comes back.
    async fn hours(&self, hours: f64) {
        let begun = self.clock.hours();
        self.clock.go_on(TimeDelta::seconds((hours * 3600.0) as i64));
        while !self.clock.stands.load(Relaxed) || self.clock.hours() < begun + hours - 0.02 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
    async fn asked(&self, what: &str) -> usize {
        let all = self.server.received_requests().await.unwrap();
        all.iter().filter(|r| r.url.path() == what).count()
    }
    fn stage(&self) -> Option<Stage> {
        self.updates.news().borrow().clone().map(|update| update.stage)
    }
    async fn until(&self, stage: Option<Stage>) {
        for _ in 0..5000 {
            if self.stage() == stage {
                return;
            }
            self.clock.go_on(TimeDelta::minutes(1));
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        panic!("{:?} instead of {stage:?}", self.stage());
    }
    fn waits(&self) -> bool {
        self.updates.me.ready(&Note::default()).is_some()
    }
}
fn list(version: &str) -> Value {
    value(version, SYSTEM, PACKAGE, b"package")
}
const READY: Option<Stage> = Some(Stage::Ready { after: None });
const FOUND: Option<Stage> = Some(Stage::Found { failed: false });

#[tokio::test]
async fn looks_at_the_start_and_then_once_an_hour() {
    let desk = Desk::new(true).await;
    desk.release(signed(&list("0.3.0")), b"package").await;
    desk.run();
    desk.hours(0.1).await;
    assert_eq!(desk.asked("/latest.json").await, 1, "at once");
    desk.hours(0.8).await;
    assert_eq!(desk.asked("/latest.json").await, 1);
    desk.hours(3.2).await;
    assert_eq!(desk.asked("/latest.json").await, 5);
    assert_eq!(
        (desk.stage(), desk.asked(&format!("/{PACKAGE}")).await),
        (None, 0),
        "it has this version"
    );
    // The laptop was closed for a night, and then the clock was set back.
    desk.clock.jump(9);
    desk.hours(0.1).await;
    assert_eq!(desk.asked("/latest.json").await, 6);
    desk.clock.jump(-5);
    desk.hours(0.1).await;
    assert_eq!(desk.asked("/latest.json").await, 7);
}
#[tokio::test]
async fn a_new_try_is_there_after_five_minutes() {
    let server = MockServer::start().await;
    let source = Source(server.uri());
    let desk = Desk::of(&DEV, "0.3.5-dev.12", server, source, true);
    let release = async |version: &str| desk.release(dev_list(version, SYSTEM, PACKAGE, b"package"), b"package").await;
    release("0.3.5-dev.12").await;
    desk.run();
    desk.hours(0.5).await;
    let asked = desk.asked("/latest.json").await;
    assert!((6..=7).contains(&asked), "{asked} times in half an hour");
    assert_eq!(desk.stage(), None);
    // The number counts, not the version before it.
    release("0.3.4-dev.13").await;
    desk.hours(0.1).await;
    assert_eq!(desk.stage(), READY);
    let update = desk.updates.news().borrow().clone().unwrap();
    assert_eq!(update.version, "0.3.4-dev.13");
    assert!(desk.waits());
}
#[tokio::test]
async fn neither_edition_loads_what_is_for_the_other_one() {
    for (edition, version, list) in [
        (&ICEPICK, "0.3.0", dev_list("0.3.5-dev.12", SYSTEM, PACKAGE, b"package")),
        (&DEV, "0.3.0-dev.1", signed(&list("0.3.1"))),
    ] {
        let server = MockServer::start().await;
        let source = Source(server.uri());
        let desk = Desk::of(edition, version, server, source, true);
        desk.release(list, b"package").await;
        desk.run();
        desk.hours(1.5).await;
        assert!(desk.asked("/latest.json").await >= 2);
        assert_eq!(
            (desk.stage(), desk.asked(&format!("/{PACKAGE}")).await, desk.waits()),
            (None, 0, false)
        );
    }
}
#[tokio::test]
async fn a_new_version_is_loaded_without_a_word_and_then_ready() {
    let desk = Desk::new(true).await;
    desk.release(signed(&list("0.3.1")), b"package").await;
    let mut news = desk.updates.news();
    desk.run();
    news.changed().await.unwrap();
    let update = news.borrow_and_update().clone().unwrap();
    assert_eq!((update.version.as_str(), update.notes.as_str()), ("0.3.1", "Better."));
    assert_eq!(Some(update.stage), READY, "the first news is that it is here");
    assert!(desk.waits() && desk.updates.can_restart());
    desk.hours(3.0).await;
    assert_eq!(desk.asked(&format!("/{PACKAGE}")).await, 1, "once is enough");
    // Without the internet it is still ready, and after a new start of the program too.
    desk.server.reset().await;
    desk.hours(2.0).await;
    assert_eq!(desk.stage(), READY);
}
#[tokio::test]
async fn another_program_that_runs_is_named() {
    let desk = Desk::new(true).await;
    desk.release(signed(&list("0.3.1")), b"package").await;
    let other = desk.updates.me.state.join("programs/1 icepick mcp");
    let file = fs::File::create(&other).unwrap();
    file.lock().unwrap();
    desk.run();
    desk.until(Some(Stage::Ready {
        after: Some("icepick mcp".into()),
    }))
    .await;
    assert!(!desk.updates.can_restart());
    drop(file);
    desk.until(READY).await;
    assert!(desk.updates.can_restart());
}
#[tokio::test]
async fn without_automatic_updates_the_button_loads_it() {
    let desk = Desk::new(false).await;
    desk.release(signed(&list("0.3.1")), b"package").await;
    desk.run();
    desk.until(FOUND).await;
    desk.hours(1.5).await;
    assert_eq!((desk.asked(&format!("/{PACKAGE}")).await, desk.waits()), (0, false));
    desk.updates.install();
    desk.until(READY).await;
    // The wish is on the disk for the next start.
    assert_eq!(Note::read(&desk.updates.me.folder()).wanted.as_deref(), Some("0.3.1"));

    // The setting changes while the window is open.
    let desk = Desk::new(false).await;
    desk.release(signed(&list("0.3.1")), b"package").await;
    desk.run();
    desk.until(FOUND).await;
    desk.auto.store(true, Relaxed);
    desk.until(READY).await;
    desk.auto.store(false, Relaxed);
    desk.until(FOUND).await;
}
#[tokio::test]
async fn a_broken_download_gets_a_second_try_and_then_waits_an_hour() {
    let desk = Desk::new(true).await;
    let file = format!("/{PACKAGE}");
    desk.release(signed(&list("0.3.1")), b"pack").await;
    desk.run();
    desk.hours(0.5).await;
    assert_eq!((desk.asked(&file).await, desk.stage(), desk.waits()), (2, None, false));
    desk.hours(1.0).await;
    assert_eq!(desk.asked(&file).await, 4);
    // A wrong one of the right size.
    desk.release(signed(&list("0.3.1")), b"PACKAGE").await;
    desk.hours(1.0).await;
    assert_eq!((desk.asked(&file).await, desk.stage()), (2, None));
    desk.release(signed(&list("0.3.1")), b"package").await;
    desk.until(READY).await;

    // Whoever pressed the button hears that it did not work, and can press it again.
    let desk = Desk::new(false).await;
    desk.release(signed(&list("0.3.1")), b"pack").await;
    desk.run();
    desk.until(FOUND).await;
    desk.updates.install();
    desk.until(Some(Stage::Found { failed: true })).await;
    desk.release(signed(&list("0.3.1")), b"package").await;
    desk.updates.install();
    desk.until(READY).await;
}
#[tokio::test]
async fn what_is_not_for_us_is_no_news() {
    let mut other_system = list("0.3.1");
    other_system["packages"] = serde_json::json!({ "windows-x86_64": other_system["packages"][SYSTEM] });
    for wrong in [
        signed_by(8, &list("0.3.1")),
        signed(&list("0.2.9")),
        signed(&other_system),
        b"<html>Not found</html>".to_vec(),
    ] {
        let desk = Desk::new(true).await;
        desk.release(wrong, b"package").await;
        desk.run();
        desk.hours(1.5).await;
        assert_eq!((desk.stage(), desk.asked("/latest.json").await), (None, 2));
        assert_eq!((desk.asked(&format!("/{PACKAGE}")).await, desk.waits()), (0, false));
    }
}
#[tokio::test]
async fn a_version_that_did_not_start_here_is_left_out() {
    let desk = Desk::new(true).await;
    let folder = desk.updates.me.folder();
    icepick_system::private_folder(&folder).unwrap();
    Note::change(&folder, |note| note.failed = Some("0.3.1".into())).unwrap();
    desk.release(signed(&list("0.3.1")), b"package").await;
    desk.run();
    desk.hours(1.5).await;
    assert_eq!((desk.stage(), desk.asked(&format!("/{PACKAGE}")).await), (None, 0));
    desk.release(signed(&list("0.3.2")), b"package").await;
    desk.until(READY).await;
}
#[tokio::test]
async fn without_a_network_nothing_is_said() {
    let nobody = Source("http://127.0.0.1:1".into());
    let desk = Desk::at(MockServer::start().await, nobody, true);
    desk.run();
    desk.hours(2.5).await;
    assert_eq!(desk.stage(), None);
}
#[tokio::test]
async fn a_folder_that_we_may_not_change_is_said_once() {
    let desk = Desk::new(true).await;
    desk.release(signed(&list("0.3.1")), b"package").await;
    // The second program is somewhere else, so this is no folder from a package.
    let program = desk
        .updates
        .me
        .program
        .with_file_name(if cfg!(windows) { "icepick.exe" } else { "icepick" });
    fs::remove_file(program).unwrap();
    desk.run();
    desk.until(Some(Stage::Stuck(Stuck::Closed))).await;
    desk.updates.told();
    desk.until(None).await;
    desk.hours(1.5).await;
    assert_eq!((desk.stage(), desk.asked(&format!("/{PACKAGE}")).await), (None, 0));
    desk.release(signed(&list("0.3.2")), b"package").await;
    desk.until(Some(Stage::Stuck(Stuck::Closed))).await;
}
