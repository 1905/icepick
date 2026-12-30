//! Whole updates with shell scripts as the programs. update integration tests and update integration tests do it with the real ones.
use super::*;
use crate::{
    list::testing::{dev_list, signed, signed_by, test_key, value},
    place::testing::{all, tar_gz, write},
};
use icepick_model::edition::{DEV, ICEPICK};
use std::cell::Cell;

const SYSTEM: &str = "linux-x86_64";
const PACKAGE: &str = "icepick-0.3.1-linux-x86_64.tar.gz";
/// The folder in the package.
const TOP: &str = "icepick-9.9.9";

struct Desk {
    dir: tempfile::TempDir,
    me: Me,
    auto: Cell<bool>,
    at_rest: Cell<bool>,
    wakes: Cell<bool>,
}
impl Desk {
    /// Version 0.3.0 is installed, and nothing else is there.
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let (home, state) = (dir.path().join("home"), dir.path().join("state"));
        // The old window says that it was started.
        let old = format!(
            "#!/bin/sh\necho \"started $ICEPICK_UPDATE\" >> {}/old\n",
            dir.path().display()
        );
        write(&home, &[("bin/icepick", "old"), ("bin/icepick-app", &old)]);
        let program = home.join("bin/icepick-app");
        let file = File::open(&program).unwrap();
        icepick_system::set_mode(&file, 0o755).unwrap();
        icepick_system::private_folder(&state.join("update")).unwrap();
        Self {
            me: Me {
                version: "0.3.0".parse().unwrap(),
                program: program.canonicalize().unwrap(),
                state,
                system: SYSTEM,
                edition: &ICEPICK,
                key: test_key(),
            },
            dir,
            auto: Cell::new(true),
            at_rest: Cell::new(true),
            wakes: Cell::new(false),
        }
    }
    /// The window of the new version is this script. `NOTE` in it is the note.
    fn with(script: &str) -> Self {
        let desk = Self::new();
        desk.load("0.3.1", script);
        desk
    }
    fn load(&self, version: &str, script: &str) {
        self.load_with(script, |package| signed(&value(version, SYSTEM, PACKAGE, package)));
    }
    fn load_with(&self, script: &str, list: impl Fn(&[u8]) -> Vec<u8>) {
        let folder = self.me.folder();
        let script = script.replace("NOTE", &folder.join("note.json").to_string_lossy());
        let files = [
            (format!("{TOP}/bin/icepick"), "new"),
            (format!("{TOP}/bin/icepick-app"), script.as_str()),
        ];
        tar_gz(
            &folder.join(PACKAGE),
            &files.each_ref().map(|(path, content)| (path.as_str(), *content)),
        );
        let package = fs::read(folder.join(PACKAGE)).unwrap();
        fs::write(folder.join("latest.json"), list(&package)).unwrap();
    }
    fn begin_as(&self, role: &str) -> Begin {
        let ask = Ask {
            wake: &|| self.wakes.get(),
            auto: &|| self.auto.get(),
            at_rest: &|| self.at_rest.get(),
        };
        begin_as(role, Some(&self.me), &self.me.state, &ask)
    }
    fn begin(&self) -> Begin {
        self.begin_as("")
    }
    /// The window opens, and the version before is still there.
    fn opens(&self) -> Box<Opened> {
        let Begin::Open(opened) = self.begin() else {
            panic!("no window")
        };
        assert_eq!(self.version(), "old");
        opened
    }
    fn version(&self) -> String {
        let names: Vec<_> = all(&self.dir.path().join("home")).into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["bin/icepick", "bin/icepick-app"], "nothing else may be left");
        self.terminal()
    }
    fn terminal(&self) -> String {
        fs::read_to_string(self.dir.path().join("home/bin/icepick")).unwrap()
    }
    fn note(&self) -> Note {
        Note::read(&self.me.folder())
    }
    fn is_waiting(&self) -> bool {
        self.me.folder().join("latest.json").exists()
    }
}
/// What `Trial::works` does.
const GOOD: &str =
    "#!/bin/sh\n[ \"$ICEPICK_UPDATE\" = trial ] || exit 3\nsed 's/\"trying\"/\"works\"/' NOTE > NOTE.x && mv NOTE.x NOTE\n";
const BROKEN: &str = "#!/bin/sh\nexit 1\n";

#[test]
fn the_new_version_takes_the_place_of_both_programs() {
    let desk = Desk::with(GOOD);
    assert!(matches!(desk.begin(), Begin::Leave(true)));
    assert!(matches!(desk.note().step, Step::Works(_)));
    assert_eq!(desk.terminal(), "new");
    // Its next start sweeps up what the first one could not.
    let new = Me {
        version: "0.3.1".parse().unwrap(),
        ..desk.me.clone()
    };
    let desk = Desk { me: new, ..desk };
    let Begin::Open(opened) = desk.begin() else {
        panic!("no window")
    };
    assert!(opened.trial.is_none() && opened.went_back_from.is_none());
    assert_eq!((desk.version(), desk.note().step), ("new".into(), Step::Rest));
    assert!(!desk.is_waiting());
}
/// Whatever lies in the folder, each edition installs only what is for it.
#[test]
fn a_try_takes_the_place_of_a_try() {
    let of = |edition, version: &str| {
        let desk = Desk::new();
        let me = Me {
            edition,
            version: version.parse().unwrap(),
            ..desk.me.clone()
        };
        Desk { me, ..desk }
    };
    let a_try = |version: &'static str| move |package: &[u8]| dev_list(version, SYSTEM, PACKAGE, package);
    let desk = of(&DEV, "0.3.5-dev.12");
    desk.load_with(GOOD, a_try("0.3.4-dev.13"));
    assert!(matches!(desk.begin(), Begin::Leave(true)));
    assert_eq!(desk.terminal(), "new");

    let old = of(&DEV, "0.3.5-dev.12");
    old.load_with(GOOD, a_try("0.4.0-dev.11"));
    let other = of(&DEV, "0.3.5-dev.12");
    other.load("0.3.6", GOOD);
    let usual = of(&ICEPICK, "0.3.5");
    usual.load_with(GOOD, a_try("0.4.0-dev.13"));
    for desk in [old, other, usual] {
        drop(desk.opens());
        assert!(!desk.is_waiting());
    }
}
#[test]
fn a_new_version_that_does_not_start_goes_away_again() {
    for script in [BROKEN, "no program at all", "#!/nowhere/sh\n"] {
        let desk = Desk::with(script);
        assert_eq!(desk.opens().went_back_from.as_deref(), Some("0.3.1"), "{script}");
        assert_eq!((desk.note().failed.as_deref(), desk.note().step), (Some("0.3.1"), Step::Rest));
        // It does not come again, but a later one does.
        desk.load("0.3.1", GOOD);
        assert_eq!(desk.opens().went_back_from, None);
        assert!(!desk.is_waiting());
        desk.load("0.3.2", GOOD);
        assert!(matches!(desk.begin(), Begin::Leave(true)));
    }
}
#[test]
fn nothing_changes_while_a_gpu_is_on_or_another_program_runs() {
    let desk = Desk::with(GOOD);
    desk.at_rest.set(false);
    drop(desk.opens());
    desk.at_rest.set(true);
    // An agent has its tools open.
    let other = desk.me.state.join("programs/1 icepick mcp");
    let file = File::create(&other).unwrap();
    file.lock().unwrap();
    assert_eq!(desk.opens().here.unwrap().others(), ["icepick mcp"]);
    assert!(desk.is_waiting());
    drop(file);
    assert!(matches!(desk.begin(), Begin::Leave(true)));
    assert_eq!(desk.terminal(), "new");
}
#[test]
fn without_automatic_updates_the_user_has_to_want_it() {
    let desk = Desk::with(GOOD);
    desk.auto.set(false);
    drop(desk.opens());
    assert!(desk.is_waiting());
    Note::change(&desk.me.folder(), |note| note.wanted = Some("0.3.0".into())).unwrap();
    drop(desk.opens());
    Note::change(&desk.me.folder(), |note| note.wanted = Some("0.3.1".into())).unwrap();
    assert!(matches!(desk.begin(), Begin::Leave(true)));
    // "Restart now" is a wish too.
    let desk = Desk::with(GOOD);
    desk.auto.set(false);
    assert!(matches!(desk.begin_as(RESTART), Begin::Leave(true)));
}
#[test]
fn only_a_whole_newer_package_with_our_signature_is_installed() {
    let trick = |what: &dyn Fn(&Path, &[u8])| {
        let desk = Desk::with(GOOD);
        let folder = desk.me.folder();
        what(&folder, &fs::read(folder.join(PACKAGE)).unwrap());
        drop(desk.opens());
        assert!(!desk.is_waiting(), "it is of no use");
    };
    let list = |folder: &Path, list: Vec<u8>| fs::write(folder.join("latest.json"), list).unwrap();
    trick(&|folder, package| list(folder, signed_by(8, &value("0.3.1", SYSTEM, PACKAGE, package))));
    trick(&|folder, package| list(folder, signed(&value("0.3.0", SYSTEM, PACKAGE, package))));
    trick(&|folder, package| list(folder, signed(&value("0.2.9", SYSTEM, PACKAGE, package))));
    trick(&|folder, package| list(folder, signed(&value("0.3.1", "windows-x86_64", PACKAGE, package))));
    trick(&|folder, package| {
        let mut other = package.to_vec();
        *other.last_mut().unwrap() ^= 1;
        fs::write(folder.join(PACKAGE), other).unwrap();
    });
    trick(&|folder, package| fs::write(folder.join(PACKAGE), &package[..package.len() - 1]).unwrap());
    trick(&|folder, _| fs::remove_file(folder.join(PACKAGE)).unwrap());
}
/// Exactly what a power failure leaves behind.
fn cut(desk: &Desk, pieces_moved: usize, step: fn(Change) -> Step) {
    let place = Place::of(&desk.me.program).unwrap();
    let change = Change {
        from: "0.3.0".into(),
        to: "0.3.1".into(),
        pieces: place.unpack(&desk.me.folder().join(PACKAGE)).unwrap(),
    };
    place::swap(&change.pieces[..pieces_moved]).unwrap();
    Note::change(&desk.me.folder(), |note| note.step = step(change)).unwrap();
}
#[test]
fn a_power_failure_in_the_middle_leaves_one_whole_version() {
    // The old window starts, because it changes last.
    for moved in [0, 1] {
        let desk = Desk::with(GOOD);
        cut(&desk, moved, Step::Moving);
        desk.auto.set(false);
        assert_eq!(desk.opens().went_back_from, None);
        assert!(desk.is_waiting(), "the next start tries again");
    }
    // The new window starts, and nobody watched it yet.
    let as_new = |desk: Desk| Desk {
        me: Me {
            version: "0.3.1".parse().unwrap(),
            ..desk.me.clone()
        },
        ..desk
    };
    for step in [Step::Moving, Step::Trying] {
        let desk = as_new(Desk::with(GOOD));
        cut(&desk, 2, step);
        assert!(matches!(desk.begin(), Begin::Leave(true)));
        assert!(matches!(desk.note().step, Step::Works(_)));
        assert_eq!(desk.terminal(), "new");
    }
    let desk = as_new(Desk::with(BROKEN));
    cut(&desk, 2, Step::Trying);
    assert!(matches!(desk.begin(), Begin::Leave(true)));
    assert_eq!(desk.version(), "old");
    // The old window is on its way, and it is the one that tells the user.
    let started = desk.dir.path().join("old");
    for _ in 0..200 {
        if started.exists() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(fs::read_to_string(started).unwrap(), "started \n");
    let old = Me {
        version: "0.3.0".parse().unwrap(),
        ..desk.me.clone()
    };
    let desk = Desk { me: old, ..desk };
    assert_eq!(desk.opens().went_back_from.as_deref(), Some("0.3.1"));
    assert_eq!(desk.opens().went_back_from, None, "once is enough");
}
#[test]
fn a_version_that_never_gets_to_the_end_is_left_alone() {
    let desk = Desk::with(GOOD);
    // There is no room for a new file.
    let in_the_way = desk.dir.path().join("home/bin/.icepick.icepick-new");
    fs::create_dir(&in_the_way).unwrap();
    for begun in 1..=TRIES {
        assert!(matches!(desk.begin(), Begin::Open(_)));
        assert!(desk.is_waiting());
        assert_eq!(desk.note().begun, begun);
        fs::create_dir_all(&in_the_way).unwrap();
    }
    drop(desk.begin());
    assert_eq!(desk.note().failed.as_deref(), Some("0.3.1"));
    drop(desk.begin());
    assert!(!desk.is_waiting());
    assert_eq!(desk.terminal(), "old");
}
#[test]
fn a_second_start_shows_the_window_that_is_there() {
    let desk = Desk::with(GOOD);
    desk.wakes.set(true);
    assert!(matches!(desk.begin(), Begin::Leave(true)));
    assert_eq!(desk.version(), "old");
    // The window of before still answers while it ends. This start does not listen to it.
    assert!(matches!(desk.begin_as(RESTART), Begin::Leave(true)));
    assert_eq!(desk.terminal(), "new");
}
#[test]
fn old_files_that_cannot_go_yet_keep_the_next_version_out() {
    let desk = Desk::with(GOOD);
    // A folder with something in it, instead of a program that still runs on Windows.
    let held = desk.dir.path().join("home/bin/held");
    fs::create_dir_all(held.join("inside")).unwrap();
    let change = Change {
        from: "0.3.0".into(),
        to: "0.3.0".into(),
        pieces: vec![place::Piece {
            at: held.join("inside/icepick/icepick"),
            had_old: true,
        }],
    };
    fs::write(held.join("inside/icepick"), "a file, so nothing can be below it").unwrap();
    Note::change(&desk.me.folder(), |note| note.step = Step::Works(change)).unwrap();
    assert!(matches!(desk.begin(), Begin::Open(_)));
    assert_eq!(desk.terminal(), "old");
    assert!(desk.is_waiting() && matches!(desk.note().step, Step::Works(_)));
    fs::remove_dir_all(&held).unwrap();
    assert!(matches!(desk.begin(), Begin::Leave(true)));
}
#[test]
fn a_new_version_says_when_it_works() {
    let desk = Desk::with(GOOD);
    cut(&desk, 2, Step::Trying);
    let Begin::Open(opened) = desk.begin_as(TRIAL) else {
        panic!("no window")
    };
    assert!(opened.here.is_some());
    assert!(matches!(desk.note().step, Step::Trying(_)), "not before its window is there");
    opened.trial.unwrap().works();
    assert!(!desk.is_waiting());
    for _ in 0..200 {
        // Read once: it can change between two looks.
        let step = desk.note().step;
        if step == Step::Rest {
            break;
        }
        assert!(matches!(step, Step::Works(_)));
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!((desk.version(), desk.note()), ("new".into(), Note::default()));
}
#[test]
fn a_build_that_is_no_package_only_says_that_it_runs() {
    let dir = tempfile::tempdir().unwrap();
    let build = icepick_model::Build::read("0.3.0", None);
    assert!(Me::new(&build, std::env::current_exe().ok(), dir.path()).is_none());
    let no = &|| false;
    let ask = Ask {
        wake: no,
        auto: no,
        at_rest: no,
    };
    let Begin::Open(opened) = begin_as("", None, dir.path(), &ask) else {
        panic!("no window")
    };
    assert!(opened.here.is_some() && opened.trial.is_none());
    // The state folder cannot be used. Whoever opens the session says so.
    let file = dir.path().join("file");
    fs::write(&file, "").unwrap();
    let Begin::Open(opened) = begin_as("", None, &file, &ask) else {
        panic!("no window")
    };
    assert!(opened.here.is_none());
}
