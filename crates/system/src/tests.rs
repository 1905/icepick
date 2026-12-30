use super::*;
use std::{fs, io::ErrorKind, path::Path, time::Duration};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

const PATIENCE: Duration = Duration::from_secs(5);

async fn ask(path: &Path, line: &'static str) -> std::io::Result<String> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || ask_now(&path, line, PATIENCE, 1000))
        .await
        .unwrap()
}
fn nobody<T>(answer: std::io::Result<T>) -> bool {
    matches!(
        answer.err().unwrap().kind(),
        ErrorKind::NotFound | ErrorKind::ConnectionRefused
    )
}
#[tokio::test]
async fn a_door_opens_for_everybody_who_comes_until_it_is_closed() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("door");
    assert!(nobody(visit(&path).await) && nobody(ask(&path, "?\n").await));
    let door = Door::open(&path).unwrap();
    // Repeats one line in capitals, and then hangs up.
    let host = tokio::spawn(async move {
        loop {
            let mut guest = BufReader::new(door.guest().await.unwrap().unwrap());
            tokio::spawn(async move {
                let mut line = String::new();
                guest.read_line(&mut line).await.unwrap();
                guest.write_all(line.to_uppercase().as_bytes()).await.unwrap();
            });
        }
    });
    let (mut one, pid) = visit(&path).await.unwrap();
    assert_eq!(pid, Some(std::process::id()));
    // While the first one is still inside.
    let (two, three) = tokio::join!(ask(&path, "two\n"), ask(&path, "three\n"));
    assert_eq!((two.unwrap(), three.unwrap()), ("TWO\n".into(), "THREE\n".into()));
    one.write_all(b"one\n").await.unwrap();
    let mut all = String::new();
    one.read_to_string(&mut all).await.unwrap();
    assert_eq!(all, "ONE\n");

    host.abort();
    let _ = host.await;
    // The file stays, as after a crash. The next one takes its place.
    assert!(path.exists());
    assert!(nobody(visit(&path).await) && nobody(ask(&path, "?\n").await));
    let _door = Door::open(&path).unwrap();
    visit(&path).await.unwrap();
}
#[tokio::test]
async fn a_question_without_an_answer_ends_in_time() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("door");
    let door = Door::open(&path).unwrap();
    let begun = std::time::Instant::now();
    let asked = tokio::task::spawn_blocking(move || ask_now(&path, "?\n", Duration::from_millis(300), 1000));
    let _guest = door.guest().await.unwrap();
    asked.await.unwrap().unwrap_err();
    assert!(begun.elapsed() < PATIENCE);
}
#[test]
fn a_file_takes_the_place_of_another_one() {
    let folder = tempfile::tempdir().unwrap();
    let (old, new) = (folder.path().join("old"), folder.path().join("new"));
    fs::write(&old, "old").unwrap();
    fs::write(&new, "new").unwrap();
    // Somebody reads the old one at this moment.
    let reader = fs::File::open(&old).unwrap();
    rename(&new, &old).unwrap();
    settled(&old).unwrap();
    settled(&new).unwrap();
    drop(reader);
    assert_eq!(fs::read_to_string(&old).unwrap(), "new");
}
#[test]
fn a_new_private_folder_is_really_new() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("a/b");
    private_folder(&path).unwrap();
    private_folder(&path).unwrap();
    new_private_folder(&path).unwrap_err();
    new_private_folder(&path.join("c")).unwrap();
    fs::write(path.join("c/file"), "x").unwrap();
}
#[cfg(windows)]
mod windows {
    use super::*;
    use std::process::Command;

    fn icacls(path: &Path, args: &[&str]) -> String {
        let out = Command::new("icacls").arg(path).args(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8_lossy(&out.stdout).into_owned()
    }
    /// Who has a right on it, one per line.
    fn rights(path: &Path) -> usize {
        icacls(path, &[]).lines().filter(|line| line.contains(":(")).count()
    }
    #[test]
    fn a_private_folder_is_closed_for_others_with_all_that_is_in_it() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("ours");
        fs::create_dir(&path).unwrap();
        fs::write(path.join("before"), "x").unwrap();
        // Everybody, here and for all that comes later.
        icacls(&path, &["/grant", "*S-1-1-0:(OI)(CI)F"]);
        let open = rights(&path.join("before"));
        private_folder(&path).unwrap();
        fs::write(path.join("after"), "x").unwrap();
        for path in [&path, &path.join("before"), &path.join("after")] {
            assert_eq!(
                rights(path),
                3,
                "this user, the system, administrators: {}",
                icacls(path, &[])
            );
        }
        assert_eq!(open, 4 + usize::from(open > 4), "the test itself works");
    }
    #[tokio::test]
    async fn a_file_that_names_something_else_is_no_door() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("door");
        for name in [
            "",
            "half",
            r"\\.\pipe\lsass",
            r"C:\Windows\win.ini",
            r"\\.\pipe\icepick-12-34",
        ] {
            fs::write(&path, name).unwrap();
            assert!(nobody(visit(&path).await), "{name}");
        }
    }
}

#[test]
fn a_new_file_takes_the_place_and_the_old_one_stays_beside_it() {
    let dir = tempfile::tempdir().unwrap();
    let [new, place, old] = ["new", "place", "old"].map(|name| dir.path().join(name));
    let read = |path: &std::path::Path| std::fs::read_to_string(path).unwrap();
    std::fs::write(&new, "new").unwrap();
    std::fs::write(&place, "old").unwrap();
    take_place(&new, &place, &old).unwrap();
    assert_eq!((read(&place), read(&old), new.exists()), ("new".into(), "old".into(), false));
    // And back.
    take_place(&old, &place, &new).unwrap();
    assert_eq!((read(&place), read(&new), old.exists()), ("old".into(), "new".into(), false));
    // Without a new one nothing changes.
    std::fs::remove_file(&new).unwrap();
    assert!(take_place(&new, &place, &old).is_err());
    assert_eq!(read(&place), "old");
}
#[cfg(unix)]
#[test]
fn a_whole_folder_takes_the_place_of_another_one() {
    let dir = tempfile::tempdir().unwrap();
    let [new, place, old] = ["new", "place", "old"].map(|name| dir.path().join(name));
    for (folder, name) in [(&new, "b"), (&place, "a")] {
        std::fs::create_dir(folder).unwrap();
        std::fs::write(folder.join(name), "").unwrap();
    }
    take_place(&new, &place, &old).unwrap();
    assert!(place.join("b").exists() && !place.join("a").exists() && old.join("a").exists() && !new.exists());
}
