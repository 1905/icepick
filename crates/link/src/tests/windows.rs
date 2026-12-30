//! The line with the `ssh` of Windows, to a real `sshd` on another computer. Windows integration tests/line.sh starts both sides, and the
//! two talk through files in one folder.
use super::*;
use icepick_model::{Step, Usd};
use std::{
    fs,
    path::Path,
    process::Command,
    time::{Duration, Instant},
};
use tokio::time::{sleep, timeout};

const BOOT: &str = "0123456789abcdef";
const OUR_KEY: &str = "sk-ip-A1b2C3d4E5f6G7h8";
const FOLDER: &str = "ICEPICK_LINE";
/// Set if the agent on the other side is a far end for `near.rs`. Otherwise it is one of before.
const FAR_END: &str = "ICEPICK_FAR_END";

async fn until(what: &str, mut done: impl AsyncFnMut() -> bool) {
    let begun = Instant::now();
    while !done().await {
        assert!(begun.elapsed() < Duration::from_secs(60), "never: {what}");
        sleep(Duration::from_millis(100)).await;
    }
    println!("{what}: {:.1} s", begun.elapsed().as_secs_f32());
}
/// What the other side writes when it has done its part.
async fn word(folder: &Path, name: &str) -> String {
    let file = folder.join(name);
    until(name, async || file.exists()).await;
    sleep(Duration::from_millis(300)).await;
    fs::read_to_string(file).unwrap().trim().into()
}
fn ssh_programs() -> usize {
    let list = Command::new("tasklist")
        .args(["/NH", "/FI", "IMAGENAME eq ssh.exe"])
        .output()
        .unwrap();
    String::from_utf8_lossy(&list.stdout).matches("ssh.exe").count()
}
fn launcher(folder: &Path) -> SshLauncher {
    SshLauncher {
        far: line::Far {
            ask_every_s: 1,
            ..line::Far::default()
        },
        ..SshLauncher::new(folder.join("our lines"))
    }
}
fn pod(address: &str) -> Pod {
    let (host, port) = address.rsplit_once(':').unwrap();
    Pod {
        id: "pod-1".into(),
        boot_id: BOOT.into(),
        running: true,
        ssh: Some((host.into(), port.parse().unwrap())),
        price: Usd::cents(63),
        created: icepick_fakes::now(),
        gpu_name: "RTX 5090".into(),
        deleting: false,
    }
}
async fn connect(folder: &Path, address: &str) -> Box<dyn Line> {
    let (launcher, pod, settings) = (launcher(folder), pod(address), Settings::default());
    let line = timeout(Duration::from_secs(60), launcher.connect(&pod, &settings)).await;
    line.expect("an answer in time").unwrap()
}
async fn model() -> std::result::Result<String, reqwest::Error> {
    let web = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    let port = Settings::default().port;
    web.get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .await?
        .text()
        .await
}

/// Requests of a coding agent that grow. The other side answers with the hash of what the engine got.
async fn questions() {
    let web = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", Settings::default().port);
    let message = |n: usize| format!(r"result {n} of a tool\n").repeat(200);
    let (mut body, mut times) = (String::from("start "), vec![]);
    for n in 0..30 {
        body += &message(n);
        let begun = Instant::now();
        let ask = web.post(&url).bearer_auth(OUR_KEY).body(body.clone());
        let answer = ask.send().await.unwrap().text().await.unwrap();
        times.push(begun.elapsed().as_secs_f32() * 1000.0);
        assert_eq!(answer, crate::image::sha256(body.as_bytes()));
    }
    println!("30 questions, the last with {} KB, in ms: {times:.1?}", body.len() / 1000);
}
#[tokio::test(flavor = "multi_thread")]
#[ignore = "Windows integration tests/line.sh runs it with a machine on the other side"]
async fn the_whole_life_of_a_line() {
    let folder = PathBuf::from(std::env::var_os(FOLDER).unwrap());
    let lines = folder.join("our lines");
    let made = Keys::make(&lines, BOOT, &Secret::new(OUR_KEY)).await.unwrap();
    fs::write(folder.join("host"), made.host.expose()).unwrap();
    fs::write(folder.join("public"), &made.public).unwrap();
    let address = word(&folder, "address").await;

    let begun = Instant::now();
    let line = connect(&folder, &address).await;
    println!("connected: {:.1} s", begun.elapsed().as_secs_f32());
    assert_eq!(model().await.unwrap(), "the model");
    let report = line.report().await.unwrap();
    assert_eq!((report.boot_id.as_str(), report.step), (BOOT, Step::Ready));
    let far_end = std::env::var_os(FAR_END).is_some();
    // That one is only the end of the line, without a log.
    if !far_end {
        assert_eq!(line.log_tail(2).await.unwrap(), ["two with …", "three"]);
    }
    let programs = if far_end { 3 } else { 2 };
    assert_eq!(
        ssh_programs(),
        programs,
        "the line, one for the status, and one for the model if the agent takes it"
    );
    questions().await;
    assert_eq!(ssh_programs(), programs, "all questions go over the same");
    let begun = Instant::now();
    for _ in 0..50 {
        line.report().await.unwrap();
    }
    println!("50 reports: {:.1} s", begun.elapsed().as_secs_f32());
    assert_eq!(ssh_programs(), programs, "one connection is enough for all questions");

    // The machine hangs up on both.
    fs::write(folder.join("break"), "").unwrap();
    until("the break is noticed", async || {
        !line.alive().await || line.report().await.is_err()
    })
    .await;
    until("the line is back", async || line.alive().await && line.report().await.is_ok()).await;
    assert_eq!(model().await.unwrap(), "the model");
    drop(line);
    until("no ssh is left", async || ssh_programs() == 0).await;

    // `taskkill /F` gives the program no chance to clean up.
    let mut victim = Command::new(std::env::current_exe().unwrap());
    let mut victim = victim.args(["--exact", "tests::victim", "--ignored"]).spawn().unwrap();
    until("another program has a line", async || model().await.is_ok()).await;
    victim.kill().unwrap();
    victim.wait().unwrap();
    until("no ssh is left after a crash", async || ssh_programs() == 0).await;

    let line = connect(&folder, &address).await;
    line.close().await;
    assert!(!lines.join(BOOT).exists() && line.report().await.is_err());
    until("no ssh is left at the end", async || ssh_programs() == 0).await;
}
#[tokio::test]
#[ignore = "only the test above starts it, in a process of its own"]
async fn victim() {
    let folder = PathBuf::from(std::env::var_os(FOLDER).unwrap());
    let address = fs::read_to_string(folder.join("address")).unwrap();
    let _line = connect(&folder, address.trim()).await;
    std::future::pending::<()>().await;
}

#[test]
fn a_computer_without_ssh_says_what_to_do() {
    let nowhere = r"C:\icepick-has-no-such-folder";
    let mut child = Command::new(std::env::current_exe().unwrap());
    let child = child.args(["--exact", "tests::nothing_is_installed", "--ignored", "--nocapture"]);
    let out = child.env("PATH", nowhere).env("SystemRoot", nowhere).output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    let want = "Icepick needs OpenSSH on this computer (ssh and ssh-keygen). Windows has it: open Settings";
    assert!(said.contains(want), "{out:?}");
}
#[tokio::test]
#[ignore = "only the test above starts it, in a process of its own"]
async fn nothing_is_installed() {
    let home = tempfile::tempdir().unwrap();
    let no_ssh = Keys::make(home.path(), BOOT, &Secret::new(OUR_KEY)).await.err().unwrap();
    println!("{no_ssh}");
}
