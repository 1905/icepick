//! `start.sh` as far as it can run outside of a container: its form, that it loads and unpacks an image, and that a machine that cannot
//! start deletes itself.
use super::{BASE64, START};
use crate::image::sha256;
use base64::Engine;
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Output},
};
use tempfile::TempDir;
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate, matchers::path};

#[test]
fn the_script_is_correct_bash() {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("start.sh");
    fs::write(&script, START).unwrap();
    let checked = Command::new("bash").arg("-n").arg(&script).output().unwrap();
    assert!(checked.status.success(), "{}", String::from_utf8_lossy(&checked.stderr));
    match Command::new("shellcheck").arg(&script).output() {
        Ok(found) => assert!(found.status.success(), "{}", String::from_utf8_lossy(&found.stdout)),
        Err(_) => eprintln!("skipped: shellcheck is not installed"),
    }
}
/// Lium refuses a machine when a value of its environment is "excessively long". 9,864 letters passed on 25 December 2026, about 200 more did not.
#[test]
fn the_script_is_short_enough_for_lium() {
    let long = BASE64.encode(START).len();
    assert!(long <= 9_900, "{long} letters: make start.sh shorter, comments count too");
}
/// A command that plays another one. A child writes it, so no test holds the file open while another one starts it.
fn play(dir: &Path, name: &str, body: &str) {
    let written = Command::new("sh")
        .args(["-c", r#"printf '#!/bin/sh\n%s\n' "$2" > "$1""#, "sh"])
        .arg(dir.join(name))
        .arg(body)
        .status();
    assert!(written.unwrap().success());
    fs::set_permissions(dir.join(name), fs::Permissions::from_mode(0o755)).unwrap();
}
/// The script with `dir` in place of the disk of the machine.
fn inside(dir: &Path) -> String {
    let mut script = START.to_owned();
    for (old, new) in [
        ("work=/icepick-image\n", format!("work='{}'\n", dir.join("work").display())),
        (
            r#"tar -xpf "$layer" -C / "#,
            format!(r#"tar -xpf "$layer" -C '{}' "#, dir.join("root").display()),
        ),
    ] {
        assert_eq!(script.matches(old).count(), 1);
        script = script.replace(old, &new);
    }
    script
}
/// Runs the script with a description that is incomplete, and returns the calls of `curl` and the output.
fn fail(provider: &str, answer: &str, env: &[(&str, &str)]) -> (String, String) {
    let dir = tempfile::tempdir().unwrap();
    let calls = dir.path().join("calls");
    play(dir.path(), "sleep", "exit 0");
    play(dir.path(), "perl", "exit 0");
    play(
        dir.path(),
        "curl",
        r#"{ echo "arguments: $*"; cat; } >> "$CALLS"; printf '%s' "$ANSWER""#,
    );
    let mut bash = Command::new("bash");
    bash.arg("-c").arg(inside(dir.path())).env_clear().envs(env.iter().copied());
    bash.env("PATH", format!("{}:/usr/bin:/bin", dir.path().display()))
        .env("CALLS", &calls)
        .env("ANSWER", answer);
    let out = bash
        .env("ICEPICK_PROVIDER", provider)
        .env("ICEPICK_BOOT_ID", "0123456789abcdef")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    (
        fs::read_to_string(&calls).unwrap_or_default(),
        String::from_utf8(out.stderr).unwrap(),
    )
}
#[test]
fn a_machine_that_cannot_start_deletes_itself() {
    let runpod = [("RUNPOD_POD_ID", "p1"), ("RUNPOD_API_KEY", "hidden")];
    let vast = [("CONTAINER_ID", "7"), ("CONTAINER_API_KEY", "hidden")];
    let done = r#"{"data":{"podTerminate":null}}"#;
    for (provider, answer, env, tries) in [
        ("runpod", done, &runpod[..], 1),
        ("runpod", r#"{"errors":[{"message":"no"}],"data":null}"#, &runpod, 30),
        ("runpod", done, &[], 0),
        ("vast", "200", &vast, 1),
        ("vast", "404", &vast, 1),
        ("vast", "500", &vast, 30),
        ("vast", "404", &[], 0),
        ("lium", "", &[], 0),
    ] {
        let (calls, said) = fail(provider, answer, env);
        assert!(said.contains("icepick: the image description is incomplete"), "{said}");
        assert_eq!(calls.matches("arguments: ").count(), tries, "{provider} {answer}: {said}");
        assert_eq!(
            said.contains("the provider deletes this machine"),
            tries == 1,
            "{provider} {answer}: {said}"
        );
        // The key goes to curl on its input, not in an argument.
        assert_eq!(calls.matches("header = \"Authorization: Bearer hidden\"\n").count(), tries);
        assert!(!calls.lines().any(|l| l.starts_with("arguments: ") && l.contains("hidden")) && !said.contains("hidden"));
    }
    let (calls, _) = fail("runpod", done, &runpod);
    let body = calls.split("-d ").nth(1).unwrap().lines().next().unwrap();
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["query"], r#"mutation { podTerminate(input:{podId:"p1"}) }"#);
}

/// A layer with one file, packed like a real one.
fn layer(name: &str, content: &[u8]) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(name), content).unwrap();
    let pack = r#"tar --format=v7 --mtime=@0 --owner=0 --group=0 --numeric-owner -cC "$1" "$2" | gzip -9n"#;
    let made = Command::new("sh").args(["-c", pack, "sh"]).arg(dir.path()).arg(name).output();
    made.unwrap().stdout
}
/// Bytes that gzip cannot make smaller.
fn noise(len: usize) -> Vec<u8> {
    let mut x = 1_u64;
    let next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    std::iter::repeat_with(next)
        .take(len / 8)
        .flat_map(u64::to_le_bytes)
        .collect()
}
/// Where the parts really are: it gives the bytes that a request asks for.
struct Store(Vec<u8>);
impl Respond for Store {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let range = request.headers["range"].to_str().unwrap();
        let (from, to) = range.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
        let (from, to): (usize, usize) = (from.parse().unwrap(), to.parse().unwrap());
        ResponseTemplate::new(206)
            .insert_header("Content-Range", format!("bytes {from}-{to}/{}", self.0.len()))
            .set_body_bytes(&self.0[from..=to])
    }
}
/// A layer at the address of its checksum, which sends on to `/store/`. Returns its line for the script.
async fn put(server: &MockServer, status: u16, layer: &[u8], store: impl Respond + 'static) -> String {
    let (hash, uri) = (sha256(layer), server.uri());
    // Hugging Face sends small parts on to a path of its own, large ones to another server, each time with a text.
    let (to, text) = match status {
        307 => (format!("/store/{hash}?etag=%22a%22"), 386),
        _ => (format!("{uri}/store/{hash}?X-Amz-Expires=3600&Signature=a~b_"), 1260),
    };
    let elsewhere = ResponseTemplate::new(status)
        .insert_header("Location", to)
        .set_body_string("x".repeat(text));
    Mock::given(path(format!("/{hash}")))
        .respond_with(elsewhere)
        .mount(server)
        .await;
    Mock::given(path(format!("/store/{hash}")))
        .respond_with(store)
        .mount(server)
        .await;
    format!("layer {hash} {} {uri}/{hash}\n", layer.len())
}
/// Runs the whole script with the real curl. The folder `root` gets what the machine would have, the file `asked` what curl was told.
async fn start(layers: &str) -> (Output, TempDir) {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir(dir.path().join("root")).unwrap();
    for name in ["sleep", "perl", "ldconfig"] {
        play(dir.path(), name, "exit 0");
    }
    play(dir.path(), "curl", r#"tee -a "${0%/*}/asked" | PATH=/usr/bin:/bin curl "$@""#);
    let links = format!("{layers}dir {}\nrun cat\nrun tiny\n", dir.path().join("root").display());
    let mut bash = tokio::process::Command::new("bash");
    bash.arg("-c").arg(inside(dir.path())).env_clear();
    bash.env("PATH", format!("{}:/usr/bin:/bin", dir.path().display()))
        .env("ICEPICK_IMAGE_LINKS", BASE64.encode(links))
        .env("ICEPICK_PROVIDER", "lium")
        .env("ICEPICK_BOOT_ID", "0123456789abcdef");
    (bash.output().await.unwrap(), dir)
}
#[tokio::test]
async fn the_parts_of_the_image_are_loaded_from_where_a_redirect_leads() {
    let big = noise(9_000_000);
    let (small_layer, big_layer) = (layer("tiny", b"hi\n"), layer("big", &big));
    // Smaller than the text of its redirect, and more than one part.
    assert!(small_layer.len() < 100, "{}", small_layer.len());
    assert!(big_layer.len() > 8 << 20, "{}", big_layer.len());
    let server = MockServer::start().await;
    let small = put(&server, 307, &small_layer, Store(small_layer.clone())).await;
    let large = put(&server, 302, &big_layer, Store(big_layer.clone())).await;
    let (out, dir) = start(&(small + &large)).await;
    let said = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success() && said.contains("icepick: 2 layers, 8 MiB"), "{said}");
    // The start command of the image, with a file of the image.
    assert_eq!(out.stdout, b"hi\n");
    assert!(fs::read(dir.path().join("root/big")).unwrap() == big);
    // Each part came at the first try.
    let asked = server.received_requests().await.unwrap();
    let stored = asked.iter().filter(|r| r.url.path().starts_with("/store/"));
    let mut ranges: Vec<_> = stored.map(|r| r.headers["range"].to_str().unwrap().to_owned()).collect();
    let mut want =
        [(0, small_layer.len()), (0, 8 << 20), (8 << 20, big_layer.len())].map(|(from, to)| format!("bytes={from}-{}", to - 1));
    ranges.sort();
    want.sort();
    assert_eq!(ranges, want);
    assert_eq!(asked.len(), 6);
    // The curl of the machine, 8.5, stops at a redirect whose text is larger than the limit. Newer ones do not, so look at the limit itself.
    let told = fs::read_to_string(dir.path().join("asked")).unwrap();
    let limits: Vec<usize> = told
        .lines()
        .filter_map(|line| line.strip_prefix("max-filesize = "))
        .map(|limit| limit.parse().unwrap())
        .collect();
    assert_eq!(limits, [4096, 8 << 20, big_layer.len() - (8 << 20)]);
}
#[tokio::test]
async fn a_redirect_to_something_else_ends_the_start() {
    let good = layer("tiny", b"hi\n");
    let mut other = good.clone();
    *other.last_mut().unwrap() ^= 1;
    let server = MockServer::start().await;
    let swapped = put(&server, 307, &good, Store(other)).await;
    let (out, dir) = start(&swapped).await;
    let said = String::from_utf8(out.stderr).unwrap();
    assert!(said.contains("icepick: layer 1 has a wrong SHA-256"), "{said}");
    assert_eq!((out.status.code(), out.stdout.len()), (Some(1), 0));
    assert!(!dir.path().join("root/tiny").exists());

    // The answer that counts is the last one, not the redirect. Asking again would not help.
    let server = MockServer::start().await;
    let refused = put(&server, 302, &good, ResponseTemplate::new(403)).await;
    let (out, _dir) = start(&refused).await;
    let said = String::from_utf8(out.stderr).unwrap();
    assert!(
        said.contains("icepick: Hugging Face refused a part of the engine: HTTP 403"),
        "{said}"
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[test]
fn a_slow_line_that_the_user_picked_may_be_slow() {
    let mut offer = icepick_fakes::scenes::offer();
    let mut least = |listed| {
        offer.net_mbps = listed;
        super::least_mb_s(&offer)
    };
    assert_eq!(
        (least(Some(2200)), least(Some(400)), least(Some(20)), least(None)),
        (100, 25, 10, 100)
    );
}
