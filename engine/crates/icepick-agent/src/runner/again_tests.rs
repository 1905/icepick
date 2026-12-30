//! An engine that ends or hangs after it was ready. The engine is a real process, a stand-in without a model. Around it is what a pod
//! has: the check of the card, the counters, the log, the line to the user.
use super::*;
use crate::{
    LogRing, api, host::HostReader, line, metrics::Collector, pod::GpuCheckCfg, pod::PodGpuCheck, pod::PodLlama,
    process::LlamaArgs, process::Spec, testutil::*,
};
use axum::{Router, body::Body, extract::Request, http::StatusCode, routing::any};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::atomic::AtomicUsize};
use tokio::net::TcpListener;

const KEY: &str = "sk-ip-test";

/// Not a test: this is the process of the stand-in. `llama-server` in the folder of a test starts it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "the stand-in engine, which other tests start"]
async fn stand_in() {
    let Ok(dir) = std::env::var("DIR") else {
        return;
    };
    let is = move |name: &str| Path::new(&dir).join(name).exists();
    if is("bad") {
        eprintln!("E load_model: error: bad file");
        std::process::exit(1);
    }
    while is("slow") {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    let tokens = Arc::new(AtomicUsize::new(0));
    let answer = move |request: Request| {
        let (is, tokens) = (is.clone(), tokens.clone());
        async move {
            match request.uri().path() {
                "/health" => (StatusCode::OK, Body::from("ok")),
                "/metrics" if is("no-metrics") => (StatusCode::INTERNAL_SERVER_ERROR, Body::empty()),
                "/metrics" => {
                    let n = tokens.load(Ordering::SeqCst);
                    let text = format!("llamacpp:prompt_tokens_total {n}\nllamacpp:requests_processing 0\n");
                    (StatusCode::OK, Body::from(text))
                }
                "/crash" => {
                    eprintln!("E ggml_cuda: error: out of memory");
                    std::process::exit(1)
                }
                "/words" => {
                    let words = futures_util::stream::unfold(0, |n| async move {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        Some((Ok::<_, std::io::Error>(format!("data: {n}\n\n")), n + 1))
                    });
                    (StatusCode::OK, Body::from_stream(words))
                }
                _ => {
                    let body = axum::body::to_bytes(request.into_body(), usize::MAX).await;
                    tokens.fetch_add(100, Ordering::SeqCst);
                    eprintln!("I slot print_timing: id  0 | task 1 | total time = 1.00 ms");
                    (StatusCode::OK, Body::from(body.unwrap()))
                }
            }
        }
    };
    let door = TcpListener::bind(std::env::var("ENGINE").unwrap()).await;
    let app = Router::new().fallback(any(answer));
    axum::serve(door.unwrap(), app).await.unwrap();
}

struct World {
    dir: tempfile::TempDir,
    runner: Arc<Runner>,
    killer: Arc<FakeKiller>,
    downloads: Arc<AtomicUsize>,
    stop: CancellationToken,
    run: tokio::task::JoinHandle<Result<()>>,
    /// Our program, as the app sees it.
    url: String,
    web: reqwest::Client,
}
/// An address of its own for each engine and its followers. A free port of 127.0.0.1 could go to another test between two of them.
fn address() -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let (test, n) = (std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst));
    format!("127.{}.{}.{n}:8080", 1 + test % 250, test / 250 % 250)
}
fn quick(c: &mut RunnerConfig) {
    c.tick = Duration::from_millis(50);
    c.again.card = Duration::from_millis(1500);
    c.again.hangs = Duration::from_millis(500);
}
async fn world(change: impl FnOnce(&mut RunnerConfig)) -> World {
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("llama-server");
    let script = "#!/bin/sh\n\
        if [ \"$1\" = --list-devices ]; then\n\
        [ -e \"$DIR/no-card\" ] || echo 'CUDA0: RTX 5090 (32000 MiB, 31000 MiB free)'\n\
        exit\nfi\n\
        echo $$ >> \"$DIR/pids\"\n\
        exec \"$ITSELF\" runner::again_tests::stand_in --exact --ignored --nocapture\n";
    write_program(&bin, script);
    let engine = address();
    let itself = std::env::current_exe().unwrap();
    let env = [
        ("PATH", "/usr/bin:/bin"),
        ("DIR", dir.path().to_str().unwrap()),
        ("ITSELF", itself.to_str().unwrap()),
        ("ENGINE", &engine),
    ];
    let env: Vec<_> = env.map(|(k, v)| (k.to_owned(), v.to_owned())).into();
    let logs = Arc::new(LogRing::new(1000));
    let (killer, downloads, stop) = (
        Arc::new(FakeKiller::default()),
        Arc::new(AtomicUsize::new(0)),
        CancellationToken::new(),
    );
    let loads = downloads.clone();
    let model = icepick_proto::catalog::get("qwen4-q4").unwrap();
    let deps = Deps {
        download: Arc::new(FakeDownload {
            run: Box::new(move |_, _| {
                loads.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            }),
        }),
        gpu_check: Arc::new(PodGpuCheck(GpuCheckCfg {
            llama_bin: bin.clone(),
            model_id: "qwen4-q4".into(),
            min_free_mib: 1000,
            give_up_after: Duration::from_secs(60),
            retry_every: Duration::from_millis(100),
            try_timeout: Duration::from_secs(5),
            env: env.clone(),
            logs: logs.clone(),
            nvidia_smi: None,
            model: None,
            spec: Spec::Off,
            detected_gpu: None,
        })),
        llama: Arc::new(PodLlama {
            bin,
            args: LlamaArgs::of(model, "m".into(), String::new(), Spec::Off),
            api_key: KEY.into(),
            env,
            logs: logs.clone(),
            life: stop.clone(),
            now: Mutex::default(),
            health_base: format!("http://{engine}"),
            poll: Duration::from_millis(10),
            warm_cache: Default::default(),
            read_ahead: false,
            release_cache: Vec::new(),
            gpu: None,
            max_ctx_24gb: 0,
            has_pictures: false,
        }),
        metrics: Arc::new(Collector {
            llama_url: format!("http://{engine}"),
            api_key: KEY.into(),
            http: crate::http::client().clone(),
            nvidia_smi: fake_smi(dir.path()),
            host: Arc::new(HostReader::pod("/")),
            logs: logs.clone(),
            detected_gpu: None,
        }),
        ..fake_deps(killer.clone())
    };
    let mut config = cfg();
    quick(&mut config);
    change(&mut config);
    let runner = Runner::new(deps, config);
    let door = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", door.local_addr().unwrap());
    let now = runner.clone();
    let app =
        api::router(runner.clone(), KEY.into(), logs, bytes::Bytes::new())
            .merge(line::router(&engine, KEY.into(), move || now.engine()));
    tokio::spawn(line::serve(door, app));
    let run = tokio::spawn(runner.clone().run(stop.clone()));
    World {
        dir,
        runner,
        killer,
        downloads,
        stop,
        run,
        url,
        web: reqwest::Client::builder().no_proxy().build().unwrap(),
    }
}
/// The same, once its engine is ready.
async fn ready(change: impl FnOnce(&mut RunnerConfig)) -> World {
    let world = world(change).await;
    world.until(Stage::Ready, 1).await;
    world
}
impl World {
    /// Until the engine with this number is there.
    async fn until(&self, stage: Stage, engines: usize) -> Status {
        within(Duration::from_secs(20), async {
            loop {
                let s = self.runner.status();
                if s.stage == stage && self.engines().len() == engines {
                    return s;
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await
    }
    /// The process of every engine so far.
    fn engines(&self) -> Vec<String> {
        let pids = std::fs::read_to_string(self.dir.path().join("pids")).unwrap_or_default();
        pids.lines().map(String::from).collect()
    }
    fn signal(&self, signal: &str) {
        let pid = self.engines().pop().unwrap();
        let sent = std::process::Command::new("kill").args([signal, &pid]).status();
        assert!(sent.unwrap().success());
    }
    fn set(&self, name: &str) {
        std::fs::write(self.dir.path().join(name), "").unwrap();
    }
    /// The engine ends by itself, with an error in its log.
    async fn crash(&self) {
        let _ = self.web.get(format!("{}/line/crash", self.url)).send().await;
    }
    /// As the app sends it: `from` names the part that is there already.
    async fn ask(&self, body: &str, from: Option<(&str, usize)>) -> reqwest::Response {
        let sha = |text: &str| hex::encode(Sha256::digest(text));
        let mut ask = self.web.post(format!("{}/line/v1/chat", self.url));
        ask = ask.bearer_auth(KEY).header("icepick-body", sha(body));
        let mut sent = body.to_owned();
        if let Some((old, same)) = from {
            sent = body[same..].to_owned();
            let parts = format!("{} 0+{same} ~{}", sha(old), sent.len());
            ask = ask.header("icepick-from", parts);
        }
        ask.body(sent).send().await.unwrap()
    }
    /// The end of the machine, after this many deletes.
    async fn ended(self, deletes: usize) -> (Status, usize) {
        within(Duration::from_secs(20), self.run).await.unwrap().unwrap();
        assert_eq!(self.killer.calls.load(Ordering::SeqCst), deletes);
        let pids = std::fs::read_to_string(self.dir.path().join("pids")).unwrap();
        (self.runner.status(), pids.lines().count())
    }
}

#[tokio::test]
async fn an_engine_that_crashes_once_is_back_without_a_download() {
    let world = ready(|_| ()).await;
    let first = world.ask("0123456789", None).await;
    assert_eq!(first.text().await.unwrap(), "0123456789");
    let tokens = |s: &Status| s.llama.as_ref().map_or(0, |l| l.prompt_tokens_total);
    while tokens(&world.runner.status()) < 100 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let before = world.runner.status();
    world.crash().await;
    // A client that asks again and again gets clear answers only. The line needs the new part only, also now.
    let mut said = vec![];
    loop {
        let answer = world.ask("0123new", Some(("0123456789", 4))).await;
        assert!(!answer.headers().contains_key("icepick-line"));
        said.push(answer.status().as_u16());
        if said.last() == Some(&200) {
            assert_eq!(answer.text().await.unwrap(), "0123new");
            break;
        }
        let s = world.runner.status();
        assert!(tokens(&s) >= 100 && matches!(s.stage, Stage::Load | Stage::Ready), "{s:?}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    said.pop();
    assert!(!said.is_empty() && said.iter().all(|s| *s == 503), "{said:?}");
    let after = world.until(Stage::Ready, 2).await;
    assert_eq!(after.stage_detail, "");
    assert_eq!(after.timings, before.timings, "those of the start");
    assert_eq!(world.downloads.load(Ordering::SeqCst), 1);
    assert_eq!(world.killer.calls.load(Ordering::SeqCst), 0);
    // The new one counts from 0, and the user sees one total.
    within(Duration::from_secs(5), async {
        while tokens(&world.runner.status()) != 200 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
}
#[tokio::test]
async fn the_fourth_crash_ends_the_machine() {
    let world = ready(|_| ()).await;
    for engine in 2..5 {
        world.crash().await;
        world.until(Stage::Ready, engine).await;
    }
    world.crash().await;
    let (s, engines) = world.ended(1).await;
    assert_eq!((s.kill_reason.as_str(), engines), ("failed", 4));
    assert_eq!(
        s.stage_detail,
        "llama-server exited: exit status 1: E ggml_cuda: error: out of memory"
    );
}
#[tokio::test]
async fn an_answer_that_a_crash_cuts_off_does_not_look_complete() {
    let world = ready(|_| ()).await;
    let words = world.web.get(format!("{}/line/words", world.url));
    let mut words = words.send().await.unwrap();
    assert!(words.chunk().await.unwrap().is_some());
    world.signal("-KILL");
    let end = within(Duration::from_secs(5), async {
        loop {
            match words.chunk().await {
                Ok(Some(_)) => {}
                end => return end,
            }
        }
    });
    assert!(end.await.is_err());
    world.until(Stage::Ready, 2).await;
    assert_eq!(world.ask("again", None).await.status(), 200);
}
#[tokio::test]
async fn an_engine_that_hangs_is_replaced() {
    let world = ready(|_| ()).await;
    world.set("slow");
    world.signal("-STOP");
    let s = world.until(Stage::Load, 2).await;
    assert_eq!(s.stage_detail, "llama-server did not answer any more");
    std::fs::remove_file(world.dir.path().join("slow")).unwrap();
    world.until(Stage::Ready, 2).await;
    assert_eq!(world.ask("again", None).await.status(), 200);
    assert_eq!(world.killer.calls.load(Ordering::SeqCst), 0);
}
#[tokio::test]
async fn without_numbers_a_working_engine_goes_on_and_a_quiet_one_ends_later() {
    let world = ready(|c| c.idle = Duration::from_millis(1000)).await;
    world.set("no-metrics");
    let begun = Instant::now();
    while begun.elapsed() < Duration::from_millis(3000) {
        assert_eq!(world.ask("work", None).await.status(), 200);
        assert_eq!(world.runner.status().stage, Stage::Ready);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let quiet = Instant::now();
    let (s, engines) = world.ended(1).await;
    let after = quiet.elapsed();
    assert!((900..2500).contains(&after.as_millis()), "{after:?}");
    // It is seen as a failure and not as idleness, and an engine that answers /health is not killed for it.
    assert_eq!((s.kill_reason.as_str(), engines), ("failed", 1));
    assert!(
        s.stage_detail.contains("gave no numbers and showed no work"),
        "{}",
        s.stage_detail
    );
}
#[tokio::test]
async fn starting_again_is_not_use() {
    let world = ready(|c| c.idle = Duration::from_millis(2500)).await;
    let begun = Instant::now();
    tokio::time::sleep(Duration::from_millis(800)).await;
    world.signal("-KILL");
    world.until(Stage::Ready, 2).await;
    let (s, engines) = world.ended(1).await;
    let after = begun.elapsed();
    assert_eq!((s.kill_reason.as_str(), engines), ("idle", 2));
    assert!((2300..3000).contains(&after.as_millis()), "{after:?}");
}
/// The engine of `slow` never gets ready again.
async fn starting_for_ever(change: impl FnOnce(&mut RunnerConfig)) -> World {
    let world = ready(change).await;
    world.set("slow");
    world.signal("-KILL");
    world.until(Stage::Load, 2).await;
    world
}
fn runs(pid: &str) -> bool {
    Path::new("/proc").join(pid).exists()
}
#[tokio::test]
async fn a_stop_while_it_starts_again() {
    let world = starting_for_ever(|_| ()).await;
    let pid = world.engines().pop().unwrap();
    assert!(runs(&pid));
    world.stop.cancel();
    let end = within(Duration::from_secs(5), world.run).await.unwrap();
    assert!(matches!(end, Err(Error::Cancelled)));
    within(Duration::from_secs(5), async {
        while runs(&pid) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert_eq!(world.killer.calls.load(Ordering::SeqCst), 0);
}
#[tokio::test]
async fn the_time_limits_count_while_it_starts_again() {
    let ends = Utc::now() + chrono::TimeDelta::milliseconds(2500);
    let world = starting_for_ever(|c| c.expires_at = ends).await;
    assert_eq!(world.ended(1).await.0.kill_reason, "expired");
    let world = starting_for_ever(|c| c.idle = Duration::from_millis(1500)).await;
    assert_eq!(world.ended(1).await.0.kill_reason, "idle");
    let world = starting_for_ever(|c| c.again.load = Duration::from_millis(700)).await;
    let (s, engines) = world.ended(1).await;
    assert_eq!((s.kill_reason.as_str(), engines), ("failed", 2));
    assert!(
        s.stage_detail.starts_with("load: not ready again after 700ms"),
        "{}",
        s.stage_detail
    );
}
#[tokio::test]
async fn without_a_card_nothing_is_started() {
    let world = ready(|_| ()).await;
    world.set("no-card");
    let begun = Instant::now();
    world.crash().await;
    let (s, engines) = world.ended(1).await;
    assert_eq!((s.kill_reason.as_str(), engines), ("failed", 1));
    assert_eq!(
        s.stage_detail,
        "gpu: it does not answer any more (llama-server exited: exit status 1: E ggml_cuda: error: out of memory)"
    );
    assert!(begun.elapsed() < Duration::from_secs(4));
}
#[tokio::test]
async fn three_starts_that_fail_are_enough() {
    let world = ready(|_| ()).await;
    world.set("bad");
    world.crash().await;
    let (s, engines) = world.ended(1).await;
    assert_eq!((s.kill_reason.as_str(), engines), ("failed", 4));
    assert_eq!(
        s.stage_detail,
        "load: llama-server exited while loading: exit status 1: E load_model: error: bad file"
    );
}
#[tokio::test]
async fn an_engine_that_was_never_ready_is_not_started_again() {
    let world = world(|_| ()).await;
    world.set("bad");
    let (s, engines) = world.ended(1).await;
    assert_eq!((s.kill_reason.as_str(), engines), ("failed", 1));
    assert_eq!(s.stage_detail, "load: llama-server exited while loading: exit status 1");
}
/// Three times within ten minutes, not three times in all.
#[tokio::test(start_paused = true)]
async fn a_crash_now_and_then_is_repaired_each_time() {
    let mut d = fake_deps(Arc::new(FakeKiller::default()));
    let starts = Arc::new(AtomicUsize::new(0));
    let count = starts.clone();
    d.llama = Arc::new(FakeLlama {
        start: Box::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok(timed_exit(Duration::from_secs(250), "now and then")) })
        }),
        healthy: Box::new(|_| Box::pin(async { Ok(()) })),
    });
    let mut c = cfg();
    c.tick = Duration::from_secs(30);
    let runner = Runner::new(d, c);
    let stop = CancellationToken::new();
    let run = tokio::spawn(runner.clone().run(stop.clone()));
    tokio::time::sleep(Duration::from_secs(10 * 250 + 10)).await;
    assert_eq!(runner.status().stage, Stage::Ready);
    assert_eq!(starts.load(Ordering::SeqCst), 11);
    stop.cancel();
    let _ = run.await;
}
