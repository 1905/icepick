//! Prepares the GPU code while the model downloads and the GPU has nothing to do.
//!
//! On a fresh host the driver spends about 10 s on the engine's GPU code: 3 s in the server's own
//! warm-up and 7 s in the first request. It keeps the result in the CUDA compute cache. The warm-up
//! here fills a cache of its own, and the real server uses that cache only if the warm-up finished.
//! Every failure and every early end of the download leaves the start as it was without a warm-up.
//! If the real server then ends while it loads, it gets a second try without the prepared cache.
use crate::{Error, LogSource, Result, host::GpuHardware, process, runner::Warmup};
use async_trait::async_trait;
use icepick_proto::catalog::Model;
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    Off,
    /// Only read the engine library into memory when the load starts.
    Pages,
    /// Load all GPU code of the engine once. Needs no model.
    Code,
    /// Run a small model of zeros with the flags of the real server and send it one request.
    #[default]
    Model,
}
impl Mode {
    pub const VALID: &'static str = "off, pages, code, model";
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "" => Ok(Self::default()),
            "off" => Ok(Self::Off),
            "pages" => Ok(Self::Pages),
            "code" => Ok(Self::Code),
            "model" => Ok(Self::Model),
            _ => Err(format!("want one of {}, got {s:?}", Self::VALID)),
        }
    }
}

/// The heads of the small models, by the name in the catalog. Written by
/// `engine startup latency probes make-small --header-only` from the real model files.
const HEADS: [(&str, &[u8]); 4] = [
    ("warmup.gguf", include_bytes!("../assets/warmup.gguf")),
    ("warmup-muse.gguf", include_bytes!("../assets/warmup-muse.gguf")),
    // Muse in the NVFP4 format. The one before is for the INT4 file, `catalog-muse-int4.json`.
    ("warmup-muse-nvfp4.gguf", include_bytes!("../assets/warmup-muse-nvfp4.gguf")),
    ("warmup-muse-draft.gguf", include_bytes!("../assets/warmup-muse-draft.gguf")),
];
/// The size of `warmup.gguf`, for a model whose catalog entry names no small one.
const MODEL_BYTES: u64 = 3_462_395_744;
/// As many tokens as a short first message. Fewer select other GPU code.
const PROMPT_TOKENS: u32 = 43;
/// A smaller cache is not a finished one: 147 MB were measured. The driver does not report that it
/// could not write, for example without permission or on a full disk.
const MIN_CACHE_BYTES: u64 = 16 << 20;
/// The small server never runs next to the real one, but next to the VPN proxy on 8082.
const PORT: u16 = 8083;
/// How long the small server may take to end by itself.
const EXIT: Duration = Duration::from_secs(5);

/// The server must use the same settings, or the driver does not find the prepared code.
pub fn cache_env(cache: &Path) -> Vec<(String, String)> {
    vec![
        ("CUDA_CACHE_PATH".into(), cache.to_string_lossy().into_owned()),
        ("CUDA_CACHE_MAXSIZE".into(), (1_u64 << 32).to_string()),
        // From driver 620 on, code is prepared per kernel and not cached unless this is set.
        ("CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION".into(), "1".into()),
    ]
}

/// A small stand-in for one file of the model.
pub struct Small {
    pub path: PathBuf,
    head: &'static [u8],
    /// The rest of the file is a hole that reads as zeros and takes no disk space.
    bytes: u64,
}
impl Small {
    /// First the model, then its draft model if it has one.
    pub fn of(model: &Model, dir: &Path) -> Vec<Self> {
        let small = |name: &str, bytes| Self {
            path: dir.join(name),
            // Without a head the engine refuses the file, and the start goes on without a warm-up.
            head: (HEADS.iter().find(|(n, _)| *n == name)).map_or(&[], |(_, head)| head),
            bytes,
        };
        if model.warmup.is_empty() {
            return vec![small(HEADS[0].0, MODEL_BYTES)];
        }
        let named = model.warmup.iter();
        named.map(|f| small(&f.file, f.size as u64)).collect()
    }
    async fn write(&self) -> Result<()> {
        if let Some(dir) = self.path.parent() {
            tokio::fs::create_dir_all(dir).await?;
        }
        tokio::fs::write(&self.path, self.head).await?;
        let mut open = tokio::fs::File::options();
        let file = open.write(true).open(&self.path).await?;
        Ok(file.set_len(self.bytes).await?)
    }
}

pub struct PodWarmup {
    pub mode: Mode,
    pub bin: PathBuf,
    /// Flags of the small model's server.
    pub args: process::LlamaArgs,
    /// The files in these flags.
    pub files: Vec<Small>,
    pub api_key: String,
    /// Environment of the real server, without the cache settings.
    pub env: Vec<(String, String)>,
    pub cache: PathBuf,
    pub limit: Duration,
    pub logs: LogSource,
    /// Set when the cache is complete.
    pub done: Arc<AtomicBool>,
    /// Set when a process was started.
    pub ran: AtomicBool,
    /// Detected GPU hardware, populated once GPU probe completes so `ICEPICK_ON` and `ctx` match the card.
    pub gpu: Option<Arc<OnceLock<GpuHardware>>>,
    /// Safe context ceiling for 24 GB cards (`0` falls back to `MAX_CTX_24GB`).
    pub max_ctx_24gb: i64,
    /// Whether the real model has a vision projector (`pictures`) so `pictures-host` is injected on 24 GB cards.
    pub has_pictures: bool,
}
#[async_trait]
impl Warmup for PodWarmup {
    async fn run(&self, cancel: CancellationToken) {
        if !matches!(self.mode, Mode::Code | Mode::Model) {
            return;
        }
        let start = Instant::now();
        // Dropping the token ends the process on every way out.
        let stop = cancel.child_token();
        let _guard = stop.clone().drop_guard();
        let work = async {
            tokio::fs::create_dir_all(&self.cache).await?;
            match self.mode {
                Mode::Code => self.load_code(stop.clone()).await,
                _ => self.run_model(stop.clone()).await,
            }
        };
        // Cancelling kills the process, and that ends the work. So this returns only after the
        // process is gone and its GPU memory is free.
        tokio::pin!(work);
        let result = tokio::select! {
            result = &mut work => result,
            () = tokio::time::sleep(self.limit) => {
                stop.cancel();
                let _ = work.await;
                Err(Error::msg("time limit"))
            }
        };
        let result = result.and_then(|()| match folder_bytes(&self.cache) {
            n if n >= MIN_CACHE_BYTES => Ok(()),
            n => Err(Error::msg(format!("the driver wrote only {n} bytes of GPU code"))),
        });
        if self.mode == Mode::Model {
            for f in &self.files {
                let _ = tokio::fs::remove_file(&f.path).await;
            }
        }
        let after_s = start.elapsed().as_secs_f64();
        match result {
            Ok(()) => {
                self.done.store(true, Ordering::Release);
                tracing::info!(service="icepick-agent", mode=?self.mode, after_s, "gpu warm-up done");
            }
            Err(e) => {
                tracing::warn!(service="icepick-agent", mode=?self.mode, after_s, error=%e, "gpu warm-up skipped");
            }
        }
    }
    fn forget(&self) -> bool {
        self.done.store(false, Ordering::Release);
        self.ran.swap(false, Ordering::AcqRel)
    }
}
impl PodWarmup {
    /// At the lowest priority: the download needs the CPU for checksums.
    fn spawn(&self, args: Vec<String>, extra: &[(&str, &str)], stop: CancellationToken) -> Result<process::Proc> {
        let mut nice = vec!["-n".into(), "19".into(), self.bin.to_string_lossy().into_owned()];
        nice.extend(args);
        let mut env = if let Some(hw) = self.gpu.as_ref().and_then(|g| g.get()) {
            process::prepare_engine_env(&self.env, hw.arch, hw.tier, self.has_pictures)
        } else {
            self.env.clone()
        };
        env.extend(cache_env(&self.cache));
        env.extend(extra.iter().map(|(k, v)| ((*k).into(), (*v).into())));
        let p = process::start_process(
            Path::new("/usr/bin/nice"),
            &nice,
            &env,
            self.logs.clone(),
            Some("warmup"),
            stop,
        )?;
        self.ran.store(true, Ordering::Release);
        // If memory runs out, the kernel must end this process and not the agent.
        let _ = std::fs::write(format!("/proc/{}/oom_score_adj", p.pid), "1000");
        Ok(p)
    }
    async fn load_code(&self, stop: CancellationToken) -> Result<()> {
        let extra = [("CUDA_MODULE_LOADING", "EAGER"), ("CUDA_BINARY_LOADER_THREAD_COUNT", "4")];
        let p = self.spawn(vec!["--list-devices".into()], &extra, stop)?;
        p.exited.await.map_err(|_| Error::msg("process lost"))?
    }
    async fn run_model(&self, stop: CancellationToken) -> Result<()> {
        for f in &self.files {
            f.write().await?;
        }
        let mut launch_args = self.args.clone();
        if let Some(hw) = self.gpu.as_ref().and_then(|g| g.get()) {
            launch_args.ctx = process::cap_ctx_for_limit(launch_args.ctx, self.max_ctx_24gb, hw.tier);
        }
        let mut args = launch_args.to_args();
        // Each number of guesses uses other GPU code. The small model guesses wrong and would stay at
        // the base, so it starts at the maximum. The end of the reply runs the smaller numbers.
        let at = |flag: &str| args.iter().position(|a| a == flag).map(|i| i + 1);
        if let (Some(base), Some(most)) = (at("--spec-draft-n-base"), at("--spec-draft-n-max")) {
            args[base] = args[most].clone();
        }
        let mut p = self.spawn(args, &[], stop.clone())?;
        let base = format!("http://{}:{}", self.args.host, self.args.port);
        let request = async {
            crate::health::wait_healthy(&base, Duration::from_millis(100), stop.clone()).await?;
            let body = serde_json::json!({
                "prompt": (100..100 + PROMPT_TOKENS).collect::<Vec<_>>(),
                "n_predict": 8, "temperature": 0, "cache_prompt": false,
            });
            let r = crate::http::client()
                .post(format!("{base}/completion"))
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| Error::msg(e.to_string()))?;
            // The body ends after the last token, when all code has run.
            let status = r.status();
            r.bytes().await.map_err(|e| Error::msg(e.to_string()))?;
            if status == 200 {
                Ok(())
            } else {
                Err(Error::msg(format!("HTTP {status}")))
            }
        };
        let result = tokio::select! { biased;
            _ = &mut p.exited => return Err(Error::msg("the small server ended early")),
            r = request => r,
        };
        if result.is_ok() {
            // A normal end, as in the measurements: the driver may still have to write its cache.
            let pid = nix::unistd::Pid::from_raw(p.pid as i32);
            let _ = nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM);
            if tokio::time::timeout(EXIT, &mut p.exited).await.is_ok() {
                return if stop.is_cancelled() { Err(Error::Cancelled) } else { Ok(()) };
            }
        }
        // Its GPU memory must be free before the real server starts.
        stop.cancel();
        let _ = p.exited.await;
        result.and(Err(Error::msg("the small server did not end")))
    }
}

/// The flags of the real server, with the small files in `dir`.
pub fn small_server_args(model: &Model, spec: process::Spec, dir: &Path) -> (process::LlamaArgs, Vec<Small>) {
    let files = Small::of(model, dir);
    let path = |i: usize| {
        let file = files.get(i).map(|f| f.path.to_string_lossy().into_owned());
        file.unwrap_or_default()
    };
    let args = process::LlamaArgs {
        alias: "warmup".into(),
        port: PORT,
        ..process::LlamaArgs::of(model, path(0), path(1), spec)
    };
    (args, files)
}

/// All files below `dir`. The cache holds about 60 small files.
fn folder_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => folder_bytes(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

/// Reads the engine library into memory next to the starting server, which never waits for it.
/// The model download can have pushed the library out of memory.
pub fn read_ahead(bin: &Path) {
    let lib = bin.with_file_name("libggml-cuda.so");
    std::thread::spawn(move || {
        if let Ok(mut f) = std::fs::File::open(lib) {
            let _ = std::io::copy(&mut f, &mut std::io::sink());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// The size of a complete cache.
    const FILL: &str = "truncate -s 20M \"$CUDA_CACHE_PATH/code\"";
    /// `body` runs as the engine in a shell. `$CUDA_CACHE_PATH/log` is a good place for its notes.
    fn warmup(dir: &Path, mode: Mode, port: u16, body: &str) -> PodWarmup {
        let bin = dir.join("llama-server");
        std::fs::write(&bin, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let model = icepick_proto::catalog::get("qwen4-q4").unwrap();
        let (mut args, files) = small_server_args(model, process::Spec::MtpNgram, dir);
        args.port = port;
        PodWarmup {
            mode,
            bin,
            args,
            files,
            api_key: "key".into(),
            env: vec![("PATH".into(), "/usr/bin:/bin".into())],
            cache: dir.join("cache"),
            limit: Duration::from_secs(20),
            logs: Arc::new(crate::LogRing::new(50)),
            done: Arc::default(),
            ran: AtomicBool::new(false),
            gpu: None,
            max_ctx_24gb: 0,
            has_pictures: false,
        }
    }
    fn done(w: &PodWarmup) -> bool {
        w.done.load(Ordering::Acquire)
    }
    fn note(w: &PodWarmup) -> String {
        std::fs::read_to_string(w.cache.join("log")).unwrap_or_default()
    }

    #[test]
    fn modes() {
        assert_eq!(Mode::parse("").unwrap(), Mode::Model);
        assert_eq!(Mode::parse("off").unwrap(), Mode::Off);
        assert_eq!(Mode::parse("code").unwrap(), Mode::Code);
        assert!(Mode::parse("on").unwrap_err().contains("off, pages, code, model"));
    }
    #[test]
    fn every_model_has_a_small_one_that_fits_its_flags() {
        for model in icepick_proto::catalog::all() {
            let spec = process::Spec::for_model("", model).unwrap();
            let (args, files) = small_server_args(model, spec, Path::new("/m"));
            assert_eq!(files.len(), 1 + usize::from(model.draft.is_some()));
            for f in &files {
                assert!(f.head.starts_with(b"GGUF"), "{}", f.path.display());
                assert!(f.bytes > f.head.len() as u64 && f.bytes < 4 << 30);
            }
            assert_eq!(Path::new(&args.model_path), files[0].path);
            let draft = args.draft.map(|d| PathBuf::from(d.path));
            assert_eq!(draft.as_ref(), files.get(1).map(|f| &f.path));
        }
    }
    #[tokio::test]
    async fn a_draft_model_warms_up_with_its_own_small_one() {
        let server = small_server().await;
        let dir = tempfile::tempdir().unwrap();
        let body = "stat -c %s \"$2\" > \"$CUDA_CACHE_PATH/log\"; echo \"$ICEPICK_ON $@\" >> \"$CUDA_CACHE_PATH/log\"; \
                    for f in \"$@\"; do case \"$f\" in *draft.gguf) stat -c %s \"$f\" >> \"$CUDA_CACHE_PATH/log\";; esac; done";
        let body = format!("{body}; {FILL}; exec sleep 60");
        let mut w = warmup(dir.path(), Mode::Model, 1, &body);
        let muse = icepick_proto::catalog::get("muse-q4").unwrap();
        let (args, files) = small_server_args(muse, process::Spec::DflashNgram, dir.path());
        (w.args, w.files) = (args, files);
        w.args.port = server.address().port();
        w.env.extend(muse.env.clone());
        w.run(CancellationToken::new()).await;
        assert!(done(&w));
        let text = note(&w);
        let [small, draft] = [&muse.warmup[0], &muse.warmup[1]];
        assert!(
            text.starts_with(&format!("{}\n{} -m ", small.size, muse.env["ICEPICK_ON"])),
            "{text}"
        );
        assert!(text.ends_with(&format!("\n{}\n", draft.size)), "{text}");
        assert!(text.contains("--spec-type draft-dflash2,ngram-mod") && text.contains("/warmup-muse-draft.gguf -ngld 99"));
        assert!(w.files.iter().all(|f| !f.path.exists()));
    }
    #[tokio::test]
    async fn off_and_pages_start_nothing() {
        for mode in [Mode::Off, Mode::Pages] {
            let dir = tempfile::tempdir().unwrap();
            let w = warmup(dir.path(), mode, 1, "echo ran > \"$CUDA_CACHE_PATH/log\"");
            w.run(CancellationToken::new()).await;
            assert!(!done(&w) && !w.cache.exists() && !w.forget());
        }
    }
    #[tokio::test]
    async fn code_loads_everything_into_its_own_cache() {
        let dir = tempfile::tempdir().unwrap();
        let body = "echo \"$1 $CUDA_MODULE_LOADING $CUDA_BINARY_LOADER_THREAD_COUNT $CUDA_CACHE_MAXSIZE $(nice)\" > \"$CUDA_CACHE_PATH/log\"";
        let w = warmup(dir.path(), Mode::Code, 1, &format!("{body}; {FILL}"));
        w.run(CancellationToken::new()).await;
        assert!(done(&w));
        assert_eq!(note(&w), "--list-devices EAGER 4 4294967296 19\n");
        // After a failed load the real server starts without this cache, and only once.
        assert!(w.forget() && !done(&w) && !w.forget());
    }
    #[tokio::test]
    async fn a_failed_or_slow_warmup_is_not_used() {
        let dir = tempfile::tempdir().unwrap();
        let w = warmup(dir.path(), Mode::Code, 1, "exit 3");
        w.run(CancellationToken::new()).await;
        assert!(!done(&w));
        let mut w = warmup(dir.path(), Mode::Code, 1, "exec sleep 60");
        w.limit = Duration::from_millis(100);
        w.run(CancellationToken::new()).await;
        assert!(!done(&w));
        w.bin = dir.path().join("missing");
        w.run(CancellationToken::new()).await;
        assert!(!done(&w));
        // The folder cannot be made. Permissions would not stop root.
        std::fs::write(dir.path().join("file"), "").unwrap();
        w.cache = dir.path().join("file/cache");
        w.run(CancellationToken::new()).await;
        assert!(!done(&w));
    }
    #[tokio::test]
    async fn a_cache_that_the_driver_did_not_write_is_not_used() {
        let dir = tempfile::tempdir().unwrap();
        let body = "echo index > \"$CUDA_CACHE_PATH/log\"";
        let w = warmup(dir.path(), Mode::Code, 1, body);
        w.run(CancellationToken::new()).await;
        assert_eq!(note(&w), "index\n");
        assert!(!done(&w));
    }
    #[tokio::test]
    async fn the_time_limit_waits_for_the_end_of_the_process() {
        let dir = tempfile::tempdir().unwrap();
        let body = "echo $$ > \"$CUDA_CACHE_PATH/log\"; exec sleep 60";
        let mut w = warmup(dir.path(), Mode::Code, 1, body);
        w.limit = Duration::from_millis(500);
        w.run(CancellationToken::new()).await;
        let process = format!("/proc/{}", note(&w).trim());
        assert!(process.len() > 6 && !Path::new(&process).exists());
        assert!(!done(&w) && w.forget());
    }
    #[tokio::test]
    async fn the_kernel_ends_the_warmup_first_when_memory_runs_out() {
        let dir = tempfile::tempdir().unwrap();
        let body = "sleep 0.3; cat /proc/$$/oom_score_adj > \"$CUDA_CACHE_PATH/log\"";
        let w = warmup(dir.path(), Mode::Code, 1, body);
        w.run(CancellationToken::new()).await;
        assert_eq!(note(&w), "1000\n");
    }
    #[tokio::test]
    async fn the_end_of_the_download_stops_the_process() {
        for mode in [Mode::Code, Mode::Model] {
            let dir = tempfile::tempdir().unwrap();
            let body = "echo $$ > \"$CUDA_CACHE_PATH/log\"; exec sleep 60";
            let w = warmup(dir.path(), mode, 1, body);
            let cancel = CancellationToken::new();
            let stop = async {
                while note(&w).is_empty() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                cancel.cancel();
                Instant::now()
            };
            let ((), at) = tokio::join!(w.run(cancel.clone()), stop);
            assert!(at.elapsed() < Duration::from_secs(1));
            assert!(!done(&w) && !Path::new(&w.args.model_path).exists());
            let process = format!("/proc/{}", note(&w).trim());
            assert!(!Path::new(&process).exists(), "still alive: {process}");
        }
    }
    /// Answers like the small server.
    async fn small_server() -> wiremock::MockServer {
        use wiremock::{
            Mock, MockServer, Request, ResponseTemplate,
            matchers::{header, method, path},
        };
        let server = MockServer::start().await;
        Mock::given(path("/health"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/completion"))
            .and(header("authorization", "Bearer key"))
            .and(|r: &Request| {
                let body: serde_json::Value = r.body_json().unwrap();
                body["prompt"].as_array().unwrap().len() == PROMPT_TOKENS as usize
            })
            // the shell needs a moment to set its traps
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(500)))
            .expect(1)
            .mount(&server)
            .await;
        server
    }
    #[tokio::test]
    async fn a_model_server_ends_normally_so_that_the_driver_can_write_its_cache() {
        let server = small_server().await;
        // This one writes its cache only at a normal end.
        let normal = format!("trap '{FILL}; exit 0' TERM; while :; do sleep 0.05; done");
        let dir = tempfile::tempdir().unwrap();
        let w = warmup(dir.path(), Mode::Model, server.address().port(), &normal);
        w.run(CancellationToken::new()).await;
        assert!(done(&w));
    }
    #[tokio::test]
    async fn a_model_server_that_does_not_end_is_killed_and_not_used() {
        let server = small_server().await;
        let stuck = format!("echo $$ > \"$CUDA_CACHE_PATH/log\"; {FILL}; trap '' TERM; while :; do sleep 0.05; done");
        let dir = tempfile::tempdir().unwrap();
        let w = warmup(dir.path(), Mode::Model, server.address().port(), &stuck);
        w.run(CancellationToken::new()).await;
        assert!(!done(&w));
        assert!(!Path::new(&format!("/proc/{}", note(&w).trim())).exists());
    }
    #[tokio::test]
    async fn model_runs_with_the_server_flags_and_leaves_nothing() {
        let server = small_server().await;
        let dir = tempfile::tempdir().unwrap();
        // the size is noted before the request, because the file goes away after it
        let body = "stat -c %s \"$2\" > \"$CUDA_CACHE_PATH/log\"; echo \"$@\" >> \"$CUDA_CACHE_PATH/log\"";
        let body = format!("{body}; {FILL}; exec sleep 60");
        let w = warmup(dir.path(), Mode::Model, server.address().port(), &body);
        w.run(CancellationToken::new()).await;
        assert!(done(&w));
        let text = note(&w);
        assert!(text.starts_with(&format!("{MODEL_BYTES}\n")), "{text}");
        assert!(text.contains("--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU"));
        assert!(text.contains("--spec-draft-n-max 4 --spec-draft-n-base 4 --spec-draft-vocab 81920 --spec-ngram-mod"));
        assert!(!Path::new(&w.args.model_path).exists());
    }
    #[tokio::test]
    async fn warmup_applies_late_detected_24gb_gpu_env_and_ctx_cap() {
        let server = small_server().await;
        let dir = tempfile::tempdir().unwrap();
        let body = format!(
            "echo \"$ICEPICK_ON\" > \"$CUDA_CACHE_PATH/log\"; echo \"$@\" >> \"$CUDA_CACHE_PATH/log\"; {FILL}; exec sleep 60"
        );
        let mut w = warmup(dir.path(), Mode::Model, 1, &body);
        let muse = icepick_proto::catalog::get("muse-q4").unwrap();
        let (mut args, files) = small_server_args(muse, process::Spec::DflashNgram, dir.path());
        args.ctx = 262_144;
        args.port = server.address().port();
        (w.args, w.files) = (args, files);
        w.env.extend(muse.env.clone());
        let detected = Arc::new(OnceLock::new());
        let _ = detected.set(crate::host::parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0").unwrap());
        w.gpu = Some(detected);
        w.max_ctx_24gb = muse.longest_ctx_for_tier(icepick_proto::catalog::VramTier::Gb24);
        w.has_pictures = muse.pictures.is_some();
        w.run(CancellationToken::new()).await;
        assert!(done(&w));
        let text = note(&w);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "fp4-flow,nv-int8,look-i8,pictures-host");
        assert!(lines[1].contains("-c 131072"), "{}", lines[1]);
    }
    #[test]
    fn muse_int4_and_qwen4_q3_select_non_nvfp4_warmup_files() {
        let muse_int4 = icepick_proto::catalog::get("muse-int4").unwrap();
        let (m_args, m_files) = small_server_args(muse_int4, process::Spec::DflashNgram, Path::new("/m"));
        assert_eq!(m_files.len(), 2);
        assert_eq!(m_files[0].path, Path::new("/m/warmup-muse.gguf"));
        assert_eq!(m_files[0].bytes, 1_641_584_480);
        assert_eq!(m_files[1].path, Path::new("/m/warmup-muse-draft.gguf"));
        assert_eq!(m_files[1].bytes, 1_665_075_808);
        assert_eq!(m_args.model_path, "/m/warmup-muse.gguf");
        assert_eq!(m_args.draft.as_ref().unwrap().path, "/m/warmup-muse-draft.gguf");

        let q3 = icepick_proto::catalog::get("qwen4-q3").unwrap();
        let (q_args, q_files) = small_server_args(q3, process::Spec::MtpNgram, Path::new("/m"));
        assert_eq!(q_files.len(), 1);
        assert_eq!(q_files[0].path, Path::new("/m/warmup.gguf"));
        assert_eq!(q_files[0].bytes, MODEL_BYTES);
        assert_eq!(q_args.model_path, "/m/warmup.gguf");
        assert!(q_args.draft.is_none());
    }
    #[tokio::test]
    async fn warmup_applies_late_detected_24gb_ada_caps_for_muse_int4_and_qwen4_q3() {
        let server = small_server().await;
        let dir = tempfile::tempdir().unwrap();
        let body = format!(
            "echo \"${{ICEPICK_ON:-none}}\" > \"$CUDA_CACHE_PATH/log\"; echo \"$@\" >> \"$CUDA_CACHE_PATH/log\"; {FILL}; exec sleep 60"
        );
        let detected = Arc::new(OnceLock::new());
        let _ = detected.set(crate::host::parse_gpu_probe("NVIDIA GeForce RTX 4090, 24564, 8.9").unwrap());

        // muse-int4 on 24 GB Ada: injects pictures-host and caps ctx 262K -> 131K, uses warmup-muse.gguf.
        let mut w_muse = warmup(dir.path(), Mode::Model, 1, &body);
        let muse_int4 = icepick_proto::catalog::get("muse-int4").unwrap();
        let (mut m_args, m_files) = small_server_args(muse_int4, process::Spec::DflashNgram, dir.path());
        m_args.ctx = 262_144;
        m_args.port = server.address().port();
        (w_muse.args, w_muse.files) = (m_args, m_files);
        w_muse.env.extend(muse_int4.env.clone());
        w_muse.gpu = Some(detected.clone());
        w_muse.max_ctx_24gb = muse_int4.longest_ctx_for_tier(icepick_proto::catalog::VramTier::Gb24);
        w_muse.has_pictures = muse_int4.pictures.is_some();
        w_muse.run(CancellationToken::new()).await;
        assert!(done(&w_muse));
        let lines: Vec<String> = note(&w_muse).lines().map(String::from).collect();
        assert_eq!(lines[0], "pictures-host");
        assert!(lines[1].contains("warmup-muse.gguf"), "{}", lines[1]);
        assert!(lines[1].contains("-c 131072"), "{}", lines[1]);

        // qwen4-q3 on 24 GB Ada: keeps 65,536 ctx and row-groups,pictures-host, loses experts-i8.
        let server2 = small_server().await;
        let dir2 = tempfile::tempdir().unwrap();
        let mut w_q3 = warmup(dir2.path(), Mode::Model, 1, &body);
        let q3 = icepick_proto::catalog::get("qwen4-q3").unwrap();
        let (mut q_args, q_files) = small_server_args(q3, process::Spec::MtpNgram, dir2.path());
        q_args.ctx = 65_536;
        q_args.port = server2.address().port();
        (w_q3.args, w_q3.files) = (q_args, q_files);
        w_q3.env.extend(q3.env.clone());
        w_q3.gpu = Some(detected);
        w_q3.max_ctx_24gb = q3.longest_ctx_for_tier(icepick_proto::catalog::VramTier::Gb24);
        w_q3.has_pictures = q3.pictures.is_some();
        w_q3.run(CancellationToken::new()).await;
        assert!(done(&w_q3));
        let lines2: Vec<String> = note(&w_q3).lines().map(String::from).collect();
        assert_eq!(lines2[0], "row-groups,pictures-host");
        assert!(lines2[1].contains("warmup.gguf"), "{}", lines2[1]);
        assert!(lines2[1].contains("-c 65536"), "{}", lines2[1]);
    }
}
