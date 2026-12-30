use crate::{
    Error, LogSource, Result,
    download::{Shard, ShardPool, download_parallel_inner},
    process::{self, LlamaArgs},
    runner::*,
    source::{ChunkSource, HttpSource, Source, redact_url},
    warmup::{self, PodWarmup},
};
use async_trait::async_trait;
use icepick_proto::{DownloadProgress, GoTime, Timings, catalog};
use std::{
    future::Future,
    path::PathBuf,
    sync::{
        Arc, LazyLock, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering},
    },
    time::Duration,
};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

pub const LLAMA_BIN: &str = "/app/llama-server";
pub const CUDA_LD_PATH: &str = "/app:/usr/local/cuda/lib64";
pub const MODEL_DIR: &str = "/models";
pub const SLOW_CHECK_AFTER: Duration = Duration::from_secs(20);
/// The slow check judges the rate over this window, so a link still ramping up is not penalised.
const SLOW_WINDOW: Duration = Duration::from_secs(5);
pub const SSH_MAX_CONNS: usize = 8;
pub const BIN_DIR: &str = "/icepick/bin";
pub const RELEASE_JSON: &str = "/icepick/release.json";
pub const WARM_CACHE: &str = "/icepick/cuda-cache";
/// What the engine said in this time before its end belongs to the end.
const LAST_WORDS: Duration = Duration::from_secs(5);

pub fn free_mib(text: &str) -> Option<i64> {
    static RE: LazyLock<regex_lite::Regex> =
        LazyLock::new(|| regex_lite::Regex::new(r"CUDA0: .*\((\d+) MiB, (\d+) MiB free\)").unwrap());
    RE.captures(text)?.get(2)?.as_str().parse().ok()
}
pub struct GpuCheckCfg {
    pub llama_bin: PathBuf,
    pub model_id: String,
    pub min_free_mib: i64,
    pub give_up_after: Duration,
    pub retry_every: Duration,
    pub try_timeout: Duration,
    pub env: Vec<(String, String)>,
    pub logs: LogSource,
    /// Optional path to `nvidia-smi` for GPU architecture and VRAM tier probing.
    pub nvidia_smi: Option<PathBuf>,
    /// Model entry for GPU compatibility validation and tier-adjusted `min_free_mib`.
    pub model: Option<catalog::Model>,
    /// Speculative decoding mode (used to include draft VRAM overhead in tier check).
    pub spec: process::Spec,
    /// Shared slot populated with detected GPU hardware for `PodWarmup`, `PodLlama`, and `Collector`.
    pub detected_gpu: Option<Arc<OnceLock<crate::host::GpuHardware>>>,
}
impl GpuCheckCfg {
    pub fn pod(model: &catalog::Model, spec: process::Spec, env: Vec<(String, String)>, logs: LogSource) -> Self {
        Self::pod_for_tier(model, spec, catalog::VramTier::Gb32Plus, env, logs)
    }
    pub fn pod_for_tier(
        model: &catalog::Model,
        spec: process::Spec,
        tier: catalog::VramTier,
        env: Vec<(String, String)>,
        logs: LogSource,
    ) -> Self {
        Self {
            llama_bin: LLAMA_BIN.into(),
            model_id: model.id.clone(),
            min_free_mib: model.required_vram_mib_for_tier(tier, spec.extra_vram_mib(model)),
            give_up_after: Duration::from_secs(180),
            retry_every: Duration::from_secs(10),
            try_timeout: Duration::from_secs(60),
            env,
            logs,
            nvidia_smi: Some(PathBuf::from("nvidia-smi")),
            model: Some(model.clone()),
            spec,
            detected_gpu: None,
        }
    }
}
pub struct PodGpuCheck(pub GpuCheckCfg);
#[async_trait]
impl GpuCheck for PodGpuCheck {
    async fn check(&self, cancel: CancellationToken) -> Result<()> {
        let cfg = &self.0;
        let start = Instant::now();
        let mut probed = cfg.detected_gpu.as_ref().and_then(|slot| slot.get().cloned());
        for attempt in 1.. {
            if probed.is_none()
                && let Some(smi) = &cfg.nvidia_smi
            {
                let probe = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(Error::Cancelled),
                    res = crate::host::probe_gpu_if_present(smi) => res,
                };
                if let Some(hw) = probe? {
                    tracing::info!(
                        service = "icepick-agent",
                        gpu = %hw.name,
                        vram_total_mib = hw.vram_total_mib,
                        compute_cap = hw.compute_cap.map(|c| c.to_string()),
                        arch = hw.arch.map(catalog::GpuArch::as_str),
                        tier = hw.tier.as_str(),
                        "gpu hardware probed"
                    );
                    if let Some(model) = &cfg.model {
                        model
                            .check_gpu_compat(hw.arch, hw.tier, hw.vram_total_mib, cfg.spec.extra_vram_mib(model))
                            .map_err(Error::msg)?;
                    }
                    if let Some(slot) = &cfg.detected_gpu {
                        let _ = slot.set(hw.clone());
                    }
                    probed = Some(hw);
                }
            }
            let mut command = tokio::process::Command::new(&cfg.llama_bin);
            command
                .arg("--list-devices")
                .env_clear()
                .envs(cfg.env.iter().cloned())
                .env("LD_LIBRARY_PATH", CUDA_LD_PATH)
                .kill_on_drop(true);
            let output = tokio::select! {biased;_=cancel.cancelled()=>return Err(Error::Cancelled),out=tokio::time::timeout(cfg.try_timeout,command.output())=>out};
            let text = match output {
                Ok(Ok(o)) => String::from_utf8_lossy(&[o.stdout, o.stderr].concat()).into_owned(),
                Ok(Err(e)) => e.to_string(),
                Err(_) => "CUDA check timed out".into(),
            };
            // Our engine has code for one GPU generation and exits on any other. Retrying cannot help.
            if let Some(line) = text.lines().find(|l| l.starts_with("unsupported GPU:")) {
                return Err(Error::msg(line));
            }
            if text.contains("CUDA0:") {
                for line in text.lines() {
                    cfg.logs.write(format!("[gpu-check] {line}\n").as_bytes());
                    println!("[gpu-check] {line}");
                }
                let min_free_mib = match (&probed, &cfg.model) {
                    (Some(hw), Some(model)) => model.required_vram_mib_for_tier(hw.tier, cfg.spec.extra_vram_mib(model)),
                    _ => cfg.min_free_mib,
                };
                let free = free_mib(&text).unwrap_or(0);
                if free < min_free_mib {
                    return Err(Error::msg(format!(
                        "only {free} MiB VRAM free, {} needs {min_free_mib} MiB",
                        cfg.model_id
                    )));
                }
                tracing::info!(
                    service = "icepick-agent",
                    attempt,
                    after_s = start.elapsed().as_secs_f64(),
                    free_mib = free,
                    "gpu check ok"
                );
                return Ok(());
            }
            tracing::warn!(service="icepick-agent", attempt,out=%process::last_line(&text),"gpu check failed, retrying");
            if start.elapsed() > cfg.give_up_after {
                return Err(Error::msg(format!(
                    "llama-server sees no CUDA device after {attempt} tries / {:.0}s: {}",
                    start.elapsed().as_secs_f64(),
                    process::last_line(&text)
                )));
            }
            tokio::select! {biased;_=cancel.cancelled()=>return Err(Error::Cancelled),_=tokio::time::sleep(cfg.retry_every)=>{}}
        }
        unreachable!()
    }
}
pub struct SlowGate {
    after: Duration,
    floor: f64,
    source: String,
    sample: Option<(Duration, i64)>,
    checked: bool,
}
impl SlowGate {
    pub fn new(after: Duration, floor_mbps: f64, redacted_src: String) -> Self {
        Self {
            after,
            floor: floor_mbps,
            source: redacted_src,
            sample: None,
            checked: false,
        }
    }
    pub fn observe(&mut self, elapsed: Duration, bytes: i64) -> Option<String> {
        if self.checked {
            return None;
        }
        if elapsed <= self.after {
            if self.sample.is_none() && elapsed >= self.after.saturating_sub(SLOW_WINDOW) {
                self.sample = Some((elapsed, bytes));
            }
            return None;
        }
        self.checked = true;
        let (from, base) = self.sample.unwrap_or_default();
        let mbps = (bytes - base) as f64 / (elapsed - from).as_secs_f64().max(1e-9) / 1e6;
        (mbps < self.floor).then(|| {
            format!(
                "host: download too slow: {mbps:.1} MB/s after {:.0}s from {} (min {:.0})",
                elapsed.as_secs_f64(),
                self.source,
                self.floor
            )
        })
    }
}
pub async fn download_any<F, Fut>(
    cancel: &CancellationToken,
    urls: &[String],
    try_one: F,
    on_switch: impl Fn(&Error, &str),
) -> Result<()>
where
    F: Fn(usize, String) -> Fut,
    Fut: Future<Output = Result<()>>,
{
    for (i, url) in urls.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        match try_one(i, url.clone()).await {
            Ok(()) => return Ok(()),
            Err(e) => {
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                if i + 1 == urls.len() {
                    return Err(e);
                }
                on_switch(&e, &urls[i + 1]);
            }
        }
    }
    Ok(())
}
pub type MakeSource = Arc<dyn Fn(&str) -> Result<Arc<dyn Source>> + Send + Sync>;
/// `ranges` is read with HTTP range requests; any other URL is a chunk-object prefix.
pub fn chunks_or_ranges(ranges: String, size: i64) -> MakeSource {
    Arc::new(move |url| {
        Ok(if url == ranges {
            Arc::new(HttpSource::http1(url)) as Arc<dyn Source>
        } else {
            Arc::new(ChunkSource::new(url, size))
        })
    })
}
pub struct ModelDownload {
    pub urls: Vec<String>,
    pub dst: PathBuf,
    pub size: i64,
    pub sha: String,
    pub chunk_sha: Vec<String>,
    pub conns: usize,
    pub min_mbps: f64,
    pub slow_check_after: Duration,
    pub make_source: MakeSource,
}
impl ModelDownload {
    pub fn conns_for(&self, url: &str) -> usize {
        if url.starts_with("ssh://") {
            self.conns.min(SSH_MAX_CONNS)
        } else {
            self.conns
        }
    }
}
#[async_trait]
impl Download for ModelDownload {
    async fn run(&self, cancel: CancellationToken, on_progress: &(dyn Fn(DownloadProgress) + Sync)) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if let Some(parent) = self.dst.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        download_any(
            &cancel,
            &self.urls,
            |i, url| {
                let cancel = &cancel;
                async move {
                    let source = (self.make_source)(&url)?;
                    let child = cancel.child_token();
                    let _guard = child.clone().drop_guard();
                    let start = Instant::now();
                    let gate = Mutex::new(SlowGate::new(self.slow_check_after, self.min_mbps, redact_url(&url)));
                    let cause = Mutex::new(None);
                    // Restarted chunks lower the net count; the gate judges bytes actually received.
                    // Single-stream downloads leave `received` at zero, so the larger count wins.
                    let received = Arc::new(AtomicI64::new(0));
                    let progress = |mut dp: DownloadProgress| {
                        if i > 0 {
                            dp.source = redact_url(&url);
                        }
                        let bytes = dp.bytes.max(received.load(Ordering::Relaxed));
                        on_progress(dp);
                        if let Some(error) = gate.lock().unwrap().observe(start.elapsed(), bytes) {
                            *cause.lock().unwrap() = Some(error);
                            child.cancel();
                        }
                    };
                    let result = crate::download::download_parallel_counted(
                        child.clone(),
                        source.as_ref(),
                        &self.dst,
                        self.size,
                        &self.sha,
                        &self.chunk_sha,
                        self.conns_for(&url),
                        received.clone(),
                        Some(&progress),
                    )
                    .await;
                    if cancel.is_cancelled() {
                        return Err(Error::Cancelled);
                    }
                    if let Some(error) = cause.into_inner().unwrap() {
                        return Err(Error::msg(error));
                    }
                    result
                }
            },
            |error, next| {
                tracing::warn!(service="icepick-agent", error=%error, next=%redact_url(next), "source failed, switching");
            },
        )
        .await
    }
}
pub struct FileDownload {
    pub urls: Vec<String>,
    pub dst: PathBuf,
    pub size: i64,
    pub sha: String,
    pub chunk_sha: Vec<String>,
    pub make_source: MakeSource,
}

pub struct MultiFileDownload {
    pub files: Vec<FileDownload>,
    pub conns: usize,
    pub min_mbps: f64,
    pub slow_check_after: Duration,
}

impl MultiFileDownload {
    pub fn conns_for(&self, url: &str) -> usize {
        if url.starts_with("ssh://") {
            self.conns.min(SSH_MAX_CONNS)
        } else {
            self.conns
        }
    }
}

#[async_trait]
impl Download for MultiFileDownload {
    async fn run(&self, cancel: CancellationToken, on_progress: &(dyn Fn(DownloadProgress) + Sync)) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let total_bytes: i64 = self.files.iter().map(|f| f.size).sum();
        let overall_start = Instant::now();
        let last_source = Mutex::new(String::new());
        let mut deferred_verify: Vec<(&FileDownload, PathBuf)> = Vec::new();
        let mut staged: Vec<(PathBuf, &PathBuf)> = Vec::new();
        let shard_bytes: Vec<AtomicI64> = self.files.iter().map(|_| AtomicI64::new(0)).collect();
        let active_shards = AtomicUsize::new(self.files.len());
        let run_result: Result<f64> = async {
            for f in &self.files {
                if let Some(parent) = f.dst.parent() {
                    tokio::fs::create_dir_all(parent).await?;
                }
                let part = PathBuf::from(format!("{}.part", f.dst.display()));
                staged.push((part.clone(), &f.dst));
                let verify_inline = f.urls.len() > 1 && f.chunk_sha.is_empty();
                if f.chunk_sha.is_empty() && !verify_inline {
                    deferred_verify.push((f, part));
                }
            }
            let shared_cancel = cancel.child_token();
            let _cancel_guard = shared_cancel.clone().drop_guard();
            let max = self.files.iter().flat_map(|f| &f.urls)
                .map(|url| self.conns_for(url)).max().unwrap_or(1);
            let pool = ShardPool::new(max, self.files.len());
            let ssh = tokio::sync::Semaphore::new(SSH_MAX_CONNS);
            let futs = self.files.iter().enumerate().map(|(idx, f)| {
                let (pool, ssh) = (&pool, &ssh);
                let part = &staged[idx].0;
                let shared_cancel = &shared_cancel;
                let cancel = &cancel;
                let shard_bytes = &shard_bytes;
                let active_shards = &active_shards;
                let last_source = &last_source;
                let verify_inline = f.urls.len() > 1 && f.chunk_sha.is_empty();
                async move {
                    struct ActiveGuard<'a>(&'a AtomicUsize);
                    impl Drop for ActiveGuard<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    let _active = ActiveGuard(active_shards);
                    download_any(
                        shared_cancel,
                        &f.urls,
                        |i, url| async move {
                            shard_bytes[idx].store(0, Ordering::Relaxed);
                            let source = (f.make_source)(&url)?;
                            let child = shared_cancel.child_token();
                            let _guard = child.clone().drop_guard();
                            let start = Instant::now();
                            let redacted = redact_url(&url);
                            let floor = if self.min_mbps > 0.0 {
                                self.min_mbps
                                    / active_shards.load(Ordering::Relaxed).max(1) as f64
                            } else {
                                0.0
                            };
                            let gate = Mutex::new(SlowGate::new(
                                self.slow_check_after,
                                floor,
                                redacted.clone(),
                            ));
                            let cause = Mutex::new(None);
                            let received = Arc::new(AtomicI64::new(0));
                            let progress = |mut dp: DownloadProgress| {
                                if i > 0 {
                                    dp.source = redacted.clone();
                                    *last_source.lock().unwrap() = redacted.clone();
                                }
                                let bytes = dp.bytes.max(received.load(Ordering::Relaxed));
                                if !dp.verifying {
                                    shard_bytes[idx]
                                        .store(dp.bytes.clamp(0, f.size), Ordering::Relaxed);
                                }
                                let agg_bytes = shard_bytes
                                    .iter()
                                    .map(|b| b.load(Ordering::Relaxed))
                                    .sum::<i64>()
                                    .min(total_bytes);
                                let mut reported = dp;
                                reported.bytes = agg_bytes;
                                reported.total = total_bytes;
                                if !reported.verifying {
                                    reported.mbps = agg_bytes as f64
                                        / overall_start.elapsed().as_secs_f64().max(1e-9)
                                        / 1e6;
                                }
                                // Reserve the final bytes==total completion event until every shard is done.
                                if reported.bytes == total_bytes && !reported.verifying {
                                    reported.bytes = total_bytes.saturating_sub(1);
                                }
                                on_progress(reported.clone());
                                if !reported.verifying
                                    && let Some(error) =
                                        gate.lock().unwrap().observe(start.elapsed(), bytes)
                                {
                                    *cause.lock().unwrap() = Some(error);
                                    child.cancel();
                                }
                            };
                            let shard = Shard {
                                pool,
                                index: idx,
                                transport: url.starts_with("ssh://").then_some(ssh),
                            };
                            let result = download_parallel_inner(
                                child.clone(),
                                source.as_ref(),
                                part,
                                f.size,
                                &f.sha,
                                &f.chunk_sha,
                                self.conns_for(&url),
                                received.clone(),
                                verify_inline,
                                Some(&progress),
                                Some(shard),
                            ).await;
                            if cancel.is_cancelled() {
                                return Err(Error::Cancelled);
                            }
                            if let Some(error) = cause.into_inner().unwrap() {
                                return Err(Error::msg(error));
                            }
                            result
                        },
                        |error, next| {
                            tracing::warn!(service="icepick-agent", error=%error, next=%redact_url(next), "source failed, switching");
                        },
                    )
                    .await?;
                    pool.finish(idx);
                    shard_bytes[idx].store(f.size, Ordering::Relaxed);
                    Ok::<(), Error>(())
                }
            });
            futures_util::future::try_join_all(futs).await?;
            let download_mbps =
                total_bytes as f64 / overall_start.elapsed().as_secs_f64().max(1e-9) / 1e6;
            if !deferred_verify.is_empty() {
                let verify_total: i64 = deferred_verify.iter().map(|(f, _)| f.size).sum();
                let mut verified_base: i64 = 0;
                for (f, part) in &deferred_verify {
                    let base = verified_base;
                    let progress = |mut dp: DownloadProgress| {
                        dp.bytes = (base + dp.bytes).min(verify_total);
                        dp.total = verify_total;
                        on_progress(dp);
                    };
                    let got = crate::download::hash_file(
                        cancel.clone(),
                        part,
                        f.size,
                        Some(&progress),
                    )
                    .await?;
                    if got != f.sha {
                        return Err(Error::msg(format!(
                            "download {}: sha256 {got}, want {}",
                            f.dst.display(),
                            f.sha
                        )));
                    }
                    verified_base += f.size;
                }
            }
            for (part, dst) in &staged {
                tokio::fs::rename(part, dst).await?;
            }
            Ok(download_mbps)
        }
        .await;
        let download_mbps = match run_result {
            Ok(mbps) => mbps,
            Err(e) => {
                for (part, _) in &staged {
                    let _ = tokio::fs::remove_file(part).await;
                }
                return Err(e);
            }
        };
        on_progress(DownloadProgress {
            bytes: total_bytes,
            total: total_bytes,
            mbps: download_mbps,
            verifying: false,
            source: last_source.into_inner().unwrap(),
            routes: None,
        });
        Ok(())
    }
}

pub fn tunnel_env(clean: &[(String, String)], token: &str) -> Vec<(String, String)> {
    let mut env = clean.to_vec();
    env.push(("TUNNEL_TOKEN".into(), token.into()));
    env
}
pub fn llama_env(clean: &[(String, String)], api_key: &str) -> Vec<(String, String)> {
    let mut env = clean.to_vec();
    env.push(("LD_LIBRARY_PATH".into(), CUDA_LD_PATH.into()));
    env.push(("LLAMA_API_KEY".into(), api_key.into()));
    env
}
/// The environment of this container, then what the catalog says about the model.
fn model_env(clean: &[(String, String)], model: &catalog::Model) -> Vec<(String, String)> {
    let mut env = clean.to_vec();
    let set = |key: &str| clean.iter().any(|(k, _)| k == key);
    env.extend(model.env.clone().into_iter().filter(|(k, _)| !set(k)));
    env
}
/// Prepared engine settings for the detected GPU (compat-checked, `ICEPICK_ON` prepared,
/// context-capped, and VRAM requirement adjusted for `pictures-host`).
pub struct PreparedEngine {
    pub ctx: i64,
    pub tier: catalog::VramTier,
    pub min_free_mib: i64,
    pub engine_env: Vec<(String, String)>,
    pub server_args: LlamaArgs,
    pub warmup_args: LlamaArgs,
    pub warmup_files: Vec<warmup::Small>,
}
pub fn prepare_engine_for_gpu(
    model: &catalog::Model,
    cfg: &crate::config::AgentConfig,
    clean: &[(String, String)],
    engram_ram_resident: bool,
    gpu: Option<&crate::host::GpuHardware>,
) -> Result<PreparedEngine> {
    let raw_env = model_env(clean, model);
    let (ctx, tier, engine_env) = if let Some(hw) = gpu {
        model
            .check_gpu_compat(hw.arch, hw.tier, hw.vram_total_mib, cfg.spec.extra_vram_mib(model))
            .map_err(Error::msg)?;
        let capped = process::cap_ctx_for_gpu(model, cfg.ctx, hw.tier);
        if capped < cfg.ctx {
            tracing::warn!(
                service = "icepick-agent",
                model = %model.id,
                requested_ctx = cfg.ctx,
                capped_ctx = capped,
                tier = hw.tier.as_str(),
                "clamping context length for GPU VRAM tier"
            );
        }
        let env = process::prepare_engine_env(&raw_env, hw.arch, hw.tier, model.pictures.is_some());
        (capped, hw.tier, env)
    } else {
        (cfg.ctx, catalog::VramTier::Gb32Plus, raw_env)
    };
    let min_free_mib = model.required_vram_mib_for_tier(tier, cfg.spec.extra_vram_mib(model));
    let mut server = server_args(model, cfg, engram_ram_resident);
    server.ctx = ctx;
    let (mut warmup_a, warmup_files) = warmup_args(model, cfg);
    warmup_a.ctx = ctx;
    Ok(PreparedEngine {
        ctx,
        tier,
        min_free_mib,
        engine_env,
        server_args: server,
        warmup_args: warmup_a,
        warmup_files,
    })
}
fn server_args(model: &catalog::Model, cfg: &crate::config::AgentConfig, engram_ram_resident: bool) -> LlamaArgs {
    let path = |file: &str| format!("{MODEL_DIR}/{file}");
    let draft = model.draft.as_ref().map(|d| path(&d.file));
    let pictures = model.pictures.as_ref();
    LlamaArgs {
        ctx: cfg.ctx,
        pictures: pictures.map(|p| (path(&p.file), p.args.clone())),
        reasoning: cfg.reasoning,
        engram_ram_resident,
        ..LlamaArgs::of(model, path(&model.file), draft.unwrap_or_default(), cfg.spec)
    }
}
fn warmup_args(model: &catalog::Model, cfg: &crate::config::AgentConfig) -> (LlamaArgs, Vec<warmup::Small>) {
    let (args, files) = warmup::small_server_args(model, cfg.spec, MODEL_DIR.as_ref());
    let args = LlamaArgs {
        ctx: cfg.ctx,
        reasoning: cfg.reasoning,
        ..args
    };
    (args, files)
}
pub struct PodTunnel {
    pub bin: PathBuf,
    pub url: String,
    pub token: String,
    pub env: Vec<(String, String)>,
    pub logs: LogSource,
}
#[async_trait]
impl Tunnel for PodTunnel {
    async fn start(&self, boot: CancellationToken, life: CancellationToken) -> Result<Exit> {
        tokio::select! {biased;_=boot.cancelled()=>return Err(Error::Cancelled),result=async {
            if self.url.is_empty() {
                let meta = tokio::fs::symlink_metadata(&self.bin).await?;
                if !meta.is_file() {
                    return Err(Error::msg("Docker image tunnel binary is not a regular file"));
                }
                Ok(())
            } else {
                if let Some(parent)=self.bin.parent(){tokio::fs::create_dir_all(parent).await?;}
                crate::fetch::fetch_file(&self.url,&self.bin,0o755,-1,"").await
            }
        }=>result?}
        if boot.is_cancelled() || life.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(process::start_process(
            &self.bin,
            &["tunnel".into(), "--no-autoupdate".into(), "run".into()],
            &tunnel_env(&self.env, &self.token),
            self.logs.clone(),
            Some("cloudflared"),
            life,
        )?
        .exited)
    }
}
pub struct PodLlama {
    pub bin: PathBuf,
    pub args: LlamaArgs,
    pub api_key: String,
    pub env: Vec<(String, String)>,
    pub logs: LogSource,
    pub life: CancellationToken,
    /// Ends the engine that was started last.
    pub now: Mutex<CancellationToken>,
    pub health_base: String,
    pub poll: Duration,
    /// The compute cache of a finished warm-up.
    pub warm_cache: (PathBuf, Arc<AtomicBool>),
    pub read_ahead: bool,
    /// Model files whose Linux page cache is dropped once the engine is healthy,
    /// keeping host RAM free for the KV/chat store on 56 GB rentals.
    pub release_cache: Vec<PathBuf>,
    /// Detected GPU hardware, populated once GPU probe completes so `ICEPICK_ON` and `ctx` match the card.
    pub gpu: Option<Arc<OnceLock<crate::host::GpuHardware>>>,
    /// Safe context ceiling for 24 GB cards (`0` falls back to `MAX_CTX_24GB`).
    pub max_ctx_24gb: i64,
    /// Whether the model has a vision projector (`pictures`) so `pictures-host` is injected on 24 GB cards.
    pub has_pictures: bool,
}
/// Files whose Linux page cache is no longer needed once llama-server has loaded them.
/// On < 48 GB hosts where Qwen uses file-backed mmap for Engram, keep the page cache intact.
pub(crate) fn cache_files_to_release(model: &catalog::Model, dir: &std::path::Path, engram_ram_resident: bool) -> Vec<PathBuf> {
    if model.engram_offload && !engram_ram_resident {
        return Vec::new();
    }
    model.files().into_iter().map(|f| dir.join(f.file)).collect()
}
pub(crate) fn release_file_cache(paths: &[PathBuf]) -> usize {
    let mut released = 0usize;
    for path in paths {
        let Ok(file) = std::fs::File::open(path) else {
            continue;
        };
        let _ = file.sync_data();
        match nix::fcntl::posix_fadvise(&file, 0, 0, nix::fcntl::PosixFadviseAdvice::POSIX_FADV_DONTNEED) {
            Ok(()) => released += 1,
            Err(e) => tracing::warn!(
                service = "icepick-agent",
                path = %path.display(),
                error = %e,
                "failed to drop model file cache"
            ),
        }
    }
    if released > 0 {
        tracing::info!(service = "icepick-agent", files = released, "dropped model file page cache");
    }
    released
}
#[async_trait]
impl Llama for PodLlama {
    async fn start(&self) -> Result<Exit> {
        if self.life.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let base_env = if let Some(hw) = self.gpu.as_ref().and_then(|g| g.get()) {
            process::prepare_engine_env(&self.env, hw.arch, hw.tier, self.has_pictures)
        } else {
            self.env.clone()
        };
        let mut env = llama_env(&base_env, &self.api_key);
        if self.warm_cache.1.load(Ordering::Acquire) {
            env.extend(warmup::cache_env(&self.warm_cache.0));
        }
        if self.read_ahead {
            warmup::read_ahead(&self.bin);
        }
        let mut launch_args = self.args.clone();
        if let Some(hw) = self.gpu.as_ref().and_then(|g| g.get()) {
            launch_args.ctx = process::cap_ctx_for_limit(launch_args.ctx, self.max_ctx_24gb, hw.tier);
        }
        let kill = self.life.child_token();
        *self.now.lock().unwrap() = kill.clone();
        Ok(process::start_process(
            &self.bin,
            &launch_args.to_args(),
            &env,
            self.logs.clone(),
            Some("llama"),
            kill,
        )?
        .exited)
    }
    async fn wait_healthy(&self, cancel: CancellationToken) -> Result<()> {
        crate::health::wait_healthy(&self.health_base, self.poll, cancel).await?;
        if !self.release_cache.is_empty() {
            let paths = self.release_cache.clone();
            let _ = tokio::task::spawn_blocking(move || release_file_cache(&paths)).await;
        }
        Ok(())
    }
    fn kill(&self) {
        self.now.lock().unwrap().cancel();
    }
    fn last_words(&self) -> String {
        let lines = self.logs.recent(LAST_WORDS);
        let its = lines.iter().filter_map(|l| l.strip_prefix("[llama] "));
        let last = process::last_line(&its.collect::<Vec<_>>().join("\n"));
        last.chars().take(300).collect()
    }
}
pub fn boot_timings(get: &dyn Fn(&str) -> Option<String>) -> Timings {
    let ts = |key| {
        get(key)
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
    };
    let (t0, apt, zip) = (ts("ICEPICK_T_BOOT0"), ts("ICEPICK_T_APT"), ts("ICEPICK_T_ZIP"));
    let mut t = Timings::default();
    if t0 > 0.0 {
        t.container_started_at = GoTime::from_utc(chrono::DateTime::from_timestamp_nanos((t0 * 1e9) as i64));
        if apt > t0 {
            t.bootstrap_apt_s = apt - t0;
        }
        if zip > apt && apt > 0.0 {
            t.bootstrap_zip_s = zip - apt;
        }
    }
    t
}

// The subscriber writes one formatted event at a time to both destinations.
#[derive(Clone)]
struct LogWriter(LogSource);
impl std::io::Write for LogWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        std::io::stdout().lock().write_all(bytes)?;
        self.0.write(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        std::io::stdout().flush()
    }
}
pub fn init_logging(logs: LogSource) {
    let writer = LogWriter(logs);
    let _ = tracing_subscriber::fmt()
        .json()
        .flatten_event(true)
        .with_target(false)
        .with_current_span(false)
        .with_span_list(false)
        .with_writer(move || writer.clone())
        .try_init();
}
/// Hugging Face, and more routes when private regions or a chunk store are configured. A model without
/// checksums for its parts takes the single-source path. Also returns the name of the first source.
fn model_download(model: &catalog::Model, cfg: &crate::config::AgentConfig) -> (Arc<dyn Download>, String) {
    let base = model.store(crate::config::chunk_store(&cfg.model_base_url));
    let pinned = model.files().iter().all(|f| !f.chunk_sha.is_empty());
    if pinned {
        let dir = std::path::Path::new(MODEL_DIR);
        let plan = crate::routed::Plan::new(model, dir, cfg.regions.clone(), base, &cfg.location);
        let start = plan.start.clone().unwrap_or_default();
        let download = crate::routed::RoutedDownload {
            plan,
            conns: cfg.dl_conns,
            min_mbps: cfg.min_mbps as f64,
            slow_check_after: SLOW_CHECK_AFTER,
            policy: crate::routes::Policy::default(),
        };
        return (Arc::new(download), start);
    }
    let files = single_source_files(model, base);
    let first = redact_url(&files[0].urls[0]);
    let download = MultiFileDownload {
        files,
        conns: cfg.dl_conns,
        min_mbps: cfg.min_mbps as f64,
        slow_check_after: SLOW_CHECK_AFTER,
    };
    (Arc::new(download), first)
}
/// A chunk store first, if there is one, then Hugging Face, if the files are there.
fn single_source_files(model: &catalog::Model, base: Option<&str>) -> Vec<FileDownload> {
    let base = model.store(base);
    model
        .files()
        .into_iter()
        .map(|f| {
            let hf = model.hf_url(&f.file);
            let urls = match base {
                Some(base) if model.repo.is_empty() => vec![f.url(base)],
                Some(base) if !f.chunk_sha.is_empty() => vec![f.url(base), hf.clone()],
                _ => vec![hf.clone()],
            };
            FileDownload {
                urls,
                dst: PathBuf::from(MODEL_DIR).join(&f.file),
                size: f.size,
                sha: f.sha256,
                chunk_sha: f.chunk_sha,
                make_source: chunks_or_ranges(hf, f.size),
            }
        })
        .collect()
}
pub async fn run(get: &(dyn Fn(&str) -> Option<String> + Sync), logs: LogSource) -> Result<()> {
    use crate::{
        config::AgentConfig,
        metrics::Collector,
        selfkill::{RetryKiller, self_api},
    };
    let cfg = AgentConfig::from_vars(get)?;
    let model = catalog::get(&cfg.model).map_err(|e| Error::msg(e.to_string()))?.clone();
    let version = tokio::fs::read(RELEASE_JSON)
        .await
        .unwrap_or_else(|_| br#"{"version":"unknown"}"#.to_vec());
    let effective_ram = process::effective_ram_bytes();
    let engram_ram_resident = model.engram_offload && process::engram_ram_resident_for(effective_ram);
    let detected_gpu = Arc::new(OnceLock::new());
    if let Some(hw) = crate::host::probe_gpu_if_present(std::path::Path::new("nvidia-smi")).await? {
        let _ = detected_gpu.set(hw);
    }
    let clean = process::clean_env();
    let prepared = prepare_engine_for_gpu(&model, &cfg, &clean, engram_ram_resident, detected_gpu.get())?;
    let max_ctx_24gb = model.longest_ctx_for_tier(catalog::VramTier::Gb24);
    let has_pictures = model.pictures.is_some();
    tracing::info!(
        service = "icepick-agent",
        model = %model.file,
        ctx = prepared.ctx,
        spec = cfg.spec.as_str(),
        reasoning = cfg.reasoning.as_str(),
        gpu_arch = detected_gpu.get().and_then(|g| g.arch).map(catalog::GpuArch::as_str),
        gpu_tier = detected_gpu.get().map(|g| g.tier.as_str()),
        compute_cap = detected_gpu
            .get()
            .and_then(|g| g.compute_cap)
            .map(|c| c.to_string()),
        effective_ram_gib = effective_ram.map(|b| b as f64 / (1024.0 * 1024.0 * 1024.0)),
        engram_ram_resident,
        expires_at = %cfg.expires_at,
        "start"
    );
    let life = CancellationToken::new();
    let _guard = life.clone().drop_guard();
    let api = self_api(
        &cfg.provider,
        &cfg.runpod_pod_id,
        &cfg.runpod_api_key,
        &cfg.vast_id,
        &cfg.vast_api_key,
    )
    .ok_or_else(|| Error::msg("invalid provider instance credentials"))?;
    let (download, initial_source) = model_download(&model, &cfg);
    let warm = Arc::new(AtomicBool::new(false));
    let mut gpu_check_cfg = GpuCheckCfg::pod_for_tier(&model, cfg.spec, prepared.tier, clean.clone(), logs.clone());
    gpu_check_cfg.detected_gpu = Some(detected_gpu.clone());
    let d = Deps {
        tunnel: if cfg.connection == "ssh" {
            Arc::new(PrivateConnection)
        } else {
            Arc::new(PodTunnel {
                bin: PathBuf::from(BIN_DIR).join("cloudflared"),
                url: String::new(),
                token: cfg.cf_tunnel_token,
                env: clean.clone(),
                logs: logs.clone(),
            })
        },
        gpu_check: Arc::new(PodGpuCheck(gpu_check_cfg)),
        download,
        warmup: Arc::new(PodWarmup {
            mode: cfg.gpu_warmup,
            bin: LLAMA_BIN.into(),
            args: prepared.warmup_args,
            files: prepared.warmup_files,
            api_key: cfg.icepick_api_key.clone(),
            env: llama_env(&prepared.engine_env, &cfg.icepick_api_key),
            cache: WARM_CACHE.into(),
            limit: Duration::from_secs(120),
            logs: logs.clone(),
            done: warm.clone(),
            ran: AtomicBool::new(false),
            gpu: Some(detected_gpu.clone()),
            max_ctx_24gb,
            has_pictures,
        }),
        llama: Arc::new(PodLlama {
            bin: LLAMA_BIN.into(),
            args: prepared.server_args,
            api_key: cfg.icepick_api_key.clone(),
            env: prepared.engine_env,
            logs: logs.clone(),
            life: life.clone(),
            now: Mutex::default(),
            health_base: format!("http://{}", crate::LLAMA_ADDR),
            poll: Duration::from_secs(2),
            warm_cache: (WARM_CACHE.into(), warm),
            read_ahead: cfg.gpu_warmup != warmup::Mode::Off,
            release_cache: cache_files_to_release(&model, std::path::Path::new(MODEL_DIR), engram_ram_resident),
            gpu: Some(detected_gpu.clone()),
            max_ctx_24gb,
            has_pictures,
        }),
        metrics: Arc::new(Collector {
            llama_url: format!("http://{}", crate::LLAMA_ADDR),
            api_key: cfg.icepick_api_key.clone(),
            http: crate::http::client().clone(),
            nvidia_smi: PathBuf::new(),
            host: Arc::new(crate::host::HostReader::pod(MODEL_DIR)),
            logs: logs.clone(),
            detected_gpu: Some(detected_gpu),
        }),
        killer: Arc::new(RetryKiller { api }),
    };
    let mut timings = boot_timings(get);
    timings.download_conns = cfg.dl_conns as i64;
    timings.download_source = initial_source;
    let idle = Duration::from_secs(
        (cfg.idle_min as u64)
            .checked_mul(60)
            .ok_or_else(|| Error::msg("config: ICEPICK_IDLE_MIN: too large"))?,
    );
    let runner = Runner::new(
        d,
        RunnerConfig {
            boot_id: cfg.boot_id,
            timings,
            model: cfg.model,
            ctx: prepared.ctx,
            idle,
            expires_at: cfg.expires_at,
            boot_timeout: cfg.boot_timeout,
            tick: Duration::from_secs(30),
            fail_grace: Duration::from_secs(120),
            again: Again::default(),
        },
    );
    // It ends with this function, and all its connections with it.
    let mut vpn = tokio::task::JoinSet::new();
    let owner = runner.clone();
    vpn.spawn(crate::vpn::run(cfg.vpn, crate::VPN_ADDR, move || owner.vpn_listens()));
    let server = async {
        let listener = tokio::net::TcpListener::bind(crate::AGENT_ADDR).await?;
        let engine = runner.clone();
        let line = crate::line::router(crate::LLAMA_ADDR, cfg.icepick_api_key.clone(), move || engine.engine());
        let api = crate::api::router(runner.clone(), cfg.icepick_api_key, logs, version.into());
        crate::line::serve(listener, api.merge(line)).await
    };
    tokio::pin!(server);
    let run = runner.clone().run(life);
    tokio::pin!(run);
    tokio::select! {
        result=&mut run=>result,
        result=&mut server=>{if let Err(e)=result{tracing::error!(service="icepick-agent", error=%e,"api server");}run.await}
    }
}
/// Status served after a startup error that happened before the agent API was up,
/// so the laptop can show the reason before the instance deletes itself. Serving
/// stops a few seconds after the first read, or after `grace` with no reader.
pub struct FailReport {
    pub addr: String,
    pub boot_id: String,
    pub grace: Duration,
}
const FAIL_REPORT_DRAIN: Duration = Duration::from_secs(5);
impl FailReport {
    async fn serve(self, error: &str) {
        let status = icepick_proto::Status {
            boot_id: self.boot_id,
            stage: icepick_proto::Stage::Failed,
            stage_detail: error.to_owned(),
            kill_reason: "failed".into(),
            ..Default::default()
        };
        let Ok(mut body) = serde_json::to_vec(&status) else {
            return;
        };
        body.push(b'\n');
        let body = bytes::Bytes::from(body);
        let Ok(listener) = tokio::net::TcpListener::bind(&self.addr).await else {
            return;
        };
        let read = Arc::new(tokio::sync::Notify::new());
        let notify = read.clone();
        let router = axum::Router::new().route(
            "/api/status",
            axum::routing::get(move || {
                notify.notify_one();
                let body = body.clone();
                async move { ([(axum::http::header::CONTENT_TYPE, "application/json")], body) }
            }),
        );
        let drained = async move {
            read.notified().await;
            tokio::time::sleep(FAIL_REPORT_DRAIN).await;
        };
        let serve = axum::serve(listener, router).with_graceful_shutdown(drained);
        let _ = tokio::time::timeout(self.grace, serve).await;
    }
}
pub async fn main_flow<F>(
    run: F,
    api: Option<Arc<dyn crate::selfkill::PodApi>>,
    report: Option<FailReport>,
    kill_budget: Duration,
) -> std::process::ExitCode
where
    F: Future<Output = Result<()>> + Send + 'static,
{
    let error = match tokio::spawn(run).await {
        Ok(Ok(())) => return std::process::ExitCode::SUCCESS,
        Ok(Err(e)) => e.to_string(),
        Err(e) if e.is_panic() => {
            let payload = e.into_panic();
            let msg = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            format!("panic: {msg}")
        }
        Err(e) => e.to_string(),
    };
    eprintln!("icepick-agent fatal: {error}");
    if let Some(report) = report {
        report.serve(&error).await;
    }
    if let Some(api) = api {
        let killer = crate::selfkill::RetryKiller { api };
        let _ = tokio::time::timeout(kill_budget, killer.kill_self(CancellationToken::new())).await;
    } else {
        eprintln!(
            "icepick-agent: no instance id/key for provider {:?}, cannot self-terminate",
            std::env::var("ICEPICK_PROVIDER").unwrap_or_default()
        );
    }
    std::process::ExitCode::FAILURE
}
pub fn bench_line(source: &str, conns: usize, bytes: i64, mbps: f64, error: Option<&str>) -> String {
    let mut value =
        serde_json::json!({"source":source.chars().take(40).collect::<String>(),"conns":conns,"bytes":bytes,"mbps":mbps});
    if let Some(error) = error {
        value["err"] = error.into();
    }
    value.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LogRing,
        process::Spec,
        source::{BoxRead, HttpSource},
        testutil::*,
    };
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn script(dir: &std::path::Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        write_program(&p, &format!("#!/bin/sh\n{body}\n"));
        p
    }
    fn gpu_cfg(bin: PathBuf) -> GpuCheckCfg {
        let mut c = GpuCheckCfg::pod(
            catalog::get("qwen4-q4").unwrap(),
            Spec::Off,
            vec![("PATH".into(), "/bin:/usr/bin".into())],
            Arc::new(LogRing::new(100)),
        );
        c.llama_bin = bin;
        c.nvidia_smi = None;
        c.retry_every = Duration::from_millis(10);
        c.give_up_after = Duration::from_secs(3);
        c.try_timeout = Duration::from_secs(2);
        c
    }
    async fn fatal(panic: bool) {
        use wiremock::{
            Mock, MockServer, ResponseTemplate,
            matchers::{body_string_contains, header, method},
        };
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(header("Authorization", "Bearer podkey"))
            .and(header("User-Agent", crate::http::USER_AGENT.as_str()))
            .and(body_string_contains("podTerminate"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"data":{"podTerminate":null}})))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(body_string_contains("desiredStatus"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"data":{"pod":null}})))
            .expect(1)
            .mount(&server)
            .await;
        let mut api = crate::selfkill::RunPodSelf::new("pod", "podkey");
        api.url = server.uri();
        let code = main_flow(
            async move {
                if panic {
                    panic!("test startup panic");
                }
                Err(Error::msg("test startup error"))
            },
            Some(Arc::new(api)),
            None,
            Duration::from_secs(2),
        )
        .await;
        assert_eq!(code, std::process::ExitCode::FAILURE);
    }
    #[tokio::test]
    async fn early_fatal_serves_failed_status_before_exit() {
        let addr = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().to_string()
        };
        let flow = tokio::spawn(main_flow(
            async { Err(Error::msg("config: ICEPICK_MODEL: required")) },
            None,
            Some(FailReport {
                addr: addr.clone(),
                boot_id: "b1".into(),
                grace: Duration::from_secs(5),
            }),
            Duration::from_secs(1),
        ));
        let url = format!("http://{addr}/api/status");
        let mut status = None;
        for _ in 0..50 {
            if let Ok(r) = reqwest::get(&url).await {
                status = Some(r.json::<icepick_proto::Status>().await.unwrap());
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let status = status.expect("failure status served");
        assert_eq!(status.stage, icepick_proto::Stage::Failed);
        assert_eq!(status.boot_id, "b1");
        assert_eq!(status.stage_detail, "config: ICEPICK_MODEL: required");
        assert_eq!(flow.await.unwrap(), std::process::ExitCode::FAILURE);
    }
    #[tokio::test]
    async fn fatal_error_self_terminates() {
        fatal(false).await;
    }
    #[tokio::test]
    async fn panic_in_run_self_terminates() {
        fatal(true).await;
    }
    #[test]
    fn bench_line_shape() {
        let value: serde_json::Value = serde_json::from_str(&bench_line(&"x".repeat(60), 4, 100, 12.3, None)).unwrap();
        assert_eq!(value.as_object().unwrap().len(), 4);
        assert_eq!(value["source"].as_str().unwrap().len(), 40);
        assert_eq!(value["conns"], 4);
        assert_eq!(value["bytes"], 100);
        assert_eq!(value["mbps"], 12.3);
        let value: serde_json::Value = serde_json::from_str(&bench_line("src", 1, 0, 0.0, Some("failed"))).unwrap();
        assert_eq!(value["err"], "failed");
    }
    #[test]
    fn free_mib_reads_cuda0_free() {
        assert_eq!(
            free_mib("CUDA0: NVIDIA GeForce RTX 5090 (32109 MiB, 31000 MiB free)"),
            Some(31000)
        );
        assert_eq!(free_mib("CUDA1: GPU (32000 MiB, 31000 MiB free)"), None);
        assert_eq!(free_mib("CUDA0: unknown"), None);
    }
    #[test]
    fn gpu_check_defaults_are_3min_10s_1min() {
        let c = GpuCheckCfg::pod(
            catalog::get("qwen4-q4").unwrap(),
            Spec::Off,
            vec![],
            Arc::new(LogRing::new(1)),
        );
        assert_eq!(
            (c.give_up_after, c.retry_every, c.try_timeout),
            (Duration::from_secs(180), Duration::from_secs(10), Duration::from_secs(60))
        );
        assert_eq!(c.min_free_mib, 26283);
    }
    #[test]
    fn gpu_check_reserves_vram_for_mtp() {
        let need =
            |spec| GpuCheckCfg::pod(catalog::get("qwen4-q4").unwrap(), spec, vec![], Arc::new(LogRing::new(1))).min_free_mib;
        assert_eq!(need(Spec::Off), 26283);
        assert_eq!(need(Spec::Ngram), 26283);
        assert_eq!(need(Spec::Mtp), 27819);
        assert_eq!(need(Spec::MtpNgram), 27819);
    }
    /// What the client sends, and nothing else.
    fn started(model: &str, ctx: &str) -> (&'static catalog::Model, crate::config::AgentConfig) {
        let vars = [
            ("ICEPICK_API_KEY", "key"),
            ("ICEPICK_CONNECTION", "ssh"),
            ("ICEPICK_MODEL", model),
            ("ICEPICK_MODEL_BASE_URL", "https://huggingface.co"),
            ("ICEPICK_DL_CONNS", "32"),
            ("ICEPICK_PROVIDER", "lium"),
            ("ICEPICK_CTX", ctx),
            ("ICEPICK_EXPIRES_AT", "2026-12-24T20:00:00Z"),
        ];
        let get = |k: &str| vars.iter().find(|v| v.0 == k).map(|v| v.1.to_owned());
        let cfg = crate::config::AgentConfig::from_vars(&get).unwrap();
        (catalog::get(model).unwrap(), cfg)
    }
    /// The complete command of release 0.5. It must never change by accident: every measured number of `qwen4-q4` belongs to it.
    #[test]
    fn the_command_of_qwen_is_the_measured_one() {
        let (model, cfg) = started("qwen4-q4", "65536");
        let command = |load: &str, lazy: &str| {
            format!(
                "-m /models/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf \
                 --alias icepick-01,qwen4-35b-a3b-abliterated-q4 --host 127.0.0.1 --port 8080 \
                 -ngl 99 -c 65536 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 4096 \
                 --cache-type-k f16 --cache-type-v f16 --jinja --no-chat-input-special --metrics --no-webui \
                 --load-mode {load} --lazy-mode {lazy} -ot per_layer_token_embd=CPU \
                 --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-n-base 2 --spec-draft-vocab 81920 \
                 --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 79"
            )
        };
        let pictures = " --mmproj /models/mmproj-Qwen4-35B-A3B-BF16.gguf";
        let split = |s: String| s.split(' ').map(String::from).collect::<Vec<_>>();
        for (resident, load, lazy) in [(true, "none", "off"), (false, "mmap", "on")] {
            let args = server_args(model, &cfg, resident).to_args();
            assert_eq!(args, split(command(load, lazy) + pictures));
        }
        let (small, files) = warmup_args(model, &cfg);
        let want = command("mmap", "on")
            .replace(&model.file, "warmup.gguf")
            .replace(&format!("icepick-01,{}", model.alias), "warmup")
            .replace("--port 8080", "--port 8083");
        assert_eq!(small.to_args(), split(want));
        assert_eq!(files.len(), 1);
        let clean = vec![("PATH".to_owned(), "/bin".to_owned())];
        let on = ("ICEPICK_ON".to_owned(), "row-groups,experts-i8,pictures-host".to_owned());
        assert_eq!(model_env(&clean, model), [clean[0].clone(), on]);
    }
    /// The command that was measured on the card (`docs/muse/report.md`).
    #[test]
    fn the_command_of_muse_is_the_measured_one() {
        let (model, cfg) = started("muse-q4", "131072");
        let want = "-m /models/Muse-Glimmer-1.5-30B-Unbound-NVFP4T-Q4_K.gguf \
                    --alias icepick-01,muse-glimmer-1.5-30b-unbound-q4 --host 127.0.0.1 --port 8080 \
                    -ngl 99 -c 131072 --parallel 1 -fa on -t 4 -tb 16 -b 4096 -ub 1024 \
                    --cache-type-k f16 --cache-type-v f16 --jinja --metrics --no-webui --reasoning-effort low \
                    --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 15 --spec-draft-n-base 7 --spec-draft-sampling probabilistic \
                    --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 \
                    -md /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngld 99";
        let split = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let pictures = " --mmproj /models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 2048";
        let all = format!("{want}{pictures}");
        assert_eq!(server_args(model, &cfg, false).to_args(), split(&all));
        let small = want
            .replace(&model.file, "warmup-muse-nvfp4.gguf")
            .replace(&model.extra_files[0].file, "warmup-muse-draft.gguf")
            .replace(&format!("icepick-01,{}", model.alias), "warmup")
            .replace("--port 8080", "--port 8083");
        assert_eq!(warmup_args(model, &cfg).0.to_args(), split(&small));

        let clean = vec![("PATH".to_owned(), "/bin".to_owned())];
        let pair = |k: &str, v: &str| (k.to_owned(), v.to_owned());
        let off = pair("ICEPICK_OFF", "prompt-small");
        let on = pair("ICEPICK_ON", "fp4-flow,nv-int8,look-i8");
        assert_eq!(model_env(&clean, model), [clean[0].clone(), off, on.clone()]);
        let own = vec![pair("ICEPICK_OFF", "other")];
        let both = [own[0].clone(), on];
        assert_eq!(model_env(&own, model), both, "what the user sets wins");

        // Without its draft model it starts without the file.
        let mut plain = started("muse-q4", "131072").1;
        plain.spec = Spec::Off;
        let args = server_args(model, &plain, false).to_args();
        let plain = want.split(" --spec-type").next().unwrap();
        assert_eq!(args, split(&format!("{plain}{pictures}")));
    }
    /// Another file format of a model must not need new code: everything comes from its entry.
    #[test]
    fn another_file_format_is_a_change_of_data() {
        let (muse, cfg) = started("muse-q4", "131072");
        let mut entry = serde_json::to_value(muse).unwrap();
        entry["file"] = "Muse-NVFP4.gguf".into();
        entry["size"] = 20_000_000_000_i64.into();
        entry["extra_files"][0]["file"] = "draft-NVFP4.gguf".into();
        entry["env"]["ICEPICK_ON"] = "nvfp4-flow".into();
        let args = ["--spec-type", "draft-dflash2", "--spec-draft-n-max", "15"];
        entry["draft"] = serde_json::json!({"file": "draft-NVFP4.gguf", "args": args, "vram_mib": 2048});
        entry.as_object_mut().unwrap().remove("pictures");
        entry["extra_files"].as_array_mut().unwrap().truncate(1);
        let new: catalog::Model = serde_json::from_value(entry).unwrap();
        let line = server_args(&new, &cfg, false).to_args().join(" ");
        assert!(line.starts_with("-m /models/Muse-NVFP4.gguf --alias icepick-01,"), "{line}");
        let end = "--reasoning-effort low --spec-type draft-dflash2 --spec-draft-n-max 15 -md /models/draft-NVFP4.gguf -ngld 99";
        assert!(line.ends_with(end), "{line}");
        let env = model_env(&[], &new);
        assert_eq!(env.len(), 2);
        assert!(env.contains(&("ICEPICK_ON".into(), "nvfp4-flow".into())));
        let files = single_source_files(&new, None);
        assert!(files[1].dst.ends_with("draft-NVFP4.gguf"));
        let need = GpuCheckCfg::pod(&new, cfg.spec, vec![], Arc::new(LogRing::new(1)));
        let mib = (20_000_000_000 + muse.extra_files[0].size) >> 20;
        assert_eq!(need.min_free_mib, mib + 2560 + 2048);
    }
    #[test]
    fn muse_needs_card_memory_for_all_files_and_none_of_the_host() {
        let model = catalog::get("muse-q4").unwrap();
        let logs = Arc::new(LogRing::new(1));
        let need = |spec| GpuCheckCfg::pod(model, spec, vec![], logs.clone()).min_free_mib;
        assert_eq!((need(Spec::DflashNgram), need(Spec::Off)), (22839, 21303));
        assert!(!model.engram_offload);
        let files = single_source_files(model, None);
        let paths: Vec<_> = files.iter().map(|f| f.dst.to_str().unwrap()).collect();
        assert_eq!(
            paths,
            [
                "/models/Muse-Glimmer-1.5-30B-Unbound-NVFP4T-Q4_K.gguf",
                "/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                "/models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
            ]
        );
    }
    #[tokio::test]
    async fn gpu_check_retries_until_cuda0() {
        let dir = tempfile::tempdir().unwrap();
        let count = dir.path().join("n");
        let bin = script(
            dir.path(),
            "gpu",
            &format!(
                "n=0; [ ! -f '{0}' ] || n=$(cat '{0}'); n=$((n+1)); echo $n > '{0}'; [ $n -ge 3 ] && echo 'CUDA0: GPU (32109 MiB, 31000 MiB free)'",
                count.display()
            ),
        );
        PodGpuCheck(gpu_cfg(bin)).check(CancellationToken::new()).await.unwrap();
        assert_eq!(std::fs::read_to_string(count).unwrap().trim(), "3");
    }
    #[tokio::test]
    async fn gpu_check_gives_up_after_window() {
        let dir = tempfile::tempdir().unwrap();
        let bin = script(dir.path(), "gpu", "echo 'error no device'");
        let mut cfg = gpu_cfg(bin);
        cfg.give_up_after = Duration::from_millis(50);
        let e = PodGpuCheck(cfg).check(CancellationToken::new()).await.unwrap_err();
        assert!(e.to_string().contains("sees no CUDA device"));
    }
    #[tokio::test]
    async fn gpu_check_hung_try_is_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("once");
        let bin = script(
            dir.path(),
            "gpu",
            &format!(
                "if [ ! -f '{0}' ]; then touch '{0}'; exec sleep 30; fi\necho 'CUDA0: GPU (32109 MiB, 31000 MiB free)'",
                marker.display()
            ),
        );
        let mut c = gpu_cfg(bin);
        c.give_up_after = Duration::from_secs(2);
        c.try_timeout = Duration::from_millis(100);
        within(Duration::from_secs(5), PodGpuCheck(c).check(CancellationToken::new()))
            .await
            .unwrap();
    }
    #[tokio::test]
    async fn gpu_check_reports_unsupported_gpu_without_retry() {
        let dir = tempfile::tempdir().unwrap();
        let line = "unsupported GPU: NVIDIA GeForce RTX 4090 has compute capability 8.9; this build runs only on 12.0";
        let bin = script(dir.path(), "gpu", &format!("echo '{line}' >&2; exit 1"));
        let mut cfg = gpu_cfg(bin);
        cfg.give_up_after = Duration::from_secs(60);
        cfg.retry_every = Duration::from_secs(60);
        let e = within(Duration::from_secs(5), PodGpuCheck(cfg).check(CancellationToken::new()))
            .await
            .unwrap_err();
        assert_eq!(e.to_string(), line);
    }
    #[tokio::test]
    async fn gpu_check_short_vram_is_bad_host() {
        let dir = tempfile::tempdir().unwrap();
        let bin = script(dir.path(), "gpu", "echo 'CUDA0: GPU (32109 MiB, 20000 MiB free)'");
        let e = PodGpuCheck(gpu_cfg(bin)).check(CancellationToken::new()).await.unwrap_err();
        assert_eq!(e.to_string(), "only 20000 MiB VRAM free, qwen4-q4 needs 26283 MiB");
    }
    #[test]
    fn without_private_regions_hugging_face_is_the_only_source() {
        let model = catalog::get("qwen4-q4").unwrap();
        let files = single_source_files(model, None);
        assert_eq!(files.len(), 3);
        for (f, spec) in files.iter().zip(model.files()) {
            assert_eq!(f.urls, [model.hf_url(&spec.file)]);
            assert_eq!(f.chunk_sha, spec.chunk_sha);
        }
        let files = single_source_files(model, Some("https://cdn.example"));
        assert_eq!(
            files[0].urls,
            [
                format!("https://cdn.example/models/{}", model.sha256),
                model.hf_url(&model.file)
            ]
        );
        // Muse is also hosted on Hugging Face (pinned revision), so HF is the default source for both models.
        let muse = catalog::get("muse-q4").unwrap();
        for (f, spec) in single_source_files(muse, None).iter().zip(muse.files()) {
            assert_eq!(f.urls, [muse.hf_url(&spec.file)]);
        }
        let (_, mut cfg) = started("qwen4-q4", "65536");
        assert_eq!(model_download(muse, &cfg).1, crate::routed::HUGGING_FACE);
        assert_eq!(model_download(model, &cfg).1, crate::routed::HUGGING_FACE);
        // Our own store: it is the first of two routes, so a connection that gets stuck there is replaced.
        cfg.model_base_url = "https://cdn.example".into();
        assert_eq!(model_download(model, &cfg).1, crate::routed::BASE);
        // The status JSON has no new field either.
        let status = serde_json::to_string(&DownloadProgress::default()).unwrap();
        assert!(!status.contains("routes"), "{status}");
    }
    #[tokio::test]
    async fn multi_file_download_fetches_and_verifies_all_shards() {
        let chunk = 64 << 10;
        let b1 = data(2 * chunk + 19);
        let b2 = data(chunk + 7);
        let s1 = RangeServer::new(b1.clone(), Fault::Normal).await;
        let s2 = RangeServer::new(b2.clone(), Fault::Normal).await;
        let dir = tempfile::tempdir().unwrap();
        let d1 = dir.path().join("sub/m-00001-of-00002.gguf");
        let d2 = dir.path().join("sub/m-00002-of-00002.gguf");
        let dl = MultiFileDownload {
            files: vec![
                FileDownload {
                    urls: vec![s1.url.clone()],
                    dst: d1.clone(),
                    size: b1.len() as i64,
                    sha: hex::encode(Sha256::digest(&*b1)),
                    chunk_sha: vec![],
                    make_source: chunks_or_ranges(s1.url.clone(), b1.len() as i64),
                },
                FileDownload {
                    urls: vec![s2.url.clone()],
                    dst: d2.clone(),
                    size: b2.len() as i64,
                    sha: hex::encode(Sha256::digest(&*b2)),
                    chunk_sha: vec![],
                    make_source: chunks_or_ranges(s2.url.clone(), b2.len() as i64),
                },
            ],
            conns: 2,
            min_mbps: 0.0,
            slow_check_after: Duration::from_secs(60),
        };
        let events = Mutex::new(Vec::new());
        let tuning = crate::download::Tuning {
            chunk: chunk as i64,
            ..Default::default()
        };
        within(
            Duration::from_secs(10),
            crate::download::with_tuning(
                tuning,
                dl.run(CancellationToken::new(), &|p| {
                    events.lock().unwrap().push(p);
                }),
            ),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&d1).unwrap(), *b1);
        assert_eq!(std::fs::read(&d2).unwrap(), *b2);
        let events = events.into_inner().unwrap();
        let total = (b1.len() + b2.len()) as i64;
        assert!(events.iter().any(|e| e.verifying && e.total == total));
        let last = events.last().unwrap();
        assert_eq!((last.bytes, last.total, last.verifying), (total, total, false));
    }
    #[tokio::test]
    async fn multi_file_download_runs_shards_concurrently_with_chunk_sha() {
        let chunk = 64 << 10;
        let b1 = data(2 * chunk + 19);
        let b2 = data(chunk + 7);
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        struct BarrierSource {
            bytes: Arc<Vec<u8>>,
            barrier: Arc<tokio::sync::Barrier>,
            entered: std::sync::atomic::AtomicBool,
        }
        impl std::fmt::Display for BarrierSource {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("https://barrier")
            }
        }
        #[async_trait]
        impl Source for BarrierSource {
            async fn open(&self, offset: i64, len: i64) -> Result<(BoxRead, i64)> {
                if !self.entered.swap(true, Ordering::SeqCst) {
                    self.barrier.wait().await;
                }
                let start = offset as usize;
                let end = if len < 0 {
                    self.bytes.len()
                } else {
                    (start + len as usize).min(self.bytes.len())
                };
                let slice = self.bytes[start..end].to_vec();
                Ok((Box::new(std::io::Cursor::new(slice)), self.bytes.len() as i64))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let d1 = dir.path().join("sub/m-00001-of-00002.gguf");
        let d2 = dir.path().join("sub/m-00002-of-00002.gguf");
        let mk = |bytes: Arc<Vec<u8>>, b: Arc<tokio::sync::Barrier>| -> MakeSource {
            let src = Arc::new(BarrierSource {
                bytes,
                barrier: b,
                entered: std::sync::atomic::AtomicBool::new(false),
            });
            Arc::new(move |_| Ok(src.clone() as Arc<dyn Source>))
        };
        let dl = MultiFileDownload {
            files: vec![
                FileDownload {
                    urls: vec!["https://barrier/1".into()],
                    dst: d1.clone(),
                    size: b1.len() as i64,
                    sha: hex::encode(Sha256::digest(&*b1)),
                    chunk_sha: chunk_table(&b1, chunk as i64),
                    make_source: mk(b1.clone(), barrier.clone()),
                },
                FileDownload {
                    urls: vec!["https://barrier/2".into()],
                    dst: d2.clone(),
                    size: b2.len() as i64,
                    sha: hex::encode(Sha256::digest(&*b2)),
                    chunk_sha: chunk_table(&b2, chunk as i64),
                    make_source: mk(b2.clone(), barrier.clone()),
                },
            ],
            conns: 32,
            min_mbps: 0.0,
            slow_check_after: Duration::from_secs(60),
        };
        assert_eq!(dl.conns_for("https://barrier/1"), 32);
        assert_eq!(dl.conns_for("ssh://host"), 8);
        let events = Mutex::new(Vec::new());
        let tuning = crate::download::Tuning {
            chunk: chunk as i64,
            ..Default::default()
        };
        // A sequential loop would deadlock at the 2-party barrier and time out.
        within(
            Duration::from_secs(10),
            crate::download::with_tuning(
                tuning,
                dl.run(CancellationToken::new(), &|p| {
                    events.lock().unwrap().push(p);
                }),
            ),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&d1).unwrap(), *b1);
        assert_eq!(std::fs::read(&d2).unwrap(), *b2);
        let events = events.into_inner().unwrap();
        let total = (b1.len() + b2.len()) as i64;
        // Inline chunk_sha verification skips the post-download deferred hash pass.
        assert!(events.iter().all(|e| !e.verifying));
        let last = events.last().unwrap();
        assert_eq!((last.bytes, last.total, last.verifying), (total, total, false));
    }
    // Match the production 93 + 43 chunk split with small, paced HTTP responses.
    // Check the bytes after timing so even the benchmark catches bad offset writes.
    async fn timed_shards(lengths: [usize; 2], conns: usize) -> (Duration, [usize; 2]) {
        let chunk = 8 << 10;
        let dir = tempfile::tempdir().unwrap();
        let mut files = Vec::new();
        let mut servers = Vec::new();
        for chunks in lengths {
            let bytes = data(chunks * chunk - 13);
            let server = RangeServer::chunked(
                bytes.clone(),
                chunk,
                ChunkOpts {
                    pace: Duration::from_millis(1),
                    ..Default::default()
                },
            )
            .await;
            files.push(FileDownload {
                urls: vec![server.prefix.clone()],
                dst: dir.path().join(format!("model-{}.gguf", files.len())),
                size: bytes.len() as i64,
                sha: hex::encode(Sha256::digest(&*bytes)),
                chunk_sha: chunk_table(&bytes, chunk as i64),
                make_source: chunks_or_ranges(String::new(), bytes.len() as i64),
            });
            servers.push(server);
        }
        let dl = MultiFileDownload {
            files,
            conns,
            min_mbps: 0.0,
            slow_check_after: SLOW_CHECK_AFTER,
        };
        let tuning = crate::download::Tuning {
            chunk: chunk as i64,
            ..Default::default()
        };
        let start = Instant::now();
        within(
            Duration::from_secs(10),
            crate::download::with_tuning(tuning, dl.run(CancellationToken::new(), &|_| {})),
        )
        .await
        .unwrap();
        let elapsed = start.elapsed();
        for (server, file) in servers.iter().zip(&dl.files) {
            assert_eq!(std::fs::read(&file.dst).unwrap(), *data(file.size as usize));
            for index in 0..file.chunk_sha.len() {
                assert_eq!(server.calls_for(index), 1);
            }
        }
        (elapsed, [servers[0].max_inflight(), servers[1].max_inflight()])
    }

    #[tokio::test]
    async fn multi_file_download_reuses_idle_streams_in_either_order() {
        // Hold every large-file request open until the entire budget is in use.
        // A fixed split cannot pass this barrier, even on a very fast machine.
        struct Gated {
            fail: bool,
            bytes: Arc<Vec<u8>>,
            barrier: tokio::sync::Barrier,
            calls: AtomicUsize,
        }
        impl std::fmt::Display for Gated {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("gated")
            }
        }
        #[async_trait]
        impl Source for Gated {
            async fn open(&self, off: i64, len: i64) -> Result<(BoxRead, i64)> {
                assert!(len > 0, "must use verified ranges even with a single slot");
                self.calls.fetch_add(1, Ordering::Relaxed);
                let reached = self.barrier.wait().await;
                if self.fail {
                    // One header fails while the other request hangs. The next
                    // source must be able to acquire every slot, including these two.
                    if reached.is_leader() {
                        return Err(Error::Permanent("source unavailable".into()));
                    }
                    return std::future::pending().await;
                }
                let bytes = &self.bytes[off as usize..(off + len) as usize];
                Ok((Box::new(std::io::Cursor::new(bytes.to_vec())), self.bytes.len() as i64))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let chunk = 1024;
        for conns in [1, 2, 3, 5, 32] {
            for large in 0..2 {
                let failed = Arc::new(Gated {
                    fail: true,
                    bytes: Arc::default(),
                    barrier: tokio::sync::Barrier::new(2),
                    calls: AtomicUsize::new(0),
                });
                let retry = large == 1 && conns > 1;
                let mut files = Vec::new();
                let mut sources = Vec::new();
                for i in 0..2 {
                    let count = if i == large { conns } else { 1 };
                    let bytes = data(count * chunk - 7);
                    let src = Arc::new(Gated {
                        fail: false,
                        bytes: bytes.clone(),
                        barrier: tokio::sync::Barrier::new(count),
                        calls: AtomicUsize::new(0),
                    });
                    sources.push(src.clone());
                    let primary = failed.clone();
                    let mut urls = vec!["https://gated".into()];
                    if retry && i == large {
                        urls.insert(0, "ssh://unavailable".into());
                    }
                    files.push(FileDownload {
                        urls,
                        dst: dir.path().join(format!("shard-{i}")),
                        size: bytes.len() as i64,
                        sha: hex::encode(Sha256::digest(&*bytes)),
                        chunk_sha: chunk_table(&bytes, chunk as i64),
                        make_source: Arc::new(move |url| {
                            let source = if url.starts_with("ssh://") { &primary } else { &src };
                            Ok(source.clone() as Arc<dyn Source>)
                        }),
                    });
                }
                let dl = MultiFileDownload {
                    files,
                    conns,
                    min_mbps: 0.0,
                    slow_check_after: SLOW_CHECK_AFTER,
                };
                let tuning = crate::download::Tuning {
                    chunk: chunk as i64,
                    ..Default::default()
                };
                within(
                    Duration::from_secs(5),
                    crate::download::with_tuning(tuning, dl.run(CancellationToken::new(), &|_| {})),
                )
                .await
                .unwrap();
                if retry {
                    assert_eq!(failed.calls.load(Ordering::Relaxed), 2);
                }
                for (file, src) in dl.files.iter().zip(sources) {
                    assert_eq!(std::fs::read(&file.dst).unwrap(), *src.bytes);
                    assert_eq!(src.calls.load(Ordering::Relaxed), file.chunk_sha.len());
                }
            }
        }
    }

    #[tokio::test]
    #[ignore = "manual loopback comparison, run with --ignored --nocapture"]
    async fn bench_gguf_shards() {
        let (time, peaks) = timed_shards([93, 43], 32).await;
        println!("gguf_elapsed_us={} peaks={peaks:?}", time.as_micros());
    }

    #[tokio::test]
    async fn multi_file_download_cleans_part_files_on_error_and_cancel() {
        let chunk = 64 << 10;
        let b1 = data(2 * chunk);
        let s1 = RangeServer::new(b1.clone(), Fault::Normal).await;
        let dir = tempfile::tempdir().unwrap();
        let d1 = dir.path().join("m-1.gguf");
        let d2 = dir.path().join("m-2.gguf");
        let missing = s1.url.replace("/file", "/missing");
        let dl = MultiFileDownload {
            files: vec![
                FileDownload {
                    urls: vec![s1.url.clone()],
                    dst: d1.clone(),
                    size: b1.len() as i64,
                    sha: hex::encode(Sha256::digest(&*b1)),
                    chunk_sha: chunk_table(&b1, chunk as i64),
                    make_source: chunks_or_ranges(s1.url.clone(), b1.len() as i64),
                },
                FileDownload {
                    urls: vec![missing.clone()],
                    dst: d2.clone(),
                    size: chunk as i64,
                    sha: "0".repeat(64),
                    chunk_sha: vec!["0".repeat(64)],
                    make_source: chunks_or_ranges(missing, chunk as i64),
                },
            ],
            conns: 4,
            min_mbps: 0.0,
            slow_check_after: Duration::from_secs(60),
        };
        let tuning = crate::download::Tuning {
            chunk: chunk as i64,
            ..Default::default()
        };
        let err = within(
            Duration::from_secs(10),
            crate::download::with_tuning(tuning, dl.run(CancellationToken::new(), &|_| {})),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("404"), "{err}");
        assert!(!d1.exists() && !d2.exists());
        assert!(!PathBuf::from(format!("{}.part", d1.display())).exists());
        assert!(!PathBuf::from(format!("{}.part", d2.display())).exists());

        // Cancellation cleans up every shard's .part file too.
        let cancel = CancellationToken::new();
        let c = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            c.cancel();
        });
        let dl_cancel = MultiFileDownload {
            files: vec![
                FileDownload {
                    urls: vec!["https://slow/1".into()],
                    dst: d1.clone(),
                    size: 100_000,
                    sha: String::new(),
                    chunk_sha: vec![],
                    make_source: Arc::new(|_| Ok(Arc::new(Trickle))),
                },
                FileDownload {
                    urls: vec!["https://slow/2".into()],
                    dst: d2.clone(),
                    size: 100_000,
                    sha: String::new(),
                    chunk_sha: vec![],
                    make_source: Arc::new(|_| Ok(Arc::new(Trickle))),
                },
            ],
            conns: 4,
            min_mbps: 0.0,
            slow_check_after: Duration::from_secs(60),
        };
        let err = within(Duration::from_secs(5), dl_cancel.run(cancel, &|_| {}))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Cancelled));
        assert!(!PathBuf::from(format!("{}.part", d1.display())).exists());
        assert!(!PathBuf::from(format!("{}.part", d2.display())).exists());
    }
    #[tokio::test]
    async fn unreachable_cdn_switches_immediately_to_hugging_face() {
        let chunk = 64 << 10;
        let bytes = data(2 * chunk + 13);
        let hf = RangeServer::new(bytes.clone(), Fault::Normal).await;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_addr = listener.local_addr().unwrap();
        drop(listener);
        let dead_cdn = format!("http://{dead_addr}/models/dead");
        let dir = tempfile::tempdir().unwrap();
        let dst = dir.path().join("m.gguf");
        let dl = MultiFileDownload {
            files: vec![FileDownload {
                urls: vec![dead_cdn, hf.url.clone()],
                dst: dst.clone(),
                size: bytes.len() as i64,
                sha: hex::encode(Sha256::digest(&*bytes)),
                chunk_sha: chunk_table(&bytes, chunk as i64),
                make_source: chunks_or_ranges(hf.url.clone(), bytes.len() as i64),
            }],
            conns: 4,
            min_mbps: 0.0,
            slow_check_after: Duration::from_secs(60),
        };
        let tuning = crate::download::Tuning {
            chunk: chunk as i64,
            ..Default::default()
        };
        within(
            Duration::from_secs(3),
            crate::download::with_tuning(tuning, dl.run(CancellationToken::new(), &|_| {})),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), *bytes);
        assert!(hf.calls() > 0);
    }
    #[test]
    fn slow_gate_decides_once_after_20s() {
        let secs = Duration::from_secs;
        let mut s = SlowGate::new(SLOW_CHECK_AFTER, 100.0, "https://h".into());
        assert!(s.observe(secs(19), 10_000_000).is_none());
        // sample kept at 19 s (>= 15 s): 199.8 MB over 2 s
        assert_eq!(
            s.observe(secs(21), 10_000_000 + 199_800_000).unwrap(),
            "host: download too slow: 99.9 MB/s after 21s from https://h (min 100)"
        );
        assert!(s.observe(secs(22), 1).is_none());
        let mut s = SlowGate::new(SLOW_CHECK_AFTER, 100.0, "https://h".into());
        assert!(s.observe(secs(21), 3_150_000_000).is_none());
        assert!(s.observe(secs(22), 3_150_000_001).is_none());
    }
    #[test]
    fn slow_gate_judges_trailing_rate_not_cumulative_average() {
        let secs = Duration::from_secs;
        let mut s = SlowGate::new(SLOW_CHECK_AFTER, 100.0, "https://h".into());
        assert!(s.observe(secs(10), 100_000_000).is_none());
        assert!(s.observe(secs(15), 300_000_000).is_none());
        // cumulative 1000 MB / 21 s = 47.6 MB/s, trailing 700 MB / 6 s = 116.7 MB/s
        assert!(s.observe(secs(21), 1_000_000_000).is_none());
        let mut s = SlowGate::new(SLOW_CHECK_AFTER, 100.0, "https://h".into());
        assert!(s.observe(secs(15), 3_000_000_000).is_none());
        // cumulative 3.5 GB / 21 s is above the floor, trailing 500 MB / 6 s = 83.3 MB/s is not
        assert_eq!(
            s.observe(secs(21), 3_500_000_000).unwrap(),
            "host: download too slow: 83.3 MB/s after 21s from https://h (min 100)"
        );
    }
    #[tokio::test]
    async fn download_any_falls_back_on_any_error() {
        for error in ["host: download too slow", "HTTP 403", "gave up after 8 resumes"] {
            let calls = AtomicUsize::new(0);
            let switches = AtomicUsize::new(0);
            download_any(
                &CancellationToken::new(),
                &["a".into(), "b".into()],
                |i, _| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    async move { if i == 0 { Err(Error::msg(error)) } else { Ok(()) } }
                },
                |_, _| {
                    switches.fetch_add(1, Ordering::SeqCst);
                },
            )
            .await
            .unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert_eq!(switches.load(Ordering::SeqCst), 1);
        }
        let cancel = CancellationToken::new();
        let calls = AtomicUsize::new(0);
        let e = download_any(
            &cancel,
            &["a".into(), "b".into()],
            |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                cancel.cancel();
                async { Err(Error::Cancelled) }
            },
            |_, _| panic!("switched after cancel"),
        )
        .await
        .unwrap_err();
        assert!(matches!(e, Error::Cancelled));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let e = download_any(
            &CancellationToken::new(),
            &["a".into(), "b".into()],
            |_, url| async move { Err(Error::msg(url)) },
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(e.to_string(), "b");
    }
    struct Trickle;
    impl std::fmt::Display for Trickle {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("https://slow")
        }
    }
    #[async_trait]
    impl Source for Trickle {
        async fn open(&self, _: i64, _: i64) -> Result<(BoxRead, i64)> {
            let stream = futures_util::stream::unfold((), |()| async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                Some((Ok::<_, std::io::Error>(bytes::Bytes::from_static(&[0; 1024])), ()))
            });
            Ok((Box::new(tokio_util::io::StreamReader::new(Box::pin(stream))), 100_000))
        }
    }
    fn download(dst: PathBuf) -> ModelDownload {
        ModelDownload {
            urls: vec!["https://slow".into()],
            dst,
            size: 100_000,
            sha: String::new(),
            chunk_sha: vec![],
            conns: 1,
            min_mbps: 1000.0,
            slow_check_after: Duration::from_millis(100),
            make_source: Arc::new(|_| Ok(Arc::new(Trickle))),
        }
    }
    #[tokio::test]
    async fn slow_source_fails_with_host_marker() {
        let dir = tempfile::tempdir().unwrap();
        let d = download(dir.path().join("m"));
        let e = within(Duration::from_secs(3), d.run(CancellationToken::new(), &|_| {}))
            .await
            .unwrap_err();
        assert!(e.to_string().contains("host: download too slow"), "{e}");
    }
    #[tokio::test]
    async fn r2_slow_switches_to_fallback_source() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = data(100_000);
        let server = RangeServer::new(bytes.clone(), Fault::Normal).await;
        let mut d = download(dir.path().join("m"));
        d.urls.push(server.url.clone());
        d.sha = hex::encode(Sha256::digest(&*bytes));
        d.conns = 2;
        // Only the slow source with its 0.04 MB/s may miss this limit, not the local server on a busy machine.
        d.min_mbps = 0.1;
        d.slow_check_after = Duration::from_millis(500);
        d.make_source = Arc::new(|url| {
            if url == "https://slow" {
                Ok(Arc::new(Trickle))
            } else {
                Ok(Arc::new(HttpSource::new(url)))
            }
        });
        let sources = Mutex::new(Vec::new());
        within(
            Duration::from_secs(4),
            d.run(CancellationToken::new(), &|p| {
                sources.lock().unwrap().push(p.source);
            }),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&d.dst).unwrap(), *bytes);
        assert!(sources.lock().unwrap().contains(&redact_url(&server.url)));
    }
    #[tokio::test]
    async fn missing_chunks_switch_to_hugging_face_ranges() {
        let chunk = 64 << 10;
        let bytes = data(3 * chunk + 37);
        let cdn = RangeServer::chunked(
            bytes.clone(),
            chunk,
            ChunkOpts {
                missing: Some(1),
                ..Default::default()
            },
        )
        .await;
        let hf = RangeServer::new(bytes.clone(), Fault::Normal).await;
        let dir = tempfile::tempdir().unwrap();
        let mut d = download(dir.path().join("m"));
        d.urls = vec![cdn.prefix.clone(), hf.url.clone()];
        d.size = bytes.len() as i64;
        d.sha = hex::encode(Sha256::digest(&*bytes));
        d.chunk_sha = chunk_table(&bytes, chunk as i64);
        d.conns = 2;
        d.min_mbps = 0.0;
        d.make_source = chunks_or_ranges(hf.url.clone(), d.size);
        let tuning = crate::download::Tuning {
            chunk: chunk as i64,
            ..Default::default()
        };
        within(
            Duration::from_secs(10),
            crate::download::with_tuning(tuning, d.run(CancellationToken::new(), &|_| {})),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&d.dst).unwrap(), *bytes);
        assert!(hf.calls() > 0);
        assert!(hf.ranges().iter().all(|r| r.starts_with("bytes=")));
    }
    #[test]
    fn ssh_source_conns_capped_at_8() {
        let mut d = download(PathBuf::new());
        d.conns = 32;
        assert_eq!(d.conns_for("ssh://host"), 8);
        assert_eq!(d.conns_for("https://host"), 32);
    }
    #[test]
    fn boot_timings() {
        let get = |key: &str| match key {
            "ICEPICK_T_BOOT0" => Some("100.5".into()),
            "ICEPICK_T_APT" => Some("110.5".into()),
            "ICEPICK_T_ZIP" => Some("112".into()),
            _ => None,
        };
        let t = super::boot_timings(&get);
        assert_eq!(
            serde_json::to_value(t.container_started_at).unwrap(),
            "1970-01-01T00:01:40.5Z"
        );
        assert_eq!((t.bootstrap_apt_s, t.bootstrap_zip_s), (10.0, 1.5));
        assert!(super::boot_timings(&|_| None).container_started_at.is_zero());
        assert_eq!(
            super::boot_timings(&|k| if k == "ICEPICK_T_APT" { None } else { get(k) }).bootstrap_zip_s,
            0.0
        );
    }
    #[tokio::test]
    async fn pod_children_env_has_only_their_own_secret() {
        let dir = tempfile::tempdir().unwrap();
        let bin = script(dir.path(), "dump", "env");
        let clean = process::CleanEnv::filter(
            [
                "ICEPICK_API_KEY",
                "ICEPICK_MODEL_R2",
                "CF_TUNNEL_TOKEN",
                "RUNPOD_API_KEY",
                "CONTAINER_API_KEY",
                "LLAMA_ARG_HOST",
                "PATH",
            ]
            .into_iter()
            .map(|k| {
                (
                    k.into(),
                    if k == "PATH" {
                        "/usr/bin:/bin".into()
                    } else {
                        "secret".into()
                    },
                )
            }),
        );
        for (env, want, other) in [
            (tunnel_env(&clean, "tunnel"), "TUNNEL_TOKEN=tunnel", "LLAMA_API_KEY"),
            (llama_env(&clean, "llama"), "LLAMA_API_KEY=llama", "TUNNEL_TOKEN"),
        ] {
            let logs = Arc::new(LogRing::new(100));
            let p = process::start_process(&bin, &[], &env, logs.clone(), None, CancellationToken::new()).unwrap();
            p.exited.await.unwrap().unwrap();
            let output = logs.tail(100).join("\n");
            assert!(output.contains(want));
            assert!(!output.contains(other));
            for bad in [
                "ICEPICK_API_KEY",
                "ICEPICK_MODEL_R2",
                "CF_TUNNEL_TOKEN",
                "RUNPOD_API_KEY",
                "CONTAINER_API_KEY",
                "LLAMA_ARG_HOST",
            ] {
                assert!(!output.contains(bad));
            }
            if want.starts_with("LLAMA") {
                assert!(output.contains(&format!("LD_LIBRARY_PATH={CUDA_LD_PATH}")));
            }
        }
    }
    #[tokio::test]
    async fn server_uses_the_warm_cache_only_when_it_is_complete() {
        for warm in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join("out");
            let body = format!("echo \"${{CUDA_CACHE_PATH:-none}}\" > {0}.tmp; mv {0}.tmp {0}", out.display());
            let llama = PodLlama {
                bin: script(dir.path(), "llama-server", &body),
                args: LlamaArgs {
                    model_path: "m".into(),
                    alias: "m".into(),
                    host: "127.0.0.1".into(),
                    port: 1,
                    ctx: 1,
                    ubatch: 1024,
                    spec: process::Spec::Off,
                    engram_offload: false,
                    engram_ram_resident: false,
                    reasoning: process::Reasoning::Default,
                    draft: None,
                    pictures: None,
                    template_guards_input: false,
                    effort: String::new(),
                },
                api_key: String::new(),
                env: vec![("PATH".into(), "/usr/bin:/bin".into())],
                logs: Arc::new(crate::LogRing::new(10)),
                life: CancellationToken::new(),
                now: Mutex::default(),
                health_base: String::new(),
                poll: Duration::from_secs(1),
                warm_cache: ("/warm".into(), Arc::new(AtomicBool::new(warm))),
                read_ahead: true,
                release_cache: Vec::new(),
                gpu: None,
                max_ctx_24gb: 0,
                has_pictures: false,
            };
            llama.start().await.unwrap().await.unwrap().unwrap();
            let want = if warm { "/warm" } else { "none" };
            assert_eq!(std::fs::read_to_string(&out).unwrap().trim(), want);
        }
    }
    #[test]
    fn cache_files_to_release_respects_engram_mmap_mode() {
        let dir = std::path::Path::new("/models");
        let qwen = catalog::get("qwen4-q4").unwrap();
        assert!(cache_files_to_release(qwen, dir, false).is_empty());
        assert_eq!(cache_files_to_release(qwen, dir, true).len(), 3);
        let muse = catalog::get("muse-q4").unwrap();
        assert_eq!(cache_files_to_release(muse, dir, false).len(), 3);
    }
    #[test]
    fn release_file_cache_handles_real_and_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("model.gguf");
        std::fs::write(&real, b"hello model cache").unwrap();
        let missing = dir.path().join("missing.gguf");
        assert_eq!(release_file_cache(&[real, missing]), 1);
    }
    #[tokio::test]
    async fn pod_tunnel_fetches_then_starts() {
        use wiremock::{Mock, MockServer, ResponseTemplate, matchers::any};
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string("#!/bin/sh\necho \"$@\"\n"))
            .mount(&server)
            .await;
        let dir = tempfile::tempdir().unwrap();
        let logs = Arc::new(LogRing::new(10));
        let t = PodTunnel {
            bin: dir.path().join("bin/cloudflared"),
            url: server.uri(),
            token: "test".into(),
            env: vec![],
            logs: logs.clone(),
        };
        t.start(CancellationToken::new(), CancellationToken::new())
            .await
            .unwrap()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(logs.tail(1), ["[cloudflared] tunnel --no-autoupdate run"]);
    }
    #[tokio::test]
    async fn bundled_tunnel_runs_existing_binary_and_never_fetches() {
        let dir = tempfile::tempdir().unwrap();
        let bin = script(dir.path(), "cloudflared", "echo \"$@\"");
        let logs = Arc::new(LogRing::new(10));
        let tunnel = PodTunnel {
            bin: bin.clone(),
            url: String::new(),
            token: "fixture".into(),
            env: vec![],
            logs: logs.clone(),
        };
        tunnel
            .start(CancellationToken::new(), CancellationToken::new())
            .await
            .unwrap()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(logs.tail(1), ["[cloudflared] tunnel --no-autoupdate run"]);
        std::fs::remove_file(&bin).unwrap();
        assert!(
            tunnel
                .start(CancellationToken::new(), CancellationToken::new())
                .await
                .is_err()
        );
        assert!(!bin.exists(), "missing bundled binary must not be downloaded");
        let target = script(dir.path(), "other", "exit 0");
        std::os::unix::fs::symlink(target, &bin).unwrap();
        assert!(
            tunnel
                .start(CancellationToken::new(), CancellationToken::new())
                .await
                .is_err()
        );
    }
    #[test]
    fn wave1_blackwell_pro_engine_preparation_and_download_routing() {
        let clean = vec![("PATH".to_owned(), "/usr/bin:/bin".to_owned())];
        let hw_5090 = crate::host::parse_gpu_probe("NVIDIA GeForce RTX 5090, 32607, 12.0").unwrap();
        let hw_pro4500 = crate::host::parse_gpu_probe("NVIDIA RTX PRO 4500 Blackwell, 32619, 12.0").unwrap();
        let hw_pro4000 = crate::host::parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0").unwrap();
        let hw_pro5000 = crate::host::parse_gpu_probe("NVIDIA RTX PRO 5000 Blackwell, 49140, 12.0").unwrap();

        let (q4, q4_cfg) = started("qwen4-q4", "65536");
        let (q3, q3_cfg) = started("qwen4-q3", "65536");
        let (muse, muse_cfg_262) = started("muse-q4", "262144");
        let (_, muse_cfg_131) = started("muse-q4", "131072");

        // RTX 5090, RTX PRO 4500 (32 GB), and RTX PRO 5000 (48 GB): 100% identical to 0.5.4.
        for hw in [&hw_5090, &hw_pro4500, &hw_pro5000] {
            let prep_q4 = prepare_engine_for_gpu(q4, &q4_cfg, &clean, true, Some(hw)).unwrap();
            assert_eq!(prep_q4.tier, catalog::VramTier::Gb32Plus);
            assert_eq!(prep_q4.ctx, 65_536);
            assert_eq!(prep_q4.min_free_mib, 27_819);
            assert_eq!(
                prep_q4.engine_env,
                vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("ICEPICK_ON".into(), "row-groups,experts-i8,pictures-host".into()),
                ]
            );

            let prep_muse = prepare_engine_for_gpu(muse, &muse_cfg_262, &clean, false, Some(hw)).unwrap();
            assert_eq!(prep_muse.tier, catalog::VramTier::Gb32Plus);
            assert_eq!(prep_muse.ctx, 262_144);
            assert_eq!(prep_muse.min_free_mib, 22_839);
            assert_eq!(
                prep_muse.engine_env,
                vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("ICEPICK_OFF".into(), "prompt-small".into()),
                    ("ICEPICK_ON".into(), "fp4-flow,nv-int8,look-i8".into()),
                ]
            );

            let prep_q3 = prepare_engine_for_gpu(q3, &q3_cfg, &clean, true, Some(hw)).unwrap();
            assert_eq!(prep_q3.ctx, 65_536);
            assert_eq!(prep_q3.min_free_mib, 22_709);
        }

        // RTX PRO 4000 (24,467 MiB, sm_120):
        // 1) muse-q4 auto-adds pictures-host (keeping fp4-flow,nv-int8,look-i8), caps ctx <= 131K,
        //    and lowers min_free_mib to 21,252 MiB.
        let prep_m24 = prepare_engine_for_gpu(muse, &muse_cfg_262, &clean, false, Some(&hw_pro4000)).unwrap();
        assert_eq!(prep_m24.tier, catalog::VramTier::Gb24);
        assert_eq!(prep_m24.ctx, 131_072);
        assert_eq!(prep_m24.min_free_mib, 21_252);
        assert_eq!(
            prep_m24.engine_env,
            vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                ("ICEPICK_OFF".into(), "prompt-small".into()),
                ("ICEPICK_ON".into(), "fp4-flow,nv-int8,look-i8,pictures-host".into()),
            ]
        );
        assert!(prep_m24.server_args.to_args().windows(2).any(|w| w == ["-c", "131072"]));
        let prep_m24_default = prepare_engine_for_gpu(muse, &muse_cfg_131, &clean, false, Some(&hw_pro4000)).unwrap();
        assert_eq!(prep_m24_default.ctx, 131_072);

        // 2) qwen4-q3 passes cleanly with ubatch=2048, ctx=65536, min_free_mib=22,709 MiB.
        let prep_q3_24 = prepare_engine_for_gpu(q3, &q3_cfg, &clean, false, Some(&hw_pro4000)).unwrap();
        assert_eq!(prep_q3_24.tier, catalog::VramTier::Gb24);
        assert_eq!(prep_q3_24.ctx, 65_536);
        assert_eq!(prep_q3_24.min_free_mib, 22_709);
        assert_eq!(
            prep_q3_24.engine_env,
            vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                ("ICEPICK_ON".into(), "row-groups,experts-i8,pictures-host".into()),
            ]
        );
        let q3_argv = prep_q3_24.server_args.to_args();
        assert!(q3_argv.windows(2).any(|w| w == ["-ub", "2048"]), "{q3_argv:?}");
        assert!(q3_argv.windows(2).any(|w| w == ["-c", "65536"]), "{q3_argv:?}");
        assert!(
            q3_argv
                .windows(2)
                .any(|w| w == ["--mmproj", "/models/mmproj-Qwen4-35B-A3B-BF16.gguf"]),
            "{q3_argv:?}"
        );

        // 3) qwen4-q4 (27,819 MiB) is cleanly rejected on RTX PRO 4000 with a clear VRAM error.
        let err_q4 = prepare_engine_for_gpu(q4, &q4_cfg, &clean, false, Some(&hw_pro4000))
            .err()
            .unwrap()
            .to_string();
        assert!(
            err_q4.contains("27819 MiB") && err_q4.contains("24467 MiB") && err_q4.contains("qwen4-q3"),
            "{err_q4}"
        );

        // qwen4-q3 downloads straight from Hugging Face via RoutedDownload (never R2).
        assert_eq!(model_download(q3, &q3_cfg).1, crate::routed::HUGGING_FACE);
        for (f, spec) in single_source_files(q3, None).iter().zip(q3.files()) {
            assert_eq!(f.urls, [q3.hf_url(&spec.file)]);
        }
    }
    #[tokio::test]
    async fn pod_gpu_check_and_llama_handle_rtx_pro_4000_4500_5000() {
        let dir = tempfile::tempdir().unwrap();
        let muse = catalog::get("muse-q4").unwrap();
        let q3 = catalog::get("qwen4-q3").unwrap();
        let q4 = catalog::get("qwen4-q4").unwrap();

        let smi_pro4000 = script(dir.path(), "smi-pro4000", "echo 'NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0'");
        let smi_pro4500 = script(dir.path(), "smi-pro4500", "echo 'NVIDIA RTX PRO 4500 Blackwell, 32619, 12.0'");
        let smi_pro5000 = script(dir.path(), "smi-pro5000", "echo 'NVIDIA RTX PRO 5000 Blackwell, 49140, 12.0'");
        let llama_list_pro4000 = script(
            dir.path(),
            "llama-list-pro4000",
            // 22,800 MiB free: below 32 GB muse-q4 min_free_mib (22,839),
            // but comfortably above Gb24 pictures-host muse-q4 (21,252) and qwen4-q3 (22,709)!
            "echo 'CUDA0: NVIDIA RTX PRO 4000 Blackwell (24467 MiB, 22800 MiB free)'",
        );
        let llama_list_32gb = script(
            dir.path(),
            "llama-list-32gb",
            "echo 'CUDA0: NVIDIA RTX PRO 4500 Blackwell (32619 MiB, 31500 MiB free)'",
        );

        // muse-q4 on RTX PRO 4000 passes PodGpuCheck with 22,800 MiB free because Gb24 lowers
        // min_free_mib from 22,839 -> 21,252 MiB even when probed late inside PodGpuCheck!
        let detected = Arc::new(OnceLock::new());
        let mut c_muse = GpuCheckCfg::pod(
            muse,
            Spec::DflashNgram,
            vec![("PATH".into(), "/bin:/usr/bin".into())],
            Arc::new(LogRing::new(50)),
        );
        c_muse.llama_bin = llama_list_pro4000.clone();
        c_muse.nvidia_smi = Some(smi_pro4000.clone());
        c_muse.detected_gpu = Some(detected.clone());
        PodGpuCheck(c_muse).check(CancellationToken::new()).await.unwrap();
        assert_eq!(detected.get().unwrap().tier, catalog::VramTier::Gb24);
        assert_eq!(detected.get().unwrap().arch, Some(catalog::GpuArch::BlackwellSm120));

        // qwen4-q3 on RTX PRO 4000 passes PodGpuCheck (22,709 <= 22,800).
        let mut c_q3 = GpuCheckCfg::pod_for_tier(
            q3,
            Spec::MtpNgram,
            catalog::VramTier::Gb24,
            vec![("PATH".into(), "/bin:/usr/bin".into())],
            Arc::new(LogRing::new(50)),
        );
        c_q3.llama_bin = llama_list_pro4000.clone();
        c_q3.nvidia_smi = Some(smi_pro4000.clone());
        PodGpuCheck(c_q3).check(CancellationToken::new()).await.unwrap();

        // qwen4-q4 on RTX PRO 4000 fails immediately without retrying.
        let mut c_q4 = GpuCheckCfg::pod(
            q4,
            Spec::MtpNgram,
            vec![("PATH".into(), "/bin:/usr/bin".into())],
            Arc::new(LogRing::new(50)),
        );
        c_q4.llama_bin = llama_list_pro4000;
        c_q4.nvidia_smi = Some(smi_pro4000);
        c_q4.give_up_after = Duration::from_secs(60);
        c_q4.retry_every = Duration::from_secs(60);
        let err = within(Duration::from_secs(5), PodGpuCheck(c_q4).check(CancellationToken::new()))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("27819 MiB") && err.to_string().contains("24467 MiB"),
            "{err}"
        );

        // RTX PRO 4500 (32 GB) and RTX PRO 5000 (48 GB) pass PodGpuCheck for qwen4-q4.
        for smi in [&smi_pro4500, &smi_pro5000] {
            let mut c = GpuCheckCfg::pod(
                q4,
                Spec::MtpNgram,
                vec![("PATH".into(), "/bin:/usr/bin".into())],
                Arc::new(LogRing::new(50)),
            );
            c.llama_bin = llama_list_32gb.clone();
            c.nvidia_smi = Some(smi.clone());
            PodGpuCheck(c).check(CancellationToken::new()).await.unwrap();
        }

        // PodLlama applies late-detected RTX PRO 4000 pictures-host injection and 131K ctx cap.
        let out = dir.path().join("launch.txt");
        let dump_bin = script(
            dir.path(),
            "llama-dump",
            &format!("printf '%s\\n%s\\n' \"${{ICEPICK_ON:-none}}\" \"$*\" > '{}'", out.display()),
        );
        let llama = PodLlama {
            bin: dump_bin,
            args: LlamaArgs {
                ctx: 262_144,
                ..LlamaArgs::of(muse, "/models/m.gguf".into(), "/models/d.gguf".into(), Spec::DflashNgram)
            },
            api_key: "k".into(),
            env: vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                ("ICEPICK_ON".into(), "fp4-flow,nv-int8,look-i8".into()),
            ],
            logs: Arc::new(LogRing::new(20)),
            life: CancellationToken::new(),
            now: Mutex::default(),
            health_base: String::new(),
            poll: Duration::from_secs(1),
            warm_cache: Default::default(),
            read_ahead: false,
            release_cache: Vec::new(),
            gpu: Some(detected),
            max_ctx_24gb: muse.longest_ctx_for_tier(catalog::VramTier::Gb24),
            has_pictures: muse.pictures.is_some(),
        };
        llama.start().await.unwrap().await.unwrap().unwrap();
        let captured = std::fs::read_to_string(&out).unwrap();
        let lines: Vec<&str> = captured.lines().collect();
        assert_eq!(lines[0], "fp4-flow,nv-int8,look-i8,pictures-host");
        assert!(lines[1].contains("-c 131072"), "{}", lines[1]);
    }
    #[test]
    fn wave2_ampere_ada_24gb_48gb_engine_preparation() {
        let clean = vec![("PATH".to_owned(), "/usr/bin:/bin".to_owned())];
        let hw_3090 = crate::host::parse_gpu_probe("NVIDIA GeForce RTX 3090, 24576, 8.6").unwrap();
        let hw_a5000 = crate::host::parse_gpu_probe("NVIDIA RTX A5000, 24564, 8.6").unwrap();
        let hw_4090 = crate::host::parse_gpu_probe("NVIDIA GeForce RTX 4090, 24564, 8.9").unwrap();
        let hw_a6000 = crate::host::parse_gpu_probe("NVIDIA RTX A6000, 49140, 8.6").unwrap();
        let hw_a40 = crate::host::parse_gpu_probe("NVIDIA A40, 46068, 8.6").unwrap();

        let (q4, q4_cfg) = started("qwen4-q4", "65536");
        let (q3, q3_cfg) = started("qwen4-q3", "65536");
        let (muse_nvfp4, muse_nvfp4_cfg) = started("muse-q4", "131072");
        let (muse_int4, muse_int4_cfg_262) = started("muse-int4", "262144");

        // 24 GB Ampere/Ada (RTX 3090, RTX A5000, RTX 4090):
        // - muse-int4 auto-injects pictures-host, caps ctx <= 131K, min_free_mib = 21,252
        // - qwen4-q3 strips Blackwell-only experts-i8 -> row-groups,pictures-host, min_free_mib = 22,709
        // - qwen4-q4 (27,819) and muse-q4 (NVFP4) are rejected
        for hw in [&hw_3090, &hw_a5000, &hw_4090] {
            let prep_m = prepare_engine_for_gpu(muse_int4, &muse_int4_cfg_262, &clean, false, Some(hw)).unwrap();
            assert_eq!(prep_m.tier, catalog::VramTier::Gb24);
            assert_eq!(prep_m.ctx, 131_072);
            assert_eq!(prep_m.min_free_mib, 21_252);
            assert_eq!(
                prep_m.engine_env,
                vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("ICEPICK_OFF".into(), "prompt-small".into()),
                    ("ICEPICK_ON".into(), "pictures-host".into()),
                ]
            );
            assert_eq!(prep_m.warmup_files[0].path, PathBuf::from("/models/warmup-muse.gguf"));

            let prep_q3 = prepare_engine_for_gpu(q3, &q3_cfg, &clean, false, Some(hw)).unwrap();
            assert_eq!(prep_q3.tier, catalog::VramTier::Gb24);
            assert_eq!(prep_q3.ctx, 65_536);
            assert_eq!(prep_q3.min_free_mib, 22_709);
            assert_eq!(
                prep_q3.engine_env,
                vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("ICEPICK_ON".into(), "row-groups,pictures-host".into()),
                ]
            );

            assert!(prepare_engine_for_gpu(q4, &q4_cfg, &clean, false, Some(hw)).is_err());
            assert!(prepare_engine_for_gpu(muse_nvfp4, &muse_nvfp4_cfg, &clean, false, Some(hw)).is_err());
        }

        // 48 GB Ampere (RTX A6000, A40):
        // - qwen4-q4 passes with experts-i8 stripped -> row-groups,pictures-host
        // - muse-int4 passes at 262K without pictures-host (min_free_mib = 22,839)
        // - muse-q4 (NVFP4) is rejected on architecture
        for hw in [&hw_a6000, &hw_a40] {
            let prep_q4 = prepare_engine_for_gpu(q4, &q4_cfg, &clean, true, Some(hw)).unwrap();
            assert_eq!(prep_q4.tier, catalog::VramTier::Gb32Plus);
            assert_eq!(prep_q4.ctx, 65_536);
            assert_eq!(prep_q4.min_free_mib, 27_819);
            assert_eq!(
                prep_q4.engine_env,
                vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("ICEPICK_ON".into(), "row-groups,pictures-host".into()),
                ]
            );

            let prep_m = prepare_engine_for_gpu(muse_int4, &muse_int4_cfg_262, &clean, false, Some(hw)).unwrap();
            assert_eq!(prep_m.tier, catalog::VramTier::Gb32Plus);
            assert_eq!(prep_m.ctx, 262_144);
            assert_eq!(prep_m.min_free_mib, 22_839);
            assert_eq!(
                prep_m.engine_env,
                vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("ICEPICK_OFF".into(), "prompt-small".into()),
                ]
            );

            assert!(prepare_engine_for_gpu(muse_nvfp4, &muse_nvfp4_cfg, &clean, false, Some(hw)).is_err());
        }

        // muse-int4 downloads straight from Hugging Face via RoutedDownload.
        assert_eq!(model_download(muse_int4, &muse_int4_cfg_262).1, crate::routed::HUGGING_FACE);
    }
    #[tokio::test]
    async fn pod_gpu_check_and_llama_handle_24gb_ampere_ada_and_busy_gate() {
        let dir = tempfile::tempdir().unwrap();
        let muse_int4 = catalog::get("muse-int4").unwrap();
        let q3 = catalog::get("qwen4-q3").unwrap();
        let q4 = catalog::get("qwen4-q4").unwrap();
        let muse_nvfp4 = catalog::get("muse-q4").unwrap();

        let smi_3090 = script(dir.path(), "smi-3090", "echo 'NVIDIA GeForce RTX 3090, 24576, 8.6'");
        let smi_4090 = script(dir.path(), "smi-4090", "echo 'NVIDIA GeForce RTX 4090, 24564, 8.9'");
        // Below the 24 GB tier: refused before any model is looked at.
        let smi_a4500 = script(dir.path(), "smi-a4500", "echo 'NVIDIA RTX A4500, 20475, 8.6'");
        let llama_list_clean = script(
            dir.path(),
            "llama-list-clean",
            "echo 'CUDA0: NVIDIA GeForce RTX 4090 (24564 MiB, 24100 MiB free)'",
        );
        // Busy card: only 21,000 MiB free (< 21,252 MiB required for muse-int4).
        let llama_list_busy = script(
            dir.path(),
            "llama-list-busy",
            "echo 'CUDA0: NVIDIA GeForce RTX 3090 (24576 MiB, 21000 MiB free)'",
        );

        // muse-int4 and qwen4-q3 pass PodGpuCheck on both RTX 3090 and RTX 4090.
        for smi in [&smi_3090, &smi_4090] {
            let detected = Arc::new(OnceLock::new());
            let mut c_m = GpuCheckCfg::pod(
                muse_int4,
                Spec::DflashNgram,
                vec![("PATH".into(), "/bin:/usr/bin".into())],
                Arc::new(LogRing::new(50)),
            );
            c_m.llama_bin = llama_list_clean.clone();
            c_m.nvidia_smi = Some(smi.clone());
            c_m.detected_gpu = Some(detected.clone());
            PodGpuCheck(c_m).check(CancellationToken::new()).await.unwrap();
            assert_eq!(detected.get().unwrap().tier, catalog::VramTier::Gb24);

            let mut c_q3 = GpuCheckCfg::pod(
                q3,
                Spec::MtpNgram,
                vec![("PATH".into(), "/bin:/usr/bin".into())],
                Arc::new(LogRing::new(50)),
            );
            c_q3.llama_bin = llama_list_clean.clone();
            c_q3.nvidia_smi = Some(smi.clone());
            PodGpuCheck(c_q3).check(CancellationToken::new()).await.unwrap();
        }

        // Busy 24 GB card with 21,000 MiB free rejects muse-int4 (needs 21,252 MiB).
        let mut c_busy = GpuCheckCfg::pod(
            muse_int4,
            Spec::DflashNgram,
            vec![("PATH".into(), "/bin:/usr/bin".into())],
            Arc::new(LogRing::new(50)),
        );
        c_busy.llama_bin = llama_list_busy;
        c_busy.nvidia_smi = Some(smi_3090);
        let err = PodGpuCheck(c_busy).check(CancellationToken::new()).await.unwrap_err();
        assert!(
            err.to_string().contains("21000 MiB") && err.to_string().contains("21252 MiB"),
            "{err}"
        );

        // qwen4-q4 and muse-q4 fail immediately on 24 GB Ada without retrying, and so does every
        // model on a card below the 24 GB tier.
        for (model, spec, smi, needle) in [
            (q4, Spec::MtpNgram, &smi_4090, "27819 MiB"),
            (muse_nvfp4, Spec::DflashNgram, &smi_4090, "Blackwell"),
            (muse_int4, Spec::DflashNgram, &smi_a4500, "22528 MiB"),
        ] {
            let mut c = GpuCheckCfg::pod(
                model,
                spec,
                vec![("PATH".into(), "/bin:/usr/bin".into())],
                Arc::new(LogRing::new(50)),
            );
            c.llama_bin = llama_list_clean.clone();
            c.nvidia_smi = Some(smi.clone());
            c.give_up_after = Duration::from_secs(60);
            c.retry_every = Duration::from_secs(60);
            let err = within(Duration::from_secs(5), PodGpuCheck(c).check(CancellationToken::new()))
                .await
                .unwrap_err();
            assert!(err.to_string().contains(needle), "{err}");
        }

        // Late-detected 24 GB Ada in PodLlama: muse-int4 caps 262K -> 131K + pictures-host;
        // qwen4-q3 keeps 65K and loses experts-i8.
        let detected_ada = Arc::new(OnceLock::new());
        let _ = detected_ada.set(crate::host::parse_gpu_probe("NVIDIA GeForce RTX 4090, 24564, 8.9").unwrap());
        let out_m = dir.path().join("launch-muse.txt");
        let dump_m = script(
            dir.path(),
            "llama-dump-m",
            &format!("printf '%s\\n%s\\n' \"${{ICEPICK_ON:-none}}\" \"$*\" > '{}'", out_m.display()),
        );
        let llama_m = PodLlama {
            bin: dump_m,
            args: LlamaArgs {
                ctx: 262_144,
                ..LlamaArgs::of(muse_int4, "/models/m.gguf".into(), "/models/d.gguf".into(), Spec::DflashNgram)
            },
            api_key: "k".into(),
            env: vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                ("ICEPICK_OFF".into(), "prompt-small".into()),
            ],
            logs: Arc::new(LogRing::new(20)),
            life: CancellationToken::new(),
            now: Mutex::default(),
            health_base: String::new(),
            poll: Duration::from_secs(1),
            warm_cache: Default::default(),
            read_ahead: false,
            release_cache: Vec::new(),
            gpu: Some(detected_ada.clone()),
            max_ctx_24gb: muse_int4.longest_ctx_for_tier(catalog::VramTier::Gb24),
            has_pictures: muse_int4.pictures.is_some(),
        };
        llama_m.start().await.unwrap().await.unwrap().unwrap();
        let cap_m = std::fs::read_to_string(&out_m).unwrap();
        let lines_m: Vec<&str> = cap_m.lines().collect();
        assert_eq!(lines_m[0], "pictures-host");
        assert!(lines_m[1].contains("-c 131072"), "{}", lines_m[1]);

        let out_q = dir.path().join("launch-q3.txt");
        let dump_q = script(
            dir.path(),
            "llama-dump-q3",
            &format!("printf '%s\\n%s\\n' \"${{ICEPICK_ON:-none}}\" \"$*\" > '{}'", out_q.display()),
        );
        let llama_q = PodLlama {
            bin: dump_q,
            args: LlamaArgs {
                ctx: 65_536,
                ..LlamaArgs::of(q3, "/models/q.gguf".into(), String::new(), Spec::MtpNgram)
            },
            api_key: "k".into(),
            env: vec![
                ("PATH".into(), "/usr/bin:/bin".into()),
                ("ICEPICK_ON".into(), "row-groups,experts-i8,pictures-host".into()),
            ],
            logs: Arc::new(LogRing::new(20)),
            life: CancellationToken::new(),
            now: Mutex::default(),
            health_base: String::new(),
            poll: Duration::from_secs(1),
            warm_cache: Default::default(),
            read_ahead: false,
            release_cache: Vec::new(),
            gpu: Some(detected_ada),
            max_ctx_24gb: q3.longest_ctx_for_tier(catalog::VramTier::Gb24),
            has_pictures: q3.pictures.is_some(),
        };
        llama_q.start().await.unwrap().await.unwrap().unwrap();
        let cap_q = std::fs::read_to_string(&out_q).unwrap();
        let lines_q: Vec<&str> = cap_q.lines().collect();
        assert_eq!(lines_q[0], "row-groups,pictures-host");
        assert!(lines_q[1].contains("-c 65536"), "{}", lines_q[1]);
    }
}
