use crate::{Error, LogSource, Result};
use icepick_proto::catalog::{ComputeCap, GpuArch, MAX_CTX_24GB, Model, VramTier};
use std::{path::Path, process::Stdio};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, BufReader},
    process::Command,
    sync::oneshot,
};
use tokio_util::sync::CancellationToken;

pub struct CleanEnv;
impl CleanEnv {
    pub fn is_stripped(key: &str) -> bool {
        key.starts_with("LLAMA_ARG_")
            || (key.starts_with("ICEPICK_") && !matches!(key, "ICEPICK_ON" | "ICEPICK_OFF" | "ICEPICK_STAMPS"))
            || key == "LD_LIBRARY_PATH"
            || key.ends_with("_API_KEY")
            || key.ends_with("_TOKEN")
    }
    pub fn filter<I: IntoIterator<Item = (String, String)>>(env: I) -> Vec<(String, String)> {
        env.into_iter().filter(|(key, _)| !Self::is_stripped(key)).collect()
    }
}
pub fn clean_env() -> Vec<(String, String)> {
    CleanEnv::filter(std::env::vars())
}

/// `ICEPICK_ON` flags backed by Blackwell (`sm_120`, CC 12.0) kernels or Hopper+ TMA/mbarrier
/// paths that must be stripped if a `< sm_120` card (Ampere/Ada) ever reaches `process.rs`.
pub const BLACKWELL_ONLY_FLAGS: &[&str] = &[
    "fp4-flow",
    "nv-int8",
    "q4-int8",
    "q4-int8-glu",
    "q4-flow",
    "look-i8",
    "experts-i8",
    "gdn-half",
    "mixer-prefetch",
    "q8-line",
    "stream-weights",
];

pub fn is_blackwell_only_flag(flag: &str) -> bool {
    BLACKWELL_ONLY_FLAGS.contains(&flag)
}

/// Filter a comma-separated `ICEPICK_ON` list for `cc`.
/// Blackwell (`sm_120+`) passes through untouched; `< sm_120` strips Blackwell-only flags.
pub fn filter_icepick_on(raw: &str, cc: ComputeCap) -> String {
    if cc.is_blackwell() {
        return raw.to_owned();
    }
    raw.split(',')
        .map(str::trim)
        .filter(|flag| !flag.is_empty() && !is_blackwell_only_flag(flag))
        .collect::<Vec<_>>()
        .join(",")
}

/// Ensure `flag` is present in a comma-separated `ICEPICK_ON` value without duplicating it.
pub fn ensure_icepick_flag(raw: &str, flag: &str) -> String {
    let mut flags: Vec<&str> = raw.split(',').map(str::trim).filter(|f| !f.is_empty()).collect();
    if !flags.contains(&flag) {
        flags.push(flag);
    }
    flags.join(",")
}

/// Filter `ICEPICK_ON` in an engine environment for `cc`.
/// Leaves `sm_120+` environments 100% untouched. Removes `ICEPICK_ON` when no flags remain.
pub fn filter_engine_env(env: &[(String, String)], cc: ComputeCap) -> Vec<(String, String)> {
    if cc.is_blackwell() {
        return env.to_vec();
    }
    let mut out = Vec::with_capacity(env.len());
    for (key, value) in env {
        if key == "ICEPICK_ON" {
            let filtered = filter_icepick_on(value, cc);
            if !filtered.is_empty() {
                out.push((key.clone(), filtered));
            }
        } else {
            out.push((key.clone(), value.clone()));
        }
    }
    out
}

/// Prepare engine environment for the detected GPU architecture and VRAM tier:
/// - On `Gb32Plus` with Blackwell (`sm_120`) or unknown arch: returns `env` 100% untouched.
/// - On `< sm_120`: strips Blackwell-only `ICEPICK_ON` flags.
/// - On `Gb24` with a vision model (`has_pictures`): ensures `pictures-host` is set in
///   `ICEPICK_ON` while preserving all existing supported flags (e.g. `fp4-flow,nv-int8,look-i8`).
pub fn prepare_engine_env(
    env: &[(String, String)],
    arch: Option<GpuArch>,
    tier: VramTier,
    has_pictures: bool,
) -> Vec<(String, String)> {
    let mut out = match arch {
        Some(GpuArch::AmpereSm86) => filter_engine_env(env, ComputeCap::AMPERE_SM86),
        Some(GpuArch::AdaSm89) => filter_engine_env(env, ComputeCap::ADA_SM89),
        Some(GpuArch::BlackwellSm120) | None => env.to_vec(),
    };
    if has_pictures && tier.needs_pictures_host() {
        if let Some((_, value)) = out.iter_mut().find(|(k, _)| k == "ICEPICK_ON") {
            *value = ensure_icepick_flag(value, "pictures-host");
        } else {
            out.push(("ICEPICK_ON".into(), "pictures-host".into()));
        }
    }
    out
}

/// Enforce the safe context cap for the detected VRAM tier.
/// Leaves `Gb32Plus` (RTX 5090, RTX PRO 4500/5000/6000, RTX A6000, A40) untouched;
/// clamps `Gb24` to `131,072` (Muse) or `65,536` (Qwen4).
pub fn cap_ctx_for_gpu(model: &Model, requested_ctx: i64, tier: VramTier) -> i64 {
    match tier {
        VramTier::Gb32Plus => requested_ctx,
        VramTier::Gb24 => requested_ctx.min(model.longest_ctx_for_tier(tier)),
    }
}

/// Enforce a precomputed 24 GB context limit for the detected VRAM tier.
pub fn cap_ctx_for_limit(requested_ctx: i64, max_ctx_24gb: i64, tier: VramTier) -> i64 {
    match tier {
        VramTier::Gb32Plus => requested_ctx,
        VramTier::Gb24 => {
            let limit = if max_ctx_24gb > 0 { max_ctx_24gb } else { MAX_CTX_24GB };
            requested_ctx.min(limit)
        }
    }
}

// The verifier can round differently as the number of draft tokens changes.
// Keep the MTP depth at two for the output checks in docs/icepick-0.1-validation.md.
// Context n-gram lookup remains enabled.
pub const MTP_DRAFT_MAX: u32 = 4;
pub const MTP_DRAFT_BASE: u32 = 2;
/// The guesses come from the most common words only: they are ready sooner, and the model still chooses from all of them.
pub const MTP_DRAFT_VOCAB: u32 = 81_920;
pub const NGRAM_MATCH: u32 = 24;
pub const NGRAM_MIN: u32 = 48;
pub const NGRAM_MAX: u32 = 79;
// The MTP context needs VRAM on top of off: 23,368 -> 24,838 MiB with 5 drafts at
// ctx 65,536 in the same sweep. n-gram lookup used none. Fewer guesses do not need less:
// Qwen4 reserves the same buffers with 2 and with 4.
pub const MTP_VRAM_MIB: i64 = 1536;
pub use icepick_proto::catalog::ENGRAM_RAM_MIN_BYTES;
// Cgroup v1 reports ~i64::MAX when no memory limit is set; ignore >= 1 PiB.
const CGROUP_UNLIMITED_FLOOR: u64 = 1 << 50;

pub fn parse_cgroup_memory_limit(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    let bytes = trimmed.parse::<u64>().ok()?;
    (bytes > 0 && bytes < CGROUP_UNLIMITED_FLOOR).then_some(bytes)
}

pub fn parse_meminfo_total_bytes(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    kib.checked_mul(1024)
}

pub fn effective_ram_bytes_from(cgroup_v2: Option<&str>, cgroup_v1: Option<&str>, meminfo: Option<&str>) -> Option<u64> {
    [
        cgroup_v2.and_then(parse_cgroup_memory_limit),
        cgroup_v1.and_then(parse_cgroup_memory_limit),
        meminfo.and_then(parse_meminfo_total_bytes),
    ]
    .into_iter()
    .flatten()
    .min()
}

pub fn effective_ram_bytes() -> Option<u64> {
    let v2 = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok();
    let v1 = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes").ok();
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
    effective_ram_bytes_from(v2.as_deref(), v1.as_deref(), meminfo.as_deref())
}

pub fn engram_ram_resident_for(ram_bytes: Option<u64>) -> bool {
    ram_bytes.is_some_and(|b| b >= ENGRAM_RAM_MIN_BYTES)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reasoning {
    /// Leave llama-server at the model's default thinking policy (on for Qwen4).
    #[default]
    Default,
    Off,
    On,
    Auto,
}
impl Reasoning {
    pub const VALID: &'static str = "off, on, auto";
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "" => Ok(Self::Default),
            "off" => Ok(Self::Off),
            "on" => Ok(Self::On),
            "auto" => Ok(Self::Auto),
            _ => Err(format!("want one of {}, got {s:?}", Self::VALID)),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Off => "off",
            Self::On => "on",
            Self::Auto => "auto",
        }
    }
    pub fn args(self) -> Vec<String> {
        match self {
            Self::Default => Vec::new(),
            Self::Off | Self::On | Self::Auto => {
                vec!["--reasoning".to_owned(), self.as_str().to_owned()]
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Spec {
    Off,
    Mtp,
    Ngram,
    #[default]
    MtpNgram,
    /// The draft model of the catalog entry, with the flags that stand there.
    DflashNgram,
}
impl Spec {
    pub const VALID: &'static str = "off, mtp, ngram, mtp-ngram, dflash-ngram";
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s {
            "" => Ok(Self::default()),
            "off" => Ok(Self::Off),
            "mtp" => Ok(Self::Mtp),
            "ngram" => Ok(Self::Ngram),
            "mtp-ngram" => Ok(Self::MtpNgram),
            "dflash-ngram" => Ok(Self::DflashNgram),
            _ => Err(format!("want one of {}, got {s:?}", Self::VALID)),
        }
    }
    /// Empty: the way of the model. One that the model has not got is an error.
    pub fn for_model(s: &str, model: &Model) -> std::result::Result<Self, String> {
        let own = if model.draft.is_some() {
            Self::DflashNgram
        } else {
            Self::MtpNgram
        };
        if s.is_empty() {
            return Ok(own);
        }
        match (Self::parse(s)?, own) {
            (Self::Mtp | Self::MtpNgram, Self::DflashNgram) => Err(format!(
                "{} drafts with a model of its own: want one of off, ngram, dflash-ngram, got {s:?}",
                model.id
            )),
            (Self::DflashNgram, Self::MtpNgram) => Err(format!(
                "{} has no draft model: want one of off, mtp, ngram, mtp-ngram, got {s:?}",
                model.id
            )),
            (spec, _) => Ok(spec),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::Ngram => "ngram",
            Self::MtpNgram => "mtp-ngram",
            Self::DflashNgram => "dflash-ngram",
        }
    }
    pub fn extra_vram_mib(self, model: &Model) -> i64 {
        match self {
            Self::Mtp | Self::MtpNgram => MTP_VRAM_MIB,
            Self::DflashNgram => model.draft.as_ref().map_or(0, |d| d.vram_mib),
            Self::Off | Self::Ngram => 0,
        }
    }
    /// The flags of the ways that need no second model.
    pub fn args(self) -> Vec<String> {
        let (kind, mtp, ngram) = match self {
            Self::Off | Self::DflashNgram => return Vec::new(),
            Self::Mtp => ("draft-mtp", true, false),
            Self::Ngram => ("ngram-mod", false, true),
            Self::MtpNgram => ("draft-mtp,ngram-mod", true, true),
        };
        let mut args = vec!["--spec-type".to_owned(), kind.to_owned()];
        if mtp {
            for (flag, n) in [
                ("--spec-draft-n-max", MTP_DRAFT_MAX),
                ("--spec-draft-n-base", MTP_DRAFT_BASE),
                ("--spec-draft-vocab", MTP_DRAFT_VOCAB),
            ] {
                args.extend([flag.to_owned(), n.to_string()]);
            }
        }
        if ngram {
            for (flag, n) in [
                ("--spec-ngram-mod-n-match", NGRAM_MATCH),
                ("--spec-ngram-mod-n-min", NGRAM_MIN),
                ("--spec-ngram-mod-n-max", NGRAM_MAX),
            ] {
                args.extend([flag.to_owned(), n.to_string()]);
            }
        }
        args
    }
}

/// The draft model of this start.
#[derive(Clone)]
pub struct DraftArgs {
    pub path: String,
    /// From the catalog.
    pub args: Vec<String>,
}
/// The name of the model in the API, whatever runs: a tool that knows it does not care which model the next GPU has.
/// The desktop program uses it from 0.3.3 on.
pub const API_NAME: &str = "icepick-01";
#[derive(Clone)]
pub struct LlamaArgs {
    pub model_path: String,
    pub alias: String,
    pub host: String,
    pub port: u16,
    pub ctx: i64,
    pub ubatch: i64,
    pub spec: Spec,
    pub engram_offload: bool,
    pub engram_ram_resident: bool,
    pub reasoning: Reasoning,
    pub draft: Option<DraftArgs>,
    /// The file for pictures, and its flags.
    pub pictures: Option<(String, Vec<String>)>,
    pub template_guards_input: bool,
    /// Empty: the template decides.
    pub effort: String,
}
impl LlamaArgs {
    /// The server of a catalog model. `port`, paths and alias differ between the real one and the
    /// one of the warm-up, everything else has to be the same.
    pub fn of(model: &Model, model_path: String, draft_path: String, spec: Spec) -> Self {
        let draft = model.draft.as_ref().filter(|_| spec == Spec::DflashNgram);
        Self {
            model_path,
            // The first name is what the API calls the model. Both are in /v1/models.
            alias: format!("{API_NAME},{}", model.alias),
            host: "127.0.0.1".into(),
            port: 8080,
            ctx: model.usual_ctx(),
            ubatch: model.usual_ubatch(),
            spec,
            engram_offload: model.engram_offload,
            engram_ram_resident: false,
            reasoning: Reasoning::Default,
            draft: draft.map(|d| DraftArgs {
                path: draft_path,
                args: d.args.clone(),
            }),
            // The real server gets it. The one of the warm-up reads no picture.
            pictures: None,
            template_guards_input: model.template_guards_input,
            effort: model.effort.clone(),
        }
    }
    pub fn to_args(&self) -> Vec<String> {
        let port = self.port.to_string();
        let ctx = self.ctx.to_string();
        let ubatch = self.ubatch.to_string();
        let mut args: Vec<String> = [
            "-m",
            &self.model_path,
            "--alias",
            &self.alias,
            "--host",
            &self.host,
            "--port",
            &port,
            "-ngl",
            "99",
            "-c",
            &ctx,
            "--parallel",
            "1",
            "-fa",
            "on",
            "-t",
            "4",
            "-tb",
            "16",
            "-b",
            "4096",
            "-ub",
            &ubatch,
            "--cache-type-k",
            "f16",
            "--cache-type-v",
            "f16",
            "--jinja",
            // Control words inside files and tool results stay plain text.
            "--no-chat-input-special",
            "--metrics",
            "--no-webui",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        if self.template_guards_input {
            args.retain(|a| a != "--no-chat-input-special");
        }
        if self.engram_offload {
            let (load_mode, lazy_mode) = if self.engram_ram_resident {
                ("none", "off")
            } else {
                ("mmap", "on")
            };
            args.extend(
                [
                    "--load-mode",
                    load_mode,
                    "--lazy-mode",
                    lazy_mode,
                    "-ot",
                    "per_layer_token_embd=CPU",
                ]
                .into_iter()
                .map(String::from),
            );
        }
        if !self.effort.is_empty() {
            // Only for requests that name no effort.
            args.append(&mut vec!["--reasoning-effort".into(), self.effort.clone()]);
        }
        args.extend(self.reasoning.args());
        args.extend(self.spec.args());
        if let Some(draft) = &self.draft {
            args.append(&mut draft.args.clone());
            let file = ["-md", &draft.path, "-ngld", "99"].map(String::from);
            args.append(&mut file.into());
        }
        if let Some((path, more)) = &self.pictures {
            args.append(&mut vec!["--mmproj".into(), path.clone()]);
            args.append(&mut more.clone());
        }
        args
    }
}
pub fn last_line(s: &str) -> String {
    let lines = s.trim().lines().collect::<Vec<_>>();
    lines
        .iter()
        .rev()
        .find(|l| l.contains("error") || l.contains("fail"))
        .or_else(|| lines.last())
        .copied()
        .unwrap_or_default()
        .trim()
        .to_owned()
}

pub struct Proc {
    pub pid: u32,
    pub exited: oneshot::Receiver<Result<()>>,
}

async fn drain(r: impl AsyncRead + Unpin, logs: LogSource, tag: Option<&'static str>) -> std::io::Result<()> {
    let mut lines = BufReader::new(r).lines();
    while let Some(line) = lines.next_line().await? {
        let line = if let Some(tag) = tag {
            format!("[{tag}] {line}")
        } else {
            line
        };
        logs.write(format!("{line}\n").as_bytes());
        if tag.is_some() {
            println!("{line}");
        }
    }
    Ok(())
}

pub fn start_process(
    program: &Path,
    args: &[String],
    env: &[(String, String)],
    logs: LogSource,
    tag: Option<&'static str>,
    kill: CancellationToken,
) -> Result<Proc> {
    if kill.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let mut child = Command::new(program)
        .args(args)
        .env_clear()
        .envs(env.iter().cloned())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let pid = child.id().expect("new child has a PID");
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let (tx, exited) = oneshot::channel();
    tokio::spawn(async move {
        let out = tokio::spawn(drain(stdout, logs.clone(), tag));
        let err = tokio::spawn(drain(stderr, logs, tag));
        let status = tokio::select! {
            status = child.wait() => status,
            () = kill.cancelled() => { let _ = child.start_kill(); child.wait().await }
        };
        // Drain before publishing completion, so the last error line is available to the runner.
        let _ = tokio::join!(out, err);
        let result = status.map_err(Error::from).and_then(|status| {
            if status.success() {
                Ok(())
            } else if let Some(code) = status.code() {
                Err(Error::msg(format!("exit status {code}")))
            } else {
                use std::os::unix::process::ExitStatusExt;
                Err(Error::msg(format!("signal: {}", status.signal().unwrap_or_default())))
            }
        });
        let _ = tx.send(result);
    });
    Ok(Proc { pid, exited })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LogRing;
    use std::{sync::Arc, time::Duration};
    #[test]
    fn clean_env() {
        let keys = [
            "LLAMA_ARG_HOST",
            "ICEPICK_MODEL_SSH_KEY",
            "ICEPICK_API_KEY",
            "ICEPICK_BOOT_ID",
            "ICEPICK_PROVIDER",
            "ICEPICK_MODEL_R2",
            "ICEPICK_ON",
            "ICEPICK_OFF",
            "ICEPICK_STAMPS",
            "LLAMA_API_KEY",
            "RUNPOD_API_KEY",
            "CONTAINER_API_KEY",
            "CF_TUNNEL_TOKEN",
            "LD_LIBRARY_PATH",
            "PATH",
            "HOME",
        ];
        let input = keys.map(|k| (k.to_owned(), if k == "PATH" { "/bin" } else { "/root" }.to_owned()));
        assert_eq!(
            CleanEnv::filter(input),
            [
                ("ICEPICK_ON".into(), "/root".into()),
                ("ICEPICK_OFF".into(), "/root".into()),
                ("ICEPICK_STAMPS".into(), "/root".into()),
                ("PATH".into(), "/bin".into()),
                ("HOME".into(), "/root".into())
            ]
        );
    }
    #[test]
    fn llama_args() {
        let m = icepick_proto::catalog::get("qwen4-q4").unwrap();
        let path = format!("/models/{}", m.file);
        assert_eq!(
            LlamaArgs {
                model_path: path.clone(),
                alias: m.alias.clone(),
                host: "127.0.0.1".into(),
                port: 8080,
                ctx: 65536,
                ubatch: 1024,
                spec: Spec::Off,
                engram_offload: false,
                engram_ram_resident: false,
                reasoning: Reasoning::Default,
                draft: None,
                pictures: None,
                template_guards_input: false,
                effort: String::new(),
            }
            .to_args(),
            [
                "-m",
                &path,
                "--alias",
                &m.alias,
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "-ngl",
                "99",
                "-c",
                "65536",
                "--parallel",
                "1",
                "-fa",
                "on",
                "-t",
                "4",
                "-tb",
                "16",
                "-b",
                "4096",
                "-ub",
                "1024",
                "--cache-type-k",
                "f16",
                "--cache-type-v",
                "f16",
                "--jinja",
                "--no-chat-input-special",
                "--metrics",
                "--no-webui"
            ]
        );
        let with_engram_mmap = LlamaArgs {
            model_path: path.clone(),
            alias: m.alias.clone(),
            host: "127.0.0.1".into(),
            port: 8080,
            ctx: 65536,
            ubatch: 1024,
            spec: Spec::Off,
            engram_offload: true,
            engram_ram_resident: false,
            reasoning: Reasoning::Default,
            draft: None,
            pictures: None,
            template_guards_input: false,
            effort: String::new(),
        }
        .to_args();
        assert!(with_engram_mmap.ends_with(&[
            "--load-mode".into(),
            "mmap".into(),
            "--lazy-mode".into(),
            "on".into(),
            "-ot".into(),
            "per_layer_token_embd=CPU".into(),
        ]));
        let with_engram_ram = LlamaArgs {
            model_path: path,
            alias: m.alias.clone(),
            host: "127.0.0.1".into(),
            port: 8080,
            ctx: 65536,
            ubatch: 1024,
            spec: Spec::Off,
            engram_offload: true,
            engram_ram_resident: true,
            reasoning: Reasoning::Off,
            draft: None,
            pictures: None,
            template_guards_input: false,
            effort: String::new(),
        }
        .to_args();
        assert!(with_engram_ram.ends_with(&[
            "--load-mode".into(),
            "none".into(),
            "--lazy-mode".into(),
            "off".into(),
            "-ot".into(),
            "per_layer_token_embd=CPU".into(),
            "--reasoning".into(),
            "off".into(),
        ]));
    }
    #[test]
    fn host_ram_guard_selects_engram_residency_safely() {
        let gib = |n: u64| n * 1024 * 1024 * 1024;
        // 62 GB cgroup v2 limit on a 503 GiB host -> uses minimum (62 GB >= 48 GiB -> RAM resident).
        let ram = effective_ram_bytes_from(
            Some("61999996928\n"),
            None,
            Some("MemTotal:       528103796 kB\nMemFree: 100 kB\n"),
        );
        assert_eq!(ram, Some(61_999_996_928));
        assert!(engram_ram_resident_for(ram));
        // Tight 32 GiB cgroup v2 container on 503 GiB host -> falls back to mmap+lazy.
        let tight = effective_ram_bytes_from(Some(&format!("{}\n", gib(32))), None, Some("MemTotal:       528103796 kB\n"));
        assert_eq!(tight, Some(gib(32)));
        assert!(!engram_ram_resident_for(tight));
        // Uncapped cgroup v2 ("max") and v1 sentinel (~8 EiB) -> uses /proc/meminfo.
        let uncapped = effective_ram_bytes_from(
            Some("max\n"),
            Some("9223372036854771712\n"),
            Some("MemTotal:       67108864 kB\n"),
        );
        assert_eq!(uncapped, Some(gib(64)));
        assert!(engram_ram_resident_for(uncapped));
        // Cgroup v1 real 40 GiB cap beats 64 GiB MemTotal -> falls back to mmap+lazy.
        let v1_cap = effective_ram_bytes_from(None, Some(&format!("{}\n", gib(40))), Some("MemTotal:       67108864 kB\n"));
        assert_eq!(v1_cap, Some(gib(40)));
        assert!(!engram_ram_resident_for(v1_cap));
        // Exact boundary (48 GiB) and unknown (None).
        assert!(engram_ram_resident_for(Some(ENGRAM_RAM_MIN_BYTES)));
        assert!(!engram_ram_resident_for(Some(ENGRAM_RAM_MIN_BYTES - 1)));
        assert!(!engram_ram_resident_for(None));
    }
    #[test]
    fn reasoning_parse_and_args() {
        assert_eq!(Reasoning::parse(""), Ok(Reasoning::Default));
        assert!(Reasoning::Default.args().is_empty());
        for (raw, mode) in [("off", Reasoning::Off), ("on", Reasoning::On), ("auto", Reasoning::Auto)] {
            assert_eq!(Reasoning::parse(raw), Ok(mode));
            assert_eq!(mode.args(), ["--reasoning", raw]);
        }
        assert!(Reasoning::parse("bogus").unwrap_err().contains(Reasoning::VALID));
    }
    #[test]
    fn spec_args() {
        let ngram = [
            "--spec-ngram-mod-n-match",
            &NGRAM_MATCH.to_string(),
            "--spec-ngram-mod-n-min",
            &NGRAM_MIN.to_string(),
            "--spec-ngram-mod-n-max",
            &NGRAM_MAX.to_string(),
        ]
        .map(String::from);
        let mtp = [
            "--spec-draft-n-max",
            "4",
            "--spec-draft-n-base",
            "2",
            "--spec-draft-vocab",
            "81920",
        ]
        .map(String::from);
        let with = |kind: &str, parts: &[&[String]]| {
            let mut v = vec!["--spec-type".to_owned(), kind.to_owned()];
            parts.iter().for_each(|p| v.extend_from_slice(p));
            v
        };
        for (spec, want) in [
            (Spec::Off, Vec::new()),
            (Spec::Mtp, with("draft-mtp", &[&mtp])),
            (Spec::Ngram, with("ngram-mod", &[&ngram])),
            (Spec::MtpNgram, with("draft-mtp,ngram-mod", &[&mtp, &ngram])),
        ] {
            assert_eq!(spec.args(), want, "{spec:?}");
        }
    }
    #[test]
    fn spec_parse() {
        assert_eq!(Spec::parse(""), Ok(Spec::default()));
        for spec in [Spec::Off, Spec::Mtp, Spec::Ngram, Spec::MtpNgram, Spec::DflashNgram] {
            assert_eq!(Spec::parse(spec.as_str()), Ok(spec));
        }
        for bad in ["MTP", "bogus", " off"] {
            assert!(Spec::parse(bad).unwrap_err().contains(Spec::VALID), "{bad}");
        }
    }
    #[test]
    fn each_model_drafts_in_its_own_way() {
        let [qwen, muse] = ["qwen4-q4", "muse-q4"].map(|id| icepick_proto::catalog::get(id).unwrap());
        assert_eq!(Spec::for_model("", qwen), Ok(Spec::MtpNgram));
        assert_eq!(Spec::for_model("", muse), Ok(Spec::DflashNgram));
        for (model, good, bad) in [
            (qwen, &["off", "mtp", "ngram", "mtp-ngram"][..], &["dflash-ngram"][..]),
            (muse, &["off", "ngram", "dflash-ngram"], &["mtp", "mtp-ngram"]),
        ] {
            for s in good {
                assert_eq!(Spec::for_model(s, model).unwrap().as_str(), *s);
            }
            for s in bad {
                let e = Spec::for_model(s, model).unwrap_err();
                assert!(e.starts_with(&model.id) && e.contains(&good.join(", ")), "{e}");
            }
            assert!(Spec::for_model("bogus", model).is_err());
        }
    }
    #[test]
    fn llama_args_with_spec() {
        let args = |spec| LlamaArgs {
            model_path: "/models/m.gguf".into(),
            alias: "a".into(),
            host: "127.0.0.1".into(),
            port: 8080,
            ctx: 65536,
            ubatch: 1024,
            spec,
            engram_offload: false,
            engram_ram_resident: false,
            reasoning: Reasoning::Default,
            draft: None,
            pictures: None,
            template_guards_input: false,
            effort: String::new(),
        };
        let mut want = args(Spec::Off).to_args();
        want.extend(Spec::MtpNgram.args());
        assert_eq!(args(Spec::MtpNgram).to_args(), want);
    }
    #[test]
    fn last_line() {
        for (s, want) in [
            (
                "Available devices:\n  ggml_metal_init: error: failed\n  done\n",
                "ggml_metal_init: error: failed",
            ),
            ("a\n b \n", "b"),
            ("one line", "one line"),
            ("", ""),
        ] {
            assert_eq!(super::last_line(s), want);
        }
    }
    #[tokio::test]
    async fn start_process() {
        let logs = Arc::new(LogRing::new(10));
        let p = super::start_process(
            Path::new("/bin/sh"),
            &["-c".into(), "echo hi; exit 3".into()],
            &[],
            logs.clone(),
            None,
            CancellationToken::new(),
        )
        .unwrap();
        assert_eq!(p.exited.await.unwrap().unwrap_err().to_string(), "exit status 3");
        assert_eq!(logs.tail(1), ["hi"]);
    }
    #[tokio::test]
    async fn start_process_tags_lines() {
        let logs = Arc::new(LogRing::new(10));
        let p = super::start_process(
            Path::new("/bin/sh"),
            &["-c".into(), "echo hi".into()],
            &[],
            logs.clone(),
            Some("llama"),
            CancellationToken::new(),
        )
        .unwrap();
        p.exited.await.unwrap().unwrap();
        assert_eq!(logs.tail(1), ["[llama] hi"]);
    }
    #[tokio::test]
    async fn start_process_does_not_inherit_parent_env() {
        let logs = Arc::new(LogRing::new(100));
        let p = super::start_process(
            Path::new("/usr/bin/env"),
            &[],
            &[("A".into(), "1".into())],
            logs.clone(),
            None,
            CancellationToken::new(),
        )
        .unwrap();
        p.exited.await.unwrap().unwrap();
        assert_eq!(logs.tail(100), ["A=1"]);
    }
    #[tokio::test]
    async fn start_process_kill_token_kills() {
        let token = CancellationToken::new();
        let p = super::start_process(
            Path::new("/bin/sleep"),
            &["30".into()],
            &[],
            Arc::new(LogRing::new(10)),
            None,
            token.clone(),
        )
        .unwrap();
        token.cancel();
        let error = tokio::time::timeout(Duration::from_secs(2), p.exited)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.to_string(), "signal: 9");
    }
    #[test]
    fn icepick_on_filtering_and_24gb_pictures_host_injection() {
        let sm86 = ComputeCap::AMPERE_SM86;
        let sm89 = ComputeCap::ADA_SM89;
        let sm120 = ComputeCap::BLACKWELL_SM120;

        // Blackwell (sm_120) passes through untouched.
        for raw in ["row-groups,experts-i8,pictures-host", "fp4-flow,nv-int8,look-i8"] {
            assert_eq!(filter_icepick_on(raw, sm120), raw);
        }

        // < sm_120 strips Blackwell-only flags while keeping verified safe ones.
        for cc in [sm86, sm89] {
            assert_eq!(
                filter_icepick_on("row-groups,experts-i8,pictures-host", cc),
                "row-groups,pictures-host"
            );
            assert_eq!(filter_icepick_on("fp4-flow,nv-int8,look-i8", cc), "");
        }

        // Gb32Plus on Blackwell leaves muse-q4 100% untouched.
        let env_muse = vec![
            ("PATH".into(), "/usr/bin".into()),
            ("ICEPICK_OFF".into(), "prompt-small".into()),
            ("ICEPICK_ON".into(), "fp4-flow,nv-int8,look-i8".into()),
        ];
        assert_eq!(
            prepare_engine_env(&env_muse, Some(GpuArch::BlackwellSm120), VramTier::Gb32Plus, true),
            env_muse
        );

        // Gb24 on Blackwell (RTX PRO 4000) injects pictures-host while preserving Blackwell flags,
        // and stays idempotent if applied twice.
        let muse_24 = prepare_engine_env(&env_muse, Some(GpuArch::BlackwellSm120), VramTier::Gb24, true);
        assert_eq!(
            muse_24,
            vec![
                ("PATH".into(), "/usr/bin".into()),
                ("ICEPICK_OFF".into(), "prompt-small".into()),
                ("ICEPICK_ON".into(), "fp4-flow,nv-int8,look-i8,pictures-host".into()),
            ]
        );
        assert_eq!(
            prepare_engine_env(&muse_24, Some(GpuArch::BlackwellSm120), VramTier::Gb24, true),
            muse_24
        );

        // Without pictures, Gb24 does not inject pictures-host.
        assert_eq!(
            prepare_engine_env(&env_muse, Some(GpuArch::BlackwellSm120), VramTier::Gb24, false),
            env_muse
        );

        // Model without ICEPICK_ON still gets ICEPICK_ON=pictures-host on Gb24.
        let bare = vec![("PATH".into(), "/usr/bin".into())];
        assert_eq!(
            prepare_engine_env(&bare, Some(GpuArch::BlackwellSm120), VramTier::Gb24, true),
            vec![
                ("PATH".into(), "/usr/bin".into()),
                ("ICEPICK_ON".into(), "pictures-host".into()),
            ]
        );

        // Wave 2: Ada/Ampere on Gb24 strips Blackwell flags AND ensures pictures-host.
        for arch in [GpuArch::AmpereSm86, GpuArch::AdaSm89] {
            assert_eq!(
                prepare_engine_env(&env_muse, Some(arch), VramTier::Gb24, true),
                vec![
                    ("PATH".into(), "/usr/bin".into()),
                    ("ICEPICK_OFF".into(), "prompt-small".into()),
                    ("ICEPICK_ON".into(), "pictures-host".into()),
                ]
            );
            // muse-int4 on 48 GB Ampere/Ada (Gb32Plus): keeps ICEPICK_OFF=prompt-small without pictures-host.
            let env_muse_int4 = vec![
                ("PATH".into(), "/usr/bin".into()),
                ("ICEPICK_OFF".into(), "prompt-small".into()),
            ];
            assert_eq!(
                prepare_engine_env(&env_muse_int4, Some(arch), VramTier::Gb32Plus, true),
                env_muse_int4
            );
            // qwen4-q3 on Ampere/Ada strips experts-i8 while keeping row-groups,pictures-host.
            let env_q3 = vec![
                ("PATH".into(), "/usr/bin".into()),
                ("ICEPICK_ON".into(), "row-groups,experts-i8,pictures-host".into()),
            ];
            assert_eq!(
                prepare_engine_env(&env_q3, Some(arch), VramTier::Gb24, true),
                vec![
                    ("PATH".into(), "/usr/bin".into()),
                    ("ICEPICK_ON".into(), "row-groups,pictures-host".into()),
                ]
            );
        }
    }
    #[test]
    fn context_cap_by_vram_tier() {
        let muse = icepick_proto::catalog::get("muse-q4").unwrap();
        let muse_int4 = icepick_proto::catalog::get("muse-int4").unwrap();
        let q3 = icepick_proto::catalog::get("qwen4-q3").unwrap();
        let q4 = icepick_proto::catalog::get("qwen4-q4").unwrap();

        // Gb32Plus leaves requested context untouched.
        assert_eq!(cap_ctx_for_gpu(muse, 262_144, VramTier::Gb32Plus), 262_144);
        assert_eq!(cap_ctx_for_gpu(muse_int4, 262_144, VramTier::Gb32Plus), 262_144);
        assert_eq!(cap_ctx_for_gpu(q4, 131_072, VramTier::Gb32Plus), 131_072);
        assert_eq!(cap_ctx_for_gpu(q3, 65_536, VramTier::Gb32Plus), 65_536);

        // Gb24 caps Muse to 131,072 and Qwen4 to 65,536.
        assert_eq!(cap_ctx_for_gpu(muse, 262_144, VramTier::Gb24), 131_072);
        assert_eq!(cap_ctx_for_gpu(muse_int4, 262_144, VramTier::Gb24), 131_072);
        assert_eq!(cap_ctx_for_gpu(muse, 131_072, VramTier::Gb24), 131_072);
        assert_eq!(cap_ctx_for_gpu(muse, 65_536, VramTier::Gb24), 65_536);
        assert_eq!(cap_ctx_for_gpu(q3, 65_536, VramTier::Gb24), 65_536);
        assert_eq!(cap_ctx_for_gpu(q4, 131_072, VramTier::Gb24), 65_536);

        assert_eq!(cap_ctx_for_limit(262_144, 131_072, VramTier::Gb24), 131_072);
        assert_eq!(cap_ctx_for_limit(262_144, 131_072, VramTier::Gb32Plus), 262_144);
        assert_eq!(cap_ctx_for_limit(131_072, 0, VramTier::Gb24), MAX_CTX_24GB);
    }
}
