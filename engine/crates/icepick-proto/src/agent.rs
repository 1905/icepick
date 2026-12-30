use crate::GoTime;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    #[default]
    Boot,
    Tunnel,
    Gpu,
    Verify,
    Download,
    Load,
    Ready,
    Failed,
    Terminating,
    #[serde(other)]
    Unknown,
}
impl Stage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Boot => "boot",
            Self::Tunnel => "tunnel",
            Self::Gpu => "gpu",
            Self::Verify => "verify",
            Self::Download => "download",
            Self::Load => "load",
            Self::Ready => "ready",
            Self::Failed => "failed",
            Self::Terminating => "terminating",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DownloadProgress {
    pub bytes: i64,
    pub total: i64,
    pub mbps: f64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub verifying: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    /// Present only when several download routes are configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routes: Option<DownloadRoutes>,
}

/// How a multi-route download chose its routes, and what each one delivered.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DownloadRoutes {
    /// Route picked from the host location. Empty when there was no preference.
    pub start: String,
    pub start_reason: String,
    /// Route or routes ("weur+huggingface") that get new chunks now.
    pub current: String,
    pub switches: Vec<RouteSwitch>,
    pub routes: Vec<RouteStats>,
    pub verified_bytes: i64,
    /// Received and thrown away: wrong digests and restarted chunks.
    pub discarded_bytes: i64,
    /// Received, but the chunk is not complete yet.
    pub unfinished_bytes: i64,
    /// Streams taken from one connection to another, for any reason.
    pub moves: i64,
    pub trials: i64,
    /// Verified bytes over the elapsed time, all routes together.
    pub mbps: f64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteSwitch {
    pub at_s: f64,
    pub from: String,
    pub to: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RouteStats {
    pub name: String,
    pub verified_bytes: i64,
    /// Chunks this route finished. A chunk moved between routes counts for the last one.
    pub verified_chunks: i64,
    pub received_bytes: i64,
    pub failures: i64,
    /// Slow streams taken away from this route.
    pub slow_moves: i64,
    /// Verified bytes over the whole download time.
    pub mbps: f64,
    /// Verified bytes over the time its connections spent transferring them.
    pub conn_mbps: f64,
    /// Median time to first byte.
    pub first_byte_ms: i64,
    /// Fraction of all verified bytes.
    pub share: f64,
    /// Why the route is out of use. Empty while it is usable.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dropped: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Gpu {
    pub name: String,
    pub vram_used_mb: i64,
    pub vram_total_mb: i64,
    pub util_pct: i64,
    // Since 0.1.1. Missing: an older agent, or the card does not tell.
    /// What the card draws now. The driver averages over about a second.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_w: Option<f64>,
    /// The limit that is set now, not the highest possible one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_limit_w: Option<f64>,
    /// Of the GPU chip, not of its memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature_c: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_mhz: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_clock_mhz: Option<i64>,
    /// Version of the NVIDIA driver on the host.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    /// CUDA compute capability reported by the driver (e.g. `"12.0"`, `"8.9"`, `"8.6"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Host {
    /// The load is always the one of the whole host, with everybody on it.
    pub load1: f64,
    pub load5: f64,
    pub load15: f64,
    /// Without the file cache. Since 0.1.1 both numbers are those of our container if it has a
    /// limit, else those of the whole host.
    pub mem_used_mb: i64,
    pub mem_total_mb: i64,
    // Since 0.1.1. Missing: an older agent, or not known (yet).
    /// 100 is all of `threads`, since the last reading (1 to 30 s). What our container uses, or the
    /// whole host if the container cannot see its own use.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_model: Option<String>,
    /// Processor threads that we may use, not those of the host.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<i64>,
    /// The file system with the model, in units of 1024 x 1024 bytes like the memory. On a shared
    /// host this can include the files of others.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_used_mb: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_total_mb: Option<i64>,
    /// Traffic with the outside since the last reading, in units of 1000 bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub net_down_kb_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub net_up_kb_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Llama {
    pub requests_processing: i64,
    pub requests_deferred: i64,
    pub prompt_tokens_total: i64,
    pub gen_tokens_total: i64,
    pub prompt_tps: f64,
    pub gen_tps: f64,
    // Since 0.1.1. Missing: an older agent, or nothing was read or written in the last 5 seconds.
    /// Writing speed of the last seconds, not the average of finished answers like `gen_tps`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_gen_tps: Option<f64>,
    /// The same for reading the prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_prompt_tps: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Timings {
    pub container_started_at: GoTime,
    pub bootstrap_apt_s: f64,
    pub bootstrap_zip_s: f64,
    pub tunnel_s: f64,
    pub gpu_check_s: f64,
    pub download_s: f64,
    pub download_mbps: f64,
    pub download_source: String,
    pub download_conns: i64,
    pub verify_s: f64,
    pub load_s: f64,
    pub ready_at: GoTime,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Status {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub boot_id: String,
    pub stage: Stage,
    pub stage_detail: String,
    pub download: DownloadProgress,
    pub uptime_s: i64,
    pub idle_s: i64,
    pub kill_in_s: i64,
    pub kill_reason: String,
    pub expires_at: GoTime,
    pub gpu: Option<Gpu>,
    pub host: Option<Host>,
    pub llama: Option<Llama>,
    pub metrics_failures: i64,
    pub model: String,
    pub ctx: i64,
    pub timings: Timings,
    /// The proxy for the user's own traffic listens. Missing: an agent before 0.5.4, which has none.
    pub vpn: bool,
}
