//! The agent on the machine: its status and its log.
use crate::{near::Kept, pictures::Made, road::Road, words::clean};
use hyper::{HeaderMap, header::AUTHORIZATION};
use icepick_model::{Ai, Download, Effort, Error, Machine, Result, Sample, Secret, Step, Time, Totals, ports::Report};
use serde::Deserialize;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

const MAX_STATUS: usize = 256 << 10;
const MAX_LOG: usize = 4 << 20;
/// The agent keeps no more.
const MAX_LINES: usize = 1000;

pub struct Agent {
    pub road: Road,
    key: Secret,
    /// Longer than one connection: the machine still has them after a break.
    kept: Mutex<Kept>,
    pub made: Arc<Made>,
    /// If the model reads pictures. Empty until it has said so.
    pub sees: OnceLock<bool>,
    /// Active model and live default reasoning effort applied by the local proxy.
    reasoning: Mutex<(Ai, Effort)>,
}
impl Agent {
    pub fn new(road: Road, key: Secret, ai: Ai, effort: Effort) -> Self {
        Self {
            road,
            key,
            kept: Mutex::default(),
            made: Arc::default(),
            sees: OnceLock::new(),
            reasoning: Mutex::new((ai, ai.resolve_effort(effort))),
        }
    }
    pub fn reasoning(&self) -> (Ai, Effort) {
        *self.reasoning.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn set_effort(&self, effort: Effort) {
        let mut guard = self.reasoning.lock().unwrap_or_else(PoisonError::into_inner);
        guard.1 = guard.0.resolve_effort(effort);
    }
    pub fn kept(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn forget_requests(&self) {
        *self.kept() = Kept::default();
    }
    /// If a request has the key, in one of the two ways that the engine takes. The engine checks it again.
    pub fn knows(&self, headers: &HeaderMap) -> bool {
        let said = headers
            .get(AUTHORIZATION)
            .filter(|v| !v.is_empty())
            .or_else(|| headers.get("x-api-key"));
        let said = said.and_then(|v| v.to_str().ok()).unwrap_or_default();
        said.strip_prefix("Bearer ").unwrap_or(said) == self.key.expose()
    }
    /// If our program on the machine is a far end for `near.rs`. An older one does not know the question.
    pub async fn is_far_end(&self) -> bool {
        matches!(self.road.get("/line", &self.key, 64).await, Ok((200, _)))
    }
    async fn get(&self, path: &str, limit: usize) -> Result<Vec<u8>> {
        match self.road.get(path, &self.key, limit).await? {
            (200, answer) => Ok(answer),
            (status, _) => Err(Error::Other(format!("our program on the machine answers with HTTP {status}"))),
        }
    }
    pub async fn report(&self, now: Time) -> Result<Report> {
        let status: Status = serde_json::from_slice(&self.get("/api/status", MAX_STATUS).await?)
            .map_err(|_| Error::Other("our program on the machine gives an answer that Icepick does not understand".into()))?;
        Ok(status.report(now, self.key.expose()))
    }
    pub async fn log_tail(&self, lines: usize) -> Result<Vec<String>> {
        let log = self
            .get(&format!("/api/logs?n={}", lines.clamp(1, MAX_LINES)), MAX_LOG)
            .await?;
        let log = String::from_utf8_lossy(&log);
        let skip = log.lines().count().saturating_sub(lines);
        Ok(log.lines().skip(skip).map(|line| clean(line, self.key.expose())).collect())
    }
}

/// The fields of `GET /api/status` that we use. All numbers are read as `f64`, so that `575` and `575.0` are the same.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Status {
    boot_id: String,
    stage: String,
    stage_detail: String,
    kill_reason: String,
    idle_s: Option<f64>,
    download: Progress,
    gpu: Option<Gpu>,
    host: Option<Host>,
    llama: Option<Llama>,
    vpn: bool,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Progress {
    bytes: f64,
    total: f64,
    /// Megabytes per second.
    mbps: f64,
    verifying: bool,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Gpu {
    name: String,
    vram_used_mb: Option<f64>,
    vram_total_mb: Option<f64>,
    util_pct: Option<f64>,
    power_w: Option<f64>,
    power_limit_w: Option<f64>,
    temperature_c: Option<f64>,
    clock_mhz: Option<f64>,
    memory_clock_mhz: Option<f64>,
    driver: String,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Host {
    mem_used_mb: Option<f64>,
    mem_total_mb: Option<f64>,
    cpu_pct: Option<f64>,
    cpu_model: String,
    threads: Option<f64>,
    disk_used_mb: Option<f64>,
    disk_total_mb: Option<f64>,
    net_down_kb_s: Option<f64>,
    net_up_kb_s: Option<f64>,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Llama {
    requests_processing: f64,
    requests_deferred: f64,
    prompt_tokens_total: f64,
    gen_tokens_total: f64,
    prompt_tps: f64,
    gen_tps: f64,
    live_prompt_tps: Option<f64>,
    live_gen_tps: Option<f64>,
}
impl Status {
    fn report(self, now: Time, key: &str) -> Report {
        let failure = self.failure(key);
        let step = failure.as_ref().map_or_else(|| step(&self.stage), |(step, _)| *step);
        let (gpu, host) = (self.gpu.unwrap_or_default(), self.host.unwrap_or_default());
        let llama = self.llama.unwrap_or_default();
        // A newer agent leaves the live speed out when nobody is served. Only it knows the driver and the threads.
        let quiet = !gpu.driver.is_empty() || host.threads.is_some();
        let speed = |live: Option<f64>, late: f64| live.unwrap_or(if quiet { 0.0 } else { late }) as f32;
        // The agent asks the engine for the requests only every 30 seconds, but the live speed is that of now.
        let live = [llama.live_gen_tps, llama.live_prompt_tps]
            .into_iter()
            .flatten()
            .any(|speed| speed > 0.0);
        let net = [host.net_down_kb_s, host.net_up_kb_s]
            .into_iter()
            .flatten()
            .reduce(|a, b| a + b);
        let download = (step == Step::Download && self.download.total > 0.0).then(|| self.download.model());
        Report {
            boot_id: self.boot_id,
            step,
            detail: clean(&self.stage_detail, key),
            download,
            failure: failure.map(|(_, why)| why),
            machine: Machine {
                gpu_name: clean(&gpu.name, key),
                gpu_memory_mb: whole(gpu.vram_total_mb),
                power_limit_w: small(gpu.power_limit_w),
                gpu_clock_mhz: whole(gpu.clock_mhz),
                memory_clock_mhz: whole(gpu.memory_clock_mhz),
                driver: clean(&gpu.driver, key),
                cpu: clean(&host.cpu_model, key),
                threads: whole(host.threads),
                memory_mb: whole(host.mem_total_mb),
                disk_mb: whole(host.disk_total_mb),
            },
            sample: Sample {
                at: now,
                // Agent 0.1.0 has no live speed. Its `*_tps` are the tokens of the answers that ended since its last look at
                // the engine, up to 30 s ago, divided by the time that the engine worked on them: a real speed, but late, and
                // 0 while the first long answer is still being written. The difference of the totals would be no better:
                // it moves only when an answer ends, and it counts the pauses.
                writing: speed(llama.live_gen_tps, llama.gen_tps),
                reading: speed(llama.live_prompt_tps, llama.prompt_tps),
                busy: live || llama.requests_processing + llama.requests_deferred > 0.0,
                totals: Totals {
                    written: llama.gen_tokens_total as u64,
                    read: llama.prompt_tokens_total as u64,
                },
                gpu_load: small(gpu.util_pct),
                gpu_memory_mb: whole(gpu.vram_used_mb),
                power_w: small(gpu.power_w),
                temperature_c: small(gpu.temperature_c),
                cpu_load: small(host.cpu_pct),
                memory_mb: whole(host.mem_used_mb),
                disk_mb: whole(host.disk_used_mb),
                net_kb_s: small(net),
            },
            // Before Ready the agent does not count.
            idle_seconds: self.idle_s.filter(|_| step == Step::Ready).map(|s| s as u64),
            vpn: self.vpn,
        }
    }
    /// The step that failed and why. The agent writes `<step>: <reason>`.
    fn failure(&self, key: &str) -> Option<(Step, String)> {
        if !matches!(self.stage.as_str(), "failed" | "terminating") {
            return None;
        }
        let detail = clean(&self.stage_detail, key);
        let (stage, why) = detail.split_once(": ").unwrap_or(("", &detail));
        let why = why.strip_prefix("host: ").unwrap_or(why);
        Some(match (step(stage), self.kill_reason.as_str()) {
            (Step::CheckGpu, _) => (Step::CheckGpu, format!("The GPU did not pass the check: {why}")),
            (Step::Download, _) => (Step::Download, format!("The model could not be downloaded: {why}")),
            (Step::Load, _) => (Step::Load, format!("The model did not load: {why}")),
            _ if !detail.is_empty() => (Step::Connect, format!("Our program on the machine stopped: {detail}")),
            (_, "idle") => (Step::Ready, "The machine switches itself off, because nobody used it".into()),
            (_, "expired") => (
                Step::Ready,
                "The machine switches itself off, because its longest time is over".into(),
            ),
            _ => (Step::Connect, "Our program on the machine stopped".into()),
        })
    }
}
impl Progress {
    fn model(&self) -> Download {
        Download {
            done: self.bytes as u64,
            total: self.total as u64,
            // The mean since the download began: the agent has no other speed.
            bytes_per_s: (self.mbps * 1e6) as u64,
            checking: self.verifying,
        }
    }
}
/// The stages of the agent. Everything before the check of the GPU belongs to the connection.
fn step(stage: &str) -> Step {
    match stage {
        "gpu" => Step::CheckGpu,
        "download" | "verify" => Step::Download,
        "load" => Step::Load,
        "ready" => Step::Ready,
        _ => Step::Connect,
    }
}
fn whole(v: Option<f64>) -> Option<u32> {
    v.map(|v| v.round() as u32)
}
fn small(v: Option<f64>) -> Option<f32> {
    v.map(|v| v as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn report(status: Value) -> Report {
        serde_json::from_value::<Status>(status)
            .unwrap()
            .report(icepick_fakes::now(), "the-key")
    }
    /// An answer of the released agent 0.1.0 while it works.
    fn old() -> Value {
        json!({
            "boot_id": "0123456789abcdef", "stage": "ready", "stage_detail": "",
            "download": {"bytes": 36_239_000_000_u64, "total": 36_239_000_000_u64, "mbps": 283.1},
            "uptime_s": 900, "idle_s": 42, "kill_in_s": 1758, "kill_reason": "idle", "expires_at": "2026-12-24T02:00:00Z",
            "gpu": {"name": "NVIDIA GeForce RTX 5090", "vram_used_mb": 27443, "vram_total_mb": 32607, "util_pct": 94},
            "host": {"load1": 1.2, "load5": 0.9, "load15": 0.7, "mem_used_mb": 20070, "mem_total_mb": 128_000},
            "llama": {"requests_processing": 1, "requests_deferred": 0, "prompt_tokens_total": 700_000,
                "gen_tokens_total": 98_000, "prompt_tps": 14_870.5, "gen_tps": 412.5},
            "metrics_failures": 0, "model": "qwen4-q4", "ctx": 65536, "timings": {"load_s": 7.0},
        })
    }
    #[test]
    fn the_released_agent_gives_what_it_knows() {
        let r = report(old());
        assert_eq!(
            (r.boot_id.as_str(), r.step, r.failure, r.download),
            ("0123456789abcdef", Step::Ready, None, None)
        );
        assert_eq!((r.sample.writing, r.sample.reading, r.sample.busy), (412.5, 14_870.5, true));
        assert_eq!(
            r.sample.totals,
            Totals {
                written: 98_000,
                read: 700_000
            }
        );
        assert_eq!(
            (r.sample.gpu_load, r.sample.gpu_memory_mb, r.sample.memory_mb),
            (Some(94.0), Some(27_443), Some(20_070))
        );
        assert_eq!(
            (r.sample.power_w, r.sample.cpu_load, r.sample.net_kb_s, r.sample.disk_mb),
            (None, None, None, None)
        );
        assert_eq!(
            (r.machine.gpu_name.as_str(), r.machine.driver.as_str()),
            ("NVIDIA GeForce RTX 5090", "")
        );
        assert_eq!(
            (r.machine.gpu_memory_mb, r.machine.memory_mb, r.machine.threads),
            (Some(32_607), Some(128_000), None)
        );
        assert_eq!((r.idle_seconds, r.sample.at, r.vpn), (Some(42), icepick_fakes::now(), false));
    }
    #[test]
    fn a_newer_agent_gives_everything() {
        let mut new = old();
        for (part, name, value) in [
            ("gpu", "power_w", json!(548.3)),
            ("gpu", "power_limit_w", json!(575)),
            ("gpu", "temperature_c", json!(66)),
            ("gpu", "clock_mhz", json!(2865.0)),
            ("gpu", "memory_clock_mhz", json!(13_801)),
            ("gpu", "driver", json!("595.112.07")),
            ("host", "cpu_pct", json!(6.5)),
            ("host", "cpu_model", json!("AMD EPYC 7302P")),
            ("host", "threads", json!(32)),
            ("host", "disk_used_mb", json!(37_270)),
            ("host", "disk_total_mb", json!(263_000)),
            ("host", "net_down_kb_s", json!(12.5)),
            ("host", "net_up_kb_s", json!(41)),
            ("llama", "live_gen_tps", json!(1664.0)),
            ("llama", "live_prompt_tps", json!(0)),
            ("llama", "a_field_of_the_future", json!([])),
        ] {
            new[part][name] = value;
        }
        let r = report(new.clone());
        assert_eq!((r.sample.writing, r.sample.reading), (1664.0, 0.0));
        // Without a live speed nothing is written now. The average of the last answers would stay on the screen.
        let mut quiet = new.clone();
        quiet["llama"].as_object_mut().unwrap().remove("live_gen_tps");
        assert_eq!(report(quiet).sample.writing, 0.0);
        assert_eq!(
            (r.sample.power_w, r.sample.temperature_c, r.sample.cpu_load),
            (Some(548.3), Some(66.0), Some(6.5))
        );
        assert_eq!((r.sample.disk_mb, r.sample.net_kb_s), (Some(37_270), Some(53.5)));
        let design = Machine {
            cpu: "AMD EPYC 7302P".into(),
            ..icepick_fakes::scenes::machine()
        };
        assert_eq!(r.machine, design);
        // One value that the card does not give takes nothing else away.
        new["gpu"]["power_w"] = Value::Null;
        assert_eq!(
            (report(new.clone()).sample.power_w, report(new).sample.temperature_c),
            (None, Some(66.0))
        );
    }
    /// The counters are up to 30 seconds old. An answer that began since then must not end with the idle time.
    #[test]
    fn a_live_speed_is_work_before_the_counters_say_so() {
        let mut idle = old();
        idle["llama"]["requests_processing"] = json!(0);
        idle["gpu"]["driver"] = json!("595.112.07");
        assert!(!report(idle.clone()).sample.busy);
        for speed in ["live_gen_tps", "live_prompt_tps"] {
            let mut busy = idle.clone();
            busy["llama"][speed] = json!(0.0);
            assert!(!report(busy.clone()).sample.busy, "{speed}");
            busy["llama"][speed] = json!(812.5);
            assert!(report(busy).sample.busy, "{speed}");
        }
        // The speed of the last answers, which the first agent sends in its place, is no work of now.
        let mut first = old();
        first["llama"]["requests_processing"] = json!(0);
        let sample = report(first).sample;
        assert_eq!((sample.writing, sample.busy), (412.5, false));
    }
    #[test]
    fn vpn_status_is_parsed_with_false_default() {
        assert!(!report(json!({"stage": "ready"})).vpn);
        assert!(!report(json!({"stage": "ready", "vpn": false})).vpn);
        assert!(report(json!({"stage": "ready", "vpn": true})).vpn);
    }
    #[test]
    fn every_stage_is_a_step() {
        for (stage, want) in [
            ("boot", Step::Connect),
            ("tunnel", Step::Connect),
            ("gpu", Step::CheckGpu),
            ("download", Step::Download),
            ("verify", Step::Download),
            ("load", Step::Load),
            ("ready", Step::Ready),
            ("something new", Step::Connect),
        ] {
            let r = report(json!({"stage": stage, "idle_s": 0}));
            assert_eq!((r.step, r.failure), (want, None), "{stage}");
            assert_eq!(r.idle_seconds.is_some(), want == Step::Ready, "{stage}");
        }
        // After it was ready, this step means that the engine starts again. The reason is no failure.
        let again = report(json!({"stage": "load", "stage_detail": "llama-server exited: signal: 9", "idle_s": 9}));
        assert_eq!((again.step, again.failure, again.idle_seconds), (Step::Load, None, None));
        assert_eq!(again.detail, "llama-server exited: signal: 9");
        let half = json!({"bytes": 18, "total": 36, "mbps": 283.5, "verifying": true, "source": "weur"});
        let want = Download {
            done: 18,
            total: 36,
            bytes_per_s: 283_500_000,
            checking: true,
        };
        assert_eq!(report(json!({"stage": "verify", "download": half})).download, Some(want));
        assert_eq!(report(json!({"stage": "download"})).download, None);
    }
    #[test]
    fn a_failure_says_which_step_and_why() {
        for (stage, detail, reason, step, want) in [
            (
                "failed",
                "gpu: only 9000 MiB VRAM free",
                "expired",
                Step::CheckGpu,
                "The GPU did not pass the check: only 9000 MiB VRAM free",
            ),
            (
                "terminating",
                "download: host: download too slow: 2 MB/s",
                "expired",
                Step::Download,
                "The model could not be downloaded: download too slow: 2 MB/s",
            ),
            (
                "failed",
                "load: out of memory, key the-key",
                "idle",
                Step::Load,
                "The model did not load: out of memory, key …",
            ),
            (
                "failed",
                "llama-server exited: signal 9",
                "idle",
                Step::Connect,
                "Our program on the machine stopped: llama-server exited: signal 9",
            ),
            (
                "terminating",
                "",
                "idle",
                Step::Ready,
                "The machine switches itself off, because nobody used it",
            ),
            (
                "terminating",
                "",
                "expired",
                Step::Ready,
                "The machine switches itself off, because its longest time is over",
            ),
            ("failed", "", "", Step::Connect, "Our program on the machine stopped"),
        ] {
            let r = report(json!({"stage": stage, "stage_detail": detail, "kill_reason": reason}));
            assert_eq!((r.step, r.failure.as_deref()), (step, Some(want)));
        }
    }
}
