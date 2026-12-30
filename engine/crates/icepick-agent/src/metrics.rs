use crate::{
    Error, LogSource, Result,
    host::{GpuHardware, HostReader},
};
use icepick_proto::{Gpu, Host, Llama};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};

/// One call for everything: the start of the program costs far more than a field. Every name here
/// must be known to old drivers too, because one unknown name fails the whole call.
pub const SMI_ARGS: [&str; 2] = [
    "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,power.limit,\
     temperature.gpu,clocks.current.graphics,clocks.current.memory,driver_version",
    "--format=csv,noheader,nounits",
];
const READ_TIMEOUT: Duration = Duration::from_secs(3);
/// How far back the live speed looks.
const LIVE: Duration = Duration::from_secs(5);

pub fn parse_llama(text: &str) -> Result<Llama> {
    let mut values = BTreeMap::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields = line.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 2 {
            return Err(Error::msg(format!("metrics: bad line {line:?}")));
        }
        let value = fields[1]
            .parse::<f64>()
            .map_err(|_| Error::msg(format!("metrics: bad value in {line:?}")))?;
        values.insert(fields[0].strip_prefix("llamacpp:").unwrap_or(fields[0]), value);
    }
    for key in ["requests_processing", "prompt_tokens_total"] {
        if !values.contains_key(key) {
            return Err(Error::msg(format!("metrics: missing llamacpp:{key}")));
        }
    }
    let get = |key| values.get(key).copied().unwrap_or_default();
    Ok(Llama {
        requests_processing: get("requests_processing") as i64,
        requests_deferred: get("requests_deferred") as i64,
        prompt_tokens_total: get("prompt_tokens_total") as i64,
        gen_tokens_total: get("tokens_predicted_total") as i64,
        prompt_tps: get("prompt_tokens_seconds"),
        gen_tps: get("predicted_tokens_seconds"),
        ..Default::default()
    })
}

/// What the card refuses to tell (`[N/A]`, `[Not Supported]`) never breaks the other values. The
/// four values of 0.1.0 are not optional: they are 0 then, as if the agent had not sent them.
pub fn parse_nvidia_smi(csv: &str) -> Result<Gpu> {
    let line = csv.trim().lines().next().unwrap_or_default().trim();
    let fields = line
        .split(',')
        .map(|field| Some(field.trim()).filter(|f| !f.is_empty() && !f.starts_with('[')))
        .collect::<Vec<_>>();
    let [
        name,
        used,
        total,
        util,
        power,
        limit,
        temperature,
        clock,
        memory_clock,
        driver,
    ] = fields[..]
    else {
        return Err(Error::msg(format!("nvidia-smi: want 10 fields, got {line:?}")));
    };
    let required = |field: Option<&str>| {
        field
            .map_or(Ok(0), str::parse)
            .map_err(|_| Error::msg(format!("nvidia-smi: bad number in {line:?}")))
    };
    // Some drivers write whole numbers with a point.
    let whole = |field: Option<&str>| Some(field?.parse::<f64>().ok()?.round() as i64);
    let watts = |field: Option<&str>| field?.parse().ok();
    Ok(Gpu {
        name: name.unwrap_or_default().to_owned(),
        vram_used_mb: required(used)?,
        vram_total_mb: required(total)?,
        util_pct: required(util)?,
        power_w: watts(power),
        power_limit_w: watts(limit),
        temperature_c: whole(temperature),
        clock_mhz: whole(clock),
        memory_clock_mhz: whole(memory_clock),
        driver: driver.map(str::to_owned),
        compute_cap: None,
    })
}

/// Tokens per second of the last seconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiveSpeed {
    pub gen_tps: Option<f64>,
    pub prompt_tps: Option<f64>,
}

/// Reads the speed from lines that the engine writes to its log anyway, oldest first. This costs the
/// engine nothing. `/slots` and `/metrics` would put a task into its queue, `/metrics` also starts
/// the averages of the watchdog again, and neither tells a speed while an answer is being written.
///
/// - While it writes, every 3 s: `tg_3s`, the speed since the last such line.
/// - While it reads for more than 3 s, after every block: the speed since the start of the prompt.
/// - At the end of an answer: its two averages. They count only if the whole answer fits into the
///   last seconds. Most answers to a coding agent are that short and get no other line.
///
/// With more than one slot this is the speed of the slot that wrote last.
pub fn live_speed(lines: &[String]) -> LiveSpeed {
    let mut live = LiveSpeed::default();
    let mut prompt = None;
    for line in lines {
        let Some(text) = line
            .strip_prefix("[llama] ")
            .and_then(|l| Some(l.split_once(" print_timing: ")?.1))
        else {
            continue;
        };
        if let Some(tps) = number_after(text, "tg_3s =") {
            live.gen_tps = Some(tps);
        } else if text.contains("prompt processing,") {
            live.prompt_tps = number_after(text, " s / ").or(live.prompt_tps);
        } else if let Some(ms) = number_after(text, "prompt eval time =") {
            prompt = Some((ms, number_after(text, "ms per token,")));
        } else if let Some(ms) = number_after(text, "eval time =") {
            let speed = |tps: Option<f64>| tps.filter(|tps| *tps > 0.0);
            let live_ms = LIVE.as_millis() as f64;
            if ms <= live_ms {
                live.gen_tps = speed(number_after(text, "ms per token,")).or(live.gen_tps);
            }
            if let Some((prompt_ms, tps)) = prompt.take()
                && prompt_ms + ms <= live_ms
            {
                live.prompt_tps = speed(tps).or(live.prompt_tps);
            }
        }
    }
    live
}
fn number_after(text: &str, key: &str) -> Option<f64> {
    let rest = text.split_once(key)?.1.trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(rest.len());
    rest[..end].parse().ok()
}

pub struct Collector {
    pub llama_url: String,
    pub api_key: String,
    pub http: reqwest::Client,
    pub nvidia_smi: PathBuf,
    pub host: Arc<HostReader>,
    pub logs: LogSource,
    /// Detected GPU hardware from startup/GPU check, used to attach `compute_cap` to status.
    pub detected_gpu: Option<Arc<OnceLock<GpuHardware>>>,
}

impl Collector {
    pub async fn llama(&self) -> Result<Llama> {
        let response = self
            .http
            .get(format!("{}/metrics", self.llama_url.trim_end_matches('/')))
            .bearer_auth(&self.api_key)
            .timeout(READ_TIMEOUT)
            .send()
            .await
            .map_err(|e| Error::msg(e.without_url().to_string()))?;
        if response.status() != 200 {
            return Err(Error::msg(format!("metrics: HTTP {}", response.status().as_u16())));
        }
        let text = response.text().await.map_err(|e| Error::msg(e.without_url().to_string()))?;
        parse_llama(&text)
    }
    pub async fn gpu(&self) -> Result<Gpu> {
        let binary = if self.nvidia_smi.as_os_str().is_empty() {
            std::path::Path::new("nvidia-smi")
        } else {
            &self.nvidia_smi
        };
        let output = tokio::time::timeout(
            READ_TIMEOUT,
            tokio::process::Command::new(binary)
                .args(SMI_ARGS)
                .env_clear()
                .envs(crate::process::clean_env())
                .kill_on_drop(true)
                .output(),
        )
        .await
        .map_err(|_| Error::msg("nvidia-smi: timeout"))??;
        if !output.status.success() {
            return Err(Error::msg(format!("nvidia-smi: {}", output.status)));
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let mut gpu = parse_nvidia_smi(&text)?;
        if gpu.compute_cap.is_none()
            && let Some(cc) = self
                .detected_gpu
                .as_ref()
                .and_then(|slot| slot.get())
                .and_then(|hw| hw.compute_cap)
        {
            gpu.compute_cap = Some(cc.to_string());
        }
        // Once, for the log of the pod: what the card really said.
        static SAID: std::sync::Once = std::sync::Once::new();
        if gpu.power_w.is_none() || gpu.temperature_c.is_none() || gpu.clock_mhz.is_none() {
            SAID.call_once(|| tracing::warn!(answer = text.trim(), "nvidia-smi leaves out values"));
        }
        Ok(gpu)
    }
    pub async fn host(&self) -> Result<Host> {
        let host = self.host.clone();
        tokio::time::timeout(READ_TIMEOUT, tokio::task::spawn_blocking(move || host.read()))
            .await
            .map_err(|_| Error::msg("host metrics: timeout"))?
            .map_err(|e| Error::msg(format!("host metrics: {e}")))?
    }
    pub fn live(&self) -> LiveSpeed {
        live_speed(&self.logs.recent(LIVE))
    }
    /// The engine writes such a line at the end of every answer, and every few seconds while it reads or writes a long one.
    pub fn worked(&self, within: Duration) -> bool {
        let lines = self.logs.recent(within);
        lines
            .iter()
            .any(|l| l.starts_with("[llama] ") && l.contains(" print_timing: "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{header, path},
    };

    const SAMPLE: &str = "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.\n# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total 182340\nllamacpp:tokens_predicted_total 21044\nllamacpp:prompt_tokens_seconds 2410.5\nllamacpp:predicted_tokens_seconds 48.3\nllamacpp:requests_processing 1\nllamacpp:requests_deferred 2\n";
    #[test]
    fn parse_llama() {
        assert_eq!(
            super::parse_llama(SAMPLE).unwrap(),
            Llama {
                requests_processing: 1,
                requests_deferred: 2,
                prompt_tokens_total: 182340,
                gen_tokens_total: 21044,
                prompt_tps: 2410.5,
                gen_tps: 48.3,
                ..Default::default()
            }
        );
        for s in [
            "llamacpp:tokens_predicted_total 5\n",
            "llamacpp:requests_processing abc\n",
            "llamacpp:requests_processing\n",
        ] {
            assert!(super::parse_llama(s).is_err());
        }
    }
    #[test]
    fn parse_llama_fixture() {
        super::parse_llama(include_str!("../testdata/llama_metrics.txt")).unwrap();
    }
    #[test]
    fn parse_nvidia_smi() {
        let all = Gpu {
            name: "NVIDIA GeForce RTX 5090".into(),
            vram_used_mb: 30112,
            vram_total_mb: 32607,
            util_pct: 97,
            power_w: Some(431.27),
            power_limit_w: Some(575.0),
            temperature_c: Some(61),
            clock_mhz: Some(2850),
            memory_clock_mhz: Some(13801),
            driver: Some("595.112.07".into()),
            compute_cap: None,
        };
        let parse = |rest: &str| super::parse_nvidia_smi(&format!("NVIDIA GeForce RTX 5090, 30112, 32607, {rest}\n"));
        assert_eq!(parse("97, 431.27, 575.00, 61, 2850, 13801, 595.112.07").unwrap(), all);
        assert_eq!(parse("97, 431.27, 575.00, 60.8, 2850.0, 13801, 595.112.07").unwrap(), all);
        // Each refused value alone, in every way the program says it.
        for refused in ["[N/A]", "[Not Supported]", "[Unknown Error]", ""] {
            assert_eq!(
                parse(&format!("97, {refused}, 575.00, 61, 2850, 13801, 595.112.07")).unwrap(),
                Gpu {
                    power_w: None,
                    ..all.clone()
                }
            );
            assert_eq!(
                parse(&format!(
                    "{refused}, 431.27, {refused}, {refused}, {refused}, {refused}, {refused}"
                ))
                .unwrap(),
                Gpu {
                    util_pct: 0,
                    power_w: Some(431.27),
                    power_limit_w: None,
                    temperature_c: None,
                    clock_mhz: None,
                    memory_clock_mhz: None,
                    driver: None,
                    ..all.clone()
                }
            );
        }
        for bad in ["97", "x, 1, 2, 3, 4, 5, 6", "97, 1, 2, 3, 4, 5, 6, 7"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(super::parse_nvidia_smi("").is_err());
    }

    // Lines of real runs on a RTX 5090.
    const WRITES: &str =
        "[llama] 0.10.877.165 I slot print_timing: id  0 | task 338 | n_gen =   1193, tg = 396.47 t/s, tg_3s = 401.80 t/s";
    const READS: &str = "[llama] 0.13.362.999 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =     40, progress = 0.91, t =   6.92 s / 5.78 tokens per second";
    fn end(prompt_ms: f64, ms: f64) -> [String; 4] {
        [
            format!(
                "[llama] 0.15.379.819 I slot print_timing: id  0 | task 39 | prompt eval time = {prompt_ms:>10.2} ms /  2522 tokens (    0.12 ms per token,  8270.59 tokens per second)"
            ),
            format!(
                "[llama] 0.15.379.822 I slot print_timing: id  0 | task 39 |        eval time = {ms:>10.2} ms /   400 tokens (    0.81 ms per token,  1232.31 tokens per second)"
            ),
            "[llama] 0.15.379.825 I slot print_timing: id  0 | task 39 |       total time =     628.72 ms /  2922 tokens".into(),
            "[llama] 0.15.379.938 I slot      release: id  0 | task 39 | stop processing: n_tokens = 2921, truncated = 0".into(),
        ]
    }
    fn speeds(lines: &[String]) -> (Option<f64>, Option<f64>) {
        let live = live_speed(lines);
        (live.gen_tps, live.prompt_tps)
    }
    #[test]
    fn live_speed_of_an_answer() {
        assert_eq!(speeds(&[]), (None, None));
        assert_eq!(speeds(&[WRITES.into()]), (Some(401.8), None));
        assert_eq!(speeds(&[READS.into()]), (None, Some(5.78)));
        // The newest line counts.
        let newer = WRITES.replace("401.80", "512.50");
        assert_eq!(speeds(&[READS.into(), WRITES.into(), newer]), (Some(512.5), Some(5.78)));
    }
    #[test]
    fn a_finished_answer_counts_only_if_it_was_short() {
        assert_eq!(speeds(&end(304.94, 323.78)), (Some(1232.31), Some(8270.59)));
        // Written in the last seconds, but read before that.
        assert_eq!(speeds(&end(4000.0, 3000.0)), (Some(1232.31), None));
        // An average over half a minute is not the speed of the last seconds.
        let mut long = vec![WRITES.to_owned()];
        long.extend(end(304.94, 30_000.0));
        assert_eq!(speeds(&long), (Some(401.8), None));
        // One token has no speed.
        let one = end(903.25, 0.0).map(|l| l.replace("1232.31", "   0.00"));
        assert_eq!(speeds(&one), (None, Some(8270.59)));
    }
    #[test]
    fn other_lines_have_no_speed() {
        let other = [
            // The warm-up is another process.
            WRITES.replace("[llama]", "[warmup]"),
            WRITES.replace("401.80", "nan"),
            "[llama] 0.1.2 I llama_perf_context_print: prompt eval time = 1.00 ms / 5 tokens (1 ms per token, 9.00 tokens per second)".into(),
            r#"{"message":"tg_3s = 5","service":"icepick-agent"}"#.into(),
        ];
        assert_eq!(speeds(&other), (None, None));
    }
    #[tokio::test]
    async fn collector() {
        let server = MockServer::start().await;
        Mock::given(path("/metrics"))
            .and(header("authorization", "Bearer k"))
            .and(header("user-agent", crate::http::USER_AGENT.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_string(SAMPLE))
            .mount(&server)
            .await;
        let temp = tempfile::tempdir().unwrap();
        let smi = crate::testutil::fake_smi(temp.path());
        let detected = Arc::new(OnceLock::new());
        let _ = detected.set(crate::host::parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0").unwrap());
        let mut c = Collector {
            llama_url: server.uri(),
            api_key: "k".into(),
            http: crate::http::client(),
            nvidia_smi: smi,
            host: Arc::new(HostReader::pod("/models")),
            logs: Arc::new(crate::LogRing::new(10)),
            detected_gpu: Some(detected),
        };
        assert_eq!(c.llama().await.unwrap().prompt_tokens_total, 182340);
        let gpu = c.gpu().await.unwrap();
        assert_eq!((gpu.util_pct, gpu.power_w), (4, Some(5.0)));
        assert_eq!(gpu.driver.as_deref(), Some("10"));
        assert_eq!(gpu.compute_cap.as_deref(), Some("12.0"));
        let calls = std::fs::read_to_string(temp.path().join("nvidia-smi.calls")).unwrap();
        assert_eq!(calls, "call\n");
        assert!(c.host().await.unwrap().mem_total_mb > 0);
        // The lines of the server come through its log, as in a real start.
        assert_eq!(c.live(), LiveSpeed::default());
        let line = WRITES.strip_prefix("[llama] ").unwrap();
        let args = ["-c".to_owned(), format!("echo '{line}' >&2")];
        let server = crate::process::start_process(
            "/bin/sh".as_ref(),
            &args,
            &crate::process::clean_env(),
            c.logs.clone(),
            Some("llama"),
            Default::default(),
        );
        server.unwrap().exited.await.unwrap().unwrap();
        assert_eq!(c.live().gen_tps, Some(401.8));
        assert!(c.worked(Duration::from_secs(5)) && !c.worked(Duration::ZERO));
        c.api_key = "bad".into();
        assert!(c.llama().await.is_err());
    }
    #[tokio::test]
    async fn collector_timeout() {
        let server = MockServer::start().await;
        Mock::given(path("/metrics"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(10)))
            .mount(&server)
            .await;
        let c = Collector {
            llama_url: server.uri(),
            api_key: "k".into(),
            http: crate::http::client(),
            nvidia_smi: PathBuf::new(),
            host: Arc::new(HostReader::pod("/models")),
            logs: Arc::new(crate::LogRing::new(10)),
            detected_gpu: None,
        };
        let start = std::time::Instant::now();
        assert!(c.llama().await.is_err());
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
