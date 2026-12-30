use crate::{
    Error, Result,
    process::{Reasoning, Spec},
    warmup,
};
use chrono::{DateTime, Utc};
use std::time::Duration;

pub struct AgentConfig {
    pub connection: String,
    pub icepick_api_key: String,
    pub cf_tunnel_token: String,
    pub model: String,
    pub model_base_url: String,
    /// Private regions. Empty without `ICEPICK_MODEL_R2`.
    pub regions: Vec<crate::r2::Region>,
    /// Where the provider says this host is.
    pub location: String,
    pub provider: String,
    pub runpod_pod_id: String,
    pub runpod_api_key: String,
    pub vast_id: String,
    pub vast_api_key: String,
    pub boot_id: String,
    pub ctx: i64,
    pub spec: Spec,
    pub reasoning: Reasoning,
    pub gpu_warmup: warmup::Mode,
    /// Lets the user's computer reach the internet through this machine, see [`crate::vpn`].
    pub vpn: bool,
    pub idle_min: i64,
    pub dl_conns: usize,
    pub min_mbps: i64,
    pub expires_at: DateTime<Utc>,
    pub boot_timeout: Duration,
}
impl AgentConfig {
    pub fn from_vars(get: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        let value = |key: &str| get(key).unwrap_or_default();
        let required = |key: &str| {
            let v = value(key);
            if v.is_empty() {
                Err(Error::msg(format!("config: {key}: required")))
            } else {
                Ok(v)
            }
        };
        let positive = |key: &str, default: i64| -> Result<i64> {
            let v = value(key);
            if v.is_empty() {
                return Ok(default);
            }
            v.parse::<i64>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| Error::msg(format!("config: {key}: want positive int, got {v:?}")))
        };
        let icepick_api_key = required("ICEPICK_API_KEY")?;
        let connection = value("ICEPICK_CONNECTION");
        if !matches!(connection.as_str(), "" | "ssh" | "cloudflare") {
            return Err(Error::msg("config: ICEPICK_CONNECTION: want ssh or cloudflare"));
        }
        let cf_tunnel_token = if connection == "ssh" {
            String::new()
        } else {
            required("CF_TUNNEL_TOKEN")?
        };
        let model = required("ICEPICK_MODEL")?;
        let entry = icepick_proto::catalog::get(&model).map_err(|e| Error::msg(format!("config: ICEPICK_MODEL: {e}")))?;
        let model_base_url = value("ICEPICK_MODEL_BASE_URL");
        if model_base_url.is_empty() {
            if entry.repo.is_empty() {
                return Err(Error::msg("config: ICEPICK_MODEL_BASE_URL: required"));
            }
        } else {
            url::Url::parse(&model_base_url).map_err(|_| Error::msg("config: ICEPICK_MODEL_BASE_URL: invalid URL"))?;
        }
        // Hugging Face can always serve the model, so a bad value must not stop the start.
        let regions = crate::r2::parse(&value(crate::r2::ENV)).unwrap_or_else(|e| {
            tracing::warn!(service="icepick-agent", error=%e, "private model regions ignored");
            Vec::new()
        });
        let location = host_location(get);
        let dl_conns =
            usize::try_from(positive("ICEPICK_DL_CONNS", 1)?).map_err(|_| Error::msg("config: ICEPICK_DL_CONNS: too large"))?;
        // Chunk objects need the multi-stream path; one stream reads a single URL to EOF.
        if dl_conns < 2 {
            return Err(Error::msg(format!(
                "config: ICEPICK_DL_CONNS: want at least 2, got {dl_conns}"
            )));
        }
        let mut provider = value("ICEPICK_PROVIDER");
        if provider.is_empty() {
            provider = "runpod".into();
        }
        let runpod_pod_id = value("RUNPOD_POD_ID");
        let runpod_api_key = value("RUNPOD_API_KEY");
        let vast_id = value("CONTAINER_ID");
        let vast_api_key = value("CONTAINER_API_KEY");
        match provider.as_str() {
            "runpod" if runpod_pod_id.is_empty() || runpod_api_key.is_empty() => {
                return Err(Error::msg(
                    "config: ICEPICK_PROVIDER=runpod needs RUNPOD_POD_ID and RUNPOD_API_KEY (RunPod injects them)",
                ));
            }
            "vast" if vast_id.is_empty() || vast_api_key.is_empty() => {
                return Err(Error::msg(
                    "config: ICEPICK_PROVIDER=vast needs CONTAINER_ID and CONTAINER_API_KEY (Vast injects them)",
                ));
            }
            "runpod" | "vast" | "lium" => {}
            _ => {
                return Err(Error::msg(format!(
                    "config: ICEPICK_PROVIDER: want runpod, vast or lium, got {provider:?}"
                )));
            }
        }
        let exp = value("ICEPICK_EXPIRES_AT");
        let expires_at = DateTime::parse_from_rfc3339(&exp)
            .map_err(|_| Error::msg(format!("config: ICEPICK_EXPIRES_AT: want RFC3339, got {exp:?}")))?
            .with_timezone(&Utc);
        let timeout = value("ICEPICK_BOOT_TIMEOUT");
        let boot_timeout = if timeout.is_empty() {
            Duration::from_secs(2400)
        } else {
            go_duration(&timeout)
                .ok_or_else(|| Error::msg(format!("config: ICEPICK_BOOT_TIMEOUT: invalid duration {timeout:?}")))?
        };
        let ctx = positive("ICEPICK_CTX", if entry.ctx > 0 { entry.ctx } else { 8192 })?;
        entry
            .check_ctx(ctx)
            .map_err(|e| Error::msg(format!("config: ICEPICK_CTX: {e}")))?;
        let reasoning =
            Reasoning::parse(&value("ICEPICK_REASONING")).map_err(|e| Error::msg(format!("config: ICEPICK_REASONING: {e}")))?;
        if reasoning == Reasoning::Off && !entry.effort.is_empty() {
            return Err(Error::msg(format!(
                "config: ICEPICK_REASONING: {model} cannot stop thinking, so \"off\" would do nothing. \
                 It thinks as little as it can ({}) unless a request asks for more",
                entry.effort
            )));
        }
        Ok(Self {
            connection,
            icepick_api_key,
            cf_tunnel_token,
            model,
            model_base_url,
            regions,
            location,
            provider,
            runpod_pod_id,
            runpod_api_key,
            vast_id,
            vast_api_key,
            boot_id: value("ICEPICK_BOOT_ID"),
            ctx,
            spec: Spec::for_model(&value("ICEPICK_SPEC"), entry).map_err(|e| Error::msg(format!("config: ICEPICK_SPEC: {e}")))?,
            reasoning,
            // Never needed for a start, so a bad value must not stop one.
            gpu_warmup: warmup::Mode::parse(&value("ICEPICK_GPU_WARMUP")).unwrap_or_else(|e| {
                tracing::warn!(service="icepick-agent", error=%e, "ICEPICK_GPU_WARMUP ignored");
                warmup::Mode::Off
            }),
            // The same check as in start.sh, which opens the port for SSH.
            vpn: value("ICEPICK_VPN") == "1",
            idle_min: positive("ICEPICK_IDLE_MIN", 30)?,
            dl_conns,
            min_mbps: positive("ICEPICK_MIN_MBPS", 100)?,
            expires_at,
            boot_timeout,
        })
    }
}
/// Vast and Lium: set by the client. RunPod picks the host later and sets its own variable.
pub fn host_location(get: &dyn Fn(&str) -> Option<String>) -> String {
    ["ICEPICK_GPU_LOCATION", "RUNPOD_DC_ID"]
        .into_iter()
        .filter_map(get)
        .find(|v| !v.trim().is_empty())
        .unwrap_or_default()
}
/// A chunk store the user configured. Hugging Face has no chunk objects.
pub fn chunk_store(base: &str) -> Option<&str> {
    let url = url::Url::parse(base).ok()?;
    (url.host_str() != Some("huggingface.co")).then_some(base)
}
// Go accepts compound durations and fractions. Nonpositive deadlines expire immediately.
fn go_duration(text: &str) -> Option<Duration> {
    let negative = text.starts_with('-');
    let mut rest = text.strip_prefix(['+', '-']).unwrap_or(text);
    if rest == "0" {
        return Some(Duration::ZERO);
    }
    let mut seconds = 0.0;
    let mut terms = 0;
    while !rest.is_empty() {
        let n = rest.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(rest.len());
        let amount = rest[..n].parse::<f64>().ok()?;
        rest = &rest[n..];
        let (unit, scale) = [
            ("ms", 0.001),
            ("us", 0.000001),
            ("µs", 0.000001),
            ("μs", 0.000001),
            ("ns", 0.000000001),
            ("h", 3600.0),
            ("m", 60.0),
            ("s", 1.0),
        ]
        .into_iter()
        .find(|(u, _)| rest.starts_with(u))?;
        rest = &rest[unit.len()..];
        seconds += amount * scale;
        terms += 1;
    }
    if terms == 0 || seconds > i64::MAX as f64 / 1e9 {
        return None;
    }
    Duration::try_from_secs_f64(if negative { 0.0 } else { seconds }).ok()
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    fn vars() -> BTreeMap<String, String> {
        [
            ("ICEPICK_API_KEY", "api"),
            ("CF_TUNNEL_TOKEN", "tunnel"),
            ("ICEPICK_MODEL", "qwen4-q4"),
            ("ICEPICK_MODEL_BASE_URL", "https://models.example"),
            ("ICEPICK_DL_CONNS", "32"),
            ("RUNPOD_POD_ID", "pod"),
            ("RUNPOD_API_KEY", "key"),
            ("ICEPICK_EXPIRES_AT", "2026-09-29T20:00:00Z"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect()
    }
    fn load(v: &BTreeMap<String, String>) -> Result<AgentConfig> {
        AgentConfig::from_vars(&|k| v.get(k).cloned())
    }
    #[test]
    fn load_agent() {
        use chrono::Timelike;
        let a = load(&vars()).unwrap();
        assert_eq!((a.ctx, a.idle_min, a.dl_conns), (8192, 30, 32));
        assert_eq!(a.expires_at.hour(), 20);
        assert_eq!(a.boot_timeout, Duration::from_secs(2400));
    }
    #[test]
    fn spec_mode() {
        let mut v = vars();
        assert_eq!(load(&v).unwrap().spec, Spec::default());
        v.insert("ICEPICK_SPEC".into(), "off".into());
        assert_eq!(load(&v).unwrap().spec, Spec::Off);
        v.insert("ICEPICK_SPEC".into(), "bogus".into());
        let err = load(&v).err().unwrap().to_string();
        assert!(err.contains("config: ICEPICK_SPEC: want one of off, mtp, ngram, mtp-ngram"));
    }
    #[test]
    fn reasoning_mode() {
        let mut v = vars();
        assert_eq!(load(&v).unwrap().reasoning, Reasoning::Default);
        v.insert("ICEPICK_REASONING".into(), "off".into());
        assert_eq!(load(&v).unwrap().reasoning, Reasoning::Off);
        v.insert("ICEPICK_REASONING".into(), "bogus".into());
        let err = load(&v).err().unwrap().to_string();
        assert!(err.contains("config: ICEPICK_REASONING: want one of off, on, auto"));
    }
    #[test]
    fn each_model_has_its_own_defaults_and_limits() {
        let with = |set: &[(&str, &str)]| {
            let mut v = vars();
            v.extend(set.iter().map(|(k, x)| (k.to_string(), x.to_string())));
            load(&v)
        };
        let muse = ("ICEPICK_MODEL", "muse-q4");
        let a = with(&[muse]).unwrap();
        assert_eq!((a.ctx, a.spec), (131_072, Spec::DflashNgram));
        for (set, ctx) in [
            (&[muse, ("ICEPICK_CTX", "262144")][..], 262_144),
            (&[("ICEPICK_CTX", "131072")], 131_072),
        ] {
            assert_eq!(with(set).unwrap().ctx, ctx);
        }
        for (set, want) in [
            (
                &[("ICEPICK_CTX", "131073")][..],
                "ICEPICK_CTX: qwen4-q4 works with at most 131072 tokens",
            ),
            (
                &[muse, ("ICEPICK_CTX", "262145")],
                "ICEPICK_CTX: muse-q4 works with at most 262144 tokens",
            ),
            (
                &[muse, ("ICEPICK_SPEC", "mtp-ngram")],
                "ICEPICK_SPEC: muse-q4 drafts with a model of its own",
            ),
            (
                &[("ICEPICK_SPEC", "dflash-ngram")],
                "ICEPICK_SPEC: qwen4-q4 has no draft model",
            ),
            (
                &[muse, ("ICEPICK_REASONING", "off")],
                "ICEPICK_REASONING: muse-q4 cannot stop thinking",
            ),
            (
                &[("ICEPICK_MODEL", "muse")],
                "ICEPICK_MODEL: unknown model \"muse\", valid: qwen4-q4, muse-q4, qwen4-q3, muse-int4",
            ),
        ] {
            let e = with(set).err().unwrap().to_string();
            assert!(e.starts_with(&format!("config: {want}")), "{e}");
        }
        with(&[muse, ("ICEPICK_REASONING", "on")]).unwrap();
    }
    #[test]
    fn gpu_warmup_runs_a_model_by_default_and_a_bad_value_does_not_stop_the_start() {
        let mut v = vars();
        assert_eq!(load(&v).unwrap().gpu_warmup, warmup::Mode::Model);
        v.insert("ICEPICK_GPU_WARMUP".into(), "code".into());
        assert_eq!(load(&v).unwrap().gpu_warmup, warmup::Mode::Code);
        v.insert("ICEPICK_GPU_WARMUP".into(), "bogus".into());
        assert_eq!(load(&v).unwrap().gpu_warmup, warmup::Mode::Off);
    }
    #[test]
    fn vpn_is_off_unless_it_is_exactly_1() {
        let mut v = vars();
        assert!(!load(&v).unwrap().vpn);
        for (set, on) in [("1", true), ("", false), ("0", false), ("true", false), (" 1", false)] {
            v.insert("ICEPICK_VPN".into(), set.into());
            assert_eq!(load(&v).unwrap().vpn, on, "{set:?}");
        }
    }
    #[test]
    fn min_mbps_default_100() {
        assert_eq!(load(&vars()).unwrap().min_mbps, 100);
    }
    #[test]
    fn ssh_needs_no_cloudflare_account() {
        let mut v = vars();
        v.remove("CF_TUNNEL_TOKEN");
        assert!(load(&v).is_err());
        v.insert("ICEPICK_CONNECTION".into(), "ssh".into());
        assert!(load(&v).unwrap().cf_tunnel_token.is_empty());
        v.insert("ICEPICK_CONNECTION".into(), "plain-http".into());
        assert!(load(&v).is_err());
    }
    #[test]
    fn obsolete_image_flag_cannot_bypass_download_requirements() {
        let mut v = vars();
        v.insert("ICEPICK_IMAGE_MODEL".into(), "1".into());
        v.remove("ICEPICK_MODEL_BASE_URL");
        // Hugging Face models need no chunk store URL, so omitting ICEPICK_MODEL_BASE_URL is valid.
        assert_eq!(load(&v).unwrap().model_base_url, "");
        v.insert("ICEPICK_DL_CONNS".into(), "1".into());
        assert!(
            load(&v)
                .err()
                .unwrap()
                .to_string()
                .contains("ICEPICK_DL_CONNS: want at least 2")
        );
    }
    #[test]
    fn download_mode_allows_missing_base_url_for_hf_and_needs_two_streams() {
        let err = |v: &BTreeMap<String, String>| load(v).err().map(|e| e.to_string());
        let mut v = vars();
        v.remove("ICEPICK_MODEL_BASE_URL");
        assert_eq!(load(&v).unwrap().model_base_url, "");
        assert_eq!(chunk_store(&load(&v).unwrap().model_base_url), None);
        v.insert("ICEPICK_MODEL_BASE_URL".into(), "not a url".into());
        assert!(err(&v).unwrap().contains("ICEPICK_MODEL_BASE_URL: invalid URL"));
        let mut v = vars();
        v.insert("ICEPICK_DL_CONNS".into(), "1".into());
        assert!(err(&v).unwrap().contains("ICEPICK_DL_CONNS: want at least 2"));
        v.remove("ICEPICK_DL_CONNS");
        assert!(err(&v).unwrap().contains("ICEPICK_DL_CONNS: want at least 2"));
        v.insert("ICEPICK_DL_CONNS".into(), "32".into());
        assert_eq!(load(&v).unwrap().model_base_url, "https://models.example");
    }
    #[test]
    fn default_base_url_is_not_a_chunk_store() {
        let mut v = vars();
        assert_eq!(chunk_store(&load(&v).unwrap().model_base_url), Some("https://models.example"));
        for hf in [icepick_proto::release::DEFAULT_MODEL_BASE_URL, "https://huggingface.co/"] {
            v.insert("ICEPICK_MODEL_BASE_URL".into(), hf.into());
            assert_eq!(chunk_store(&load(&v).unwrap().model_base_url), None);
        }
    }
    #[test]
    fn regions_and_location_are_optional() {
        let mut v = vars();
        let a = load(&v).unwrap();
        assert!(a.regions.is_empty() && a.location.is_empty());
        v.insert("RUNPOD_DC_ID".into(), "EU-RO-1".into());
        assert_eq!(load(&v).unwrap().location, "EU-RO-1");
        v.insert("ICEPICK_GPU_LOCATION".into(), "Texas, US".into());
        assert_eq!(load(&v).unwrap().location, "Texas, US");
        // Broken credentials leave Hugging Face.
        v.insert("ICEPICK_MODEL_R2".into(), "weur:broken".into());
        assert!(load(&v).unwrap().regions.is_empty());
    }
    #[test]
    fn load_agent_errors() {
        for (key, bad) in [
            ("ICEPICK_API_KEY", ""),
            ("ICEPICK_MODEL_BASE_URL", "bad"),
            ("ICEPICK_CTX", "0"),
            ("ICEPICK_IDLE_MIN", "-1"),
            ("ICEPICK_DL_CONNS", "bad"),
            ("ICEPICK_MIN_MBPS", "0"),
            ("ICEPICK_EXPIRES_AT", "bad"),
            ("ICEPICK_BOOT_TIMEOUT", "bad"),
        ] {
            let mut v = vars();
            v.insert(key.into(), bad.into());
            let Err(e) = load(&v) else { panic!("accepted {key}") };
            assert!(e.to_string().contains(key), "{e}");
        }
    }
    #[test]
    fn load_agent_per_provider() {
        let mut v = vars();
        v.insert("ICEPICK_PROVIDER".into(), "vast".into());
        assert!(load(&v).is_err());
        v.insert("CONTAINER_ID".into(), "1".into());
        v.insert("CONTAINER_API_KEY".into(), "vkey".into());
        v.remove("RUNPOD_API_KEY");
        assert!(load(&v).is_ok());
        v.insert("ICEPICK_PROVIDER".into(), "lium".into());
        v.remove("CONTAINER_ID");
        v.remove("CONTAINER_API_KEY");
        assert!(load(&v).is_ok());
        v.insert("ICEPICK_PROVIDER".into(), "nope".into());
        assert!(load(&v).is_err());
        v.insert("ICEPICK_PROVIDER".into(), "runpod".into());
        assert!(load(&v).is_err());
        v.insert("RUNPOD_API_KEY".into(), "key".into());
        assert!(load(&v).is_ok());
    }
    #[test]
    fn boot_timeout_go_syntax() {
        for (v, ms) in [
            ("40m", 2400000),
            ("1h30m", 5400000),
            ("90s", 90000),
            ("1.5s250ms", 1750),
            ("-1s", 0),
            ("0", 0),
        ] {
            assert_eq!(go_duration(v), Some(Duration::from_millis(ms)));
        }
        for v in ["bad", "1", "1d", "", "++1s", "1e3s", "99999999999999h"] {
            assert_eq!(go_duration(v), None, "{v}");
        }
    }
    #[test]
    fn qwen4_q3_config_defaults_and_limits() {
        let mut v = vars();
        v.insert("ICEPICK_MODEL".into(), "qwen4-q3".into());
        v.remove("ICEPICK_MODEL_BASE_URL");
        let cfg = load(&v).unwrap();
        assert_eq!(cfg.model, "qwen4-q3");
        assert_eq!(cfg.ctx, 65_536);
        assert_eq!(cfg.spec, Spec::MtpNgram);
        assert_eq!(cfg.model_base_url, "");

        v.insert("ICEPICK_CTX".into(), "65536".into());
        assert_eq!(load(&v).unwrap().ctx, 65_536);

        v.insert("ICEPICK_CTX".into(), "65537".into());
        let err = load(&v).err().unwrap().to_string();
        assert!(err.contains("ICEPICK_CTX: qwen4-q3 works with at most 65536"), "{err}");
    }
    #[test]
    fn muse_int4_config_defaults_and_limits() {
        let mut v = vars();
        v.insert("ICEPICK_MODEL".into(), "muse-int4".into());
        v.remove("ICEPICK_MODEL_BASE_URL");
        let m_cfg = load(&v).unwrap();
        assert_eq!(m_cfg.model, "muse-int4");
        assert_eq!(m_cfg.ctx, 131_072);
        assert_eq!(m_cfg.spec, Spec::DflashNgram);
        assert_eq!(m_cfg.model_base_url, "");

        v.insert("ICEPICK_CTX".into(), "262144".into());
        assert_eq!(load(&v).unwrap().ctx, 262_144);
        v.insert("ICEPICK_CTX".into(), "262145".into());
        let err = load(&v).err().unwrap().to_string();
        assert!(err.contains("ICEPICK_CTX: muse-int4 works with at most 262144"), "{err}");
        v.remove("ICEPICK_CTX");

        v.insert("ICEPICK_REASONING".into(), "off".into());
        assert!(
            load(&v)
                .err()
                .unwrap()
                .to_string()
                .contains("ICEPICK_REASONING: muse-int4 cannot stop thinking")
        );
    }
}
