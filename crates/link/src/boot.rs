//! What the machine gets for its start: a public image, one command and an environment.
use crate::{image, keys::Made};
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use chrono::SecondsFormat;
use icepick_model::{
    Ai, Error, Gpu, Offer, Result, Secret, Settings,
    ports::{Order, Plan},
};

/// Loads our image from Hugging Face and starts it.
const START: &str = include_str!("start.sh");
/// The script is in the environment, because providers pass a command through a shell or limit its length.
const RUN: &str = "printenv ICEPICK_IMAGE_BOOT | base64 -d > /icepick-start.sh && exec bash /icepick-start.sh";
/// The SSH server of the image listens here.
const PORT: u16 = 2222;
/// The app stops a quiet GPU itself, in order. The machine does the same a little later, in case this computer is off.
const IDLE_AFTER_THE_APP: u32 = 2;

/// Everything that a start needs besides the order and the settings.
pub struct Parts<'a> {
    pub image: image::Boot,
    pub keys: Made,
    pub icepick_key: &'a Secret,
    pub model_id: String,
    pub ctx: u32,
}

/// Resolves the pod catalog model ID (honoring `ICEPICK_MODEL_OVERRIDE`) and clamps context to what `gpu` supports.
pub(crate) fn resolve_model_and_ctx(
    ai: Ai,
    gpu: &Gpu,
    requested_ctx: u32,
    model_override: Option<&str>,
) -> Result<(String, u32)> {
    let model = match model_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => custom.to_owned(),
        None => ai
            .catalog_id_for_gpu(gpu)
            .ok_or_else(|| {
                Error::Other(format!(
                    "The start is not possible: {} is not supported on {}.",
                    ai.name(),
                    gpu.name
                ))
            })?
            .to_owned(),
    };
    let ctx = ai.context_for_gpu(gpu, requested_ctx);
    Ok((model, ctx))
}

/// The names are those that image 0.1.0 reads.
pub fn plan(order: &Order, settings: &Settings, parts: Parts) -> Plan {
    let mut env = vec![
        ("ICEPICK_PROVIDER", order.offer.provider().key().into()),
        ("ICEPICK_BOOT_ID", order.boot_id.clone()),
        ("ICEPICK_EXPIRES_AT", order.ends.to_rfc3339_opts(SecondsFormat::Secs, true)),
        ("ICEPICK_BOOT_TIMEOUT", "40m".into()),
        ("ICEPICK_IDLE_MIN", (settings.idle_minutes + IDLE_AFTER_THE_APP).to_string()),
        ("ICEPICK_API_KEY", parts.icepick_key.expose().into()),
        ("ICEPICK_MODEL", parts.model_id),
        ("ICEPICK_CTX", parts.ctx.to_string()),
        ("ICEPICK_DL_CONNS", "32".into()),
        ("ICEPICK_MIN_MBPS", least_mb_s(&order.offer).to_string()),
        ("ICEPICK_CONNECTION", "ssh".into()),
        ("ICEPICK_CONNECTION_PUBLIC_KEY", parts.keys.public),
        ("ICEPICK_CONNECTION_HOST_KEY", parts.keys.host.expose().into()),
        ("ICEPICK_IMAGE_BOOT", BASE64.encode(START)),
        // Lium refuses values with shell characters such as `&`.
        ("ICEPICK_IMAGE_LINKS", BASE64.encode(parts.image.text)),
    ];
    if settings.vpn {
        env.push(("ICEPICK_VPN", "1".into()));
    }
    let env = env.into_iter().map(|(name, value)| (name.to_owned(), value));
    Plan {
        image: image::BASE.into(),
        entrypoint: vec!["bash".into(), "-c".into()],
        command: vec![RUN.into()],
        env: env.chain(parts.image.gpu_env).collect(),
        ports: vec![PORT],
        disk_gb: Plan::DISK_GB,
    }
}
/// In MB per second. A machine that is far below its listed speed gives up after half a minute, before it costs much.
fn least_mb_s(offer: &Offer) -> u32 {
    let half = offer.net_mbps.map_or(100, |mbps| mbps / 8 / 2);
    half.clamp(10, 100)
}

// They run `start.sh`.
#[cfg(all(test, unix))]
mod tests;
