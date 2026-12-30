//! Our engine: the image of the machine, as links to its parts.
//!
//! The parts lie at Hugging Face for everybody, each under its checksum. The program knows the checksum of the list, the list has those
//! of the parts, and the machine looks at each part again. So nobody can put something else there, not even with our own keys.
use crate::http;
use icepick_model::{Error, GpuArch, Result};
use reqwest::{Client, StatusCode, redirect::Policy};
use ring::digest;
use serde::{Deserialize, de::DeserializeOwned};
use std::{fmt::Write, time::Duration};

/// Version 0.5.8 (Blackwell `sm_120`), by the checksum of its list.
pub const DEFAULT: &str = "sha256:418e004b35a83be00ff3be455c775d6a299086b70af32562e4bcfe38b7c2291d";

/// Version 0.5.8-ampere-ada (Ampere `sm_86` + Ada `sm_89`), by the checksum of its list.
pub const DEFAULT_AMPERE_ADA: &str = "sha256:f791db4ed3c90c81d1ff0a3264a7ddd6b4812d726ee1c99e1fedfc9b15890eff";

/// Prior 0.5.0-era defaults that require legacy container env vars and must not be reused from saved settings.
const PRIOR_DEFAULTS: [&str; 2] = [
    "sha256:575b98d0b8bc40ef918bb8cfba1355cc9fa9eb3c2f8a6a33439dea353a3c4502",
    "sha256:4bde0b20a3fbfb127cbb1c0b2918fbb403892014004db50705121c6a86063a37",
];

/// Returns the arch-scoped environment variable name that overrides the engine manifest digest.
pub const fn env_var_for_arch(arch: GpuArch) -> &'static str {
    match arch {
        GpuArch::BlackwellSm120 => "ICEPICK_IMAGE_SM120",
        GpuArch::AmpereSm86 | GpuArch::AdaSm89 => "ICEPICK_IMAGE_AMPERE_ADA",
    }
}

/// Returns the compile-time default engine manifest digest for `arch`.
pub const fn default_for_arch(arch: GpuArch) -> &'static str {
    match arch {
        GpuArch::BlackwellSm120 => DEFAULT,
        GpuArch::AmpereSm86 | GpuArch::AdaSm89 => DEFAULT_AMPERE_ADA,
    }
}

/// Returns the engine manifest digest for `arch`, honoring arch-scoped env overrides
/// (`ICEPICK_IMAGE_SM120` for Blackwell; `ICEPICK_IMAGE_AMPERE_ADA` for Ampere/Ada).
pub fn image_for_arch(arch: GpuArch) -> String {
    image_for_arch_with(arch, |name| std::env::var(name).ok())
}
pub(crate) fn image_for_arch_with(arch: GpuArch, env: impl Fn(&str) -> Option<String>) -> String {
    if let Some(custom) = env(env_var_for_arch(arch))
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
    {
        return custom;
    }
    default_for_arch(arch).into()
}
/// Resolves the engine manifest digest for `arch` using strict precedence:
/// 1. Arch-scoped env override (`ICEPICK_IMAGE_SM120` for Blackwell; `ICEPICK_IMAGE_AMPERE_ADA` for Ampere/Ada)
/// 2. Explicit `settings.image` override (ignored if it equals the opposite architecture's pinned default digest,
///    so a stale Blackwell `DEFAULT` setting cannot silently boot an Ampere/Ada card or vice versa)
/// 3. Compile-time arch default (`DEFAULT` for Blackwell; `DEFAULT_AMPERE_ADA` for Ampere/Ada)
pub(crate) fn resolve(arch: GpuArch, setting: Option<&str>) -> String {
    resolve_with(arch, setting, |name| std::env::var(name).ok())
}
pub(crate) fn resolve_with(arch: GpuArch, setting: Option<&str>, env: impl Fn(&str) -> Option<String>) -> String {
    if let Some(custom) = env(env_var_for_arch(arch))
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
    {
        return custom;
    }
    if let Some(custom) = setting.map(str::trim).filter(|s| !s.is_empty()) {
        let mismatched_default = match arch {
            GpuArch::BlackwellSm120 => custom == DEFAULT_AMPERE_ADA,
            GpuArch::AmpereSm86 | GpuArch::AdaSm89 => custom == DEFAULT,
        };
        if !mismatched_default && !PRIOR_DEFAULTS.contains(&custom) {
            return custom.into();
        }
    }
    default_for_arch(arch).into()
}
/// The public image that the machine starts from: `buildpack-deps:noble-curl` of 2026-12-16, Ubuntu 24.04 with curl, 43 MB.
pub const BASE: &str = "buildpack-deps@sha256:02a8f5c7f6c0ffcc3241a0eb1680adead4a96b9ddec0917a1b0ec0642333f8c7";
/// The first layer of `BASE`, unpacked. Our image has the same one, so the machine does not load it again.
const BASE_LAYER: &str = "sha256:855889d32447ce372fa8c98ee62f260af318983a1580b4470812cfb1e5a75124";
/// The parts of the engine, for everybody and without a login.
pub const CORE: &str = "https://huggingface.co/the1905/icepick-core/resolve/main";
const MAX_JSON: usize = 4 << 20;
const MAX_REDIRECTS: usize = 5;

/// What the machine needs to load the image itself.
pub struct Boot {
    /// The input of `start.sh`.
    pub text: String,
    /// Settings of the image that the host reads when it makes the container.
    pub gpu_env: Vec<(String, String)>,
}
/// Where the parts of the engine are.
pub struct Shelf(pub String);
impl Default for Shelf {
    fn default() -> Self {
        #[cfg(feature = "try")]
        if let Ok(world) = std::env::var("ICEPICK_TRY_WORLD") {
            return Self(format!("{world}/core"));
        }
        Self(CORE.into())
    }
}
/// The hash in `sha256:<hash>`.
fn hash(digest: &str) -> Option<&str> {
    let hash = digest.trim().strip_prefix("sha256:")?;
    let small = |b: u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    (hash.len() == 64 && hash.bytes().all(small)).then_some(hash)
}

#[derive(Deserialize)]
struct Manifest {
    config: Blob,
    layers: Vec<Blob>,
}
#[derive(Deserialize)]
struct Blob {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
    size: u64,
}
#[derive(Deserialize)]
struct Config {
    config: Settings,
    rootfs: RootFs,
}
#[derive(Deserialize)]
struct RootFs {
    diff_ids: Vec<String>,
}
#[derive(Default, Deserialize)]
#[serde(rename_all = "PascalCase", default)]
struct Settings {
    user: Option<String>,
    env: Option<Vec<String>>,
    working_dir: Option<String>,
    entrypoint: Option<Vec<String>>,
    cmd: Option<Vec<String>>,
}

impl Shelf {
    /// The engine with this checksum. Needs the internet.
    pub async fn boot(&self, engine: &str) -> Result<Boot> {
        let engine = hash(engine).ok_or_else(|| failed("the engine in the settings must look like sha256:checksum"))?;
        let web = self.web()?;
        let Manifest { config, layers } = self.read(&web, engine).await?;
        let config = hash(&config.digest).ok_or_else(|| failed("the engine has settings without a checksum"))?;
        let config: Config = self.read(&web, config).await?;
        if config.rootfs.diff_ids.len() != layers.len() {
            return Err(failed("the engine has a wrong list of parts"));
        }
        let known = usize::from(config.rootfs.diff_ids.first().is_some_and(|id| id == BASE_LAYER));
        self.describe(&layers[known..], &config.config)
    }
    /// Hugging Face sends every request on to where the part is stored, but never from an encrypted address to an open one.
    fn web(&self) -> Result<Client> {
        let encrypted = self.0.starts_with("https://");
        let follow = Policy::custom(move |next| {
            // The first one of `previous` is where we started.
            if next.previous().len() > MAX_REDIRECTS {
                next.error("too many redirects")
            } else if encrypted && next.url().scheme() != "https" {
                next.error("a redirect without encryption")
            } else {
                next.follow()
            }
        });
        Client::builder()
            .user_agent("icepick")
            .referer(false)
            .redirect(follow)
            .timeout(Duration::from_secs(20))
            .build()
            .map_err(|_| failed("the system has no usable TLS"))
    }
    async fn read<T: DeserializeOwned>(&self, web: &Client, hash: &str) -> Result<T> {
        let answer = web.get(format!("{}/{hash}", self.0)).send().await;
        let answer = answer.map_err(|e| match e.is_redirect() {
            true => failed("Hugging Face sends this download in circles or to an address without encryption"),
            false => unreachable(http::silent(&e)),
        })?;
        match answer.status() {
            StatusCode::OK => {}
            StatusCode::NOT_FOUND => return Err(failed("Hugging Face does not have this engine")),
            other => {
                let text = format!(
                    "Hugging Face has a problem now (HTTP {}). Try again in some minutes",
                    other.as_u16()
                );
                return Err(Error::Silent(text));
            }
        }
        let bytes = http::body(answer, MAX_JSON).await.map_err(unreachable)?;
        if sha256(&bytes) != hash {
            return Err(failed("the engine has a wrong checksum"));
        }
        serde_json::from_slice(&bytes).map_err(|_| failed("the engine is not one Linux image"))
    }
    /// The text for `start.sh`: a line for each layer in the order to unpack, then the settings, one per line.
    fn describe(&self, layers: &[Blob], settings: &Settings) -> Result<Boot> {
        if !matches!(settings.user.as_deref(), None | Some("" | "root" | "0" | "0:0" | "root:root")) {
            return Err(failed("the engine does not run as root"));
        }
        let run: Vec<_> = [&settings.entrypoint, &settings.cmd]
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        if run.is_empty() {
            return Err(failed("the engine has no start command"));
        }
        if !run[0].starts_with("/icepick/") {
            return Err(failed(
                "the engine image is from an older Icepick version and cannot start with this app",
            ));
        }
        let env = settings.env.as_deref().unwrap_or_default();
        let dir = settings.working_dir.as_deref().filter(|d| !d.is_empty()).unwrap_or("/");
        let line = |v: &str| !v.is_empty() && v.trim() == v && !v.contains(['\n', '\r', '\0']);
        let name =
            |v: &str| v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') && !v.starts_with(|c: char| c.is_ascii_digit());
        let variable = |v: &String| line(v) && v.split_once('=').is_some_and(|(n, _)| !n.is_empty() && name(n));
        if !run.iter().all(|v| line(v)) || !line(dir) || !env.iter().all(variable) {
            return Err(failed("the engine has a setting that cannot be passed on"));
        }
        let mut text = String::new();
        for layer in layers {
            let hash = hash(&layer.digest).filter(|_| layer.size > 0 && layer.media_type.ends_with("gzip"));
            let Some(hash) = hash else {
                return Err(failed(
                    "the engine has a part that is not compressed with gzip or has no checksum",
                ));
            };
            let _ = writeln!(text, "layer {hash} {} {}/{hash}", layer.size, self.0);
        }
        env.iter().for_each(|v| text.push_str(&format!("env {v}\n")));
        text.push_str(&format!("dir {dir}\n"));
        run.iter().for_each(|v| text.push_str(&format!("run {v}\n")));
        // `start.sh` sets all of them. The host needs these earlier, and Lium refuses values with shell characters.
        let plain = |v: &str| v.bytes().all(|b| b.is_ascii_alphanumeric() || b",._-".contains(&b));
        let gpu = env
            .iter()
            .filter_map(|v| v.split_once('='))
            .filter(|(n, v)| n.starts_with("NVIDIA_") && plain(v));
        Ok(Boot {
            text,
            gpu_env: gpu.map(|(n, v)| (n.into(), v.into())).collect(),
        })
    }
}
pub fn sha256(bytes: &[u8]) -> String {
    let hash = digest::digest(&digest::SHA256, bytes);
    hash.as_ref().iter().fold(String::new(), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}
fn unreachable(e: Error) -> Error {
    match e {
        Error::Silent(why) => Error::Silent(format!(
            "Hugging Face cannot be reached ({why}). Check the internet connection"
        )),
        other => failed(&other.to_string()),
    }
}
fn failed(why: &str) -> Error {
    Error::Other(format!("The start is not possible: {why}."))
}

#[cfg(test)]
pub mod tests;
