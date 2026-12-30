use crate::release::{DEFAULT_CLOUD_MODEL, DEFAULT_DEFAULTS, DEFAULT_MODEL_TITLE};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

pub const CHUNK_SIZE: i64 = 256 << 20;
/// Memory that a container needs to hold the 11.52 GB Engram shard in RAM
/// (`--load-mode none --lazy-mode off`). With less, the agent falls back to
/// `--load-mode mmap --lazy-mode on` to avoid cgroup OOMs.
pub const ENGRAM_RAM_MIN_BYTES: u64 = 48 * 1024 * 1024 * 1024;
/// The longest context of a model that names none. With 262,144 the first long request of
/// `qwen4-q4` ends the engine with "out of memory".
pub const MAX_CTX: i64 = 131_072;
/// Conservative fallback context cap on 24 GB GPUs when a model does not specify one.
pub const MAX_CTX_24GB: i64 = 65_536;
pub const MAX_ANSWER: i64 = 8192;
/// Minimum total VRAM for 24 GB tier GPUs (22 GiB; covers RTX PRO 4000 24,467 MiB, RTX 3090/A5000/4090).
pub const MIN_VRAM_24GB_MIB: i64 = 22 * 1024;
/// Minimum total VRAM for 32 GB+ tier GPUs (30 GiB; covers RTX 5090, RTX PRO 4500/5000/6000, RTX A6000, A40).
pub const MIN_VRAM_32GB_MIB: i64 = 30 * 1024;
/// VRAM headroom (MiB) on top of the weights (sized for 65K–262K KV cache).
pub const VRAM_HEADROOM_MIB: i64 = 2560;

/// NVIDIA CUDA compute capability (`major.minor`), e.g. 12.0 (Blackwell), 8.9 (Ada), 8.6 (Ampere).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeCap {
    pub major: u32,
    pub minor: u32,
}

impl ComputeCap {
    pub const AMPERE_SM86: Self = Self { major: 8, minor: 6 };
    pub const ADA_SM89: Self = Self { major: 8, minor: 9 };
    pub const BLACKWELL_SM120: Self = Self { major: 12, minor: 0 };

    pub fn parse(raw: &str) -> Option<Self> {
        let (maj, min) = raw.trim().split_once('.')?;
        let major = maj.trim().parse::<u32>().ok()?;
        let minor = min.trim().parse::<u32>().ok()?;
        Some(Self { major, minor })
    }

    pub fn is_blackwell(self) -> bool {
        self >= Self::BLACKWELL_SM120
    }
}

impl std::fmt::Display for ComputeCap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Supported CUDA GPU architectures (decoupled from VRAM capacity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuArch {
    /// Blackwell (`sm_120`, CC 12.0): RTX 5090, RTX PRO 4000/4500/5000/6000.
    BlackwellSm120,
    /// Ampere (`sm_86`, CC 8.6): RTX 3090 / RTX A5000 / RTX A6000 / A40.
    AmpereSm86,
    /// Ada Lovelace (`sm_89`, CC 8.9): RTX 4090 / L40S / RTX 6000 Ada.
    AdaSm89,
}

impl GpuArch {
    pub fn from_compute_cap(cc: ComputeCap) -> Result<Self, String> {
        match (cc.major, cc.minor) {
            (12, 0) => Ok(Self::BlackwellSm120),
            (8, 6) => Ok(Self::AmpereSm86),
            (8, 9) => Ok(Self::AdaSm89),
            _ => Err(format!(
                "unsupported GPU: compute capability {cc} is not supported (want 12.0, 8.9, or 8.6)"
            )),
        }
    }

    pub fn is_blackwell(self) -> bool {
        matches!(self, Self::BlackwellSm120)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::BlackwellSm120 => "sm_120",
            Self::AmpereSm86 => "sm_86",
            Self::AdaSm89 => "sm_89",
        }
    }
}

/// GPU VRAM capacity tier (decoupled from compute capability / architecture).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VramTier {
    /// 22..30 GiB (e.g. 24 GB RTX PRO 4000 Blackwell at 24,467 MiB, RTX 3090, RTX 4090).
    Gb24,
    /// >= 30 GiB (e.g. 32 GB RTX 5090 / RTX PRO 4500, 48/72 GB RTX PRO 5000, 96 GB RTX PRO 6000).
    Gb32Plus,
}

impl VramTier {
    pub fn from_vram_mib(vram_total_mib: i64) -> Result<Self, String> {
        if vram_total_mib >= MIN_VRAM_32GB_MIB {
            Ok(Self::Gb32Plus)
        } else if vram_total_mib >= MIN_VRAM_24GB_MIB {
            Ok(Self::Gb24)
        } else {
            Err(format!(
                "unsupported GPU: only {vram_total_mib} MiB VRAM total (need >= {MIN_VRAM_24GB_MIB} MiB)"
            ))
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gb24 => "24gb",
            Self::Gb32Plus => "32gb+",
        }
    }

    /// True when vision projector weights (`mmproj`) must stay in pinned host RAM
    /// (`pictures-host`) to leave VRAM headroom for model weights, draft model, and KV cache.
    pub fn needs_pictures_host(self) -> bool {
        matches!(self, Self::Gb24)
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelFile {
    pub file: String,
    pub sha256: String,
    pub size: i64,
    pub chunk_sha: Vec<String>,
}

impl ModelFile {
    pub fn url(&self, base: &str) -> String {
        format!("{}/models/{}", base.trim_end_matches('/'), self.sha256)
    }
}

/// A small second model that guesses the next words. The model checks each guess.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Draft {
    /// One of `extra_files`.
    pub file: String,
    /// All flags of `llama-server` for this way to draft, from `--spec-type` on. The agent adds
    /// only the path of the file.
    pub args: Vec<String>,
    /// Card memory that it needs besides the two files.
    pub vram_mib: i64,
}

/// The part of a model that turns a picture into what the model reads. Without it the server refuses
/// every request with a picture in it.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Pictures {
    /// One of `extra_files`.
    pub file: String,
    /// More flags of `llama-server` for it, for example the largest size of a picture.
    pub args: Vec<String>,
    /// Card memory that it needs besides its file. With `pictures-host` in `ICEPICK_ON` the file itself
    /// stays in the memory of the host.
    pub vram_mib: i64,
}

/// All facts about a model: its files, its flags and its limits. Another file format or other
/// draft flags are a change in `catalog.json` and nowhere else.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Model {
    pub id: String,
    pub file: String,
    pub sha256: String,
    pub alias: String,
    pub size: i64,
    pub chunk_sha: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub extra_files: Vec<ModelFile>,
    /// The page on Hugging Face. Empty: the files are only in our store.
    pub repo: String,
    /// The commit of that page. Its owner can put other files there under the same names.
    pub revision: String,
    pub name: String,
    pub quant: String,
    pub local: bool,
    // Supported on rented GPUs.
    pub gpu: bool,
    /// Offload n-gram embedding table (engram) to CPU/disk via mmap + lazy-mode.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub engram_offload: bool,
    /// Missing: the model drafts by itself (MTP).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<Draft>,
    /// Missing: the model reads only text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pictures: Option<Pictures>,
    /// The template of the model defuses control words in files and tool results. If not, the
    /// server has to do it (`--no-chat-input-special`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub template_guards_input: bool,
    /// How many tokens of a prompt the card reads at once. 0: `UBATCH`. More is faster for one model and slower for another.
    #[serde(skip_serializing_if = "is_zero")]
    pub ubatch: i64,
    /// Environment of `llama-server`, for example `ICEPICK_OFF`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// How much the model thinks if a request does not say. Empty: the template decides.
    /// A model with it cannot stop thinking.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub effort: String,
    /// The usual context. 0: the one of `DEFAULT_DEFAULTS`.
    #[serde(skip_serializing_if = "is_zero")]
    pub ctx: i64,
    /// The longest context that works on an RTX 5090. 0: `MAX_CTX`.
    #[serde(skip_serializing_if = "is_zero")]
    pub max_ctx: i64,
    /// The longest context that works on a 24 GB GPU. 0: `usual_ctx().min(longest_ctx())`.
    #[serde(skip_serializing_if = "is_zero")]
    pub max_ctx_24gb: i64,
    /// The longest answer that clients should ask for, with the thinking in it. 0: `MAX_ANSWER`.
    #[serde(skip_serializing_if = "is_zero")]
    pub max_answer: i64,
    /// Small stand-ins of `file` and of the draft model, for the GPU warm-up. The agent holds
    /// their heads in `assets`, the rest are zeros. Missing: the one of `qwen4-q4`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warmup: Vec<ModelFile>,
    /// The page of the people who made it, if their license asks for a link next to the name.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub credit_url: String,
}
pub const UBATCH: i64 = 1024;
fn is_zero(n: &i64) -> bool {
    *n == 0
}

static CATALOG: LazyLock<Vec<Model>> =
    LazyLock::new(|| serde_json::from_str(include_str!("../catalog.json")).expect("invalid built-in model catalog"));

#[derive(Debug, thiserror::Error)]
#[error("unknown model {id:?}, valid: {valid}")]
pub struct UnknownModel {
    pub id: String,
    pub valid: String,
}

pub fn all() -> &'static [Model] {
    &CATALOG
}

pub fn ids() -> Vec<&'static str> {
    all().iter().map(|m| m.id.as_str()).collect()
}

pub fn get(id: &str) -> Result<&'static Model, UnknownModel> {
    all().iter().find(|m| m.id == id).ok_or_else(|| UnknownModel {
        id: id.to_owned(),
        valid: ids().join(", "),
    })
}

impl Model {
    /// For headings and lists.
    pub fn title(&self) -> &str {
        if self.id == DEFAULT_CLOUD_MODEL {
            DEFAULT_MODEL_TITLE
        } else {
            &self.name
        }
    }
    /// The title, with the link that the license of the model asks for.
    pub fn credited_title(&self) -> String {
        if self.credit_url.is_empty() {
            self.title().into()
        } else {
            format!("{} ({})", self.title(), self.credit_url)
        }
    }
    /// The store that the user set, or ours if there is no other place for the files.
    pub fn store<'a>(&self, set: Option<&'a str>) -> Option<&'a str> {
        set
    }
    pub fn usual_ubatch(&self) -> i64 {
        if self.ubatch > 0 { self.ubatch } else { UBATCH }
    }
    pub fn url(&self, base: &str) -> String {
        format!("{}/models/{}", base.trim_end_matches('/'), self.sha256)
    }
    /// One of its files on Hugging Face, which serves any part of it.
    pub fn hf_url(&self, file: &str) -> String {
        format!("https://huggingface.co/{}/resolve/{}/{file}", self.repo, self.revision)
    }
    /// All GGUF files belonging to this model (primary shard first, then extra shards).
    pub fn files(&self) -> Vec<ModelFile> {
        let mut out = Vec::with_capacity(1 + self.extra_files.len());
        out.push(ModelFile {
            file: self.file.clone(),
            sha256: self.sha256.clone(),
            size: self.size,
            chunk_sha: self.chunk_sha.clone(),
        });
        out.extend(self.extra_files.iter().cloned());
        out
    }
    pub fn has_icepick_flag(&self, flag: &str) -> bool {
        self.env
            .get("ICEPICK_ON")
            .is_some_and(|v| v.split(',').any(|item| item.trim() == flag))
    }
    /// True when `pictures-host` keeps vision projector weights in host RAM on `tier`.
    pub fn uses_pictures_host(&self, tier: VramTier) -> bool {
        self.pictures.is_some() && (self.has_icepick_flag("pictures-host") || tier.needs_pictures_host())
    }
    /// Byte size of the vision projector file (`pictures.file`), or 0 if none.
    pub fn pictures_file_size(&self) -> i64 {
        let Some(pictures) = &self.pictures else {
            return 0;
        };
        self.extra_files
            .iter()
            .find(|f| f.file == pictures.file)
            .map_or(0, |f| f.size)
    }
    /// Bytes loaded into GPU VRAM given whether `pictures-host` keeps vision projector weights
    /// in pinned host RAM (leaving only `pictures.vram_mib` scratch on GPU).
    /// When `engram_offload` is set, non-vision extra shards hold CPU/SSD-mapped n-gram tables.
    pub fn vram_bytes_with_pictures_host(&self, pictures_host: bool) -> i64 {
        let pictures_bytes = self.pictures_file_size();
        if self.engram_offload {
            if pictures_host {
                self.size
            } else {
                self.size + pictures_bytes
            }
        } else if pictures_host {
            self.total_size() - pictures_bytes
        } else {
            self.total_size()
        }
    }
    /// Bytes loaded into GPU VRAM using this model's catalog `ICEPICK_ON` setting.
    pub fn vram_bytes(&self) -> i64 {
        self.vram_bytes_with_pictures_host(self.has_icepick_flag("pictures-host"))
    }
    /// Bytes loaded into GPU VRAM on `tier`, accounting for automatic `pictures-host`
    /// on `VramTier::Gb24`.
    pub fn vram_bytes_for_tier(&self, tier: VramTier) -> i64 {
        self.vram_bytes_with_pictures_host(self.uses_pictures_host(tier))
    }
    /// Minimum free VRAM (MiB) required on `tier` including headroom, draft spec, and vision scratch.
    pub fn required_vram_mib_for_tier(&self, tier: VramTier, extra_vram_mib: i64) -> i64 {
        min_free_mib(self.vram_bytes_for_tier(tier)) + extra_vram_mib + self.pictures.as_ref().map_or(0, |p| p.vram_mib)
    }
    /// True when this model's quant format requires Blackwell (`sm_120`, e.g. NVFP4).
    pub fn is_blackwell_only(&self) -> bool {
        self.quant.to_ascii_uppercase().contains("NVFP4")
    }
    /// The context of a start that names none.
    pub fn usual_ctx(&self) -> i64 {
        if self.ctx > 0 { self.ctx } else { DEFAULT_DEFAULTS.ctx }
    }
    pub fn longest_answer(&self) -> i64 {
        if self.max_answer > 0 { self.max_answer } else { MAX_ANSWER }
    }
    pub fn longest_ctx(&self) -> i64 {
        if self.max_ctx > 0 { self.max_ctx } else { MAX_CTX }
    }
    pub fn longest_ctx_for_tier(&self, tier: VramTier) -> i64 {
        match tier {
            VramTier::Gb32Plus => self.longest_ctx(),
            VramTier::Gb24 => {
                let cap = if self.max_ctx_24gb > 0 {
                    self.max_ctx_24gb
                } else {
                    self.usual_ctx()
                };
                cap.min(self.longest_ctx())
            }
        }
    }
    /// Says which context works if this one does not.
    pub fn check_ctx(&self, ctx: i64) -> Result<(), String> {
        let max = self.longest_ctx();
        if ctx <= max {
            return Ok(());
        }
        Err(format!(
            "{} works with at most {max} tokens of context on an RTX 5090, got {ctx}",
            self.id
        ))
    }
    pub fn check_ctx_for_tier(&self, ctx: i64, tier: VramTier) -> Result<(), String> {
        match tier {
            VramTier::Gb32Plus => self.check_ctx(ctx),
            VramTier::Gb24 => {
                let max = self.longest_ctx_for_tier(tier);
                if ctx <= max {
                    return Ok(());
                }
                Err(format!(
                    "{} works with at most {max} tokens of context on a {} GPU, got {ctx}",
                    self.id,
                    tier.as_str()
                ))
            }
        }
    }
    /// Validate that this model fits the detected GPU architecture and VRAM capacity.
    pub fn check_gpu_compat(
        &self,
        arch: Option<GpuArch>,
        tier: VramTier,
        vram_total_mib: i64,
        extra_vram_mib: i64,
    ) -> Result<(), String> {
        if let Some(arch) = arch
            && self.is_blackwell_only()
            && !arch.is_blackwell()
        {
            return Err(format!(
                "model {} ({}) requires Blackwell (sm_120); detected {}; use muse-int4 on Ampere/Ada",
                self.id,
                self.quant,
                arch.as_str()
            ));
        }
        let needed_mib = self.required_vram_mib_for_tier(tier, extra_vram_mib);
        if needed_mib > vram_total_mib {
            let hint = match (tier, arch) {
                (VramTier::Gb24, Some(a)) if !a.is_blackwell() => "; use qwen4-q3 or muse-int4 on a 24 GB GPU",
                (VramTier::Gb24, _) => "; use qwen4-q3 or muse-q4 on a 24 GB GPU",
                _ => "",
            };
            return Err(format!(
                "model {} needs {needed_mib} MiB VRAM, which exceeds this GPU ({vram_total_mib} MiB total){hint}",
                self.id
            ));
        }
        Ok(())
    }
    /// Total download size in bytes across all shards.
    pub fn total_size(&self) -> i64 {
        self.size + self.extra_files.iter().map(|f| f.size).sum::<i64>()
    }
}

pub fn min_free_mib(model_bytes: i64) -> i64 {
    (model_bytes >> 20) + VRAM_HEADROOM_MIB
}
