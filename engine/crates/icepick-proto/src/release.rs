use crate::GoTime;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelRef {
    pub id: String,
    pub file: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Defaults {
    pub ctx: i64,
    pub idle_min: i64,
    pub max_hours: i64,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Manifest {
    pub version: String,
    pub git_sha: String,
    pub git_dirty: bool,
    pub built_at: GoTime,
    pub built_by: String,
    pub llama_image: String,
    pub model: ModelRef,
    pub defaults: Defaults,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Resolved {
    pub manifest: Manifest,
    pub zip_key: String,
    pub zip_sha256: String,
}

/// Local image of the vendor/llama.cpp commit, made by `engine/scripts/build-pod.sh <commit>`.
/// It is not published, so a pod image build fails if this host has not built it.
pub const DEFAULT_LLAMA_IMAGE: &str = "icepick-llama:30bd7b2e3";
/// Hugging Face serves the original files, so this default adds no chunk store.
/// Published images refuse an empty base URL, which is why it is not just empty.
pub const DEFAULT_MODEL_BASE_URL: &str = "https://huggingface.co";
pub const DEFAULT_CLOUD_MODEL: &str = "qwen4-q4";
pub const DEFAULT_MODEL: &str = DEFAULT_CLOUD_MODEL;
pub const DEFAULT_MODEL_TITLE: &str = "Qwen4-35B-A3B";
pub const DEFAULT_DEFAULTS: Defaults = Defaults {
    ctx: 65536,
    idle_min: 30,
    max_hours: 12,
};
