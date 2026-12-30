use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfigShow {
    pub path: String,
    pub exists: bool,
    pub values: BTreeMap<String, String>,
    pub set: BTreeMap<String, bool>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Readiness {
    pub exists: bool,
    pub cloud_ready: bool,
    pub ready: bool,
    /// Legacy wire field. Current clients never support local inference.
    pub local_supported: bool,
    pub providers: Vec<String>,
    pub default_provider: String,
    pub default_model: String,
    /// Legacy wire field. Current readiness responses leave it at zero.
    pub local_port: u16,
    pub error: Option<String>,
}
