//! The models that Icepick can run. Everything that this program knows about one of them stands in [`Ai::facts`], so another
//! file format is a change of numbers there and nowhere else. The files, their hashes and the flags are in the catalog of the image.
use crate::{Gpu, GpuArch, VramTier};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Ai {
    #[default]
    #[serde(rename = "qwen4-q4")]
    Qwen,
    #[serde(rename = "muse-q4")]
    Muse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Off,
    Low,
    Medium,
    High,
    XHigh,
}

impl Effort {
    pub const ALL: [Effort; 5] = [Effort::Off, Effort::Low, Effort::Medium, Effort::High, Effort::XHigh];
    pub const fn as_str(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }
    /// Value sent to `llama-server` and OpenCode `reasoningEffort`.
    pub const fn api_value(self) -> &'static str {
        match self {
            Effort::Off => "none",
            other => other.as_str(),
        }
    }
    pub const fn label(self) -> &'static str {
        match self {
            Effort::Off => "Off",
            Effort::Low => "Low",
            Effort::Medium => "Medium",
            Effort::High => "High",
            Effort::XHigh => "XHigh",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
            Some(Self::Off)
        } else if s.eq_ignore_ascii_case("low") {
            Some(Self::Low)
        } else if s.eq_ignore_ascii_case("medium") {
            Some(Self::Medium)
        } else if s.eq_ignore_ascii_case("high") {
            Some(Self::High)
        } else if s.eq_ignore_ascii_case("xhigh") {
            Some(Self::XHigh)
        } else {
            None
        }
    }
}

/// The name of the model in the API, whatever runs: a tool that knows it does not care which model the next GPU has. The server
/// on the machine takes every name.
pub const API_MODEL: &str = "icepick-01";

/// Per-GPU runtime configuration matching the pod image catalog (`catalog.json`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelRuntime {
    pub catalog_id: &'static str,
    pub default_context: u32,
    pub max_context: u32,
    pub min_host_ram_gb: u32,
    pub preferred_host_ram_gb: Option<u32>,
    /// Model weight bytes loaded onto the GPU.
    pub gpu_bytes: u64,
    /// Lookup table bytes loaded into host RAM (`0` if the model has none).
    pub table_bytes: u64,
    /// Total model files downloaded to the pod, in bytes.
    pub download_bytes: u64,
}

/// Sizes are those of `catalog.json` in the repository of the image.
#[derive(Debug)]
pub struct Facts {
    /// The name for the machine and the command line.
    pub id: &'static str,
    /// The name for people. The makers of Muse ask for exactly this one, with the link, where Icepick is described for others:
    /// the README, the help of the command line and the file with the licenses. The window has only the short one.
    pub name: &'static str,
    /// The name in the window.
    pub short: &'static str,
    pub link: Option<&'static str>,
    /// The files that go onto the card, in bytes.
    pub card: u64,
    /// The word table, for the memory of the computer.
    pub table: u64,
    /// Free memory of the card that the start needs, `min_free_mib` of the agent, rounded up.
    pub needs_gb: u32,
    /// What works on an RTX 5090, the smallest first.
    pub contexts: &'static [u32],
    pub usual_context: u32,
    /// In tokens, with the thinking in it.
    pub longest_answer: u32,
    /// Tokens per second when it writes code, as measured on one RTX 5090.
    pub code_speed: i64,
    /// From the request to Ready, in minutes.
    pub start_takes: &'static str,
    /// It thinks before every answer. A request can only say how much.
    pub always_thinks: bool,
    /// Supported reasoning effort levels for this model, lowest first.
    pub efforts: &'static [Effort],
    /// Engine default reasoning effort when a request omits `reasoning_effort`.
    pub usual_effort: Effort,
}

const QWEN: Facts = Facts {
    id: "qwen4-q4",
    name: "Qwen4-35B-A3B Heretic v3",
    short: "Qwen4 Heretic",
    link: None,
    card: 25_621_928_288,
    table: 11_520_258_240,
    needs_gb: 28,
    contexts: &[32_768, 65_536, 131_072],
    usual_context: 65_536,
    longest_answer: 8192,
    code_speed: 666,
    start_takes: "3 to 10",
    always_thinks: false,
    efforts: &[Effort::Off, Effort::Low, Effort::High, Effort::XHigh],
    usual_effort: Effort::High,
};
const MUSE: Facts = Facts {
    id: "muse-q4",
    name: "Muse-Glimmer-1.5-30B-Unbound by nokeep",
    short: "Muse Glimmer",
    link: Some("https://nokeep.ai"),
    card: 19_234_607_680,
    table: 0,
    needs_gb: 21,
    contexts: &[32_768, 65_536, 131_072, 262_144],
    usual_context: 131_072,
    longest_answer: 16_384,
    code_speed: 397,
    start_takes: "2 to 6",
    always_thinks: true,
    efforts: &[Effort::Low, Effort::Medium, Effort::High, Effort::XHigh],
    usual_effort: Effort::Low,
};

impl Ai {
    pub const ALL: [Ai; 2] = [Ai::Qwen, Ai::Muse];
    pub const fn facts(self) -> &'static Facts {
        match self {
            Ai::Qwen => &QWEN,
            Ai::Muse => &MUSE,
        }
    }
    pub const fn id(self) -> &'static str {
        self.facts().id
    }
    pub const fn name(self) -> &'static str {
        self.facts().name
    }
    pub const fn short(self) -> &'static str {
        self.facts().short
    }
    /// `Qwen4`, where there is room for one word.
    pub fn word(self) -> &'static str {
        self.short().split(' ').next().unwrap_or_default()
    }
    pub fn of(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|ai| ai.id() == id)
    }
    /// `Muse-… by nokeep (https://nokeep.ai)`, where a link is only text.
    pub fn credit(self) -> String {
        match self.facts().link {
            Some(link) => format!("{} ({link})", self.name()),
            None => self.name().into(),
        }
    }
    /// All files of the model.
    pub const fn download(self) -> u64 {
        self.facts().card + self.facts().table
    }
    pub fn longest_context(self) -> u32 {
        self.facts()
            .contexts
            .iter()
            .copied()
            .max()
            .unwrap_or(self.facts().usual_context)
    }
    /// Minimum host RAM in GB required to load and run this model.
    pub const fn min_host_ram_gb(self) -> u32 {
        match self {
            Ai::Qwen => 24,
            Ai::Muse => 16,
        }
    }
    /// Preferred host RAM in GB for optimal runtime performance (e.g. `engram_offload` on Qwen4).
    pub const fn preferred_host_ram_gb(self) -> Option<u32> {
        match self {
            Ai::Qwen => Some(48),
            Ai::Muse => None,
        }
    }
    /// Deterministic catalog ID, context limits, host RAM, and exact file sizes for `(self, gpu)`.
    /// Returns `None` if this card is unsupported or has no valid catalog entry for this model.
    pub fn runtime_for_gpu(self, gpu: &Gpu) -> Option<ModelRuntime> {
        let profile = gpu.profile()?;
        let tier = gpu.vram_tier()?;
        // 24 GB cards with ECC enabled (~23,028 MiB) cannot fit qwen4-q3 (22,709 MiB free needed), while Muse fits.
        if self == Ai::Qwen && tier == VramTier::Gb24 && gpu.vram_mib.is_some_and(|mib| mib < 23_500) {
            return None;
        }
        match (self, profile.arch, tier) {
            (Ai::Qwen, GpuArch::BlackwellSm120 | GpuArch::AmpereSm86 | GpuArch::AdaSm89, VramTier::Gb32Plus) => {
                Some(ModelRuntime {
                    catalog_id: "qwen4-q4",
                    default_context: 65_536,
                    max_context: 131_072,
                    min_host_ram_gb: 24,
                    preferred_host_ram_gb: Some(48),
                    gpu_bytes: 25_621_928_288,
                    table_bytes: 11_520_258_240,
                    download_bytes: 37_142_186_528,
                })
            }
            (Ai::Qwen, GpuArch::BlackwellSm120 | GpuArch::AmpereSm86 | GpuArch::AdaSm89, VramTier::Gb24) => Some(ModelRuntime {
                catalog_id: "qwen4-q3",
                default_context: 65_536,
                max_context: 65_536,
                min_host_ram_gb: 24,
                preferred_host_ram_gb: Some(48),
                gpu_bytes: 19_360_743_520,
                table_bytes: 11_520_258_240,
                download_bytes: 31_783_823_904,
            }),
            (Ai::Muse, GpuArch::BlackwellSm120, VramTier::Gb32Plus) => Some(ModelRuntime {
                catalog_id: "muse-q4",
                default_context: 131_072,
                max_context: 262_144,
                min_host_ram_gb: 16,
                preferred_host_ram_gb: None,
                gpu_bytes: 19_234_607_680,
                table_bytes: 0,
                download_bytes: 19_234_607_680,
            }),
            (Ai::Muse, GpuArch::BlackwellSm120, VramTier::Gb24) => Some(ModelRuntime {
                catalog_id: "muse-q4",
                default_context: 131_072,
                max_context: 131_072,
                min_host_ram_gb: 16,
                preferred_host_ram_gb: None,
                gpu_bytes: 17_570_313_920,
                table_bytes: 0,
                download_bytes: 19_234_607_680,
            }),
            (Ai::Muse, GpuArch::AmpereSm86 | GpuArch::AdaSm89, VramTier::Gb32Plus) => Some(ModelRuntime {
                catalog_id: "muse-int4",
                default_context: 131_072,
                max_context: 262_144,
                min_host_ram_gb: 16,
                preferred_host_ram_gb: None,
                gpu_bytes: 19_234_607_680,
                table_bytes: 0,
                download_bytes: 19_234_607_680,
            }),
            (Ai::Muse, GpuArch::AmpereSm86 | GpuArch::AdaSm89, VramTier::Gb24) => Some(ModelRuntime {
                catalog_id: "muse-int4",
                default_context: 131_072,
                max_context: 131_072,
                min_host_ram_gb: 16,
                preferred_host_ram_gb: None,
                gpu_bytes: 17_570_313_920,
                table_bytes: 0,
                download_bytes: 19_234_607_680,
            }),
        }
    }
    /// Total model bytes downloaded for `(self, gpu)`, falling back to the base model size.
    pub fn download_for_gpu(self, gpu: &Gpu) -> u64 {
        self.runtime_for_gpu(gpu)
            .map_or_else(|| self.download(), |r| r.download_bytes)
    }
    /// GPU weight bytes loaded into VRAM for `(self, gpu)`, falling back to the base model size.
    pub fn gpu_bytes_for_gpu(self, gpu: &Gpu) -> u64 {
        self.runtime_for_gpu(gpu).map_or_else(|| self.facts().card, |r| r.gpu_bytes)
    }
    /// Host RAM lookup table bytes for `(self, gpu)`, falling back to the base model size.
    pub fn table_bytes_for_gpu(self, gpu: &Gpu) -> u64 {
        self.runtime_for_gpu(gpu)
            .map_or_else(|| self.facts().table, |r| r.table_bytes)
    }
    /// Measured decode throughput in output tokens/sec for `(self, gpu)`.
    /// Returns `None` for cards whose speed has not been measured for this model.
    pub fn expected_tok_s(self, gpu: &Gpu) -> Option<u32> {
        let profile = gpu.profile()?;
        match (self, profile.canonical) {
            (Ai::Muse, "RTX 5090") => Some(510),
            (Ai::Muse, "RTX 4090") => Some(313),
            (Ai::Muse, "RTX PRO 4500") => Some(275),
            (Ai::Muse, "RTX 3090") => Some(260),
            (Ai::Muse, "RTX PRO 4000") => Some(171),
            (Ai::Qwen, "RTX 5090") => Some(600),
            (Ai::Qwen, "RTX PRO 4500") => Some(444),
            (Ai::Qwen, "RTX 4090") => Some(324),
            (Ai::Qwen, "RTX PRO 4000") => Some(314),
            (Ai::Qwen, "RTX 3090") => Some(264),
            _ => None,
        }
    }
    /// Compact quantization label for dense UI rows (`Q4`, `Q3`, `NVFP4`, `INT4`).
    pub fn quant_short(self, gpu: &Gpu) -> Option<&'static str> {
        match self.catalog_id_for_gpu(gpu)? {
            "qwen4-q4" => Some("Q4"),
            "qwen4-q3" => Some("Q3"),
            "muse-q4" => Some("NVFP4"),
            "muse-int4" => Some("INT4"),
            _ => None,
        }
    }
    /// Full quantization label for detailed hardware readouts (`UD-Q4_K_XL`, `UD-Q3_K_XL`, `NVFP4T`, `INT4-Q4_K`).
    pub fn quant_full(self, gpu: &Gpu) -> Option<&'static str> {
        match self.catalog_id_for_gpu(gpu)? {
            "qwen4-q4" => Some("UD-Q4_K_XL"),
            "qwen4-q3" => Some("UD-Q3_K_XL"),
            "muse-q4" => Some("NVFP4T"),
            "muse-int4" => Some("INT4-Q4_K"),
            _ => None,
        }
    }
    /// Maximum context supported by this model for a given VRAM tier.
    pub const fn max_context_for_tier(self, tier: VramTier) -> u32 {
        match (self, tier) {
            (Ai::Qwen, VramTier::Gb32Plus) => 131_072,
            (Ai::Qwen, VramTier::Gb24) => 65_536,
            (Ai::Muse, VramTier::Gb32Plus) => 262_144,
            (Ai::Muse, VramTier::Gb24) => 131_072,
        }
    }
    /// Catalog ID in the pod image for this `(model, gpu)` pair, or `None` if unsupported.
    pub fn catalog_id_for_gpu(self, gpu: &Gpu) -> Option<&'static str> {
        self.runtime_for_gpu(gpu).map(|r| r.catalog_id)
    }
    /// Default context length for this `(model, gpu)` pair.
    pub fn default_context_for_gpu(self, gpu: &Gpu) -> u32 {
        self.runtime_for_gpu(gpu)
            .map_or(self.facts().usual_context, |r| r.default_context)
    }
    /// Maximum context length supported on this `(model, gpu)` pair.
    pub fn max_context_for_gpu(self, gpu: &Gpu) -> u32 {
        self.runtime_for_gpu(gpu).map_or(self.longest_context(), |r| r.max_context)
    }
    /// Clamps a requested context length to what `(self, gpu)` can safely run.
    pub fn context_for_gpu(self, gpu: &Gpu, requested: u32) -> u32 {
        requested.min(self.max_context_for_gpu(gpu))
    }
    /// Nearest supported effort level for this model.
    pub fn resolve_effort(self, effort: Effort) -> Effort {
        let facts = self.facts();
        if facts.efforts.contains(&effort) {
            return effort;
        }
        match (self, effort) {
            (Ai::Qwen, Effort::Medium) => Effort::High,
            (Ai::Muse, Effort::Off) => Effort::Low,
            _ => facts.usual_effort,
        }
    }
    /// Replaces a client-supplied effort string that this model's engine would reject or remap.
    pub fn normalize_request_effort(self, raw: &str) -> Option<&'static str> {
        match self {
            Ai::Qwen if raw.eq_ignore_ascii_case("medium") => Some("high"),
            Ai::Muse if raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("none") => Some("low"),
            _ => None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_facts_of_each_model_fit_together() {
        for ai in Ai::ALL {
            let f = ai.facts();
            assert!(f.contexts.contains(&f.usual_context) && f.contexts.is_sorted(), "{ai:?}");
            assert!(f.efforts.contains(&f.usual_effort) && f.efforts.is_sorted(), "{ai:?}");
            assert!(f.longest_answer < f.contexts[0], "{ai:?}");
            // The agent asks for the files on the card and 2.5 GB more.
            assert!(u64::from(f.needs_gb) << 30 > f.card + (5 << 29), "{ai:?}");
            assert_eq!(Ai::of(f.id), Some(ai));
            // The name in a file is the id.
            assert_eq!(serde_json::to_value(ai).unwrap(), f.id);
            assert_eq!(serde_json::from_value::<Ai>(f.id.into()).unwrap(), ai);
        }
        assert_eq!(Ai::of("qwen38-q6"), None);
        assert_eq!(Ai::default(), Ai::Qwen);
    }
    #[test]
    fn muse_has_the_name_and_the_link_that_its_license_asks_for() {
        assert_eq!(
            Ai::Muse.credit(),
            "Muse-Glimmer-1.5-30B-Unbound by nokeep (https://nokeep.ai)"
        );
        assert_eq!(Ai::Qwen.credit(), "Qwen4-35B-A3B Heretic v3");
    }
    #[test]
    fn sizes_and_contexts_are_those_of_the_image() {
        assert_eq!((Ai::Qwen.download(), Ai::Muse.download()), (37_142_186_528, 19_234_607_680));
        assert_eq!((Ai::Qwen.longest_context(), Ai::Muse.longest_context()), (131_072, 262_144));
    }
    #[test]
    fn effort_parses_serializes_and_resolves_per_model() {
        for (effort, word, api, label) in [
            (Effort::Off, "off", "none", "Off"),
            (Effort::Low, "low", "low", "Low"),
            (Effort::Medium, "medium", "medium", "Medium"),
            (Effort::High, "high", "high", "High"),
            (Effort::XHigh, "xhigh", "xhigh", "XHigh"),
        ] {
            assert_eq!((effort.as_str(), effort.api_value(), effort.label()), (word, api, label));
            assert_eq!(Effort::parse(word), Some(effort));
            assert_eq!(Effort::parse(&word.to_uppercase()), Some(effort));
            assert_eq!(serde_json::to_value(effort).unwrap(), word);
            assert_eq!(serde_json::from_value::<Effort>(word.into()).unwrap(), effort);
        }
        assert_eq!(Effort::parse("none"), Some(Effort::Off));
        assert_eq!(Effort::parse("NONE"), Some(Effort::Off));
        assert_eq!(Effort::parse("max"), None);

        assert_eq!(Ai::Qwen.resolve_effort(Effort::Medium), Effort::High);
        assert_eq!(Ai::Qwen.resolve_effort(Effort::Off), Effort::Off);
        assert_eq!(Ai::Muse.resolve_effort(Effort::Off), Effort::Low);
        assert_eq!(Ai::Muse.resolve_effort(Effort::Medium), Effort::Medium);

        assert_eq!(Ai::Qwen.normalize_request_effort("medium"), Some("high"));
        assert_eq!(Ai::Qwen.normalize_request_effort("MEDIUM"), Some("high"));
        assert_eq!(Ai::Qwen.normalize_request_effort("off"), None);
        assert_eq!(Ai::Qwen.normalize_request_effort("none"), None);
        assert_eq!(Ai::Muse.normalize_request_effort("off"), Some("low"));
        assert_eq!(Ai::Muse.normalize_request_effort("None"), Some("low"));
        assert_eq!(Ai::Muse.normalize_request_effort("medium"), None);
    }
    #[test]
    fn resolves_exact_catalog_ids_contexts_and_ram_per_gpu() {
        let gpu = |name: &str, vram_gb| Gpu {
            name: name.into(),
            vram_gb,
            vram_mib: None,
        };

        // Complete matrix: all 10 card families (11 canonical entries) x both models.
        // Only the 5 tested cards carry measured throughput; unmeasured cards return `None` from `expected_tok_s`.
        let matrix = [
            // (name, vram_gb, qwen_id, qwen_def, qwen_max, q_tok_s, q_short, q_full, muse_id, muse_def, muse_max, m_tok_s, m_short, m_full)
            (
                "RTX 5090",
                32,
                "qwen4-q4",
                65_536,
                131_072,
                Some(600),
                "Q4",
                "UD-Q4_K_XL",
                "muse-q4",
                131_072,
                262_144,
                Some(510),
                "NVFP4",
                "NVFP4T",
            ),
            (
                "RTX PRO 4500",
                32,
                "qwen4-q4",
                65_536,
                131_072,
                Some(444),
                "Q4",
                "UD-Q4_K_XL",
                "muse-q4",
                131_072,
                262_144,
                Some(275),
                "NVFP4",
                "NVFP4T",
            ),
            (
                "RTX PRO 4000",
                24,
                "qwen4-q3",
                65_536,
                65_536,
                Some(314),
                "Q3",
                "UD-Q3_K_XL",
                "muse-q4",
                131_072,
                131_072,
                Some(171),
                "NVFP4",
                "NVFP4T",
            ),
            (
                "RTX PRO 5000",
                48,
                "qwen4-q4",
                65_536,
                131_072,
                None,
                "Q4",
                "UD-Q4_K_XL",
                "muse-q4",
                131_072,
                262_144,
                None,
                "NVFP4",
                "NVFP4T",
            ),
            (
                "RTX PRO 5000 72 GB",
                72,
                "qwen4-q4",
                65_536,
                131_072,
                None,
                "Q4",
                "UD-Q4_K_XL",
                "muse-q4",
                131_072,
                262_144,
                None,
                "NVFP4",
                "NVFP4T",
            ),
            (
                "RTX 3090",
                24,
                "qwen4-q3",
                65_536,
                65_536,
                Some(264),
                "Q3",
                "UD-Q3_K_XL",
                "muse-int4",
                131_072,
                131_072,
                Some(260),
                "INT4",
                "INT4-Q4_K",
            ),
            (
                "RTX A5000",
                24,
                "qwen4-q3",
                65_536,
                65_536,
                None,
                "Q3",
                "UD-Q3_K_XL",
                "muse-int4",
                131_072,
                131_072,
                None,
                "INT4",
                "INT4-Q4_K",
            ),
            (
                "RTX 3090 Ti",
                24,
                "qwen4-q3",
                65_536,
                65_536,
                None,
                "Q3",
                "UD-Q3_K_XL",
                "muse-int4",
                131_072,
                131_072,
                None,
                "INT4",
                "INT4-Q4_K",
            ),
            (
                "RTX 4090",
                24,
                "qwen4-q3",
                65_536,
                65_536,
                Some(324),
                "Q3",
                "UD-Q3_K_XL",
                "muse-int4",
                131_072,
                131_072,
                Some(313),
                "INT4",
                "INT4-Q4_K",
            ),
            (
                "RTX A6000",
                48,
                "qwen4-q4",
                65_536,
                131_072,
                None,
                "Q4",
                "UD-Q4_K_XL",
                "muse-int4",
                131_072,
                262_144,
                None,
                "INT4",
                "INT4-Q4_K",
            ),
            (
                "A40",
                48,
                "qwen4-q4",
                65_536,
                131_072,
                None,
                "Q4",
                "UD-Q4_K_XL",
                "muse-int4",
                131_072,
                262_144,
                None,
                "INT4",
                "INT4-Q4_K",
            ),
        ];

        for (name, vram, qid, qdef, qmax, qtok, qshort, qfull, mid, mdef, mmax, mtok, mshort, mfull) in matrix {
            let card = gpu(name, vram);
            let (q_gpu, q_dl) = if vram >= 32 {
                (25_621_928_288, 37_142_186_528)
            } else {
                (19_360_743_520, 31_783_823_904)
            };
            let m_gpu = if vram >= 32 { 19_234_607_680 } else { 17_570_313_920 };
            assert_eq!(
                Ai::Qwen.runtime_for_gpu(&card),
                Some(ModelRuntime {
                    catalog_id: qid,
                    default_context: qdef,
                    max_context: qmax,
                    min_host_ram_gb: 24,
                    preferred_host_ram_gb: Some(48),
                    gpu_bytes: q_gpu,
                    table_bytes: 11_520_258_240,
                    download_bytes: q_dl,
                }),
                "Qwen on {name}"
            );
            assert_eq!(Ai::Qwen.download_for_gpu(&card), q_dl, "{name}");
            assert_eq!(Ai::Qwen.gpu_bytes_for_gpu(&card), q_gpu, "{name}");
            assert_eq!(Ai::Qwen.table_bytes_for_gpu(&card), 11_520_258_240, "{name}");
            assert_eq!(Ai::Qwen.catalog_id_for_gpu(&card), Some(qid), "{name}");
            assert_eq!(Ai::Qwen.default_context_for_gpu(&card), qdef, "{name}");
            assert_eq!(Ai::Qwen.max_context_for_gpu(&card), qmax, "{name}");
            assert_eq!(Ai::Qwen.context_for_gpu(&card, 131_072), qmax, "{name}");
            assert_eq!(Ai::Qwen.expected_tok_s(&card), qtok, "{name}");
            assert_eq!(Ai::Qwen.quant_short(&card), Some(qshort), "{name}");
            assert_eq!(Ai::Qwen.quant_full(&card), Some(qfull), "{name}");

            assert_eq!(
                Ai::Muse.runtime_for_gpu(&card),
                Some(ModelRuntime {
                    catalog_id: mid,
                    default_context: mdef,
                    max_context: mmax,
                    min_host_ram_gb: 16,
                    preferred_host_ram_gb: None,
                    gpu_bytes: m_gpu,
                    table_bytes: 0,
                    download_bytes: 19_234_607_680,
                }),
                "Muse on {name}"
            );
            assert_eq!(Ai::Muse.download_for_gpu(&card), 19_234_607_680, "{name}");
            assert_eq!(Ai::Muse.gpu_bytes_for_gpu(&card), m_gpu, "{name}");
            assert_eq!(Ai::Muse.table_bytes_for_gpu(&card), 0, "{name}");
            assert_eq!(Ai::Muse.catalog_id_for_gpu(&card), Some(mid), "{name}");
            assert_eq!(Ai::Muse.default_context_for_gpu(&card), mdef, "{name}");
            assert_eq!(Ai::Muse.max_context_for_gpu(&card), mmax, "{name}");
            assert_eq!(Ai::Muse.context_for_gpu(&card, 262_144), mmax, "{name}");
            assert_eq!(Ai::Muse.expected_tok_s(&card), mtok, "{name}");
            assert_eq!(Ai::Muse.quant_short(&card), Some(mshort), "{name}");
            assert_eq!(Ai::Muse.quant_full(&card), Some(mfull), "{name}");
        }

        // Host RAM requirements.
        assert_eq!((Ai::Qwen.min_host_ram_gb(), Ai::Qwen.preferred_host_ram_gb()), (24, Some(48)));
        assert_eq!((Ai::Muse.min_host_ram_gb(), Ai::Muse.preferred_host_ram_gb()), (16, None));

        // Unsupported or rejected cards never resolve a catalog ID.
        for bad in [
            gpu("RTX 4090 48 GB", 48),
            gpu("RTX 4090", 48),
            gpu("RTX 4090D", 24),
            gpu("RTX 3090 48 GB", 48),
            gpu("RTX 3090", 48),
            gpu("RTX PRO 6000", 96),
            gpu("RTX PRO 6000 MIG 1g.24gb", 24),
            gpu("RTX 5090D", 32),
            gpu("RTX 5090 Laptop", 24),
            gpu("CMP 170HX", 64),
            gpu("L20", 48),
            gpu("GB10", 128),
            gpu("L4", 24),
            gpu("L40", 48),
            gpu("L40S", 48),
            gpu("RTX 4500 Ada", 24),
            gpu("RTX 5000 Ada", 32),
            gpu("RTX 6000 Ada", 48),
            gpu("RTX 5880 Ada", 48),
            gpu("A10", 24),
            gpu("A30", 24),
            gpu("A100 80 GB", 80),
            gpu("Titan RTX", 24),
            gpu("Quadro RTX 6000", 24),
            gpu("RTX 2080 Ti 22 GB", 22),
            gpu("V100", 32),
            gpu("P40", 24),
            gpu("RTX 3080", 10),
            gpu("RTX 4080", 16),
            gpu("H100", 80),
            gpu("RTX PRO 4000", 20),
            gpu("RTX 5090", 24),
            gpu("RTX PRO 5000", 32),
            gpu("RTX A4500", 20),
            gpu("RTX 4000 Ada", 20),
            gpu("RTX A4500", 16),
            gpu("RTX 4000 Ada", 16),
        ] {
            for ai in Ai::ALL {
                assert_eq!(ai.runtime_for_gpu(&bad), None, "{ai:?} on {}", bad.name);
                assert_eq!(ai.catalog_id_for_gpu(&bad), None, "{ai:?} on {}", bad.name);
                assert_eq!(ai.expected_tok_s(&bad), None, "{ai:?} on {}", bad.name);
                assert_eq!(ai.quant_short(&bad), None, "{ai:?} on {}", bad.name);
                assert_eq!(ai.quant_full(&bad), None, "{ai:?} on {}", bad.name);
            }
        }
    }
    #[test]
    fn ecc_24gb_cards_block_qwen4_and_allow_muse() {
        let ecc_4090 = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(23_028),
        };
        let ecc_pro4000 = Gpu {
            name: "RTX PRO 4000".into(),
            vram_gb: 24,
            vram_mib: Some(23_499),
        };
        let full_4090 = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(24_576),
        };
        let edge_4090 = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(23_500),
        };

        assert_eq!(Ai::Qwen.runtime_for_gpu(&ecc_4090), None);
        assert_eq!(Ai::Muse.catalog_id_for_gpu(&ecc_4090), Some("muse-int4"));
        assert_eq!(Ai::Qwen.runtime_for_gpu(&ecc_pro4000), None);
        assert_eq!(Ai::Muse.catalog_id_for_gpu(&ecc_pro4000), Some("muse-q4"));

        assert_eq!(Ai::Qwen.catalog_id_for_gpu(&full_4090), Some("qwen4-q3"));
        assert_eq!(Ai::Muse.catalog_id_for_gpu(&full_4090), Some("muse-int4"));
        assert_eq!(Ai::Qwen.catalog_id_for_gpu(&edge_4090), Some("qwen4-q3"));
    }
}
