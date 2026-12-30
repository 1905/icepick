use crate::{Ai, Cloud, Usd};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    RunPod,
    Vast,
    Lium,
}
impl Provider {
    pub const ALL: [Provider; 3] = [Provider::RunPod, Provider::Vast, Provider::Lium];
    pub const fn name(self) -> &'static str {
        match self {
            Provider::RunPod => "RunPod",
            Provider::Vast => "Vast",
            Provider::Lium => "Lium",
        }
    }
    /// The name in files and in the environment of the pod.
    pub const fn key(self) -> &'static str {
        match self {
            Provider::RunPod => "runpod",
            Provider::Vast => "vast",
            Provider::Lium => "lium",
        }
    }
    /// The pod can delete itself after a quiet time. On Lium only the time limit of the rental ends it.
    pub const fn stops_when_idle(self) -> bool {
        !matches!(self, Provider::Lium)
    }
}
impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One thing that can be rented right now. `reference` is what the provider wants back to rent exactly this one.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OfferId {
    pub provider: Provider,
    pub reference: String,
}
impl OfferId {
    /// RunPod lists cards, not machines: an offer is one card in one of its two clouds.
    pub fn runpod(cloud: Cloud, card: &str) -> Self {
        let cloud = match cloud {
            Cloud::Secure => "secure",
            Cloud::Community => "community",
        };
        Self {
            provider: Provider::RunPod,
            reference: format!("{cloud}/{card}"),
        }
    }
    /// The cloud and the card of a RunPod offer. `None` for the other providers.
    pub fn runpod_card(&self) -> Option<(Cloud, &str)> {
        match (self.provider, self.reference.split_once('/')?) {
            (Provider::RunPod, ("secure", card)) => Some((Cloud::Secure, card)),
            (Provider::RunPod, ("community", card)) => Some((Cloud::Community, card)),
            _ => None,
        }
    }
}

/// GPU microarchitecture family, decoupled from VRAM tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GpuArch {
    BlackwellSm120,
    AmpereSm86,
    AdaSm89,
}

/// Usable VRAM tier, decoupled from GPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VramTier {
    Gb24,
    Gb32Plus,
}
impl VramTier {
    pub const fn of(vram_gb: u32) -> Option<Self> {
        if vram_gb >= 32 {
            Some(Self::Gb32Plus)
        } else if vram_gb >= 24 {
            Some(Self::Gb24)
        } else {
            None
        }
    }
}

/// Capabilities of a supported GPU card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuProfile {
    pub canonical: &'static str,
    pub arch: GpuArch,
    pub bw_gbs: u32,
}

/// User preference for GPU family or VRAM tier when filtering or auto-selecting offers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuPreference {
    #[default]
    #[serde(rename = "any")]
    Any,
    #[serde(rename = "5090")]
    Rtx5090,
    #[serde(rename = "pro-4500")]
    RtxPro4500,
    #[serde(rename = "pro-4000")]
    RtxPro4000,
    #[serde(rename = "pro-5000")]
    RtxPro5000,
    #[serde(rename = "3090")]
    Rtx3090,
    #[serde(rename = "3090-ti")]
    Rtx3090Ti,
    #[serde(rename = "a5000")]
    RtxA5000,
    #[serde(rename = "4090")]
    Rtx4090,
    #[serde(rename = "a6000")]
    RtxA6000,
    #[serde(rename = "a40")]
    A40,
    #[serde(rename = "32gb")]
    Gb32Plus,
    #[serde(rename = "24gb")]
    Gb24,
}
impl GpuPreference {
    pub const ALL: [GpuPreference; 13] = [
        GpuPreference::Any,
        GpuPreference::Rtx5090,
        GpuPreference::RtxPro4500,
        GpuPreference::RtxPro4000,
        GpuPreference::RtxPro5000,
        GpuPreference::Rtx3090,
        GpuPreference::Rtx3090Ti,
        GpuPreference::RtxA5000,
        GpuPreference::Rtx4090,
        GpuPreference::RtxA6000,
        GpuPreference::A40,
        GpuPreference::Gb32Plus,
        GpuPreference::Gb24,
    ];
    /// All 10 supported GPU card families, in display order.
    pub const CARDS: [GpuPreference; 10] = [
        GpuPreference::Rtx5090,
        GpuPreference::RtxPro4500,
        GpuPreference::RtxPro4000,
        GpuPreference::RtxPro5000,
        GpuPreference::Rtx3090,
        GpuPreference::Rtx3090Ti,
        GpuPreference::RtxA5000,
        GpuPreference::Rtx4090,
        GpuPreference::RtxA6000,
        GpuPreference::A40,
    ];
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Rtx5090 => "5090",
            Self::RtxPro4500 => "pro-4500",
            Self::RtxPro4000 => "pro-4000",
            Self::RtxPro5000 => "pro-5000",
            Self::Rtx3090 => "3090",
            Self::Rtx3090Ti => "3090-ti",
            Self::RtxA5000 => "a5000",
            Self::Rtx4090 => "4090",
            Self::RtxA6000 => "a6000",
            Self::A40 => "a40",
            Self::Gb32Plus => "32gb",
            Self::Gb24 => "24gb",
        }
    }
    pub const fn label(self) -> &'static str {
        match self {
            Self::Any => "Any GPU",
            Self::Rtx5090 => "RTX 5090",
            Self::RtxPro4500 => "RTX PRO 4500",
            Self::RtxPro4000 => "RTX PRO 4000",
            Self::RtxPro5000 => "RTX PRO 5000",
            Self::Rtx3090 => "RTX 3090",
            Self::Rtx3090Ti => "RTX 3090 Ti",
            Self::RtxA5000 => "RTX A5000",
            Self::Rtx4090 => "RTX 4090",
            Self::RtxA6000 => "RTX A6000",
            Self::A40 => "A40",
            Self::Gb32Plus => "32 GB+ GPU",
            Self::Gb24 => "24 GB GPU",
        }
    }
    /// VRAM tier implied by this preference, or `None` for `Any`.
    pub const fn vram_tier(self) -> Option<VramTier> {
        match self {
            Self::Any => None,
            Self::Rtx5090 | Self::RtxPro4500 | Self::RtxPro5000 | Self::RtxA6000 | Self::A40 | Self::Gb32Plus => {
                Some(VramTier::Gb32Plus)
            }
            Self::RtxPro4000 | Self::Rtx3090 | Self::Rtx3090Ti | Self::RtxA5000 | Self::Rtx4090 | Self::Gb24 => {
                Some(VramTier::Gb24)
            }
        }
    }
    /// The specific card-family preference matching `gpu`, if supported.
    pub fn family_of(gpu: &Gpu) -> Option<Self> {
        let profile = gpu.profile()?;
        match profile.canonical {
            "RTX 5090" => Some(Self::Rtx5090),
            "RTX PRO 4500" => Some(Self::RtxPro4500),
            "RTX PRO 4000" => Some(Self::RtxPro4000),
            "RTX PRO 5000" | "RTX PRO 5000 72 GB" => Some(Self::RtxPro5000),
            "RTX 3090" => Some(Self::Rtx3090),
            "RTX 3090 Ti" => Some(Self::Rtx3090Ti),
            "RTX A5000" => Some(Self::RtxA5000),
            "RTX 4090" => Some(Self::Rtx4090),
            "RTX A6000" => Some(Self::RtxA6000),
            "A40" => Some(Self::A40),
            _ => None,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "any" => Some(Self::Any),
            "5090" | "rtx-5090" | "rtx5090" | "rtx 5090" => Some(Self::Rtx5090),
            "pro-4500" | "pro4500" | "rtx-pro-4500" | "rtx pro 4500" => Some(Self::RtxPro4500),
            "pro-4000" | "pro4000" | "rtx-pro-4000" | "rtx pro 4000" => Some(Self::RtxPro4000),
            "pro-5000" | "pro5000" | "rtx-pro-5000" | "rtx pro 5000" => Some(Self::RtxPro5000),
            "3090" | "rtx-3090" | "rtx3090" | "rtx 3090" => Some(Self::Rtx3090),
            "3090-ti" | "3090ti" | "3090 ti" | "rtx-3090-ti" | "rtx3090ti" | "rtx 3090 ti" => Some(Self::Rtx3090Ti),
            "a5000" | "rtx-a5000" | "rtxa5000" | "rtx a5000" => Some(Self::RtxA5000),
            "4090" | "rtx-4090" | "rtx4090" | "rtx 4090" => Some(Self::Rtx4090),
            "a6000" | "rtx-a6000" | "rtxa6000" | "rtx a6000" => Some(Self::RtxA6000),
            "a40" | "nvidia-a40" | "nvidia a40" => Some(Self::A40),
            "32gb" | "32gb+" => Some(Self::Gb32Plus),
            "24gb" => Some(Self::Gb24),
            _ => None,
        }
    }
    /// Whether at least one canonical card matching this preference is supported and measured for `ai`.
    pub fn supports(self, ai: Ai) -> bool {
        let card_ok = |pref: GpuPreference| {
            [24, 32, 48].into_iter().any(|vram_gb| {
                let g = Gpu {
                    name: pref.label().into(),
                    vram_gb,
                    vram_mib: None,
                };
                pref.matches(&g) && g.support(ai) == Support::Yes
            })
        };
        match self {
            Self::Any => Self::CARDS.into_iter().any(card_ok),
            Self::Gb32Plus => Self::CARDS
                .into_iter()
                .any(|c| c.vram_tier() == Some(VramTier::Gb32Plus) && card_ok(c)),
            Self::Gb24 => Self::CARDS
                .into_iter()
                .any(|c| c.vram_tier() == Some(VramTier::Gb24) && card_ok(c)),
            other => card_ok(other),
        }
    }
    pub fn matches(self, gpu: &Gpu) -> bool {
        let Some(profile) = gpu.profile() else {
            return false;
        };
        match self {
            Self::Any => true,
            Self::Rtx5090 => profile.canonical == "RTX 5090",
            Self::RtxPro4500 => profile.canonical == "RTX PRO 4500",
            Self::RtxPro4000 => profile.canonical == "RTX PRO 4000",
            Self::RtxPro5000 => matches!(profile.canonical, "RTX PRO 5000" | "RTX PRO 5000 72 GB"),
            Self::Rtx3090 => profile.canonical == "RTX 3090",
            Self::Rtx3090Ti => profile.canonical == "RTX 3090 Ti",
            Self::RtxA5000 => profile.canonical == "RTX A5000",
            Self::Rtx4090 => profile.canonical == "RTX 4090",
            Self::RtxA6000 => profile.canonical == "RTX A6000",
            Self::A40 => profile.canonical == "A40",
            Self::Gb32Plus => gpu.vram_tier() == Some(VramTier::Gb32Plus),
            Self::Gb24 => gpu.vram_tier() == Some(VramTier::Gb24),
        }
    }
}
impl fmt::Display for GpuPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Name substrings that are explicitly excluded from the supported GPU registry.
const REJECTED_GPU_TOKENS: [&str; 7] = ["MIG", "LAPTOP", "5090D", "4090D", "CMP", "L20", "GB10"];

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Gpu {
    /// Short and the same for all providers: e.g. `RTX 5090`, `RTX PRO 4500`, `RTX 4090`, `RTX 3090`, `RTX A6000`.
    pub name: String,
    pub vram_gb: u32,
    /// Exact VRAM reported by the provider in MiB, when known (detects 24 GB cards reduced by ECC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_mib: Option<u32>,
}
/// Can our engine run the model on this card?
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    Yes,
    /// Enough memory, but the engine of this version does not run there.
    NotYet,
    TooSmall,
}
impl Gpu {
    /// Looks up the capability profile for this normalized GPU card.
    pub fn profile(&self) -> Option<GpuProfile> {
        let upper = self.name.to_ascii_uppercase();
        if REJECTED_GPU_TOKENS.iter().any(|bad| upper.contains(bad)) {
            return None;
        }
        match (self.name.as_str(), self.vram_gb) {
            // Wave 1: Blackwell sm_120 (Image A)
            ("RTX 5090", gb) if gb >= 32 => Some(GpuProfile {
                canonical: "RTX 5090",
                arch: GpuArch::BlackwellSm120,
                bw_gbs: 1792,
            }),
            ("RTX PRO 4500", gb) if gb >= 32 => Some(GpuProfile {
                canonical: "RTX PRO 4500",
                arch: GpuArch::BlackwellSm120,
                bw_gbs: 896,
            }),
            ("RTX PRO 4000", gb) if gb >= 24 => Some(GpuProfile {
                canonical: "RTX PRO 4000",
                arch: GpuArch::BlackwellSm120,
                bw_gbs: 672,
            }),
            ("RTX PRO 5000", gb) if gb >= 48 => Some(GpuProfile {
                canonical: "RTX PRO 5000",
                arch: GpuArch::BlackwellSm120,
                bw_gbs: 1344,
            }),
            ("RTX PRO 5000 72 GB", gb) if gb >= 48 => Some(GpuProfile {
                canonical: "RTX PRO 5000 72 GB",
                arch: GpuArch::BlackwellSm120,
                bw_gbs: 1344,
            }),
            // Wave 2: Ampere sm_86 / Ada sm_89 24-48 GB (Image B)
            ("RTX 3090", 24) => Some(GpuProfile {
                canonical: "RTX 3090",
                arch: GpuArch::AmpereSm86,
                bw_gbs: 936,
            }),
            ("RTX A5000", gb) if gb >= 24 => Some(GpuProfile {
                canonical: "RTX A5000",
                arch: GpuArch::AmpereSm86,
                bw_gbs: 768,
            }),
            ("RTX 3090 Ti", 24) => Some(GpuProfile {
                canonical: "RTX 3090 Ti",
                arch: GpuArch::AmpereSm86,
                bw_gbs: 1008,
            }),
            ("RTX 4090", 24) => Some(GpuProfile {
                canonical: "RTX 4090",
                arch: GpuArch::AdaSm89,
                bw_gbs: 1008,
            }),
            ("RTX A6000", gb) if gb >= 48 => Some(GpuProfile {
                canonical: "RTX A6000",
                arch: GpuArch::AmpereSm86,
                bw_gbs: 768,
            }),
            ("A40", gb) if gb >= 48 => Some(GpuProfile {
                canonical: "A40",
                arch: GpuArch::AmpereSm86,
                bw_gbs: 696,
            }),
            _ => None,
        }
    }
    pub const fn vram_tier(&self) -> Option<VramTier> {
        VramTier::of(self.vram_gb)
    }
    pub fn arch(&self) -> Option<GpuArch> {
        self.profile().map(|p| p.arch)
    }
    /// The engine of this version runs at least one model on this card.
    pub fn runs(&self) -> bool {
        Ai::ALL.into_iter().any(|ai| self.support(ai) == Support::Yes)
    }
    pub fn support(&self, ai: Ai) -> Support {
        if ai.catalog_id_for_gpu(self).is_some() && ai.expected_tok_s(self).is_some() {
            Support::Yes
        } else if self.vram_gb < ai.facts().needs_gb {
            Support::TooSmall
        } else {
            Support::NotYet
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Zone {
    Africa,
    America,
    Asia,
    Europe,
    MiddleEast,
    Oceania,
}
impl Zone {
    pub const ALL: [Zone; 6] = [
        Zone::Africa,
        Zone::America,
        Zone::Asia,
        Zone::Europe,
        Zone::MiddleEast,
        Zone::Oceania,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Zone::Africa => "Africa",
            Zone::America => "America",
            Zone::Asia => "Asia",
            Zone::Europe => "Europe",
            Zone::MiddleEast => "Middle East",
            Zone::Oceania => "Oceania",
        }
    }
}
/// Where the machine stands. `zone` is `None` if the provider does not say.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Place {
    /// `South Korea`, `Texas, US`. Empty if unknown.
    pub label: String,
    pub zone: Option<Zone>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Offer {
    pub id: OfferId,
    pub gpu: Gpu,
    pub place: Place,
    pub price: Usd,
    /// For each GB that the machine receives, on top of `price`. Vast bills it, the others do not.
    #[serde(default)]
    pub traffic_per_gb: Usd,
    /// Download speed of the machine, as the provider lists it.
    pub net_mbps: Option<u32>,
    /// 0 to 100, as the provider measures it.
    pub reliability: Option<f32>,
    /// The provider may take it back at any time.
    pub interruptible: bool,
    /// Available host RAM per GPU in GB, when reported by the provider.
    #[serde(default)]
    pub host_ram_gb: Option<u32>,
}
impl Offer {
    /// What one start receives besides the model: the image, and a little to spare.
    const IMAGE_BYTES: u64 = 1_500_000_000;
    pub fn provider(&self) -> Provider {
        self.id.provider
    }
    /// Can our engine run `ai` on this offer's GPU?
    pub fn support(&self, ai: Ai) -> Support {
        self.gpu.support(ai)
    }
    /// Paid once with every start.
    pub fn download_cost(&self, ai: Ai) -> Usd {
        let gb = (ai.download_for_gpu(&self.gpu) + Self::IMAGE_BYTES).div_ceil(1_000_000_000);
        Usd(self.traffic_per_gb.0 * gb as i64)
    }
    /// The download costs at least a cent. Such offers stand last and carry a red badge.
    pub fn has_download_fee(&self, ai: Ai) -> bool {
        self.download_cost(ai) >= Usd::cents(1)
    }
    /// Estimated cost per 1M output tokens at this GPU's expected decode speed (continuous generation, excluding fees).
    pub fn usd_per_million_tokens(&self, ai: Ai) -> Option<Usd> {
        let tok_s = i128::from(ai.expected_tok_s(&self.gpu)?);
        let denom = tok_s * 3600;
        let num = i128::from(self.price.0) * 1_000_000;
        let rounded = if num >= 0 {
            (num + denom / 2) / denom
        } else {
            (num - denom / 2) / denom
        };
        Some(Usd(rounded as i64))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[test]
    fn a_runpod_offer_knows_its_cloud() {
        for cloud in [Cloud::Secure, Cloud::Community] {
            let id = OfferId::runpod(cloud, "NVIDIA GeForce RTX 5090");
            assert_eq!(id.runpod_card(), Some((cloud, "NVIDIA GeForce RTX 5090")));
            let other = OfferId {
                provider: Provider::Lium,
                ..id
            };
            assert_eq!(other.runpod_card(), None);
        }
    }
    #[test]
    fn gpu_registry_covers_supported_cards_and_rejections() {
        let gpu = |name: &str, vram_gb| Gpu {
            name: name.into(),
            vram_gb,
            vram_mib: None,
        };
        for (name, vram, arch, bw, tier, measured) in [
            // Blackwell sm_120 (Image A)
            ("RTX 5090", 32, GpuArch::BlackwellSm120, 1792, VramTier::Gb32Plus, true),
            ("RTX PRO 4500", 32, GpuArch::BlackwellSm120, 896, VramTier::Gb32Plus, true),
            ("RTX PRO 4000", 24, GpuArch::BlackwellSm120, 672, VramTier::Gb24, true),
            ("RTX PRO 5000", 48, GpuArch::BlackwellSm120, 1344, VramTier::Gb32Plus, false),
            (
                "RTX PRO 5000 72 GB",
                72,
                GpuArch::BlackwellSm120,
                1344,
                VramTier::Gb32Plus,
                false,
            ),
            // Ampere sm_86 / Ada sm_89 24-48 GB (Image B)
            ("RTX 3090", 24, GpuArch::AmpereSm86, 936, VramTier::Gb24, true),
            ("RTX A5000", 24, GpuArch::AmpereSm86, 768, VramTier::Gb24, false),
            ("RTX 3090 Ti", 24, GpuArch::AmpereSm86, 1008, VramTier::Gb24, false),
            ("RTX 4090", 24, GpuArch::AdaSm89, 1008, VramTier::Gb24, true),
            ("RTX A6000", 48, GpuArch::AmpereSm86, 768, VramTier::Gb32Plus, false),
            ("A40", 48, GpuArch::AmpereSm86, 696, VramTier::Gb32Plus, false),
        ] {
            let card = gpu(name, vram);
            let p = card.profile().unwrap();
            assert_eq!((p.canonical, p.arch, p.bw_gbs), (name, arch, bw), "{name}");
            assert_eq!(card.vram_tier(), Some(tier), "{name}");
            assert_eq!(card.runs(), measured, "{name}");
            let pref = GpuPreference::family_of(&card).unwrap();
            for ai in Ai::ALL {
                assert_eq!(card.support(ai) == Support::Yes, measured, "{ai:?} on {name}");
                assert_eq!(pref.supports(ai), measured, "{ai:?} {pref:?}");
            }
        }
        for ai in Ai::ALL {
            assert!(GpuPreference::Any.supports(ai));
            assert!(GpuPreference::Gb32Plus.supports(ai));
            assert!(GpuPreference::Gb24.supports(ai));
        }
        assert_eq!(VramTier::of(32), Some(VramTier::Gb32Plus));
        assert_eq!(VramTier::of(24), Some(VramTier::Gb24));
        assert_eq!(VramTier::of(23), None);
        assert_eq!(VramTier::of(20), None);
        assert_eq!(VramTier::of(19), None);

        for (name, vram) in [
            ("RTX PRO 6000", 96),
            ("RTX PRO 6000 MIG 1g.24gb", 24),
            ("RTX PRO 5000 MIG 1g.24gb", 24),
            ("RTX 5090 Laptop", 24),
            ("RTX 4090 Laptop", 16),
            ("RTX 5090D", 32),
            ("RTX 4090D", 24),
            ("RTX 4090D 48 GB", 48),
            ("RTX 4090 48 GB", 48),
            ("RTX 4090", 48),
            ("RTX 3090 48 GB", 48),
            ("RTX 3090", 48),
            ("RTX 3090 Ti", 48),
            ("CMP 170HX", 64),
            ("L20", 48),
            ("GB10", 128),
            ("L4", 24),
            ("L40", 48),
            ("L40S", 48),
            ("RTX 4500 Ada", 24),
            ("RTX 5000 Ada", 32),
            ("RTX 6000 Ada", 48),
            ("RTX 5880 Ada", 48),
            ("A10", 24),
            ("A30", 24),
            ("A100 40 GB", 40),
            ("A100 80 GB", 80),
            ("Titan RTX", 24),
            ("Quadro RTX 6000", 24),
            ("Quadro RTX 8000", 48),
            ("RTX 2080 Ti", 11),
            ("RTX 2080 Ti 22 GB", 22),
            ("V100", 32),
            ("P40", 24),
            ("RTX 3080", 10),
            ("RTX 3080 20 GB", 20),
            ("RTX 4080", 16),
            ("RTX 5090", 24),
            ("RTX PRO 4500", 24),
            ("RTX PRO 4000", 16),
            ("RTX PRO 5000", 32),
            ("RTX 3090", 20),
            ("RTX 3090 Ti", 20),
            ("RTX A5000", 20),
            ("RTX 4090", 20),
            ("RTX A6000", 24),
            ("A40", 24),
            ("RTX A4500", 20),
            ("RTX 4000 Ada", 20),
            ("RTX A4500", 16),
            ("RTX 4000 Ada", 16),
        ] {
            let card = gpu(name, vram);
            assert_eq!(card.profile(), None, "{name} ({vram} GB)");
            assert!(!card.runs(), "{name} ({vram} GB)");
            for ai in Ai::ALL {
                assert_ne!(card.support(ai), Support::Yes, "{ai:?} on {name} ({vram} GB)");
            }
        }
    }
    #[test]
    fn gpu_preference_parses_serializes_and_matches() {
        for (pref, word) in [
            (GpuPreference::Any, "any"),
            (GpuPreference::Rtx5090, "5090"),
            (GpuPreference::RtxPro4500, "pro-4500"),
            (GpuPreference::RtxPro4000, "pro-4000"),
            (GpuPreference::RtxPro5000, "pro-5000"),
            (GpuPreference::Rtx3090, "3090"),
            (GpuPreference::Rtx3090Ti, "3090-ti"),
            (GpuPreference::RtxA5000, "a5000"),
            (GpuPreference::Rtx4090, "4090"),
            (GpuPreference::RtxA6000, "a6000"),
            (GpuPreference::A40, "a40"),
            (GpuPreference::Gb32Plus, "32gb"),
            (GpuPreference::Gb24, "24gb"),
        ] {
            assert_eq!((pref.as_str(), pref.to_string().as_str()), (word, word));
            assert_eq!(GpuPreference::parse(word), Some(pref));
            assert_eq!(GpuPreference::parse(&word.to_uppercase()), Some(pref));
            assert_eq!(serde_json::to_value(pref).unwrap(), word);
            assert_eq!(serde_json::from_value::<GpuPreference>(word.into()).unwrap(), pref);
        }
        for (alias, want) in [
            ("rtx 3090", GpuPreference::Rtx3090),
            ("rtx-3090-ti", GpuPreference::Rtx3090Ti),
            ("3090ti", GpuPreference::Rtx3090Ti),
            ("rtx a5000", GpuPreference::RtxA5000),
            ("rtx 4090", GpuPreference::Rtx4090),
            ("rtx a6000", GpuPreference::RtxA6000),
            ("nvidia a40", GpuPreference::A40),
        ] {
            assert_eq!(GpuPreference::parse(alias), Some(want), "{alias}");
        }
        assert_eq!(GpuPreference::default(), GpuPreference::Any);
        for bad in [
            "pro-6000", "4090d", "l40s", "6000-ada", "a100", "a4500", "4000-ada", "20gb", "16gb",
        ] {
            assert_eq!(GpuPreference::parse(bad), None, "{bad}");
        }

        let gpu = |name: &str, vram_gb| Gpu {
            name: name.into(),
            vram_gb,
            vram_mib: None,
        };
        let r5090 = gpu("RTX 5090", 32);
        let p4500 = gpu("RTX PRO 4500", 32);
        let p4000 = gpu("RTX PRO 4000", 24);
        let p5000 = gpu("RTX PRO 5000", 48);
        let p5000_72 = gpu("RTX PRO 5000 72 GB", 72);
        let r3090 = gpu("RTX 3090", 24);
        let r3090_ti = gpu("RTX 3090 Ti", 24);
        let a5000 = gpu("RTX A5000", 24);
        let r4090 = gpu("RTX 4090", 24);
        let a6000 = gpu("RTX A6000", 48);
        let a40 = gpu("A40", 48);
        let a4500 = gpu("RTX A4500", 20);
        let ada4000 = gpu("RTX 4000 Ada", 20);
        let p6000 = gpu("RTX PRO 6000", 96);

        for supported in [
            &r5090, &p4500, &p4000, &p5000, &p5000_72, &r3090, &r3090_ti, &a5000, &r4090, &a6000, &a40,
        ] {
            assert!(GpuPreference::Any.matches(supported), "{}", supported.name);
        }
        for rejected in [&a4500, &ada4000, &p6000] {
            assert!(!GpuPreference::Any.matches(rejected), "{}", rejected.name);
            assert_eq!(GpuPreference::family_of(rejected), None, "{}", rejected.name);
        }
        assert!(GpuPreference::Rtx5090.matches(&r5090) && !GpuPreference::Rtx5090.matches(&p4500));
        assert!(GpuPreference::RtxPro4500.matches(&p4500) && !GpuPreference::RtxPro4500.matches(&r5090));
        assert!(GpuPreference::RtxPro4000.matches(&p4000) && !GpuPreference::RtxPro4000.matches(&p4500));
        assert!(
            GpuPreference::RtxPro5000.matches(&p5000)
                && GpuPreference::RtxPro5000.matches(&p5000_72)
                && !GpuPreference::RtxPro5000.matches(&p4500)
        );
        assert!(GpuPreference::Rtx3090.matches(&r3090) && !GpuPreference::Rtx3090.matches(&r3090_ti));
        assert!(GpuPreference::Rtx3090Ti.matches(&r3090_ti) && !GpuPreference::Rtx3090Ti.matches(&r3090));
        assert!(GpuPreference::RtxA5000.matches(&a5000) && !GpuPreference::RtxA5000.matches(&a6000));
        assert!(GpuPreference::Rtx4090.matches(&r4090) && !GpuPreference::Rtx4090.matches(&r3090));
        assert!(GpuPreference::RtxA6000.matches(&a6000) && !GpuPreference::RtxA6000.matches(&a40));
        assert!(GpuPreference::A40.matches(&a40) && !GpuPreference::A40.matches(&a6000));

        assert!(
            GpuPreference::Gb32Plus.matches(&r5090)
                && GpuPreference::Gb32Plus.matches(&p4500)
                && GpuPreference::Gb32Plus.matches(&p5000)
                && GpuPreference::Gb32Plus.matches(&a6000)
                && GpuPreference::Gb32Plus.matches(&a40)
                && !GpuPreference::Gb32Plus.matches(&r4090)
                && !GpuPreference::Gb32Plus.matches(&a4500)
        );
        assert!(
            GpuPreference::Gb24.matches(&p4000)
                && GpuPreference::Gb24.matches(&r3090)
                && GpuPreference::Gb24.matches(&r3090_ti)
                && GpuPreference::Gb24.matches(&a5000)
                && GpuPreference::Gb24.matches(&r4090)
                && !GpuPreference::Gb24.matches(&r5090)
                && !GpuPreference::Gb24.matches(&a4500)
        );
    }
    #[test]
    fn ecc_24gb_vram_mib_blocks_qwen_only_and_serializes_compatibly() {
        let ecc = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(23_028),
        };
        let full = Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(24_576),
        };
        assert_eq!(ecc.support(Ai::Muse), Support::Yes);
        assert_eq!(ecc.support(Ai::Qwen), Support::TooSmall);
        assert!(ecc.runs());
        assert_eq!(full.support(Ai::Muse), Support::Yes);
        assert_eq!(full.support(Ai::Qwen), Support::Yes);

        // Older serialized JSON without `vram_mib` deserializes cleanly, and `None` is omitted on write.
        let legacy: Gpu = serde_json::from_str(r#"{"name":"RTX 4090","vram_gb":24}"#).unwrap();
        assert_eq!(legacy.vram_mib, None);
        assert_eq!(legacy.support(Ai::Qwen), Support::Yes);
        let serialized_legacy = serde_json::to_string(&legacy).unwrap();
        assert!(!serialized_legacy.contains("vram_mib"), "{serialized_legacy}");

        let serialized_ecc = serde_json::to_string(&ecc).unwrap();
        assert!(serialized_ecc.contains(r#""vram_mib":23028"#), "{serialized_ecc}");
        assert_eq!(serde_json::from_str::<Gpu>(&serialized_ecc).unwrap(), ecc);
    }
    #[test]
    fn download_cost_uses_per_variant_download_size() {
        let make = |name: &str, vram_gb: u32| Offer {
            id: OfferId {
                provider: Provider::Vast,
                reference: name.into(),
            },
            gpu: Gpu {
                name: name.into(),
                vram_gb,
                vram_mib: None,
            },
            place: Place::default(),
            price: Usd::cents(40),
            traffic_per_gb: Usd::from_dollars(0.05),
            net_mbps: Some(2400),
            reliability: None,
            interruptible: false,
            host_ram_gb: None,
        };
        // Qwen4 Q4 (37.14 + 1.50 = 38.64 -> 39 GB * $0.05 = $1.95) vs Q3 (31.78 + 1.50 = 33.28 -> 34 GB * $0.05 = $1.70).
        assert_eq!(make("RTX 5090", 32).download_cost(Ai::Qwen).to_string(), "$1.95");
        assert_eq!(make("RTX 4090", 24).download_cost(Ai::Qwen).to_string(), "$1.70");
        // Muse download is 19.23 GB on both 24 GB and 32 GB+ -> 21 GB * $0.05 = $1.05.
        assert_eq!(make("RTX 5090", 32).download_cost(Ai::Muse).to_string(), "$1.05");
        assert_eq!(make("RTX 4090", 24).download_cost(Ai::Muse).to_string(), "$1.05");
    }
}
