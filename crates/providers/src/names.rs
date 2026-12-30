//! One short name for a card, whatever the provider calls it.
use icepick_model::Gpu;

/// Memory sizes as they are sold. Drivers report a little less.
const SIZES: [u32; 28] = [
    2, 3, 4, 5, 6, 8, 10, 11, 12, 16, 20, 22, 24, 32, 40, 48, 64, 72, 80, 84, 94, 96, 128, 141, 144, 180, 192, 288,
];
/// Cards that exist with several sizes. Any other size than the usual one is part of the name. 0: always.
const USUAL_GB: [(&str, u32); 11] = [
    ("A100", 0),
    ("RTX 2080 Ti", 11),
    ("RTX 3080", 10),
    ("RTX 3090", 24),
    ("RTX 4080", 16),
    ("RTX 4080 SUPER", 16),
    ("RTX 4090", 24),
    ("RTX 4090D", 24),
    ("RTX 5080", 16),
    ("RTX 5090", 32),
    ("RTX PRO 5000", 48),
];
/// Maker, edition and connector say nothing that our users choose by.
const NOISE: [&str; 20] = [
    "NVIDIA",
    "GEFORCE",
    "TESLA",
    "GENERATION",
    "EDITION",
    "SERVER",
    "WORKSTATION",
    "BLACKWELL",
    "MAX",
    "Q",
    "WS",
    "PCIE",
    "NVL",
    "AC",
    "PC",
    "GPU",
    "HBM2",
    "HBM2E",
    "HBM3",
    "HBM3E",
];

pub fn gpu(raw: &str, memory_mib: f64) -> Gpu {
    let vram_gb = size(memory_mib / 1024.0);
    let mut name = short(raw);
    if USUAL_GB.iter().any(|&(card, usual)| card == name && usual != vram_gb) {
        name += &format!(" {vram_gb} GB");
    }
    let vram_mib = (memory_mib.is_finite() && memory_mib > 0.0).then(|| memory_mib.round() as u32);
    Gpu { name, vram_gb, vram_mib }
}

fn size(gib: f64) -> u32 {
    let sold = SIZES.into_iter().find(|&size| f64::from(size) + 0.1 >= gib);
    sold.unwrap_or(gib.round() as u32)
}

/// `NVIDIA GeForce RTX 4070 Ti SUPER` and Vast's `RTX 4070S Ti` are both `RTX 4070 Ti SUPER`.
pub fn short(raw: &str) -> String {
    let mut words: Vec<String> = Vec::new();
    let (mut is_super, mut is_laptop) = (false, false);
    for word in raw.split([' ', '-']) {
        let upper = word.to_ascii_uppercase();
        let number = upper.trim_end_matches(|c: char| !c.is_ascii_digit());
        let (number, end) = if upper.starts_with(|c: char| c.is_ascii_digit()) {
            upper.split_at(number.len())
        } else {
            ("", "")
        };
        match (upper.as_str(), end) {
            ("", _) | (_, "GB") => {}
            (w, _) if NOISE.contains(&w) || w.starts_with("SXM") => {}
            // Vast: `RTX PRO 6000 S` is the server edition, `GTX 1660 S` a SUPER. `RTX PRO 4500 SE` is Server Edition.
            ("S", _) => is_super |= !words.iter().any(|w| w == "PRO"),
            ("SE", _) if words.iter().any(|w| w == "PRO") => {}
            ("SUPER", _) => is_super = true,
            ("LAPTOP", _) => is_laptop = true,
            ("TI", _) => words.push("Ti".into()),
            ("ADA", _) => words.push("Ada".into()),
            ("TITAN", _) => words.push("Titan".into()),
            ("D", _) if !words.is_empty() => words.last_mut().into_iter().for_each(|w| w.push('D')),
            (_, "S") => {
                is_super = true;
                words.push(number.into());
            }
            (_, "ADA") => words.extend([number.into(), "Ada".into()]),
            _ => words.push(word.into()),
        }
    }
    words.extend(is_super.then(|| "SUPER".into()));
    words.extend(is_laptop.then(|| "Laptop".into()));
    words.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{OF_20_GB, OTHERS, OURS, UNMEASURED, is_ours};
    #[test]
    fn the_same_card_has_the_same_name_everywhere() {
        // Names and MiB from the lists of Vast and Lium on 2026-12-23, and RunPod's documentation.
        for (raw, mib, name, gb) in [
            ("RTX 5090", 32607.0, "RTX 5090", 32),
            ("NVIDIA GeForce RTX 5090", 32607.0, "RTX 5090", 32),
            ("NVIDIA GeForce RTX 5090", 32.0 * 1024.0, "RTX 5090", 32),
            ("RTX PRO 6000 S", 97887.0, "RTX PRO 6000", 96),
            ("RTX PRO 6000 Max-Q", 97887.0, "RTX PRO 6000", 96),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 97887.0, "RTX PRO 6000", 96),
            (
                "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
                97887.0,
                "RTX PRO 6000",
                96,
            ),
            ("RTX PRO 5000", 48935.0, "RTX PRO 5000", 48),
            ("NVIDIA RTX PRO 5000 Blackwell", 73415.0, "RTX PRO 5000 72 GB", 72),
            ("RTX 4090", 24564.0, "RTX 4090", 24),
            ("RTX 4090", 49140.0, "RTX 4090 48 GB", 48),
            ("NVIDIA GeForce RTX 4090 48GB", 49140.0, "RTX 4090 48 GB", 48),
            ("RTX 4090D", 49140.0, "RTX 4090D 48 GB", 48),
            ("NVIDIA GeForce RTX 4090 D", 24564.0, "RTX 4090D", 24),
            ("NVIDIA GeForce RTX 4080 SUPER 32GB", 32760.0, "RTX 4080 SUPER 32 GB", 32),
            ("RTX 4080S", 16376.0, "RTX 4080 SUPER", 16),
            ("RTX 4070S Ti", 16376.0, "RTX 4070 Ti SUPER", 16),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", 16376.0, "RTX 4070 Ti SUPER", 16),
            ("GTX 1660 S", 6144.0, "GTX 1660 SUPER", 6),
            ("NVIDIA GeForce RTX 2080 Ti 22GB", 22528.0, "RTX 2080 Ti 22 GB", 22),
            ("RTX 6000Ada", 49140.0, "RTX 6000 Ada", 48),
            ("NVIDIA RTX 6000 Ada Generation", 49140.0, "RTX 6000 Ada", 48),
            ("NVIDIA RTX A6000", 49140.0, "RTX A6000", 48),
            ("RTX 6000D", 85651.0, "RTX 6000D", 84),
            ("A100 SXM4", 40960.0, "A100 40 GB", 40),
            ("NVIDIA A100-SXM4-80GB", 81920.0, "A100 80 GB", 80),
            ("NVIDIA A100 80GB PCIe", 81920.0, "A100 80 GB", 80),
            ("H100 SXM", 81559.0, "H100", 80),
            ("NVIDIA H100 80GB HBM3", 81920.0, "H100", 80),
            ("NVIDIA H100 NVL", 95830.0, "H100", 94),
            ("NVIDIA H200 NVL", 143771.0, "H200", 141),
            ("NVIDIA B200", 183359.0, "B200", 180),
            ("NVIDIA B300 SXM6 AC", 275040.0, "B300", 288),
            ("NVIDIA L40S", 46068.0, "L40S", 48),
            ("A10", 23028.0, "A10", 24),
            ("Tesla V100", 32768.0, "V100", 32),
            ("Titan RTX", 24576.0, "Titan RTX", 24),
            ("CMP 170HX", 65536.0, "CMP 170HX", 64),
        ] {
            assert_eq!(
                gpu(raw, mib),
                Gpu {
                    name: name.into(),
                    vram_gb: gb,
                    vram_mib: Some(mib.round() as u32),
                },
                "{raw}"
            );
        }
    }
    #[test]
    fn only_the_real_5090_is_called_so() {
        for raw in [
            "NVIDIA GeForce RTX 5090 D",
            "RTX 5090D",
            "NVIDIA GeForce RTX 5090 Laptop GPU",
            "RTX 5090 laptop",
        ] {
            assert_ne!(gpu(raw, 24564.0).name, "RTX 5090", "{raw}");
        }
        assert_eq!(gpu("RTX 5090", 65536.0).name, "RTX 5090 64 GB");
    }
    #[test]
    fn our_measured_cards_have_one_name_at_every_provider() {
        for (long, vast, mib, name, vram_gb) in OURS {
            // RunPod gives whole GB.
            for (raw, mib) in [(long, mib), (vast, mib), (long, f64::from(vram_gb) * 1024.0)] {
                let want = Gpu {
                    name: name.into(),
                    vram_gb,
                    vram_mib: Some(mib.round() as u32),
                };
                let card = gpu(raw, mib);
                assert_eq!(card, want, "{raw} with {mib} MiB");
                assert!(card.runs(), "{raw} with {mib} MiB");
            }
        }
        for (long, vast, mib, name, vram_gb) in UNMEASURED {
            for (raw, mib) in [(long, mib), (vast, mib), (long, f64::from(vram_gb) * 1024.0)] {
                let want = Gpu {
                    name: name.into(),
                    vram_gb,
                    vram_mib: Some(mib.round() as u32),
                };
                let card = gpu(raw, mib);
                assert_eq!(card, want, "{raw} with {mib} MiB");
                assert!(card.profile().is_some() && !card.runs(), "{raw} with {mib} MiB");
            }
        }
        // Other editions of the same card, and cards that report less because ECC memory is on.
        for (raw, mib, name) in [
            ("NVIDIA RTX PRO 4500 Blackwell Server Edition", 32623.0, "RTX PRO 4500"),
            ("RTX PRO 4500 SE", 32623.0, "RTX PRO 4500"),
            ("RTX PRO 4500 S", 32623.0, "RTX PRO 4500"),
            ("RTX 4090", 23028.0, "RTX 4090"),
        ] {
            let card = gpu(raw, mib);
            assert_eq!(card.name, name, "{raw} with {mib} MiB");
            assert_eq!(card.vram_mib, Some(mib.round() as u32), "{raw} with {mib} MiB");
            assert!(is_ours(&card) && card.runs(), "{raw} with {mib} MiB");
        }
        for (raw, mib, name) in [("NVIDIA RTX A6000", 46068.0, "RTX A6000"), ("A40", 49140.0, "A40")] {
            let card = gpu(raw, mib);
            assert_eq!(card.name, name, "{raw} with {mib} MiB");
            assert_eq!(card.vram_mib, Some(mib.round() as u32), "{raw} with {mib} MiB");
            assert!(!is_ours(&card) && !card.runs(), "{raw} with {mib} MiB");
        }
        // ECC-on 24 GB card (~23,028 MiB) runs Muse but is too small for Qwen4.
        let ecc_4090 = gpu("RTX 4090", 23028.0);
        assert_eq!(ecc_4090.support(icepick_model::Ai::Muse), icepick_model::Support::Yes);
        assert_eq!(ecc_4090.support(icepick_model::Ai::Qwen), icepick_model::Support::TooSmall);
        let full_4090 = gpu("RTX 4090", 24576.0);
        assert_eq!(full_4090.support(icepick_model::Ai::Muse), icepick_model::Support::Yes);
        assert_eq!(full_4090.support(icepick_model::Ai::Qwen), icepick_model::Support::Yes);
    }
    #[test]
    fn no_other_card_is_taken_for_one_of_ours() {
        for (raw, mib) in OTHERS {
            let card = gpu(raw, mib);
            assert!(!is_ours(&card) && !card.runs(), "{raw} -> {card:?}");
        }
        assert_eq!(gpu("RTX 3090", 49140.0).name, "RTX 3090 48 GB");
        assert_eq!(gpu("NVIDIA GeForce RTX 4090 D 48GB", 49140.0).name, "RTX 4090D 48 GB");
        for (long, vast, mib) in OF_20_GB {
            let card = gpu(long, mib);
            assert_eq!((&card, card.vram_gb), (&gpu(vast, mib), 20));
            assert!(!is_ours(&card), "{card:?}");
        }
    }
}
