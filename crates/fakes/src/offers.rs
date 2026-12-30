use icepick_model::{Gpu, Offer, OfferId, Place, Provider, Usd, Zone};

type Line = (Provider, &'static str, u32, &'static str, Option<Zone>, i64, u32, f32, bool);

/// Real prices and places of 23 December 2026. Line speed and reliability are examples.
pub fn offers() -> Vec<Offer> {
    use Provider::{Lium, RunPod, Vast};
    use Zone::{Africa, America, Asia, Europe, MiddleEast};
    let table: &[Line] = &[
        (Vast, "RTX 5090", 32, "South Korea", Some(Asia), 45, 2216, 99.6, false),
        (Vast, "RTX 5090", 32, "China", Some(Asia), 48, 940, 99.1, false),
        (Lium, "RTX 5090", 32, "Japan", Some(Asia), 50, 1810, 99.4, false),
        (Lium, "RTX 5090", 32, "United States", Some(America), 50, 1240, 98.7, false),
        (Vast, "RTX 5090", 32, "Thailand", Some(Asia), 53, 610, 97.9, false),
        (Vast, "RTX 5090", 32, "Romania", Some(Europe), 53, 1050, 99.2, false),
        (Vast, "RTX 5090", 32, "Taiwan", Some(Asia), 56, 1890, 99.5, false),
        (Vast, "RTX 5090", 32, "New Jersey, US", Some(America), 58, 4200, 99.7, false),
        (Vast, "RTX 5090", 32, "Texas, US", Some(America), 58, 2650, 99.3, false),
        (Vast, "RTX 5090", 32, "Ontario, Canada", Some(America), 58, 1500, 98.8, false),
        (Lium, "RTX 5090", 32, "Ukraine", Some(Europe), 59, 980, 97.4, false),
        (Lium, "RTX 5090", 32, "Qatar", Some(MiddleEast), 59, 870, 98.1, false),
        (Lium, "RTX 5090", 32, "Netherlands", Some(Europe), 61, 3100, 99.5, false),
        (Lium, "RTX 5090", 32, "Indonesia", Some(Asia), 63, 720, 96.9, false),
        (Lium, "RTX 5090", 32, "Romania", Some(Europe), 68, 2400, 99.0, false),
        (Lium, "RTX 5090", 32, "Slovakia", Some(Europe), 80, 1950, 99.3, false),
        (RunPod, "RTX 5090", 32, "", None, 139, 5000, 99.9, false),
        (Lium, "RTX 5090", 32, "Canada", Some(America), 50, 1700, 98.2, true),
        (Lium, "RTX 5090", 32, "Argentina", Some(America), 52, 540, 96.1, true),
        (Vast, "RTX PRO 6000", 96, "Germany", Some(Europe), 100, 2900, 99.6, false),
        (Vast, "RTX PRO 6000", 96, "Czechia", Some(Europe), 110, 2100, 99.4, false),
        (Lium, "RTX PRO 6000", 96, "Spain", Some(Europe), 118, 1600, 98.9, false),
        (
            Vast,
            "RTX PRO 6000",
            96,
            "California, US",
            Some(America),
            120,
            3800,
            99.5,
            false,
        ),
        (Vast, "RTX 4090 48 GB", 48, "China", Some(Asia), 35, 820, 98.3, false),
        (
            Lium,
            "RTX 4090 48 GB",
            48,
            "United States",
            Some(America),
            50,
            1450,
            98.0,
            false,
        ),
        (
            Vast,
            "RTX 6000 Ada",
            48,
            "California, US",
            Some(America),
            54,
            1900,
            99.2,
            false,
        ),
        (Lium, "RTX 6000 Ada", 48, "Greece", Some(Europe), 60, 760, 97.7, false),
        (Lium, "A100 80 GB", 80, "United States", Some(America), 87, 1500, 99.0, false),
        (Vast, "A100 80 GB", 80, "Bulgaria", Some(Europe), 80, 2300, 99.1, false),
        (Lium, "H100", 80, "United States", Some(America), 215, 3900, 99.4, false),
        (Vast, "H100", 80, "South Africa", Some(Africa), 251, 1200, 98.6, false),
        (RunPod, "H100", 80, "", None, 319, 5000, 99.9, false),
        (Lium, "RTX 4080", 16, "United States", Some(America), 30, 1300, 98.4, false),
        (Vast, "RTX 4080", 16, "South Korea", Some(Asia), 37, 2000, 99.3, false),
    ];
    let offer = |(i, &(provider, gpu, vram_gb, place, zone, cents, net, reliability, interruptible)): (usize, &Line)| Offer {
        id: OfferId {
            provider,
            reference: format!("{}-{:04}", provider.key(), 4100 + i),
        },
        gpu: Gpu {
            name: gpu.into(),
            vram_gb,
            vram_mib: None,
        },
        place: Place {
            label: place.into(),
            zone,
        },
        price: Usd::cents(cents),
        traffic_per_gb: Usd::ZERO,
        net_mbps: Some(net),
        reliability: Some(reliability),
        interruptible,
        host_ram_gb: None,
    };
    let mut all: Vec<Offer> = table.iter().enumerate().map(offer).collect();
    // On Vast most machines bill the download of a start.
    for (place, dollars_per_gb) in [("China", 0.026), ("Thailand", 0.052), ("Texas, US", 0.0052)] {
        let fee = |o: &&mut Offer| o.provider() == Vast && o.gpu.name == "RTX 5090" && o.place.label == place;
        all.iter_mut()
            .filter(fee)
            .for_each(|o| o.traffic_per_gb = Usd::from_dollars(dollars_per_gb));
    }
    all
}
