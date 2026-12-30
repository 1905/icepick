//! A provider on this computer that gives recorded answers.
use crate::http::{Http, Pace, client};
use chrono::{DateTime, Utc};
use icepick_model::{
    Ai, Gpu, Offer, OfferId, Place, Provider, Secret, Usd,
    ports::{Order, Plan},
    settings::ProviderSettings,
};
use serde_json::Value;
use std::time::Duration;
use wiremock::{
    Mock, MockServer, Request, ResponseTemplate,
    matchers::{method, path},
};

/// The five tested, measured cards that Icepick runs on: the name at Lium and RunPod, the name at Vast, the MiB that both
/// listed on 27 December 2026, our name and GB.
pub const OURS: [(&str, &str, f64, &str, u32); 5] = [
    ("NVIDIA GeForce RTX 5090", "RTX 5090", 32607.0, "RTX 5090", 32),
    ("NVIDIA RTX PRO 4500 Blackwell", "RTX PRO 4500", 32623.0, "RTX PRO 4500", 32),
    ("NVIDIA RTX PRO 4000 Blackwell", "RTX PRO 4000", 24467.0, "RTX PRO 4000", 24),
    ("NVIDIA GeForce RTX 4090", "RTX 4090", 24564.0, "RTX 4090", 24),
    ("NVIDIA GeForce RTX 3090", "RTX 3090", 24576.0, "RTX 3090", 24),
];
/// Unmeasured cards whose names still normalize cleanly, but are excluded from rentable lists until tested and benchmarked.
pub const UNMEASURED: [(&str, &str, f64, &str, u32); 6] = [
    ("NVIDIA RTX PRO 5000 Blackwell", "RTX PRO 5000", 48935.0, "RTX PRO 5000", 48),
    (
        "NVIDIA RTX PRO 5000 Blackwell",
        "RTX PRO 5000",
        73415.0,
        "RTX PRO 5000 72 GB",
        72,
    ),
    ("NVIDIA GeForce RTX 3090 Ti", "RTX 3090 Ti", 24564.0, "RTX 3090 Ti", 24),
    ("NVIDIA RTX A5000", "RTX A5000", 24564.0, "RTX A5000", 24),
    ("NVIDIA RTX A6000", "RTX A6000", 49140.0, "RTX A6000", 48),
    ("NVIDIA A40", "A40", 46068.0, "A40", 48),
];
/// Cards that look like ours, or have the memory for a model, and are none of ours.
pub const OTHERS: [(&str, f64); 34] = [
    // More memory soldered on, or the slower card for China.
    ("NVIDIA GeForce RTX 4090 48GB", 49140.0),
    ("RTX 4090", 49140.0),
    ("NVIDIA GeForce RTX 3090 48GB", 49140.0),
    ("RTX 3090", 49140.0),
    ("NVIDIA GeForce RTX 4090 D", 24564.0),
    ("RTX 4090D", 24564.0),
    ("NVIDIA GeForce RTX 4090 D 48GB", 49140.0),
    ("NVIDIA GeForce RTX 5090 D", 32607.0),
    ("RTX 5090D", 32607.0),
    ("NVIDIA GeForce RTX 5090 Laptop GPU", 24564.0),
    // A part of a card, the small version, and the big one that is not in the list.
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb", 24576.0),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb", 49152.0),
    ("NVIDIA RTX PRO 5000 Blackwell MIG 1g.24gb", 24576.0),
    ("NVIDIA RTX PRO 4000 Blackwell SFF Edition", 24467.0),
    ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 97887.0),
    ("NVIDIA L4", 23034.0),
    ("NVIDIA L20", 49152.0),
    ("NVIDIA L40", 49140.0),
    ("NVIDIA L40S", 46068.0),
    ("NVIDIA RTX 4500 Ada Generation", 24570.0),
    ("NVIDIA RTX 5000 Ada Generation", 32760.0),
    ("NVIDIA RTX 6000 Ada Generation", 49140.0),
    ("RTX 5880Ada", 49140.0),
    ("A10", 23028.0),
    ("NVIDIA A100 80GB PCIe", 81920.0),
    ("NVIDIA GB10", 126756.0),
    ("NVIDIA CMP 170HX", 65536.0),
    ("Tesla V100", 32768.0),
    ("Titan RTX", 24576.0),
    // Passes the search at Vast with its 22 GB.
    ("RTX 2080 Ti", 22528.0),
    // 16 to 20 GB.
    ("RTX 3080", 20480.0),
    ("NVIDIA GeForce RTX 5080", 16303.0),
    ("NVIDIA GeForce RTX 4080 SUPER", 16376.0),
    ("NVIDIA RTX A4000", 16376.0),
];
/// The engine would start on these two, but no model of ours fits well into 20 GB. The name at Lium and RunPod, the name at Vast,
/// MiB.
pub const OF_20_GB: [(&str, &str, f64); 2] = [
    ("NVIDIA RTX A4500", "RTX A4500", 20470.0),
    ("NVIDIA RTX 4000 Ada Generation", "RTX 4000Ada", 20475.0),
];
pub fn is_ours(gpu: &Gpu) -> bool {
    OURS.iter()
        .any(|&(.., name, gb)| (name, gb) == (gpu.name.as_str(), gpu.vram_gb))
}

pub const BOOT_ID: &str = "0123456789abcdef";
pub const KEY: &str = "test-key-of-the-provider";
/// Stands for the links to the image: long, and never allowed in an error.
pub const LINKS: &str = "bGF5ZXIgMDAgNyBodHRwczovL3BrZy5leGFtcGxlL2hpZGRlbj9uPTE=";

/// Of a pod that we have rented, with [`BOOT_ID`].
pub fn name() -> String {
    named(BOOT_ID)
}
pub fn named(boot_id: &str) -> String {
    crate::pod_name(boot_id).unwrap()
}

/// Waits a thousandth of the real time.
pub fn http(server: &MockServer, provider: Provider) -> Http {
    let mut http = Http::new(client(), provider, &server.uri(), Secret::new(KEY));
    http.pace = Pace {
        again: http.pace.again.map(|t| t / 1000),
        look: http.pace.look.map(|t| t / 1000),
    };
    http
}
pub fn plan() -> Plan {
    let env = [
        ("ICEPICK_IMAGE_LINKS", LINKS),
        ("ICEPICK_CONNECTION_PUBLIC_KEY", "ssh-ed25519 AAAATEST"),
        ("ICEPICK_CTX", "65536"),
    ];
    Plan {
        image: "docker.io/library/debian@sha256:abc".into(),
        entrypoint: vec!["bash".into(), "-c".into()],
        command: vec!["printenv ICEPICK_IMAGE_BOOT | base64 -d > /start.sh && exec bash /start.sh".into()],
        env: env.map(|(name, value)| (name.into(), value.into())).into(),
        ports: vec![2222],
        disk_gb: Plan::DISK_GB,
    }
}
/// Ends in two and a half hours.
pub fn order(id: OfferId, price: f64) -> Order {
    let gpu = Gpu {
        name: "RTX 5090".into(),
        vram_gb: 32,
        vram_mib: None,
    };
    Order {
        offer: Offer {
            id,
            gpu,
            place: Place::default(),
            price: Usd::from_dollars(price),
            traffic_per_gb: Usd::ZERO,
            net_mbps: None,
            reliability: None,
            interruptible: false,
            host_ram_gb: None,
        },
        ai: Ai::Qwen,
        boot_id: BOOT_ID.into(),
        settings: ProviderSettings::default(),
        ends: Utc::now() + Duration::from_secs(9000),
    }
}

pub fn json(status: u16, body: Value) -> ResponseTemplate {
    ResponseTemplate::new(status).set_body_json(body)
}
/// One answer for one kind of request. The first one that fits counts.
pub async fn on(server: &MockServer, verb: &str, at: &str, answer: ResponseTemplate) {
    Mock::given(method(verb))
        .and(path(at))
        .respond_with(answer)
        .mount(server)
        .await;
}
/// Answers the first `times` requests. Mount it before the usual answer.
pub async fn first(server: &MockServer, times: u64, verb: &str, at: &str, answer: ResponseTemplate) {
    let mock = Mock::given(method(verb)).and(path(at)).respond_with(answer);
    mock.up_to_n_times(times).mount(server).await;
}
pub async fn sent(server: &MockServer, verb: &str) -> Vec<Request> {
    let all = server.received_requests().await.unwrap();
    all.into_iter().filter(|r| r.method.as_str() == verb).collect()
}
pub fn body(request: &Request) -> Value {
    request.body_json().unwrap()
}
/// A moment as the providers write it.
pub fn moment(text: &str) -> DateTime<Utc> {
    text.parse().unwrap()
}
