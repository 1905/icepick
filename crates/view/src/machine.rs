//! The machine below the speed: eight values with their last five minutes, and the facts of the rental.
use crate::{
    Now, Text,
    format::{clock, context_short, count, gb, gpu_vram, money, place, whole},
    speed::{ago, places},
};
use icepick_model::{Provider, Ready, Sample, Settings, Usd};

/// With less memory the table stays on the disk.
const TABLE_NEEDS_MB: u32 = 48 * 1024;
const UNKNOWN: &str = "–";

/// Optional GPU VPN status shown on the Ready screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VpnView {
    /// Pod confirmed its VPN exit proxy is active and forwarded locally.
    Active {
        title: &'static str,
        status: String,
        socks5: String,
        http: String,
        http_note: String,
        copy_proxy: &'static str,
        use_in_apps: &'static str,
    },
    /// Saved setting is enabled, but the running GPU was started without VPN.
    NextStart(&'static str),
}
impl VpnView {
    pub fn of(r: &Ready, s: &Settings) -> Option<Self> {
        if r.vpn
            && let Some(port) = r.rental.vpn_port()
        {
            let location = rented_place(&r.rental.offer.place.label);
            let status = if r.rental.offer.place.label.trim().is_empty() {
                "Active".into()
            } else {
                format!("Active · {location}")
            };
            let socks5 = Settings::vpn_socks5(port);
            let http = Settings::vpn_http(port);
            return Some(Self::Active {
                title: "GPU VPN",
                status,
                http_note: format!("HTTP {http} (same port)"),
                socks5,
                http,
                copy_proxy: "Copy proxy",
                use_in_apps: "Use in apps",
            });
        }
        if s.vpn {
            return Some(Self::NextStart("GPU VPN · On at next start"));
        }
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MachineView {
    pub gpu: String,
    /// The button beside the first heading.
    pub back: &'static str,
    pub gpu_tiles: [Tile; 4],
    pub computer: &'static str,
    pub computer_tiles: [Tile; 4],
    pub rental: &'static str,
    /// Name and value.
    pub facts: Vec<(&'static str, Text)>,
    /// The button beside the last fact.
    pub log: &'static str,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Tile {
    pub label: &'static str,
    /// `–` if the machine does not report it.
    pub value: String,
    pub unit: &'static str,
    pub small: String,
    /// Sixty places for five minutes, the newest one last. Empty if there is nothing to draw.
    pub curve: Vec<Option<Point>>,
}
/// While the pointer is over a point, the tile shows its value and time.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    /// 0 to 1 of the maximum.
    pub height: f32,
    pub value: String,
    pub ago: String,
}

struct Kind {
    label: &'static str,
    unit: &'static str,
    max: f32,
    one_digit: bool,
}
impl Kind {
    fn text(&self, v: f32) -> String {
        if self.one_digit { format!("{v:.1}") } else { whole(v) }
    }
    fn tile(self, r: &Ready, now: Now, value: impl Fn(&Sample) -> Option<f32>, small: String) -> Tile {
        // A value that is above the usual maximum must not leave the tile.
        let max = r.samples.iter().filter_map(&value).fold(self.max, f32::max);
        let point = |s: &Sample| {
            value(s).map(|v| Point {
                height: (v / max).clamp(0.0, 1.0),
                value: self.text(v),
                ago: ago(s.at, now),
            })
        };
        let known = r.samples.last().and_then(&value);
        let curve = if known.is_some() {
            places(&r.samples, now).into_iter().map(|s| s.and_then(point)).collect()
        } else {
            Vec::new()
        };
        Tile {
            label: self.label,
            value: known.map_or_else(|| UNKNOWN.into(), |v| self.text(v)),
            unit: self.unit,
            small,
            curve,
        }
    }
}
fn kind(label: &'static str, unit: &'static str, max: f32) -> Kind {
    Kind {
        label,
        unit,
        max,
        one_digit: unit == "GB",
    }
}
/// `of 125 GB · 10.7 GB lookup table`. Sizes of files in the same unit as the memory.
fn of_total(total_mb: Option<u32>, file: Option<(u64, &str)>) -> String {
    let Some(total) = total_mb else { return String::new() };
    let part = file.map(|(bytes, name)| format!(" · {:.1} GB {name}", gb((bytes >> 20) as u32)));
    let total = gb(total);
    let total = if total < 100.0 { format!("{total:.1}") } else { whole(total) };
    format!("of {total} GB{}", part.unwrap_or_default())
}
/// The known parts, separated by a middot.
fn join(parts: [Option<String>; 2]) -> String {
    parts.into_iter().flatten().collect::<Vec<_>>().join(" · ")
}
fn known(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| text.to_owned())
}

impl MachineView {
    pub fn of(r: &Ready, now: Now) -> Self {
        Self {
            gpu: r.rental.gpu().name.clone(),
            back: "Back to speed",
            gpu_tiles: gpu_tiles(r, now),
            computer: "Host",
            computer_tiles: computer_tiles(r, now),
            rental: "Rental",
            facts: facts(r, now),
            log: "Log",
        }
    }
}
fn gpu_tiles(r: &Ready, now: Now) -> [Tile; 4] {
    let m = &r.machine;
    let limit = m.power_limit_w.map(|w| format!("Limit {} W", whole(w)));
    let mhz = |name: &str, v: Option<u32>| v.map(|v| format!("{name} {} MHz", count(v.into())));
    let clocks = join([mhz("Core", m.gpu_clock_mhz), mhz("Mem", m.memory_clock_mhz)]);
    let memory = of_total(
        m.gpu_memory_mb,
        Some((r.rental.ai().gpu_bytes_for_gpu(r.rental.gpu()), "model")),
    );
    [
        kind("Power", "W", 600.0).tile(r, now, |s| s.power_w, limit.unwrap_or_default()),
        kind("Temperature", "°C", 100.0).tile(r, now, |s| s.temperature_c, "Throttles at 90 °C".into()),
        kind("Load", "%", 100.0).tile(r, now, |s| s.gpu_load, clocks),
        kind("Memory", "GB", m.gpu_memory_mb.map_or(1.0, gb)).tile(r, now, |s| s.gpu_memory_mb.map(gb), memory),
    ]
}
fn computer_tiles(r: &Ready, now: Now) -> [Tile; 4] {
    let m = &r.machine;
    let cpu = join([known(&m.cpu), m.threads.map(|n| format!("{n} threads"))]);
    let table = r.rental.ai().table_bytes_for_gpu(r.rental.gpu());
    let table = m
        .memory_mb
        .is_some_and(|mb| table > 0 && mb >= TABLE_NEEDS_MB)
        .then_some((table, "lookup table"));
    let line = r.rental.offer.net_mbps.map(|n| {
        if n < 1000 {
            format!("{n} Mbps link")
        } else {
            format!("{:.1} Gbps link", n as f32 / 1000.0)
        }
    });
    [
        kind("CPU", "%", 100.0).tile(r, now, |s| s.cpu_load, cpu),
        kind("RAM", "GB", m.memory_mb.map_or(1.0, gb)).tile(r, now, |s| s.memory_mb.map(gb), of_total(m.memory_mb, table)),
        kind("Disk", "GB", m.disk_mb.map_or(1.0, gb)).tile(r, now, |s| s.disk_mb.map(gb), of_total(m.disk_mb, None)),
        kind("Network", "KB/s", 80.0).tile(r, now, |s| s.net_kb_s, line.unwrap_or_default()),
    ]
}
fn facts(r: &Ready, now: Now) -> Vec<(&'static str, Text)> {
    let offer = &r.rental.offer;
    let gpu = r.rental.gpu();
    let ai = r.rental.ai();
    let million = offer
        .usd_per_million_tokens(ai)
        .unwrap_or_else(|| Usd(offer.price.0 * 1_000_000 / (ai.facts().code_speed * 3600)));
    let driver = known(&r.machine.driver).unwrap_or_else(|| UNKNOWN.into());
    let idle = format!("After {} min", r.idle_minutes);
    let format = ai.quant_full(gpu).unwrap_or_else(|| ai.id());
    let mut rows = vec![
        ("GPU", gpu_vram(gpu).into()),
        ("Format", format.into()),
        ("Context", format!("{} tokens", count(r.rental.context().into())).into()),
        ("Provider", Text::default().provider(offer.provider())),
        ("Region", rented_place(&offer.place.label).into()),
        ("Started", now.day(r.rental.since).into()),
        ("Uptime", clock(r.rental.seconds(now.at)).into()),
        (
            "Idle stop",
            if offer.provider().stops_when_idle() {
                idle.into()
            } else {
                format!("{idle} (while awake)").into()
            },
        ),
        ("Per 1M tokens", format!("{} at coding speed", money(million)).into()),
        ("Driver", driver.into()),
    ];
    if r.vpn
        && let Some(port) = r.rental.vpn_port()
    {
        rows.push(("GPU VPN", Text::from("Active · ").id(Settings::vpn_socks5(port))));
    }
    rows.push(("Pod ID", Text::default().id(&r.rental.pod)));
    rows
}
/// The machine stands somewhere, so "any region" would be wrong.
pub(crate) fn rented_place(label: &str) -> &str {
    place(label, Provider::Lium)
}
/// One quiet line for the page of the speed.
pub(crate) fn short(r: &Ready) -> Vec<String> {
    let gpu = r.rental.gpu();
    let ai = r.rental.ai();
    let mut parts = vec![gpu_vram(gpu)];
    if let Some(quant) = ai.quant_short(gpu) {
        parts.push(quant.into());
    }
    parts.push(context_short(r.rental.context()));
    if let Some(s) = r.samples.last() {
        if let Some(w) = s.power_w {
            parts.push(format!("{} W", whole(w)));
        }
        if let Some(c) = s.temperature_c {
            parts.push(format!("{} °C", whole(c)));
        }
        if s.power_w.is_none()
            && s.temperature_c.is_none()
            && let Some(load) = s.gpu_load
        {
            parts.push(format!("GPU {}%", whole(load)));
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use icepick_model::Phase;

    fn ready(name: &str) -> Ready {
        let Phase::Ready(r) = scene(name).phase else {
            panic!("{name}")
        };
        r
    }
    fn tiles(r: &Ready) -> Vec<Tile> {
        let v = MachineView::of(r, now());
        v.gpu_tiles.into_iter().chain(v.computer_tiles).collect()
    }
    #[test]
    fn sizes_use_one_unit() {
        let all = tiles(&ready("ready"));
        assert_eq!(
            (all[3].value.as_str(), all[3].small.as_str()),
            ("26.8", "of 31.8 GB · 23.9 GB model")
        );
        assert_eq!(
            (all[5].value.as_str(), all[5].small.as_str()),
            ("19.6", "of 125 GB · 10.7 GB lookup table")
        );
    }
    #[test]
    fn a_small_machine_does_not_claim_the_table_in_memory() {
        let mut r = ready("ready");
        r.machine.memory_mb = Some(27_000);
        assert_eq!(tiles(&r)[5].small, "of 26.4 GB");
    }
    #[test]
    fn muse_is_on_the_card_and_has_no_table() {
        let r = ready("ready-muse");
        let all = tiles(&r);
        assert_eq!(all[3].small, "of 31.8 GB · 17.9 GB model");
        assert_eq!(all[5].small, "of 125 GB");
        let million = |r: &Ready| {
            facts(r, now())
                .into_iter()
                .find(|f| f.0 == "Per 1M tokens")
                .expect("it")
                .1
                .to_string()
        };
        assert_eq!(million(&r), "$0.34 at coding speed");
        assert_eq!(million(&ready("ready")), "$0.29 at coding speed");
        let muse_facts = facts(&r, now());
        assert_eq!(muse_facts[0], ("GPU", "RTX 5090 32 GB".into()));
        assert_eq!(muse_facts[1], ("Format", "NVFP4T".into()));
        assert_eq!(muse_facts[2], ("Context", "131,072 tokens".into()));
    }
    #[test]
    fn twenty_four_gb_cards_show_exact_q3_and_pictures_host_model_sizes() {
        let mut qwen = ready("ready");
        qwen.rental.offer.gpu = icepick_model::Gpu {
            name: "RTX PRO 4000".into(),
            vram_gb: 24,
            vram_mib: Some(24_467),
        };
        qwen.machine.gpu_memory_mb = Some(24_576);
        let qwen_tiles = tiles(&qwen);
        assert_eq!(qwen_tiles[3].small, "of 24.0 GB · 18.0 GB model");
        assert_eq!(qwen_tiles[5].small, "of 125 GB · 10.7 GB lookup table");

        let mut muse = ready("ready-muse");
        let gpu = icepick_model::Gpu {
            name: "RTX 4090".into(),
            vram_gb: 24,
            vram_mib: Some(24_564),
        };
        muse.rental.offer.gpu = gpu.clone();
        if let Some(limits) = &mut muse.rental.limits {
            limits.gpu = Some(gpu);
        }
        muse.machine.gpu_memory_mb = Some(24_576);
        let muse_tiles = tiles(&muse);
        assert_eq!(muse_tiles[3].small, "of 24.0 GB · 16.4 GB model");
        assert_eq!(muse_tiles[5].small, "of 125 GB");
    }
    #[test]
    fn values_that_nobody_reports_have_a_dash_and_no_curve() {
        let r = ready("ready-bare");
        let all = tiles(&r);
        let dashes: Vec<_> = all.iter().filter(|t| t.value == UNKNOWN).map(|t| t.label).collect();
        assert_eq!(dashes, ["Power", "Temperature", "CPU", "Disk", "Network"]);
        assert!(all.iter().all(|t| t.curve.is_empty() == (t.value == UNKNOWN)));
        assert_eq!(short(&r), ["RTX 5090 32 GB", "Q4", "65K", "GPU 96%"]);
    }
    #[test]
    fn curves_stay_inside_the_tile() {
        let mut r = ready("ready");
        let mut high = r.samples.last().cloned().expect("a sample");
        (high.power_w, high.net_kb_s) = (Some(900.0), Some(4000.0));
        r.samples.push(high);
        for t in tiles(&r) {
            assert_eq!(t.curve.len(), 60);
            assert!(
                t.curve.iter().flatten().all(|p| (0.0..=1.0).contains(&p.height)),
                "{}",
                t.label
            );
        }
        assert_eq!(tiles(&r)[7].value, "4,000");
    }
    #[test]
    fn clocks_can_be_half_known() {
        let mut r = ready("ready");
        r.machine.gpu_clock_mhz = None;
        assert_eq!(tiles(&r)[2].small, "Mem 13,801 MHz");
    }
    #[test]
    fn vpn_view_reflects_live_status_and_next_start_note() {
        let off = scene("ready");
        let Phase::Ready(r) = &off.phase else { panic!("ready") };
        assert_eq!(VpnView::of(r, &off.settings), None);

        let next = scene("ready-vpn-next");
        let Phase::Ready(r) = &next.phase else {
            panic!("ready-vpn-next")
        };
        assert_eq!(
            VpnView::of(r, &next.settings),
            Some(VpnView::NextStart("GPU VPN · On at next start"))
        );

        let active = scene("ready-vpn");
        let Phase::Ready(r) = &active.phase else { panic!("ready-vpn") };
        let Some(VpnView::Active {
            title,
            status,
            socks5,
            http,
            http_note,
            copy_proxy,
            use_in_apps,
        }) = VpnView::of(r, &active.settings)
        else {
            panic!("expected active vpn view");
        };
        assert_eq!(
            (title, status.as_str(), copy_proxy, use_in_apps),
            ("GPU VPN", "Active · South Korea", "Copy proxy", "Use in apps")
        );
        let port = icepick_model::EDITION.vpn_port;
        assert_eq!(socks5, format!("socks5h://127.0.0.1:{port}"));
        assert_eq!(http, format!("http://127.0.0.1:{port}"));
        assert_eq!(http_note, format!("HTTP http://127.0.0.1:{port} (same port)"));
    }
}
