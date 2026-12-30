//! The state of the session, as text and as JSON. The JSON is a promise to scripts and agents: only add to it.
use crate::{Said, args::offer_id, up::step_line};
use icepick_model::{API_MODEL, EDITION, Machine, Offer, Phase, Rental, Settings, Snapshot, Starting, Time};
use icepick_view::{Doubt, FailedView, Now, RailView, StepsView, format, other_gpus, settings::PICKED};
use serde::Serialize;
use serde_json::json;

#[derive(Serialize)]
struct Status<'a> {
    /// checking, setup, off, starting, on, stopping or failed
    state: &'static str,
    may_cost_money: bool,
    /// Only while it is so: the GPU is on, and the model cannot be asked for some seconds.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    engine_restarting: bool,
    message: &'a str,
    /// The one that is rented, or that a start is about to rent.
    gpu: Option<Gpu<'a>>,
    /// More GPUs of Icepick at the connected providers. They cost money too.
    other_gpus: Vec<Gpu<'a>>,
    /// Providers that did not say whether a GPU is on. Until they do, nothing can be started.
    not_answered: Vec<&'static str>,
    starting: Option<Start>,
    /// Only while the GPU is on.
    api: Option<Api>,
    vpn: VpnStatus,
    stops: Option<Stops>,
    last_session: Option<LastSession>,
}
#[derive(Serialize)]
struct Gpu<'a> {
    name: &'a str,
    vram_gb: u32,
    host_ram_gb: Option<u32>,
    offer: String,
    provider: &'static str,
    place: &'a str,
    price_per_hour: f64,
    /// The id at the provider, once there is one.
    pod: Option<&'a str>,
    since: Option<Time>,
    spent: f64,
}
#[derive(Serialize)]
struct Start {
    step: &'static str,
    seconds: i64,
    /// It never answered yet, or stopped answering.
    silent: bool,
    note: String,
}
#[derive(Serialize)]
struct Api {
    address: String,
    /// For the requests: always the same one.
    model: &'static str,
    /// The model that it is now, as in `icepick up --model`, and its name for people.
    runs: &'static str,
    /// The pod catalog ID selected for this GPU (e.g. `qwen4-q4` or `qwen4-q3`).
    catalog_id: &'static str,
    name: &'static str,
    context: u32,
    reasoning: &'static str,
}
#[derive(Serialize)]
struct VpnStatus {
    active: bool,
    configured: bool,
    port: Option<u16>,
    socks5: Option<String>,
    http: Option<String>,
}
#[derive(Serialize)]
struct Stops {
    after_idle_minutes: u32,
    /// Nobody has asked the model since then. `None`: it works now.
    idle_since: Option<Time>,
    at_the_latest: Time,
}
#[derive(Serialize)]
struct LastSession {
    provider: &'static str,
    spent: f64,
    seconds: i64,
    ended: Time,
    /// Nobody saw the end, so this is the most that it can have cost.
    at_most: bool,
}

pub(crate) fn status(s: &Snapshot, now: Now) -> Said {
    let text = text(s, now);
    let json = json!(Status {
        state: state(&s.phase),
        may_cost_money: s.may_cost(),
        engine_restarting: matches!(&s.phase, Phase::Ready(r) if r.restarting),
        message: &text,
        gpu: gpu(&s.phase, now),
        other_gpus: s.others.iter().map(|r| gpu_of(&r.offer, Some(r), None, now)).collect(),
        not_answered: s.unsure.iter().map(|u| u.provider.key()).collect(),
        starting: match &s.phase {
            Phase::Starting(x) => Some(start(x, now)),
            _ => None,
        },
        api: match &s.phase {
            Phase::Ready(r) => Some(Api {
                address: s.settings.address(),
                model: API_MODEL,
                runs: s.ai().id(),
                catalog_id: s.ai().catalog_id_for_gpu(r.rental.gpu()).unwrap_or_else(|| s.ai().id()),
                name: s.ai().name(),
                context: s.context(),
                reasoning: s.effort().as_str(),
            }),
            _ => None,
        },
        vpn: vpn_status(s),
        stops: match &s.phase {
            Phase::Ready(r) => Some(Stops {
                after_idle_minutes: r.idle_minutes,
                idle_since: r.idle_since,
                at_the_latest: r.ends,
            }),
            _ => None,
        },
        last_session: match &s.phase {
            Phase::Off { last: Some(last) } => Some(LastSession {
                provider: last.provider.key(),
                spent: last.spent.dollars(),
                seconds: last.seconds,
                ended: last.ended,
                at_most: last.at_most,
            }),
            _ => None,
        },
    });
    Said { text, json }
}
fn vpn_status(s: &Snapshot) -> VpnStatus {
    let active_port = match &s.phase {
        Phase::Ready(r) if r.vpn => r.rental.vpn_port(),
        _ => None,
    };
    VpnStatus {
        active: active_port.is_some(),
        configured: s.settings.vpn,
        port: active_port,
        socks5: active_port.map(Settings::vpn_socks5),
        http: active_port.map(Settings::vpn_http),
    }
}
fn state(phase: &Phase) -> &'static str {
    match phase {
        Phase::Checking { .. } => "checking",
        Phase::Setup => "setup",
        Phase::Off { .. } => "off",
        Phase::Starting(_) => "starting",
        Phase::Ready(_) => "on",
        Phase::Stopping(_) => "stopping",
        Phase::Failed(_) => "failed",
    }
}
fn gpu_hw_numbers(offer: &Offer, rental: Option<&Rental>, machine: Option<&Machine>) -> (u32, Option<u32>) {
    let gpu = rental.map_or(&offer.gpu, Rental::gpu);
    let vram_gb = if gpu.vram_gb > 0 {
        gpu.vram_gb
    } else {
        machine
            .and_then(|m| m.gpu_memory_mb)
            .map_or(0, |mb| (f64::from(mb) / 1024.0).round() as u32)
    };
    let host_ram_gb = offer
        .host_ram_gb
        .or_else(|| machine.and_then(|m| m.memory_mb).map(|mb| mb / 1024));
    (vram_gb, host_ram_gb)
}
fn gpu_hw_label(vram_gb: u32, host_ram_gb: Option<u32>) -> String {
    match (vram_gb > 0, host_ram_gb) {
        (true, Some(ram)) => format!(" ({vram_gb} GB VRAM, {ram} GB RAM)"),
        (true, None) => format!(" ({vram_gb} GB VRAM)"),
        (false, Some(ram)) => format!(" ({ram} GB RAM)"),
        (false, None) => String::new(),
    }
}
fn gpu(phase: &Phase, now: Now) -> Option<Gpu<'_>> {
    let rental = phase.rental();
    let machine = match phase {
        Phase::Ready(r) => Some(&r.machine),
        _ => None,
    };
    let offer = match phase {
        Phase::Starting(x) => &x.offer,
        _ => &rental?.offer,
    };
    Some(gpu_of(offer, rental, machine, now))
}
fn gpu_of<'a>(offer: &'a Offer, rental: Option<&'a Rental>, machine: Option<&Machine>, now: Now) -> Gpu<'a> {
    let (vram_gb, host_ram_gb) = gpu_hw_numbers(offer, rental, machine);
    let name = rental.map_or(offer.gpu.name.as_str(), |r| r.gpu().name.as_str());
    Gpu {
        name,
        vram_gb,
        host_ram_gb,
        offer: offer_id(&offer.id),
        provider: offer.provider().key(),
        place: &offer.place.label,
        price_per_hour: offer.price.dollars(),
        pod: rental.map(|r| r.pod.as_str()).filter(|pod| !pod.is_empty()),
        since: rental.map(|r| r.since),
        spent: rental.map_or(0.0, |r| r.spent(now.at).dollars()),
    }
}
fn start(x: &Starting, now: Now) -> Start {
    Start {
        step: x.step.label(),
        seconds: now.since(x.since),
        silent: x.silent,
        note: StepsView::of(x, now).note,
    }
}

/// The left column of the window in a few lines.
fn text(s: &Snapshot, now: Now) -> String {
    let rail = RailView::of(s, None, now);
    let money = rail.money.as_ref().map(|m| format!("{} {}, {}", m.big, m.label, m.line));
    let money = money.unwrap_or_default();
    let lines = match &s.phase {
        Phase::Checking { known, .. } => {
            let known = known.as_ref().map(|_| money);
            let state = [format!("{}: {}", rail.word, rail.place), rail.end.text.to_string()];
            state.into_iter().chain(known).collect()
        }
        Phase::Setup => vec![
            format!("{}: no provider connected", rail.word),
            format!("Connect one: {} connect lium (or vast, runpod)", EDITION.id),
        ],
        Phase::Off { last } => {
            let last = last.as_ref().map(|last| {
                let most = if last.at_most { "at most " } else { "" };
                let time = format::clock(last.seconds);
                format!(
                    "Last session: {most}{} for {time} on {}",
                    format::money(last.spent),
                    last.provider
                )
            });
            let state = Doubt::of(s).map_or_else(|| "nothing costs money".into(), |doubt| doubt.sentence());
            [format!("{}: {state}", rail.word)].into_iter().chain(last).collect()
        }
        Phase::Starting(x) => {
            let steps = StepsView::of(x, now);
            let (vram, ram) = gpu_hw_numbers(&x.offer, x.rental.as_ref(), None);
            let place = format!("{}: {}{}", rail.word, rail.place, gpu_hw_label(vram, ram));
            [place, step_line(&steps.steps, &steps.timer), steps.note, money]
                .into_iter()
                .filter(|l| !l.is_empty())
                .collect()
        }
        Phase::Ready(r) => {
            let restarting = r
                .restarting
                .then(|| "The engine is restarting. Try again in a few seconds.".into());
            let vpn_line = if r.vpn
                && let Some(port) = r.rental.vpn_port()
            {
                Some(format!(
                    "GPU VPN: active ({}, {})",
                    Settings::vpn_socks5(port),
                    Settings::vpn_http(port)
                ))
            } else if s.settings.vpn {
                Some("GPU VPN: activates on next start".into())
            } else {
                None
            };
            let catalog = s.ai().catalog_id_for_gpu(r.rental.gpu()).unwrap_or_else(|| s.ai().id());
            let on = [
                money,
                format!("{}. {}", rail.end.text, rail.end.more),
                format!(
                    "{}, model {API_MODEL}: routes to {PICKED} (currently {catalog} with {} context), reasoning: {}",
                    s.settings.address(),
                    format::count(s.context().into()),
                    s.effort().as_str()
                ),
            ];
            let (vram, ram) = gpu_hw_numbers(&r.rental.offer, Some(&r.rental), Some(&r.machine));
            let first = format!("{}: {}{}", rail.word, rail.place, gpu_hw_label(vram, ram));
            [first].into_iter().chain(restarting).chain(on).chain(vpn_line).collect()
        }
        Phase::Stopping(_) => vec![format!("{}: {}", rail.word, rail.place), money, rail.end.text.to_string()],
        Phase::Failed(f) => {
            let view = FailedView::of(f, s, now);
            let money = f.rental.as_ref().map(|_| money);
            [
                format!("{}: {}", rail.word, rail.place),
                format!("{}. {}", view.title, view.text).trim_end().into(),
            ]
            .into_iter()
            .chain(money)
            .collect()
        }
    };
    let other = other_gpus(s).filter(|_| s.phase.paying()).map(|other| format!("{other}."));
    lines.into_iter().chain(other).collect::<Vec<_>>().join("\n")
}
