//! How tools on this computer reach the GPU: the circuit from the GPU to the workstation, OpenCode, the local API and the VPN.
use crate::{
    MachineView, Now, Tone,
    dashboard::Shown,
    machine::rented_place,
    market::Target,
    rail::may_be_off,
    sidebar,
    speed::{Actions, address},
};
use icepick_model::{Failure, OfferId, Phase, Rental, Settings, Snapshot, Starting};

/// How the picture of the circuit looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CircuitState {
    Off,
    Starting,
    /// The tunnel is open, without the VPN.
    Ssh,
    Vpn,
    /// A GPU may cost money, and nothing reaches it.
    Lost,
    Stopping,
}
impl CircuitState {
    fn of(phase: &Phase) -> Self {
        match phase {
            Phase::Checking { .. } | Phase::Setup | Phase::Off { .. } => Self::Off,
            Phase::Starting(_) => Self::Starting,
            Phase::Ready(r) if r.vpn && r.rental.vpn_port().is_some() => Self::Vpn,
            Phase::Ready(_) => Self::Ssh,
            Phase::Stopping(_) => Self::Stopping,
            Phase::Failed(f) if f.rental.is_none() => Self::Off,
            Phase::Failed(_) => Self::Lost,
        }
    }
    fn live(self) -> bool {
        matches!(self, Self::Ssh | Self::Vpn)
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CircuitNode {
    pub title: String,
    pub detail: String,
    pub tone: Tone,
}
fn node(title: impl Into<String>, detail: impl Into<String>, tone: Tone) -> CircuitNode {
    CircuitNode {
        title: title.into(),
        detail: detail.into(),
        tone,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ConnectView {
    pub badge: &'static str,
    pub badge_tone: Tone,
    pub circuit: CircuitState,
    pub gpu_node: CircuitNode,
    pub tunnel_node: CircuitNode,
    pub workstation_node: CircuitNode,
    pub opencode_status: &'static str,
    pub opencode_actions: Actions,
    pub opencode_can_launch: bool,
    pub api_endpoint: String,
    /// The key itself comes from the backend when somebody wants to see or copy it.
    pub api_key_masked: &'static str,
    pub api_status: &'static str,
    pub api_listening: bool,
    /// The switch: on while the VPN runs, otherwise what the next start does.
    pub vpn_enabled: bool,
    /// Only while no GPU is on: the VPN of a rental is fixed at its start.
    pub vpn_can_toggle: bool,
    pub vpn_toggle_settings: Settings,
    pub vpn_label: String,
    pub vpn_note: Option<&'static str>,
    pub vpn_tone: Tone,
    /// The address that apps use, also before the VPN is on.
    pub vpn_endpoint: String,
    /// The proxy answers at this address now.
    pub vpn_can_copy: bool,
    /// The sheet for other apps has something to show, see [`crate::VpnSheetView`].
    pub vpn_use_in_apps: bool,
    pub machine: Option<MachineView>,
}
impl ConnectView {
    /// `pick` is the offer that the user chose in the market, `None` leaves it to the best pick.
    pub fn of(s: &Snapshot, pick: Option<&OfferId>, now: Now) -> Self {
        let set = &s.settings;
        let (badge, badge_tone) = sidebar::state(s, now);
        let circuit = CircuitState::of(&s.phase);
        let (live, vpn) = (circuit.live(), circuit == CircuitState::Vpn);
        let (vpn_label, vpn_tone) = vpn_state(s, circuit);
        let vpn_port = s.phase.rental().and_then(Rental::vpn_port).unwrap_or(set.vpn_port);
        Self {
            badge,
            badge_tone,
            circuit,
            gpu_node: gpu_node(s, pick, circuit),
            tunnel_node: match circuit {
                CircuitState::Off => node("Tunnel", "Off", Tone::Plain),
                CircuitState::Starting => node("Tunnel", "Starting", Tone::Amber),
                CircuitState::Ssh => node("Tunnel", "SSH", Tone::Ice),
                CircuitState::Vpn => node("GPU VPN", "Connected", Tone::Ice),
                CircuitState::Lost => node("Tunnel", "Lost link", Tone::Red),
                CircuitState::Stopping => node("Tunnel", "Closing", Tone::Amber),
            },
            workstation_node: match circuit {
                CircuitState::Ssh | CircuitState::Vpn => node("Workstation", "Local API", Tone::Ice),
                CircuitState::Lost => node("Workstation", "Local only", Tone::Ice),
                _ => node("Workstation", "Idle", Tone::Plain),
            },
            opencode_status: match (live, set.opencode_default) {
                (false, _) => "Standby",
                (true, true) => "Default model while running",
                (true, false) => "Manual",
            },
            opencode_actions: Actions::redesigned(live),
            opencode_can_launch: live,
            api_endpoint: address(s).shown,
            api_key_masked: "••••••••••••••••",
            api_status: if live { "Listening" } else { "Standby" },
            api_listening: live,
            vpn_enabled: if live { vpn } else { set.vpn },
            vpn_can_toggle: match &s.phase {
                Phase::Setup | Phase::Off { .. } => true,
                Phase::Failed(f) => f.rental.is_none(),
                _ => false,
            },
            vpn_toggle_settings: Settings {
                vpn: !set.vpn,
                ..set.clone()
            },
            vpn_label,
            vpn_note: match (circuit, set.vpn) {
                (CircuitState::Vpn, false) => Some("Off at next start"),
                (CircuitState::Ssh, true) => Some("On at next start"),
                (CircuitState::Vpn | CircuitState::Ssh, _) => Some("Fixed until this GPU stops"),
                _ => None,
            },
            vpn_tone,
            vpn_endpoint: format!("127.0.0.1:{vpn_port}"),
            vpn_can_copy: vpn,
            vpn_use_in_apps: vpn,
            machine: match &s.phase {
                Phase::Ready(r) => Some(MachineView::of(r, now)),
                _ => None,
            },
        }
    }
}
fn gpu_node(s: &Snapshot, pick: Option<&OfferId>, circuit: CircuitState) -> CircuitNode {
    let target = Target::of(s, pick);
    let shown = Shown::of(s, &target);
    let name = shown.as_ref().map_or("GPU", |x| x.gpu.name.as_str());
    let place = shown.as_ref().map_or("", |x| rented_place(&x.offer.place.label));
    const UNKNOWN: &str = "GPU · Unknown";
    match (circuit, &s.phase) {
        (_, Phase::Checking { known: Some(_), .. }) => node(name, "Checking…", Tone::Amber),
        (_, Phase::Checking { .. }) => node("GPU", "Checking…", Tone::Plain),
        // Somebody did not say what is on, so "Off" would be a guess.
        (CircuitState::Off, _) if s.may_cost() => node(UNKNOWN, "May be running", Tone::Amber),
        (CircuitState::Off, _) => node(name, "Off", Tone::Plain),
        (_, Phase::Failed(f)) if f.why == Failure::Lost || may_be_off(&f.why) => node(UNKNOWN, place, Tone::Red),
        (CircuitState::Lost, _) => node(name, place, Tone::Red),
        _ => node(name, place, Tone::Ice),
    }
}
/// The VPN in one or two words. While it runs, that is where its traffic comes out.
fn vpn_state(s: &Snapshot, circuit: CircuitState) -> (String, Tone) {
    let starts = |x: &Starting| match x.rental.as_ref().and_then(|r| r.limits.as_ref()) {
        Some(limits) => limits.vpn_port.is_some(),
        None => s.settings.vpn,
    };
    let (label, tone) = match (circuit, &s.phase) {
        (CircuitState::Vpn, Phase::Ready(r)) => {
            let place = r.rental.offer.place.label.trim();
            return (
                if place.is_empty() {
                    "Connected".into()
                } else {
                    format!("Connected · {place}")
                },
                Tone::Mint,
            );
        }
        (CircuitState::Ssh, _) => ("Off", Tone::Plain),
        (CircuitState::Lost, _) => ("Offline", Tone::Red),
        (CircuitState::Stopping, _) => ("Offline", Tone::Plain),
        (_, Phase::Starting(x)) if starts(x) => ("Starting", Tone::Amber),
        _ if s.settings.vpn => ("On at next start", Tone::Plain),
        _ => ("Off", Tone::Plain),
    };
    (label.into(), tone)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        VpnSheetView,
        testing::{now, scene},
    };
    use icepick_fakes::scenes;
    use icepick_model::EDITION;

    fn connect(s: &Snapshot) -> ConnectView {
        ConnectView::of(s, None, now())
    }
    fn say(n: &CircuitNode) -> (&str, &str, Tone) {
        (&n.title, &n.detail, n.tone)
    }
    #[test]
    fn everything_waits_while_the_gpu_is_off() {
        let v = connect(&scene("off"));
        assert_eq!((v.badge, v.badge_tone, v.circuit), ("Off", Tone::Plain, CircuitState::Off));
        assert_eq!(say(&v.gpu_node), ("RTX 5090", "Off", Tone::Plain));
        assert_eq!(say(&v.tunnel_node), ("Tunnel", "Off", Tone::Plain));
        assert_eq!(say(&v.workstation_node), ("Workstation", "Idle", Tone::Plain));
        assert_eq!((v.opencode_status, v.opencode_can_launch), ("Standby", false));
        assert_eq!((v.api_status, v.api_listening), ("Standby", false));
        assert_eq!(v.api_endpoint, format!("http://127.0.0.1:{}/v1", EDITION.port));
        assert_eq!((v.vpn_label.as_str(), v.vpn_enabled, v.vpn_can_toggle), ("Off", false, true));
        assert_eq!(v.machine, None);
        let on = Snapshot {
            settings: v.vpn_toggle_settings,
            ..scene("off")
        };
        let v = connect(&on);
        assert_eq!((v.vpn_label.as_str(), v.vpn_enabled), ("On at next start", true));
        assert_eq!(v.vpn_toggle_settings, scene("off").settings, "there and back");
    }
    #[test]
    fn a_start_is_under_way() {
        let mut s = scene("starting-download");
        s.settings.vpn = true;
        let v = connect(&s);
        assert_eq!((v.badge, v.circuit), ("Starting", CircuitState::Starting));
        assert_eq!(say(&v.gpu_node), ("RTX 5090", "South Korea", Tone::Ice));
        assert_eq!(say(&v.tunnel_node), ("Tunnel", "Starting", Tone::Amber));
        assert_eq!((v.vpn_label.as_str(), v.vpn_can_toggle), ("Starting", false));
        assert!(!v.api_listening && !v.opencode_can_launch && !v.vpn_can_copy);
    }
    #[test]
    fn a_running_gpu_has_a_tunnel_and_only_then_the_vpn() {
        let ssh = connect(&scene("ready"));
        assert_eq!(
            (ssh.badge, ssh.badge_tone, ssh.circuit),
            ("Live", Tone::Mint, CircuitState::Ssh)
        );
        assert_eq!(say(&ssh.tunnel_node), ("Tunnel", "SSH", Tone::Ice));
        assert_eq!(say(&ssh.workstation_node), ("Workstation", "Local API", Tone::Ice));
        assert_eq!((ssh.api_status, ssh.opencode_status), ("Listening", "Manual"));
        assert_eq!((ssh.vpn_label.as_str(), ssh.vpn_enabled), ("Off", false));
        assert_eq!(ssh.vpn_note, Some("Fixed until this GPU stops"));
        assert!(!ssh.vpn_can_copy && !ssh.vpn_use_in_apps && ssh.opencode_can_launch);
        assert_eq!(ssh.machine.expect("the machine").gpu, "RTX 5090");

        let mut s = scene("ready-vpn");
        assert_eq!(connect(&s).vpn_note, Some("Fixed until this GPU stops"));
        // The switch in the settings counts for the next start, the port in the settings too.
        (s.settings.vpn, s.settings.vpn_port, s.settings.opencode_default) = (false, 12_345, true);
        let vpn = connect(&s);
        assert_eq!(vpn.circuit, CircuitState::Vpn);
        assert_eq!(vpn.vpn_note, Some("Off at next start"));
        assert_eq!(say(&vpn.tunnel_node), ("GPU VPN", "Connected", Tone::Ice));
        assert_eq!(
            (vpn.vpn_label.as_str(), vpn.vpn_tone, vpn.vpn_enabled),
            ("Connected · South Korea", Tone::Mint, true)
        );
        assert_eq!(vpn.vpn_endpoint, format!("127.0.0.1:{}", EDITION.vpn_port));
        assert!(vpn.vpn_can_copy && vpn.vpn_use_in_apps && !vpn.vpn_can_toggle);
        assert_eq!(vpn.opencode_status, "Default model while running");

        let next = connect(&scene("ready-vpn-next"));
        assert_eq!(
            (next.circuit, next.vpn_label.as_str(), next.vpn_note, next.vpn_enabled),
            (CircuitState::Ssh, "Off", Some("On at next start"), false)
        );
    }
    #[test]
    fn a_gpu_that_nobody_reaches_is_not_called_off() {
        let v = connect(&scene("failed-lost"));
        assert_eq!(
            (v.badge, v.badge_tone, v.circuit),
            ("Action needed", Tone::Red, CircuitState::Lost)
        );
        assert_eq!(say(&v.gpu_node), ("GPU · Unknown", "South Korea", Tone::Red));
        assert_eq!(say(&v.tunnel_node), ("Tunnel", "Lost link", Tone::Red));
        assert_eq!((v.vpn_label.as_str(), v.vpn_tone), ("Offline", Tone::Red));
        assert!(!v.api_listening && !v.vpn_can_toggle);
        assert_eq!(
            say(&connect(&scene("failed-leftover")).gpu_node).0,
            "RTX 5090",
            "this one is on"
        );
        assert_eq!(
            say(&connect(&scene("off-unsure")).gpu_node),
            ("GPU · Unknown", "May be running", Tone::Amber)
        );
        assert_eq!(connect(&scene("failed-gone")).circuit, CircuitState::Off, "nothing is rented");
    }
    #[test]
    fn a_stop_closes_the_tunnel() {
        let v = connect(&scene("stopping"));
        assert_eq!((v.badge, v.circuit), ("Stopping", CircuitState::Stopping));
        assert_eq!(say(&v.tunnel_node), ("Tunnel", "Closing", Tone::Amber));
        assert_eq!((v.vpn_label.as_str(), v.api_status), ("Offline", "Standby"));
    }
    #[test]
    fn the_address_is_always_real_and_the_switch_is_locked_while_a_gpu_is_on() {
        for scene in scenes::all() {
            let (s, name) = (&scene.snapshot, scene.name);
            let v = connect(s);
            assert_eq!(v.vpn_endpoint, format!("127.0.0.1:{}", EDITION.vpn_port), "{name}");
            let free = matches!(s.phase, Phase::Setup | Phase::Off { .. } | Phase::Failed(_)) && !s.phase.paying();
            assert_eq!(v.vpn_can_toggle, free, "{name}");
            let sheet = matches!(&s.phase, Phase::Ready(r) if VpnSheetView::of(r).is_some());
            assert_eq!((v.vpn_can_copy, v.vpn_use_in_apps), (sheet, sheet), "{name}");
            assert_eq!(v.machine.is_some(), v.api_listening, "{name}");
        }
        let mut s = scene("off");
        s.settings.vpn_port = 12_345;
        assert_eq!(connect(&s).vpn_endpoint, "127.0.0.1:12345");
    }
}
