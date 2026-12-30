//! Modal sheet explaining how to route other apps through the active GPU VPN exit proxy.
use crate::format::place;
use icepick_model::{Provider, Ready, Settings};

pub const TRAFFIC_FEES: &str = "Provider traffic fees are outside spending limits";

/// One copyable proxy configuration row inside [`VpnSheetView`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VpnCopyRow {
    pub id: &'static str,
    pub label: &'static str,
    pub apps: &'static str,
    pub value: String,
    pub copy_name: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VpnSheetView {
    pub title: &'static str,
    pub status: String,
    pub endpoint_note: String,
    pub rows: [VpnCopyRow; 5],
    pub setup_title: &'static str,
    pub setup_line: String,
    pub caveats: [&'static str; 2],
    pub close: &'static str,
}

impl VpnSheetView {
    /// Returns the sheet model only when the running GPU has an active forwarded VPN proxy.
    pub fn of(r: &Ready) -> Option<Self> {
        if !r.vpn {
            return None;
        }
        let port = r.rental.vpn_port()?;
        let location = place(&r.rental.offer.place.label, Provider::Lium);
        let status = if r.rental.offer.place.label.trim().is_empty() {
            "Active".into()
        } else {
            format!("Active · {location}")
        };
        let host_port = format!("127.0.0.1:{port}");
        let socks5 = Settings::vpn_socks5(port);
        let http = Settings::vpn_http(port);
        let env_cmd = format!("export ALL_PROXY={socks5} HTTP_PROXY={http} HTTPS_PROXY={http}");
        let verify_cmd = format!("curl --proxy {socks5} https://api.ipify.org");
        Some(Self {
            title: "Use GPU VPN in other apps",
            status,
            endpoint_note: format!("{host_port} · SOCKS5 (remote DNS) & HTTP/HTTPS · no password"),
            rows: [
                VpnCopyRow {
                    id: "vpn-sheet-socks5",
                    label: "SOCKS5 URL",
                    apps: "Firefox, Telegram, SwitchyOmega / FoxyProxy, Proxifier, Clash",
                    value: socks5,
                    copy_name: "Copy SOCKS5 URL",
                },
                VpnCopyRow {
                    id: "vpn-sheet-http",
                    label: "HTTP proxy URL",
                    apps: "Chrome, Electron apps, macOS / Windows System Proxy",
                    value: http,
                    copy_name: "Copy HTTP proxy URL",
                },
                VpnCopyRow {
                    id: "vpn-sheet-host",
                    label: "Host & port",
                    apps: "Apps with separate Host and Port fields",
                    value: host_port,
                    copy_name: "Copy Host & port",
                },
                VpnCopyRow {
                    id: "vpn-sheet-env",
                    label: "Shell export",
                    apps: "Terminals, curl, git, scripts",
                    value: env_cmd,
                    copy_name: "Copy Shell export",
                },
                VpnCopyRow {
                    id: "vpn-sheet-verify",
                    label: "Verify exit IP",
                    apps: "Check the GPU exit IP from a terminal",
                    value: verify_cmd,
                    copy_name: "Copy Verify exit IP",
                },
            ],
            setup_title: "Browsers, Telegram & System Proxy",
            setup_line: format!(
                "Choose SOCKS5 or HTTP proxy, set host 127.0.0.1 and port {port}. Leave username and password blank; enable \"Proxy DNS\" if shown."
            ),
            caveats: [
                "127.0.0.1 only. The GPU blocks private, LAN and cloud metadata addresses.",
                "VPN stops with the GPU. Traffic does not extend the idle limit.",
            ],
            close: "Close",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::scene;
    use icepick_model::Phase;

    #[test]
    fn vpn_sheet_view_requires_active_vpn_and_formats_all_rows() {
        let Phase::Ready(off) = scene("ready").phase else {
            panic!("ready")
        };
        assert_eq!(VpnSheetView::of(&off), None);

        let Phase::Ready(next) = scene("ready-vpn-next").phase else {
            panic!("ready-vpn-next")
        };
        assert_eq!(VpnSheetView::of(&next), None);

        let Phase::Ready(active) = scene("ready-vpn").phase else {
            panic!("ready-vpn")
        };
        let sheet = VpnSheetView::of(&active).expect("active vpn sheet");
        let port = icepick_model::EDITION.vpn_port;
        assert_eq!(sheet.title, "Use GPU VPN in other apps");
        assert_eq!(sheet.status, "Active · South Korea");
        assert_eq!(
            sheet.endpoint_note,
            format!("127.0.0.1:{port} · SOCKS5 (remote DNS) & HTTP/HTTPS · no password")
        );
        assert_eq!(sheet.rows[0].value, format!("socks5h://127.0.0.1:{port}"));
        assert_eq!(sheet.rows[1].value, format!("http://127.0.0.1:{port}"));
        assert_eq!(sheet.rows[2].value, format!("127.0.0.1:{port}"));
        assert_eq!(
            sheet.rows[3].value,
            format!(
                "export ALL_PROXY=socks5h://127.0.0.1:{port} HTTP_PROXY=http://127.0.0.1:{port} HTTPS_PROXY=http://127.0.0.1:{port}"
            )
        );
        assert_eq!(
            sheet.rows[4].value,
            format!("curl --proxy socks5h://127.0.0.1:{port} https://api.ipify.org")
        );
        assert!(sheet.setup_line.contains(&format!("port {port}")));
        assert!(sheet.setup_line.contains("Proxy DNS"));
        assert!(sheet.caveats[0].contains("127.0.0.1 only"));
        assert!(sheet.caveats[1].contains("idle limit"));
        assert!(TRAFFIC_FEES.contains("spending limits"));
    }
}
