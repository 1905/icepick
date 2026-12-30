use clap::{Args as ClapArgs, Parser, Subcommand};
use icepick_model::{Ai, Cloud, EDITION, Effort, GpuPreference, OfferId, Period, Provider, Usd, this_build};
use icepick_view::{Now, version_line};
use std::sync::LazyLock;

/// Rent a private GPU, run an uncensored model on it, and use it from this computer
#[derive(Debug, Parser)]
#[command(name = EDITION.id, version = version(), after_help = EXIT_CODES)]
pub struct Args {
    /// Print the result as JSON
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub(crate) command: Command,
}
impl Args {
    /// How the window calls this program while it runs.
    pub fn name(&self) -> String {
        let word = match self.command {
            Command::Serve { .. } => " serve",
            Command::Mcp => " mcp",
            Command::Up { .. } => " up",
            _ => "",
        };
        format!("{}{word}", EDITION.id)
    }
}
const EXIT_CODES: &str = "Exit codes: 0 ok, 1 failed, 2 usage error, 3 GPU may still cost money";

/// Without the name: `clap` puts it before. It keeps the text as long as the program runs.
fn version() -> &'static str {
    static LINE: LazyLock<String> = LazyLock::new(|| version_line(&this_build!(), Now::here()));
    LINE.trim_start_matches(EDITION.name).trim_start()
}

#[derive(Debug, PartialEq, Subcommand)]
pub(crate) enum Command {
    /// Show GPU status, cost, and auto-stop time
    Status,
    /// Show spending, tokens, and spending limits
    #[command(visible_alias = "usage")]
    Stats {
        /// today, 7d, 30d, or all
        #[arg(long, value_name = "PERIOD", value_parser = period, default_value = Period::default().as_str())]
        period: Period,
    },
    /// List providers, balances, caps, and payment methods
    Providers,
    /// List available GPUs and prices
    Offers {
        /// Filter by GPU family or VRAM tier (any, 5090, pro-4500, pro-4000, pro-5000, 3090, 3090-ti, a5000, 4090, a6000, a40, 32gb, or 24gb)
        #[arg(long, value_name = "GPU", value_parser = gpu)]
        gpu: Option<GpuPreference>,
    },
    #[command(about = up_words())]
    Up {
        /// Skip confirmation and rent at current price
        #[arg(long)]
        yes: bool,
        #[arg(long, value_name = "ID", value_parser = offer, help = offer_words())]
        offer: Option<OfferId>,
        /// GPU family or VRAM tier for this start (any, 5090, pro-4500, pro-4000, pro-5000, 3090, 3090-ti, a5000, 4090, a6000, a40, 32gb, or 24gb; leaves saved setting unchanged)
        #[arg(long, value_name = "GPU", value_parser = gpu, conflicts_with = "offer")]
        gpu: Option<GpuPreference>,
        /// Model for this start (defaults to your saved setting)
        #[arg(long, value_name = "MODEL", value_parser = model, help = model_help())]
        model: Option<Ai>,
        /// Default reasoning effort (off, low, medium, high, or xhigh)
        #[arg(long, value_name = "LEVEL", value_parser = effort, help = effort_help())]
        effort: Option<Effort>,
        /// Enable GPU VPN exit proxy for this start (leaves saved setting unchanged)
        #[arg(long, conflicts_with = "no_vpn")]
        vpn: bool,
        /// Disable GPU VPN exit proxy for this start (leaves saved setting unchanged)
        #[arg(long, conflicts_with = "vpn")]
        no_vpn: bool,
    },
    /// Stop the GPU and show session cost
    Down {
        /// Forget a GPU hidden by a new provider key, or renamed on its website, after verifying it's gone
        #[arg(long)]
        forget: bool,
        /// Skip confirmation
        #[arg(long, requires = "forget")]
        yes: bool,
    },
    /// Show or set reasoning effort (updates a running GPU live)
    Effort {
        /// Reasoning effort: off, low, medium, high, or xhigh
        #[arg(value_name = "LEVEL", value_parser = effort, help = effort_help())]
        level: Option<Effort>,
        /// Target model (defaults to the active or saved model)
        #[arg(long, value_name = "MODEL", value_parser = model, help = effort_model_help())]
        model: Option<Ai>,
    },
    /// Show or update saved settings
    #[command(visible_alias = "settings")]
    Config(ConfigArgs),
    /// Inspect or configure OpenCode integration
    Opencode {
        #[command(subcommand)]
        action: Option<OpencodeCommand>,
    },
    /// Show session log
    Log {
        /// Print the log file and log directory paths (works when Icepick isn't running)
        #[arg(long, conflicts_with = "tail")]
        path: bool,
        /// Show only the last N log lines
        #[arg(long, value_name = "N")]
        tail: Option<usize>,
    },
    /// Show the API key for local tools
    Key {
        /// Print the full key
        #[arg(long)]
        show: bool,
    },
    /// Connect a provider account (prompts for key or reads from stdin)
    Connect {
        /// runpod, vast or lium
        #[arg(value_parser = provider)]
        provider: Provider,
        /// Maximum hourly price cap in USD (e.g. 0.80; lium and vast only)
        #[arg(long, value_name = "USD", value_parser = usd)]
        max_price: Option<Usd>,
        /// RunPod cloud tier: secure or community (runpod only)
        #[arg(long, value_name = "TIER", value_parser = cloud)]
        cloud: Option<Cloud>,
        /// Only to say that a key does not belong here, without repeating it.
        #[arg(hide = true, value_parser = |_: &str| Ok::<_, String>(()))]
        misplaced_key: Option<()>,
    },
    /// Remove a provider key (blocked while its GPU may be on)
    Disconnect {
        /// runpod, vast or lium
        #[arg(value_parser = provider)]
        provider: Provider,
        /// Skip confirmation
        #[arg(long)]
        yes: bool,
    },
    /// Run the background session without a window
    Serve {
        /// Exit after the GPU is off and idle for 10 minutes
        #[arg(long)]
        exit_when_off: bool,
    },
    /// Tools for AI agents over stdin and stdout (MCP)
    Mcp,
}

/// A spending limit as somebody typed it. `None`: `off`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Budget(pub Option<Usd>);

#[derive(Debug, Default, PartialEq, ClapArgs)]
pub(crate) struct ConfigArgs {
    /// Default model for the next start
    #[arg(long, value_name = "MODEL", value_parser = model, help = config_model_help())]
    pub model: Option<Ai>,
    /// Preferred GPU family or VRAM tier (any, 5090, pro-4500, pro-4000, pro-5000, 3090, 3090-ti, a5000, 4090, a6000, a40, 32gb, or 24gb)
    #[arg(long, value_name = "GPU", value_parser = gpu)]
    pub gpu: Option<GpuPreference>,
    /// Context length in tokens
    #[arg(long, value_name = "TOKENS")]
    pub context: Option<u32>,
    /// Default reasoning effort for the selected model
    #[arg(long, value_name = "LEVEL", value_parser = effort, help = effort_help())]
    pub effort: Option<Effort>,
    /// Auto-stop idle timeout in minutes (5, 10, 15, 20, 30, 45, 60, 90, 120)
    #[arg(long, value_name = "MINUTES")]
    pub idle: Option<u32>,
    /// Maximum session length in hours (1, 2, 4, 6, 8, 12, 16, 24)
    #[arg(long, value_name = "HOURS")]
    pub longest: Option<u32>,
    /// Most to spend per calendar day in USD, or off (e.g. 5.00)
    #[arg(long, value_name = "USD|off", value_parser = budget)]
    pub daily_budget: Option<Budget>,
    /// Most to spend per calendar month in USD, or off (e.g. 50.00)
    #[arg(long, value_name = "USD|off", value_parser = budget)]
    pub monthly_budget: Option<Budget>,
    /// Stop a running GPU and block new starts at a spending limit (true or false; false shows warnings only)
    #[arg(long, value_name = "true|false", value_parser = on_off)]
    pub stop_at_budget: Option<bool>,
    /// Local API port (1 to 65535)
    #[arg(long, value_name = "PORT")]
    pub port: Option<u16>,
    /// Optional GPU VPN exit proxy (on or off)
    #[arg(long, value_name = "on|off", value_parser = on_off)]
    pub vpn: Option<bool>,
    /// Local port for the GPU VPN exit proxy (1 to 65535)
    #[arg(long, value_name = "PORT")]
    pub vpn_port: Option<u16>,
    /// Automatic updates (on or off)
    #[arg(long, value_name = "on|off", value_parser = on_off)]
    pub auto_update: Option<bool>,
    /// Set Icepick as OpenCode's default model while a GPU runs (on or off)
    #[arg(long, value_name = "on|off", value_parser = on_off)]
    pub opencode_default: Option<bool>,
    /// Custom display name in OpenCode (empty string clears custom name)
    #[arg(long, value_name = "NAME")]
    pub opencode_name: Option<String>,
    /// Provider hourly price cap as provider=usd (e.g. lium=0.60; lium and vast only; repeatable)
    #[arg(long, value_name = "PROVIDER=USD", value_parser = provider_price)]
    pub max_price: Vec<(Provider, Usd)>,
    /// RunPod cloud tier (secure or community)
    #[arg(long, value_name = "TIER", value_parser = cloud)]
    pub runpod_cloud: Option<Cloud>,
}

impl ConfigArgs {
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.gpu.is_none()
            && self.context.is_none()
            && self.effort.is_none()
            && self.idle.is_none()
            && self.longest.is_none()
            && self.daily_budget.is_none()
            && self.monthly_budget.is_none()
            && self.stop_at_budget.is_none()
            && self.port.is_none()
            && self.vpn.is_none()
            && self.vpn_port.is_none()
            && self.auto_update.is_none()
            && self.opencode_default.is_none()
            && self.opencode_name.is_none()
            && self.max_price.is_empty()
            && self.runpod_cloud.is_none()
    }
}

#[derive(Debug, PartialEq, Subcommand)]
pub(crate) enum OpencodeCommand {
    /// Show OpenCode config path, status, display name, and variants
    Status,
    /// Write Icepick into OpenCode's config file (creating its folder if needed)
    Setup {
        /// Custom display name in OpenCode (empty string clears custom name)
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// Set Icepick as OpenCode's default model (restores previous model when GPU stops)
        #[arg(long)]
        default: bool,
    },
}

fn provider(name: &str) -> Result<Provider, String> {
    let known = |p: &Provider| p.key() == name.to_lowercase();
    Provider::ALL.into_iter().find(known).ok_or("use runpod, vast or lium".into())
}
pub(crate) fn model(id: &str) -> Result<Ai, String> {
    Ai::of(id).ok_or_else(|| format!("use {}", Ai::ALL.map(Ai::id).join(" or ")))
}
pub(crate) fn effort(level: &str) -> Result<Effort, String> {
    Effort::parse(level).ok_or_else(|| "use off, low, medium, high or xhigh".into())
}
pub(crate) fn gpu(value: &str) -> Result<GpuPreference, String> {
    GpuPreference::parse(value)
        .ok_or_else(|| "use any, 5090, pro-4500, pro-4000, pro-5000, 3090, 3090-ti, a5000, 4090, a6000, a40, 32gb or 24gb".into())
}
fn cloud(tier: &str) -> Result<Cloud, String> {
    match tier.trim().to_ascii_lowercase().as_str() {
        "secure" => Ok(Cloud::Secure),
        "community" => Ok(Cloud::Community),
        _ => Err("use secure or community".into()),
    }
}
fn on_off(value: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "on" | "true" => Ok(true),
        "off" | "false" => Ok(false),
        _ => Err("use on or off".into()),
    }
}
fn usd(value: &str) -> Result<Usd, String> {
    let raw = value.trim().strip_prefix('$').unwrap_or(value.trim());
    let amount: f64 = raw
        .parse()
        .map_err(|_| "enter a positive dollar amount, e.g. 0.80".to_owned())?;
    if !amount.is_finite() || amount <= 0.0 || amount > 10_000.0 {
        return Err("enter a positive dollar amount, e.g. 0.80".into());
    }
    let usd = Usd::from_dollars(amount);
    if usd < Usd::cents(1) {
        return Err("enter at least 0.01".into());
    }
    Ok(usd)
}
fn budget(value: &str) -> Result<Budget, String> {
    if ["off", "none"].contains(&value.trim().to_ascii_lowercase().as_str()) {
        return Ok(Budget(None));
    }
    let limit = usd(value).map_err(|_| "enter a dollar amount from 0.01 to 10000, e.g. 5.00, or off".to_owned())?;
    Ok(Budget(Some(limit)))
}
fn period(value: &str) -> Result<Period, String> {
    Period::parse(value).ok_or_else(|| format!("use {}", Period::ALL.map(Period::as_str).join(", ")))
}
fn provider_price(spec: &str) -> Result<(Provider, Usd), String> {
    let (name, amount) = spec
        .split_once('=')
        .ok_or_else(|| "expected format like lium=0.60".to_owned())?;
    Ok((provider(name.trim())?, usd(amount)?))
}
fn up_words() -> String {
    format!(
        "Rent the best GPU and wait until ready. Costs money until \"{} down\"",
        EDITION.id
    )
}
fn offer_words() -> String {
    format!("Rent this specific offer from \"{} offers\"", EDITION.id)
}
fn model_choices() -> String {
    Ai::ALL.map(|ai| format!("{} is {}", ai.id(), ai.credit())).join(", ")
}
fn model_help() -> String {
    format!("Model for this start: {}. Defaults to your saved setting", model_choices())
}
fn effort_model_help() -> String {
    format!("Target model: {}. Defaults to the active or saved model", model_choices())
}
fn config_model_help() -> String {
    format!("Default model for the next start: {}", model_choices())
}
fn effort_help() -> String {
    "Reasoning effort: off, low, medium, high, or xhigh (Qwen4: off/low/high/xhigh; Muse: low/medium/high/xhigh)".into()
}
/// `vast/4100`: the provider, and what it wants back to rent exactly this one.
pub(crate) fn offer(id: &str) -> Result<OfferId, String> {
    let odd = || format!("expected format like vast/12345; see \"{} offers\"", EDITION.id);
    let (name, reference) = id.split_once('/').ok_or_else(odd)?;
    Ok(OfferId {
        provider: provider(name)?,
        reference: reference.into(),
    })
}
pub(crate) fn offer_id(id: &OfferId) -> String {
    format!("{}/{}", id.provider.key(), id.reference)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn every_model_can_be_named_on_the_command_line() {
        for ai in Ai::ALL {
            let args = Args::try_parse_from(["icepick", "up", "--model", ai.id()]).unwrap();
            assert!(matches!(args.command, Command::Up { model: Some(wanted), .. } if wanted == ai));
        }
        let e = Args::try_parse_from(["icepick", "up", "--model", "muse"])
            .unwrap_err()
            .to_string();
        assert!(e.contains("use qwen4-q4 or muse-q4"), "{e}");
    }
    #[test]
    fn every_effort_can_be_named_on_the_command_line() {
        for level in Effort::ALL {
            let args = Args::try_parse_from(["icepick", "up", "--effort", level.as_str()]).unwrap();
            assert!(matches!(args.command, Command::Up { effort: Some(got), .. } if got == level));
        }
        let none = Args::try_parse_from(["icepick", "up", "--effort", "none"]).unwrap();
        assert!(matches!(
            none.command,
            Command::Up {
                effort: Some(Effort::Off),
                ..
            }
        ));
        let e = Args::try_parse_from(["icepick", "up", "--effort", "max"])
            .unwrap_err()
            .to_string();
        assert!(e.contains("use off, low, medium, high or xhigh"), "{e}");
    }
    #[test]
    fn every_offer_can_be_named_on_the_command_line() {
        let runpod = OfferId::runpod(icepick_model::Cloud::Secure, "NVIDIA GeForce RTX 5090");
        for id in icepick_fakes::offers().into_iter().map(|o| o.id).chain([runpod]) {
            assert_eq!(offer(&offer_id(&id)).unwrap(), id);
        }
        assert!(offer("4100").is_err() && offer("moon/4100").is_err());
    }
    #[test]
    fn new_cli_commands_and_flags_parse_cleanly() {
        assert_eq!(
            Args::try_parse_from(["icepick", "providers"]).unwrap().command,
            Command::Providers
        );
        let conn = Args::try_parse_from(["icepick", "connect", "lium", "--max-price", "0.80"]).unwrap();
        assert_eq!(
            conn.command,
            Command::Connect {
                provider: Provider::Lium,
                max_price: Some(Usd::cents(80)),
                cloud: None,
                misplaced_key: None,
            }
        );
        let rp = Args::try_parse_from(["icepick", "connect", "runpod", "--cloud", "community"]).unwrap();
        assert_eq!(
            rp.command,
            Command::Connect {
                provider: Provider::RunPod,
                max_price: None,
                cloud: Some(Cloud::Community),
                misplaced_key: None,
            }
        );
        assert!(Args::try_parse_from(["icepick", "connect", "lium", "--max-price", "0"]).is_err());
        assert!(Args::try_parse_from(["icepick", "connect", "lium", "--max-price", "-1"]).is_err());
        assert!(Args::try_parse_from(["icepick", "connect", "runpod", "--cloud", "public"]).is_err());

        let eff = Args::try_parse_from(["icepick", "effort", "xhigh", "--model", "muse-q4"]).unwrap();
        assert_eq!(
            eff.command,
            Command::Effort {
                level: Some(Effort::XHigh),
                model: Some(Ai::Muse),
            }
        );

        let cfg = Args::try_parse_from([
            "icepick",
            "settings",
            "--model",
            "muse-q4",
            "--gpu",
            "pro-4500",
            "--context",
            "131072",
            "--effort",
            "medium",
            "--idle",
            "15",
            "--longest",
            "6",
            "--daily-budget",
            "5",
            "--monthly-budget",
            "off",
            "--stop-at-budget",
            "false",
            "--port",
            "9001",
            "--vpn",
            "on",
            "--vpn-port",
            "10901",
            "--auto-update",
            "off",
            "--opencode-default",
            "on",
            "--opencode-name",
            "My 5090",
            "--max-price",
            "lium=0.60",
            "--max-price",
            "vast=0.95",
            "--runpod-cloud",
            "community",
        ])
        .unwrap();
        assert_eq!(
            cfg.command,
            Command::Config(ConfigArgs {
                model: Some(Ai::Muse),
                gpu: Some(GpuPreference::RtxPro4500),
                context: Some(131_072),
                effort: Some(Effort::Medium),
                idle: Some(15),
                longest: Some(6),
                daily_budget: Some(Budget(Some(Usd::cents(500)))),
                monthly_budget: Some(Budget(None)),
                stop_at_budget: Some(false),
                port: Some(9001),
                vpn: Some(true),
                vpn_port: Some(10_901),
                auto_update: Some(false),
                opencode_default: Some(true),
                opencode_name: Some("My 5090".into()),
                max_price: vec![(Provider::Lium, Usd::cents(60)), (Provider::Vast, Usd::cents(95))],
                runpod_cloud: Some(Cloud::Community),
            })
        );
        for pref in GpuPreference::ALL {
            assert_eq!(
                Args::try_parse_from(["icepick", "offers", "--gpu", pref.as_str()])
                    .unwrap()
                    .command,
                Command::Offers { gpu: Some(pref) }
            );
            assert!(matches!(
                Args::try_parse_from(["icepick", "up", "--gpu", pref.as_str()])
                    .unwrap()
                    .command,
                Command::Up { gpu: Some(got), .. } if got == pref
            ));
        }
        assert!(Args::try_parse_from(["icepick", "offers", "--gpu", "pro-6000"]).is_err());
        assert!(Args::try_parse_from(["icepick", "offers", "--gpu", "4090d"]).is_err());
        assert!(Args::try_parse_from(["icepick", "offers", "--gpu", "l40s"]).is_err());
        assert!(Args::try_parse_from(["icepick", "offers", "--gpu", "a4500"]).is_err());
        assert!(Args::try_parse_from(["icepick", "offers", "--gpu", "4000-ada"]).is_err());
        assert!(Args::try_parse_from(["icepick", "offers", "--gpu", "20gb"]).is_err());
        assert!(Args::try_parse_from(["icepick", "up", "--gpu", "pro-4000", "--offer", "vast/1"]).is_err());
        assert!(Args::try_parse_from(["icepick", "config", "--max-price", "moon=0.60"]).is_err());
        assert!(Args::try_parse_from(["icepick", "config", "--max-price", "lium"]).is_err());
        assert!(Args::try_parse_from(["icepick", "config", "--auto-update", "maybe"]).is_err());
        assert!(Args::try_parse_from(["icepick", "config", "--vpn", "true"]).is_ok());
        assert!(Args::try_parse_from(["icepick", "config", "--vpn", "false"]).is_ok());
        assert!(Args::try_parse_from(["icepick", "config", "--vpn", "maybe"]).is_err());
        assert!(matches!(
            Args::try_parse_from(["icepick", "up", "--vpn"]).unwrap().command,
            Command::Up {
                vpn: true,
                no_vpn: false,
                ..
            }
        ));
        assert!(matches!(
            Args::try_parse_from(["icepick", "up", "--no-vpn"]).unwrap().command,
            Command::Up {
                vpn: false,
                no_vpn: true,
                ..
            }
        ));
        assert!(Args::try_parse_from(["icepick", "up", "--vpn", "--no-vpn"]).is_err());

        assert_eq!(
            Args::try_parse_from(["icepick", "opencode"]).unwrap().command,
            Command::Opencode { action: None }
        );
        assert_eq!(
            Args::try_parse_from(["icepick", "opencode", "setup", "--name", "Private", "--default"])
                .unwrap()
                .command,
            Command::Opencode {
                action: Some(OpencodeCommand::Setup {
                    name: Some("Private".into()),
                    default: true,
                }),
            }
        );
        assert_eq!(
            Args::try_parse_from(["icepick", "opencode", "status"]).unwrap().command,
            Command::Opencode {
                action: Some(OpencodeCommand::Status),
            }
        );
        assert!(Args::try_parse_from(["icepick", "opencode", "skill"]).is_err());
        assert!(Args::try_parse_from(["icepick", "skill"]).is_err());
        assert_eq!(
            Args::try_parse_from(["icepick", "log", "--path"]).unwrap().command,
            Command::Log { path: true, tail: None }
        );
        assert_eq!(
            Args::try_parse_from(["icepick", "log", "--tail", "10"]).unwrap().command,
            Command::Log {
                path: false,
                tail: Some(10),
            }
        );
        assert!(Args::try_parse_from(["icepick", "log", "--path", "--tail", "5"]).is_err());
    }
    #[test]
    fn a_spending_limit_is_an_amount_or_off() {
        let read = |flag: &str, value: &str| {
            let args = Args::try_parse_from(["icepick", "config", &format!("{flag}={value}")]).ok()?;
            let Command::Config(config) = args.command else {
                panic!("config")
            };
            config.daily_budget.or(config.monthly_budget)
        };
        for flag in ["--daily-budget", "--monthly-budget"] {
            for (value, cents) in [("5", 500), ("5.00", 500), ("$12.50", 1_250), ("0.01", 1)] {
                assert_eq!(read(flag, value), Some(Budget(Some(Usd::cents(cents)))), "{value}");
            }
            for off in ["off", "none", "OFF"] {
                assert_eq!(read(flag, off), Some(Budget(None)));
            }
            for wrong in ["-1", "-0.01", "0", "0.001", "five", "", "nan", "inf", "10001"] {
                assert_eq!(read(flag, wrong), None, "{wrong}");
            }
        }
        // Without the equals sign a negative amount looks like another flag. It is wrong either way.
        assert!(Args::try_parse_from(["icepick", "config", "--daily-budget", "-1"]).is_err());
        assert!(Args::try_parse_from(["icepick", "config", "--stop-at-budget", "maybe"]).is_err());
    }
    #[test]
    fn stats_have_a_period_and_a_second_name() {
        let period = |args: &[&str]| match Args::try_parse_from(["icepick"].iter().chain(args)).ok()?.command {
            Command::Stats { period } => Some(period),
            _ => None,
        };
        assert_eq!(period(&["stats"]), Some(Period::Days30));
        for p in Period::ALL {
            assert_eq!(period(&["usage", "--period", p.as_str()]), Some(p));
        }
        assert_eq!(period(&["stats", "--period", "90d"]), None);
    }
}
