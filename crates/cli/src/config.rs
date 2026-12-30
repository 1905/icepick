//! Show or update reasoning effort and settings.
use crate::{
    Code, Fail, Said, World,
    args::ConfigArgs,
    session::{Miss, Session, TAKEN},
    up::validate_effort,
};
use icepick_model::{
    Ai, Backend, Cloud, Command, Effort, GpuPreference, Phase, Provider, Settings, Usd, settings::ProviderSettings,
};
use icepick_view::{
    format::{count, money},
    opencode::effective_name,
};
use serde_json::json;
use std::collections::BTreeMap;

pub(crate) async fn effort(world: &World, level: Option<Effort>, model: Option<Ai>) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.checked().await?;
    let target_ai = model.unwrap_or_else(|| s.ai());
    let allowed: Vec<&'static str> = target_ai.facts().efforts.iter().map(|e| e.as_str()).collect();
    let Some(wanted) = level else {
        let current = s.settings.effort(target_ai);
        let live = matches!(s.phase, Phase::Ready(_) | Phase::Starting(_)) && s.ai() == target_ai;
        let text = format!("{}: {} (allowed: {})", target_ai.id(), current.as_str(), allowed.join(", "));
        return Ok(Said {
            text,
            json: json!({
                "model": target_ai.id(),
                "name": target_ai.name(),
                "effort": current.as_str(),
                "allowed": allowed,
                "applied_live": live,
            }),
        });
    };
    validate_effort(target_ai, wanted)?;
    session.set_effort(target_ai, wanted).await?;
    let s = session.snapshot();
    let live = matches!(s.phase, Phase::Ready(_) | Phase::Starting(_)) && s.ai() == target_ai;
    let note = if live { "applied live to running GPU" } else { "saved" };
    let text = format!("{}: {} ({note})", target_ai.id(), wanted.as_str());
    Ok(Said {
        text,
        json: json!({
            "model": target_ai.id(),
            "name": target_ai.name(),
            "effort": wanted.as_str(),
            "allowed": allowed,
            "applied_live": live,
        }),
    })
}

pub(crate) async fn config(world: &World, args: ConfigArgs) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.checked().await?;
    if args.is_empty() {
        return Ok(format_settings(&s.settings));
    }

    let mut next = s.settings.clone();
    if let Some(ai) = args.model {
        next = next.with_ai(ai);
    }
    if let Some(gpu) = args.gpu {
        next.gpu = gpu;
    }
    if let Some(tokens) = args.context {
        let supported = next.ai.facts().contexts;
        if !supported.contains(&tokens) {
            let list = supported.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(", ");
            return Err(Fail::new(
                Code::WrongUse,
                format!(
                    "{} does not support {} context. Use {list}.",
                    next.ai.name(),
                    count(tokens.into())
                ),
            ));
        }
        next.context = tokens;
    }
    if let Some(level) = args.effort {
        validate_effort(next.ai, level)?;
        next = next.with_effort(next.ai, level);
    }
    if let Some(minutes) = args.idle {
        if !Settings::IDLE_MINUTES.contains(&minutes) {
            let list = Settings::IDLE_MINUTES.map(|m| m.to_string()).join(", ");
            return Err(Fail::new(
                Code::WrongUse,
                format!("Unsupported idle timeout: {minutes}. Use {list}."),
            ));
        }
        next.idle_minutes = minutes;
    }
    if let Some(hours) = args.longest {
        if !Settings::LONGEST_HOURS.contains(&hours) {
            let list = Settings::LONGEST_HOURS.map(|h| h.to_string()).join(", ");
            return Err(Fail::new(
                Code::WrongUse,
                format!("Unsupported max session length: {hours}. Use {list}."),
            ));
        }
        next.longest_hours = hours;
    }
    let daily = args.daily_budget.map_or(next.daily_budget, |limit| limit.0);
    let monthly = args.monthly_budget.map_or(next.monthly_budget, |limit| limit.0);
    next = next.with_budgets(daily, monthly, args.stop_at_budget);
    if let Some(port) = args.port {
        if port == 0 {
            return Err(Fail::new(Code::WrongUse, "Port must be between 1 and 65535."));
        }
        next.port = port;
    }
    if let Some(on) = args.vpn {
        next.vpn = on;
    }
    if let Some(port) = args.vpn_port {
        if port == 0 {
            return Err(Fail::new(Code::WrongUse, "VPN port must be between 1 and 65535."));
        }
        next.vpn_port = port;
    }
    if (next.vpn || args.vpn_port.is_some()) && next.vpn_port == next.port {
        return Err(Fail::new(
            Code::WrongUse,
            format!(
                "VPN port ({}) cannot be the same as local API port ({}).",
                next.vpn_port, next.port
            ),
        ));
    }
    if let Some(on) = args.auto_update {
        next.auto_update = on;
    }
    if let Some(on) = args.opencode_default {
        next.opencode_default = on;
    }
    if let Some(name) = args.opencode_name {
        next.opencode_name = name.trim().to_owned();
    }

    let mut provider_updates: BTreeMap<Provider, ProviderSettings> = BTreeMap::new();
    for (p, cap) in args.max_price {
        no_price_cap(p, "--runpod-cloud")?;
        let entry = provider_updates.entry(p).or_insert_with(|| s.settings.provider(p));
        entry.price_cap = cap;
    }
    if let Some(tier) = args.runpod_cloud {
        let entry = provider_updates
            .entry(Provider::RunPod)
            .or_insert_with(|| s.settings.provider(Provider::RunPod));
        entry.cloud = tier;
    }

    let general_changed = general_fields(&next) != general_fields(&s.settings);
    if general_changed {
        session.remote.send(Command::SaveSettings(next.clone()));
    }
    let mut changed_providers = Vec::new();
    for (provider, settings) in provider_updates {
        if s.settings.provider(provider) != settings {
            session.remote.send(Command::SaveProvider {
                provider,
                key: None,
                settings: settings.clone(),
            });
            changed_providers.push((provider, settings));
        }
    }

    if general_changed || !changed_providers.is_empty() {
        let expected = next.clone();
        let updated = session
            .until(TAKEN, |snap| {
                (!general_changed || general_fields(&snap.settings) == general_fields(&expected))
                    && changed_providers
                        .iter()
                        .all(|(p, wanted)| snap.settings.provider(*p) == *wanted)
            })
            .await
            .map_err(|miss| match miss {
                Miss::Late => Fail::at(&session.snapshot(), "Could not save settings."),
                Miss::Ended => session.lost(),
            })?;
        return Ok(format_settings(&updated.settings));
    }

    Ok(format_settings(&session.snapshot().settings))
}

#[derive(PartialEq, Eq)]
struct GeneralFields<'a> {
    ai: Ai,
    gpu: GpuPreference,
    context: u32,
    effort: [Effort; 2],
    idle_minutes: u32,
    longest_hours: u32,
    budgets: [Option<Usd>; 2],
    stop_at_budget: bool,
    port: u16,
    vpn: bool,
    vpn_port: u16,
    auto_update: bool,
    opencode_default: bool,
    opencode_name: &'a str,
}

fn general_fields(s: &Settings) -> GeneralFields<'_> {
    GeneralFields {
        ai: s.ai,
        gpu: s.gpu,
        context: s.context,
        effort: [s.effort(Ai::Qwen), s.effort(Ai::Muse)],
        idle_minutes: s.idle_minutes,
        longest_hours: s.longest_hours,
        budgets: [s.daily_budget, s.monthly_budget],
        stop_at_budget: s.stop_at_budget,
        port: s.port,
        vpn: s.vpn,
        vpn_port: s.vpn_port,
        auto_update: s.auto_update,
        opencode_default: s.opencode_default,
        opencode_name: s.opencode_name.as_str(),
    }
}

/// On RunPod the user chooses a cloud. A price limit there would do nothing.
pub(crate) fn no_price_cap(provider: Provider, cloud_flag: &str) -> Result<(), Fail> {
    if provider != Provider::RunPod {
        return Ok(());
    }
    Err(Fail::new(
        Code::WrongUse,
        format!("--max-price is not supported for runpod. Use {cloud_flag} secure or community instead."),
    ))
}

pub(crate) fn cloud_name(cloud: Cloud) -> &'static str {
    match cloud {
        Cloud::Secure => "secure",
        Cloud::Community => "community",
    }
}

fn format_settings(s: &Settings) -> Said {
    let display_name = effective_name(&s.opencode_name);
    let name_line = if s.opencode_name.trim().is_empty() {
        format!("{display_name} (default)")
    } else {
        display_name.clone()
    };
    let on_off = |on: bool| if on { "on" } else { "off" };
    let lium = s.provider(Provider::Lium);
    let vast = s.provider(Provider::Vast);
    let runpod = s.provider(Provider::RunPod);
    let limit = |budget: Option<Usd>| budget.map_or_else(|| "off".into(), money);
    let hours_unit = if s.longest_hours == 1 { "hour" } else { "hours" };

    let lines = [
        format!("Model: {} ({})", s.ai.id(), s.ai.name()),
        format!("GPU: {} ({})", s.gpu.as_str(), s.gpu.label()),
        format!("Context: {} tokens", count(s.context.into())),
        "Reasoning effort:".into(),
        format!("  {}: {}", Ai::Qwen.id(), s.effort(Ai::Qwen).as_str()),
        format!("  {}: {}", Ai::Muse.id(), s.effort(Ai::Muse).as_str()),
        format!("Idle timeout: {} min", s.idle_minutes),
        format!("Max session length: {} {hours_unit}", s.longest_hours),
        format!("Daily spending limit: {}", limit(s.daily_budget)),
        format!("Monthly spending limit: {}", limit(s.monthly_budget)),
        format!("Stop a running GPU at a limit: {}", on_off(s.stop_at_budget)),
        format!("Local API port: {} ({})", s.port, s.address()),
        format!("GPU VPN: {}", on_off(s.vpn)),
        format!(
            "VPN proxy port: {} ({}, {})",
            s.vpn_port,
            s.vpn_socks5_address(),
            s.vpn_http_address()
        ),
        format!("Auto-update: {}", on_off(s.auto_update)),
        format!("OpenCode default: {}", on_off(s.opencode_default)),
        format!("OpenCode name: {name_line}"),
        "Providers:".into(),
        format!("  lium: max {}/hr", money(lium.price_cap)),
        format!("  vast: max {}/hr", money(vast.price_cap)),
        format!("  runpod: cloud {}", cloud_name(runpod.cloud)),
    ];

    let json = json!({
        "model": s.ai.id(),
        "model_name": s.ai.name(),
        "gpu": s.gpu.as_str(),
        "gpu_label": s.gpu.label(),
        "context": s.context,
        "effort": {
            Ai::Qwen.id(): s.effort(Ai::Qwen).as_str(),
            Ai::Muse.id(): s.effort(Ai::Muse).as_str(),
        },
        "idle_minutes": s.idle_minutes,
        "longest_hours": s.longest_hours,
        "daily_budget": s.daily_budget.map(dollars_clean),
        "monthly_budget": s.monthly_budget.map(dollars_clean),
        "stop_at_budget": s.stop_at_budget,
        "port": s.port,
        "address": s.address(),
        "vpn": s.vpn,
        "vpn_port": s.vpn_port,
        "auto_update": s.auto_update,
        "opencode_default": s.opencode_default,
        "opencode_name": s.opencode_name,
        "opencode_display_name": display_name,
        "providers": {
            "lium": { "max_price_per_hour": dollars_clean(lium.price_cap) },
            "vast": { "max_price_per_hour": dollars_clean(vast.price_cap) },
            "runpod": { "cloud": cloud_name(runpod.cloud) },
        },
    });
    Said {
        text: lines.join("\n"),
        json,
    }
}

fn dollars_clean(usd: Usd) -> f64 {
    usd.dollars()
}
