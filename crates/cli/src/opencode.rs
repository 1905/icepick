//! Inspect or write OpenCode configuration.
use crate::{
    Code, Fail, Said, World,
    args::OpencodeCommand,
    session::{Miss, Session, TAKEN},
};
use icepick_model::{API_MODEL, Ai, Backend, Command, EDITION, Phase, ports::Tools};
use icepick_store::opencode::{self, OpenCode};
use icepick_view::opencode::effective_name;
use serde_json::{Map, Value, json};

pub(crate) async fn run(world: &World, action: Option<OpencodeCommand>) -> Result<Said, Fail> {
    match action.unwrap_or(OpencodeCommand::Status) {
        OpencodeCommand::Status => status(world).await,
        OpencodeCommand::Setup { name, default } => setup(world, name, default).await,
    }
}

fn cli_command() -> String {
    format!("opencode -m {}/{API_MODEL}", EDITION.id)
}

fn variants_json(ai: Ai) -> Value {
    let mut map = Map::new();
    for &effort in ai.facts().efforts {
        map.insert(effort.as_str().to_owned(), json!({ "reasoningEffort": effort.api_value() }));
    }
    Value::Object(map)
}

fn variants_list(ai: Ai) -> String {
    ai.facts().efforts.iter().map(|e| e.as_str()).collect::<Vec<_>>().join(", ")
}

async fn status(world: &World) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.snapshot();
    let info = opencode::inspect(&world.dirs).map_err(|e| Fail::new(Code::Failed, e.to_string()))?;
    let ai = s.ai();
    let display_name = if !s.settings.opencode_name.trim().is_empty() {
        effective_name(&s.settings.opencode_name)
    } else {
        info.configured_name.clone().unwrap_or_else(|| EDITION.name.to_owned())
    };
    let mode_text = if s.settings.opencode_default {
        "default model (restores previous model when GPU stops)"
    } else {
        "provider-only"
    };
    let mode_json = if s.settings.opencode_default {
        "default"
    } else {
        "provider_only"
    };
    let path_str = info
        .config_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "unavailable".into());
    let state_word = if info.configured { "configured" } else { "not configured" };
    let cmd = cli_command();

    let text = [
        format!("Config: {path_str} ({state_word})"),
        format!("Provider: {}", EDITION.id),
        format!("Display name: {display_name}"),
        format!("Mode: {mode_text}"),
        format!("Model: {} (variants: {})", ai.id(), variants_list(ai)),
        format!("Run: {cmd}"),
    ]
    .join("\n");

    let json = json!({
        "config_path": info.config_path.map(|p| p.to_string_lossy().into_owned()),
        "config_exists": info.config_exists,
        "configured": info.configured,
        "provider": EDITION.id,
        "model_id": API_MODEL,
        "display_name": display_name,
        "mode": mode_json,
        "default_model": s.settings.opencode_default,
        "config_default_active": info.is_default,
        "active_model": ai.id(),
        "variants": variants_json(ai),
        "cli_command": cmd,
    });
    Ok(Said { text, json })
}

async fn setup(world: &World, name: Option<String>, default: bool) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.snapshot();
    let key = session.key().await?;

    let mut next = s.settings.clone();
    if let Some(name) = name {
        next.opencode_name = name.trim().to_owned();
    }
    if default {
        next.opencode_default = true;
    }
    if next != s.settings {
        let wanted = next.clone();
        session.remote.send(Command::SaveSettings(next.clone()));
        session
            .until(TAKEN, |snap| {
                snap.settings.opencode_name == wanted.opencode_name && snap.settings.opencode_default == wanted.opencode_default
            })
            .await
            .map_err(|miss| match miss {
                Miss::Late => Fail::at(&session.snapshot(), "Could not save OpenCode settings."),
                Miss::Ended => session.lost(),
            })?;
    }

    let s = session.snapshot();
    let ai = s.ai();
    let context = s.context();
    let as_default = default || (next.opencode_default && matches!(s.phase, Phase::Ready(_)));
    let tools = OpenCode::for_dirs(&world.dirs);
    let written = tools
        .opencode(&next.address(), &key, (ai, context), as_default, &next.opencode_name, true)
        .await
        .map_err(|e| Fail::new(Code::Failed, e.to_string()))?;
    let path = written.ok_or_else(|| Fail::new(Code::Failed, "OpenCode config path is unavailable."))?;

    let display_name = effective_name(&next.opencode_name);
    let mode_text = if as_default { "default model" } else { "provider-only" };
    let mode_json = if as_default { "default" } else { "provider_only" };
    let cmd = cli_command();

    let text = [
        format!("Saved OpenCode config: {}", path.display()),
        format!("Provider: {} ({display_name})", EDITION.id),
        format!("Mode: {mode_text}"),
        format!("Model: {} (variants: {})", ai.id(), variants_list(ai)),
        format!("Run: {cmd}"),
    ]
    .join("\n");

    let json = json!({
        "config_path": path.to_string_lossy().into_owned(),
        "provider": EDITION.id,
        "model_id": API_MODEL,
        "display_name": display_name,
        "mode": mode_json,
        "default_model": next.opencode_default,
        "config_default_active": as_default,
        "active_model": ai.id(),
        "variants": variants_json(ai),
        "cli_command": cmd,
    });
    Ok(Said { text, json })
}
