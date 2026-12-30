//! Puts Icepick into the settings of OpenCode and leaves everything else there as it is, also comments. OpenCode opens with our model only while
//! a GPU answers, and an open one follows the file at once. So the user's own model is written down before ours takes its place.
use crate::{
    Dirs,
    disk::{self, PRIVATE},
    run,
};
use async_trait::async_trait;
use icepick_model::{API_MODEL, Ai, EDITION, Edition, Error, Result, Secret, edition::IDS, ports::Tools};
use jsonc_parser::{
    ParseOptions,
    cst::{CstInputValue, CstObject, CstObjectProp, CstRootNode},
};
use serde_json::{Value, json};
use std::{
    fs::{self, File, TryLockError},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::sync::Mutex;

/// Beside the settings: the last model in them that was not one of ours, `null` for none. Both editions share it, because the model of the other
/// Icepick is of no use when that one is off.
const BEFORE: &str = "model-before-icepick.json";

/// Current OpenCode config file state for this edition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenCodeStatus {
    /// Target config path (`opencode.jsonc`, or `opencode.json` if only that exists).
    pub config_path: Option<PathBuf>,
    /// Whether the config file currently exists on disk.
    pub config_exists: bool,
    /// Whether this edition's provider entry is present in the config file.
    pub configured: bool,
    /// Custom or existing display name found in the config file, if any.
    pub configured_name: Option<String>,
    /// Whether the config file's top-level `model` currently selects this edition.
    pub is_default: bool,
}

pub struct OpenCode(Arc<Mutex<Settings>>);
impl OpenCode {
    pub(crate) fn new(edition: &'static Edition, folder: Option<PathBuf>, chosen: Option<PathBuf>, config: &Path) -> Self {
        let key_file = config.join("opencode.key");
        Self(Arc::new(Mutex::new(Settings {
            edition,
            folder,
            chosen,
            key_file,
        })))
    }
    /// Opens OpenCode config writer for `dirs` using the active edition.
    pub fn for_dirs(dirs: &Dirs) -> Self {
        Self::new(
            EDITION,
            dirs.opencode.clone(),
            dirs.opencode_state.as_ref().map(|state| state.join("model.json")),
            dirs.at_home(),
        )
    }
}

/// Inspects the OpenCode config file for `dirs` without modifying it.
pub fn inspect(dirs: &Dirs) -> Result<OpenCodeStatus> {
    inspect_for(EDITION, dirs.opencode.as_deref())
}

fn inspect_for(edition: &Edition, folder: Option<&Path>) -> Result<OpenCodeStatus> {
    let Some(folder) = folder else {
        return Ok(OpenCodeStatus {
            config_path: None,
            config_exists: false,
            configured: false,
            configured_name: None,
            is_default: false,
        });
    };
    let file = settings_file(folder);
    let exists = file.symlink_metadata().is_ok();
    if !exists {
        return Ok(OpenCodeStatus {
            config_path: Some(file),
            config_exists: false,
            configured: false,
            configured_name: None,
            is_default: false,
        });
    }
    let real = real(&file)?;
    let raw = disk::read(&real)?;
    let text = text_of(raw.as_deref(), &file)?;
    let tree = parse(text).map_err(|e| in_file(&file, e))?;
    let Some(root) = tree.object_value() else {
        return Ok(OpenCodeStatus {
            config_path: Some(file),
            config_exists: true,
            configured: false,
            configured_name: None,
            is_default: false,
        });
    };
    let providers = value(&root, "provider").map_err(|e| in_file(&file, e))?;
    let entry = providers.as_ref().and_then(|all| all.get(edition.id));
    let configured = entry.is_some();
    let configured_name = entry
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let model = value(&root, "model").map_err(|e| in_file(&file, e))?;
    let is_default = model.as_ref().is_some_and(|m| {
        m.as_str()
            .and_then(|s| s.split('/').next())
            .or_else(|| m.get("providerID").and_then(Value::as_str))
            == Some(edition.id)
    });
    Ok(OpenCodeStatus {
        config_path: Some(file),
        config_exists: true,
        configured,
        configured_name,
        is_default,
    })
}
#[async_trait]
impl Tools for OpenCode {
    async fn opencode(
        &self,
        address: &str,
        key: &Secret,
        model: (Ai, u32),
        as_default: bool,
        name: &str,
        create_dir: bool,
    ) -> Result<Option<PathBuf>> {
        let (address, key, name) = (address.to_owned(), key.clone(), name.to_owned());
        run(&self.0, move |s| {
            twice(|| s.connect(&address, &key, model, as_default, &name, create_dir))
        })
        .await
    }
    async fn opencode_back(&self) -> Result<()> {
        run(&self.0, |s| twice(|| s.back())).await
    }
}

/// OpenCode or the other Icepick can write at the same moment. The second time reads the file again.
fn twice<T>(work: impl Fn() -> Result<T>) -> Result<T> {
    work().or_else(|_| work())
}

struct Settings {
    /// Each edition has an entry, a key and a copy of its own, and leaves those of the other one alone.
    edition: &'static Edition,
    folder: Option<PathBuf>,
    /// Where OpenCode remembers which models were picked in its window.
    chosen: Option<PathBuf>,
    /// OpenCode reads the key from here, so that it is not in a file that people share.
    key_file: PathBuf,
}
impl Settings {
    fn connect(
        &self,
        address: &str,
        key: &Secret,
        (ai, context): (Ai, u32),
        as_default: bool,
        display_name: &str,
        create_dir: bool,
    ) -> Result<Option<PathBuf>> {
        let Some(folder) = self.folder.as_deref() else {
            return Ok(None);
        };
        if !folder.is_dir() {
            if !create_dir {
                return Ok(None);
            }
            fs::create_dir_all(folder).map_err(|e| disk::failed("create", folder, &e))?;
        }
        let _turn = turn(folder);
        let file = settings_file(folder);
        let real = real(&file)?;
        let copy = copy_of(&file, self.edition.id);

        let before = disk::read(&real)?;
        let text = text_of(before.as_deref(), &file)?;
        let display_name = {
            let trimmed = display_name.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        };
        let wanted = Wanted {
            edition: self.edition,
            address,
            key: key_reference(&self.key_file)?,
            ai,
            context,
            as_default,
            display_name,
            model_before: own_model(folder, &file, self.edition, text)?,
        };
        let after = patch(text, &wanted).map_err(|e| in_file(&file, e))?;

        // The key first: the settings point to it.
        if disk::read(&self.key_file)?.as_deref() != Some(key.expose().as_bytes()) {
            if let Some(parent) = self.key_file.parent() {
                disk::private_folder(parent)?;
            }
            disk::write(&self.key_file, key.expose().as_bytes(), PRIVATE)?;
        }
        if after == text {
            return Ok(Some(file));
        }
        if as_default {
            write_down(text, folder).map_err(|e| in_file(&file, e))?;
        }
        if let Some(before) = &before
            && !copy.exists()
        {
            disk::write(&copy, before, PRIVATE)?;
        }
        replace(&real, before.as_deref(), &after).map_err(|e| in_file(&file, e))?;
        Ok(Some(file))
    }
    /// The user's own model again. The entry stays, so that ours can be picked.
    fn back(&self) -> Result<()> {
        let Some(folder) = self.folder.as_deref().filter(|f| f.is_dir()) else {
            return Ok(());
        };
        let _turn = turn(folder);
        let file = settings_file(folder);
        let real = real(&file)?;
        let before = disk::read(&real)?;
        let text = text_of(before.as_deref(), &file)?;
        // Without our name in it, a mistake in this file is not our business.
        if !text.contains(&format!("{}/", self.edition.id)) && !text.contains(&format!("\"{}\"", self.edition.id)) {
            return Ok(());
        }
        let own = own_model(folder, &file, self.edition, text)?;
        let (after, has_one) = give_back(text, self.edition, own.as_ref()).map_err(|e| in_file(&file, e))?;
        if after != text {
            replace(&real, before.as_deref(), &after).map_err(|e| in_file(&file, e))?;
        }
        match &self.chosen {
            Some(chosen) if !has_one => behind(chosen, self.edition),
            _ => Ok(()),
        }
    }
}
/// People keep their settings elsewhere and link to them. The link stays, the real file changes.
fn real(file: &Path) -> Result<PathBuf> {
    if !file.is_symlink() {
        return Ok(file.into());
    }
    fs::canonicalize(file).map_err(|e| disk::failed("read", file, &e))
}
fn text_of<'a>(content: Option<&'a [u8]>, file: &Path) -> Result<&'a str> {
    let text = std::str::from_utf8(content.unwrap_or_default());
    text.map_err(|_| in_file(file, broken("it is not a text file")))
}
/// The file as it was before this edition came.
fn copy_of(file: &Path, edition: &str) -> PathBuf {
    disk::beside(file, &format!(".before-{edition}"))
}
/// Ours is about to take its place.
fn write_down(text: &str, folder: &Path) -> Result<()> {
    let now = match parse(text)?.object_value() {
        Some(root) => value(&root, "model")?,
        None => None,
    };
    if now.as_ref().is_some_and(of_icepick) {
        return Ok(());
    }
    let (note, new) = (folder.join(BEFORE), now.unwrap_or_default().to_string());
    if disk::read(&note)?.as_deref() != Some(new.as_bytes()) {
        disk::write(&note, new.as_bytes(), PRIVATE)?;
    }
    Ok(())
}
/// Until 0.4 there was only the copy of the whole file, from before the first time.
fn own_model(folder: &Path, file: &Path, edition: &Edition, current: &str) -> Result<Option<Value>> {
    let note = disk::read(&folder.join(BEFORE))?.and_then(|note| serde_json::from_slice::<Value>(&note).ok());
    if let Some(note) = note {
        return Ok(Some(note).filter(|model| !model.is_null() && !of_icepick(model)));
    }
    let current_providers = providers_in(current);
    for edition in [edition.id].into_iter().chain(IDS) {
        if let Some(model) = disk::read(&copy_of(file, edition))?.and_then(|copy| model_of(&copy, current_providers.as_ref())) {
            return Ok(Some(model));
        }
    }
    Ok(None)
}
/// Without a model in its settings, OpenCode opens with the last one that was picked in its window. If that is ours, those before it count again.
fn behind(chosen: &Path, edition: &Edition) -> Result<()> {
    let before = disk::read(chosen)?;
    let all = before.as_deref().and_then(|b| serde_json::from_slice::<Value>(b).ok());
    let Some(mut all) = all else { return Ok(()) };
    let Some(recent) = all.get_mut("recent").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    let is_ours = |m: &Value| m.get("providerID").is_some_and(|p| p == edition.id);
    if !recent.first().is_some_and(is_ours) {
        return Ok(());
    }
    // `false` comes first, and nothing else changes its place.
    recent.sort_by_key(of_icepick);
    let new = serde_json::to_string_pretty(&all).map_err(|e| Error::Other(e.to_string()))?;
    replace(chosen, before.as_deref(), &new)
}
/// The two Icepicks can come at the same moment, for example when both GPUs get ready, and one of the entries would be lost. Locking the
/// folder leaves nothing in it. Windows cannot do that. Without a turn it goes on after a moment: OpenCode does not wait either.
fn turn(folder: &Path) -> Option<File> {
    let folder = File::open(folder).ok()?;
    for _ in 0..40 {
        match folder.try_lock() {
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(50)),
            done => return done.is_ok().then_some(folder),
        }
    }
    None
}
/// Not if another program changed the file since we read it.
fn replace(file: &Path, before: Option<&[u8]>, after: &str) -> Result<()> {
    if disk::read(file)?.as_deref() != before {
        return Err(broken("another program just changed it. Try again"));
    }
    let mode = icepick_system::mode_of(file).unwrap_or(PRIVATE);
    disk::write(file, after.as_bytes(), mode)
}
/// OpenCode reads both, and `.jsonc` wins. It makes that one itself if there is none.
fn settings_file(folder: &Path) -> PathBuf {
    let (jsonc, json) = (folder.join("opencode.jsonc"), folder.join("opencode.json"));
    let there = |p: &Path| p.symlink_metadata().is_ok();
    if there(&json) && !there(&jsonc) { json } else { jsonc }
}
fn key_reference(key_file: &Path) -> Result<String> {
    // OpenCode puts the file in before it reads the JSON, and `}` ends the path.
    let path = key_file
        .to_str()
        .map(|p| if cfg!(windows) { p.replace('\\', "/") } else { p.into() });
    let path = path.filter(|p| !p.contains(['}', '"', '\\']));
    let path = path.ok_or_else(|| Error::Other(format!("OpenCode cannot read a key from {}", key_file.display())))?;
    Ok(format!("{{file:{path}}}"))
}
fn broken(why: &str) -> Error {
    Error::Other(why.into())
}
fn in_file(file: &Path, why: Error) -> Error {
    Error::Other(format!(
        "The settings of OpenCode stay as they are ({}): {why}.",
        file.display()
    ))
}

struct Wanted<'a> {
    edition: &'a Edition,
    address: &'a str,
    key: String,
    ai: Ai,
    context: u32,
    as_default: bool,
    /// User-chosen display name. When present, updates both provider and model names.
    display_name: Option<&'a str>,
    /// The user's own model, from the copy that was made before the first change.
    model_before: Option<Value>,
}
/// What selects our model in OpenCode, whatever runs.
fn ours(edition: &Edition) -> Value {
    json!(format!("{}/{API_MODEL}", edition.id))
}
/// Its name in the list of OpenCode.
const NAME: &str = "Icepick 01";
/// Until 0.3.2 each model had an entry of its own, with its id and one of these names.
const NAMES_BEFORE: [&str; 3] = ["Qwen4 35B", Ai::Qwen.name(), Ai::Muse.name()];
fn patch(text: &str, wanted: &Wanted) -> Result<String> {
    let Edition { name, id: us, .. } = *wanted.edition;
    let tree = parse(text)?;
    let root = tree
        .object_value_or_create()
        .ok_or_else(|| broken("it is not a list of settings"))?;
    if listed(&root, "disabled_providers")?.is_some_and(|list| list.contains(&json!(us))) {
        return Err(broken(&format!(
            "it forbids {name}. Remove \"{us}\" from \"disabled_providers\""
        )));
    }
    if listed(&root, "enabled_providers")?.is_some_and(|list| !list.contains(&json!(us))) {
        return Err(broken(&format!(
            "it allows only some providers. Add \"{us}\" to \"enabled_providers\""
        )));
    }
    let our_model = ours(wanted.edition);

    let provider = object(&object(&root, "provider")?, us)?;
    set(&provider, "npm", json!("@ai-sdk/openai-compatible"))?;
    match wanted.display_name {
        Some(custom) => set(&provider, "name", json!(custom))?,
        None => set_if_missing(&provider, "name", json!(name))?,
    }
    let options = object(&provider, "options")?;
    set(&options, "baseURL", json!(wanted.address))?;
    set(&options, "apiKey", json!(wanted.key))?;
    let models = object(&provider, "models")?;
    for ai in Ai::ALL {
        replace_entry(&root, &models, ai.id(), wanted.edition)?;
    }
    let model = object(&models, API_MODEL)?;
    match wanted.display_name {
        Some(custom) => set(&model, "name", json!(custom))?,
        None => set_if_missing(&model, "name", json!(NAME))?,
    }
    let limit = object(&model, "limit")?;
    set(&limit, "context", json!(wanted.context))?;
    set(&limit, "output", json!(wanted.context.min(wanted.ai.facts().longest_answer)))?;
    // Both models read pictures. For a machine that is older than that, `link` leaves them out. Icepick Dev has said "only text" for some hours.
    if value(&model, "modalities")?.is_none_or(|said| said == json!({"input": ["text"], "output": ["text"]})) {
        set(&model, "modalities", json!({"input": ["text", "image"], "output": ["text"]}))?;
    }
    set(&model, "reasoning", json!(true))?;
    let (variants, variants_cst) = variants_for(wanted.ai);
    set_with(&model, "variants", variants, variants_cst)?;

    if wanted.as_default {
        set(&root, "model", our_model)?;
    } else {
        own_again(&root, wanted.edition, wanted.model_before.as_ref())?;
    }
    Ok(tree.to_string())
}
/// Only the model changes. `true`: there is one now.
fn give_back(text: &str, edition: &Edition, own: Option<&Value>) -> Result<(String, bool)> {
    let tree = parse(text)?;
    let Some(root) = tree.object_value() else {
        return Ok((text.into(), false));
    };
    own_again(&root, edition, own)?;
    let has_one = value(&root, "model")?.is_some();
    Ok((tree.to_string(), has_one))
}
/// If it is ours. The user can have chosen another one since then.
fn own_again(root: &CstObject, edition: &Edition, own: Option<&Value>) -> Result<()> {
    let Some(now) = value(root, "model")? else { return Ok(()) };
    let before = |ai: Ai| json!(format!("{}/{}", edition.id, ai.id()));
    if now != ours(edition) && !Ai::ALL.into_iter().any(|ai| now == before(ai)) {
        return Ok(());
    }
    match own {
        Some(own) => set(root, "model", own.clone()),
        None => remove(root, "model"),
    }
}
/// Removes the entry that we made for one model. What used it uses the one for all. An entry that the user changed stays, and works.
fn replace_entry(root: &CstObject, models: &CstObject, id: &str, edition: &Edition) -> Result<()> {
    let Some(entry) = value(models, id)? else {
        return Ok(());
    };
    let entry = entry
        .as_object()
        .ok_or_else(|| broken(&format!("\"{id}\" is not a list of settings")))?;
    let made_by_us = entry.iter().all(|(key, value)| match key.as_str() {
        "name" => value.as_str().is_some_and(|name| NAMES_BEFORE.contains(&name)),
        key => key == "limit",
    });
    if made_by_us {
        remove(models, id)?;
        let before = format!("{}/{id}", edition.id);
        rename_models(root, &|model| model == before, &ours(edition));
    }
    Ok(())
}
fn rename_models(object: &CstObject, old: &dyn Fn(&str) -> bool, our_model: &Value) {
    let is_old = |v: Value| v.as_str().is_some_and(old);
    for prop in object.properties() {
        if let Some(inner) = prop.object_value() {
            rename_models(&inner, old, our_model);
        } else if matches!(prop.decoded_name().as_deref(), Some("model" | "small_model"))
            && prop.value().and_then(|v| v.to_serde_value()).is_some_and(is_old)
        {
            prop.set_value(input(our_model));
        }
    }
}
/// Custom provider names declared in a config file's top-level `provider` map.
fn providers_in(text: &str) -> Option<std::collections::HashSet<String>> {
    let tree = parse(text).ok()?;
    let providers = value(&tree.object_value()?, "provider").ok()??;
    Some(providers.as_object()?.keys().cloned().collect())
}
/// Provider ID carried by a model value (`provider/model` or `{"providerID": ...}`).
fn provider_of(model: &Value) -> Option<&str> {
    match model.as_str() {
        Some(model) => model.split('/').next(),
        None => model.get("providerID").and_then(Value::as_str),
    }
}
/// The user's own model in a historical backup. Skips custom providers that were since removed.
fn model_of(content: &[u8], current_providers: Option<&std::collections::HashSet<String>>) -> Option<Value> {
    let text = std::str::from_utf8(content).ok()?;
    let tree = parse(text).ok()?;
    let root = tree.object_value()?;
    let model = value(&root, "model").ok()??;
    if of_icepick(&model) {
        return None;
    }
    if let Some(provider_id) = provider_of(&model) {
        let defined_in_backup = value(&root, "provider")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().map(|m| m.contains_key(provider_id)))
            .unwrap_or(false);
        if defined_in_backup && !current_providers.is_some_and(|p| p.contains(provider_id)) {
            return None;
        }
    }
    Some(model)
}
/// Of one of the two Icepicks. OpenCode writes a model as `provider/model`, or in parts.
fn of_icepick(model: &Value) -> bool {
    provider_of(model).is_some_and(|p| IDS.contains(&p))
}

/// JSON with comments and commas at the end, as OpenCode reads it. An error does not quote the file: there may be keys in it.
fn parse(text: &str) -> Result<CstRootNode> {
    let options = ParseOptions {
        allow_comments: true,
        allow_trailing_commas: true,
        allow_loose_object_property_names: false,
        allow_missing_commas: false,
        allow_single_quoted_strings: false,
        allow_hexadecimal_numbers: false,
        allow_unary_plus_numbers: false,
        allow_bare_decimal_point_numbers: false,
        allow_non_finite_numbers: false,
        allow_extended_string_escapes: false,
    };
    CstRootNode::parse(text, &options).map_err(|e| broken(&format!("there is a mistake in line {}", e.line_display())))
}
fn get(object: &CstObject, name: &str) -> Result<Option<CstObjectProp>> {
    let mut found = object
        .properties()
        .into_iter()
        .filter(|p| p.decoded_name().as_deref() == Some(name));
    let first = found.next();
    // OpenCode takes the last one, but nobody can know which one the user means.
    if found.next().is_some() {
        return Err(broken(&format!("\"{name}\" is there twice")));
    }
    Ok(first)
}
fn value(object: &CstObject, name: &str) -> Result<Option<Value>> {
    Ok(get(object, name)?.and_then(|p| p.value()?.to_serde_value()))
}
fn listed(object: &CstObject, name: &str) -> Result<Option<Vec<Value>>> {
    match value(object, name)? {
        None => Ok(None),
        Some(Value::Array(list)) => Ok(Some(list)),
        Some(_) => Err(broken(&format!("\"{name}\" is not a list"))),
    }
}
/// The object with this name, made if it is missing.
fn object(parent: &CstObject, name: &str) -> Result<CstObject> {
    let prop = get(parent, name)?.unwrap_or_else(|| parent.append(name, CstInputValue::Object(vec![])));
    prop.object_value()
        .ok_or_else(|| broken(&format!("\"{name}\" is not a list of settings")))
}
/// Exact `variants` map for `ai` in ascending effort order (so OpenCode cycles in order).
fn variants_for(ai: Ai) -> (Value, CstInputValue) {
    let mut map = serde_json::Map::new();
    let mut cst = Vec::with_capacity(ai.facts().efforts.len());
    for &effort in ai.facts().efforts {
        let key = effort.as_str().to_owned();
        let api = effort.api_value().to_owned();
        map.insert(key.clone(), json!({ "reasoningEffort": api }));
        cst.push((
            key,
            CstInputValue::Object(vec![("reasoningEffort".into(), CstInputValue::String(api))]),
        ));
    }
    (Value::Object(map), CstInputValue::Object(cst))
}
fn set(object: &CstObject, name: &str, new: Value) -> Result<()> {
    let cst = input(&new);
    set_with(object, name, new, cst)
}
fn set_with(object: &CstObject, name: &str, new: Value, cst: CstInputValue) -> Result<()> {
    match get(object, name)? {
        None => {
            object.append(name, cst);
        }
        // The same value in other words stays.
        Some(prop) if prop.value().and_then(|v| v.to_serde_value()).as_ref() == Some(&new) => {}
        Some(prop) => prop.set_value(cst),
    }
    Ok(())
}
fn set_if_missing(object: &CstObject, name: &str, new: Value) -> Result<()> {
    if get(object, name)?.is_none() {
        set(object, name, new)
    } else {
        Ok(())
    }
}
fn remove(object: &CstObject, name: &str) -> Result<()> {
    if let Some(prop) = get(object, name)? {
        prop.remove();
    }
    Ok(())
}
fn input(value: &Value) -> CstInputValue {
    match value {
        Value::Null => CstInputValue::Null,
        Value::Bool(b) => CstInputValue::Bool(*b),
        Value::Number(n) => CstInputValue::Number(n.to_string()),
        Value::String(s) => CstInputValue::String(s.clone()),
        Value::Array(list) => CstInputValue::Array(list.iter().map(input).collect()),
        Value::Object(all) => CstInputValue::Object(all.iter().map(|(k, v)| (k.clone(), input(v))).collect()),
    }
}

#[cfg(test)]
mod tests;
