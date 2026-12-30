#![allow(clippy::unwrap_used)]
use super::*;
use icepick_model::edition::{DEV, ICEPICK};
use icepick_system::mode_of;

const ADDRESS: &str = "http://127.0.0.1:8933/v1";
const KEY: &str = "sk-ip-made-up-key";
const OURS: &str = "icepick/icepick-01";

/// Settings as a user may have them, with an entry of the old program.
const FULL: &str = r#"// prefix
{
  "$schema": "https://opencode.ai/config.json",
  "small_model" : "other/small", // keep this exact
  "model" : "other/large",
  "provider": {
    // my own server
    "other": {"options": {"apiKey": "user-secret"}},
    "custom-local": { "options" : { "baseURL" : "https://untouched/v1", "x" : "é漢" } }, // stays
  },
  "agent": {
    "helper": {"prompt" : "custom prompt", "tools": {"skill": true}, "model": "other/large"},
    "custom": { "model" : "other/large", "temperature" : 0.5 },
  },
  "policy" : [ { "a": "b" } ],
}
// suffix
"#;
/// What must be in the file afterwards, byte for byte.
const UNTOUCHED: [&str; 10] = [
    "// prefix\n{\n",
    "\"small_model\" : \"other/small\", // keep this exact\n",
    "    // my own server\n    \"other\": {\"options\": {\"apiKey\": \"user-secret\"}},\n",
    "\"custom-local\": { \"options\" : { \"baseURL\" : \"https://untouched/v1\", \"x\" : \"é漢\" } }, // stays\n",
    "\"prompt\" : \"custom prompt\", \"tools\": {\"skill\": true}",
    "\"custom\": { \"model\" : \"other/large\", \"temperature\" : 0.5 },\n",
    "\"policy\" : [ { \"a\": \"b\" } ],\n",
    "\"$schema\": \"https://opencode.ai/config.json\",\n",
    "\"agent\": {\n",
    "}\n// suffix\n",
];

fn wanted(as_default: bool) -> Wanted<'static> {
    Wanted {
        edition: &ICEPICK,
        address: ADDRESS,
        key: "{file:/config/opencode.key}".into(),
        ai: Ai::Qwen,
        context: 65_536,
        as_default,
        display_name: None,
        model_before: None,
    }
}
fn read(text: &str) -> Value {
    parse(text).unwrap().to_serde_value().unwrap()
}

#[test]
fn a_new_file_is_readable_for_people() {
    let text = patch("", &wanted(true)).unwrap();
    let expected = r#"{
  "provider": {
    "icepick": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Icepick",
      "options": {
        "baseURL": "http://127.0.0.1:8933/v1",
        "apiKey": "{file:/config/opencode.key}"
      },
      "models": {
        "icepick-01": {
          "name": "Icepick 01",
          "limit": {
            "context": 65536,
            "output": 8192
          },
          "modalities": {
            "input": ["text", "image"],
            "output": ["text"]
          },
          "reasoning": true,
          "variants": {
            "off": {
              "reasoningEffort": "none"
            },
            "low": {
              "reasoningEffort": "low"
            },
            "high": {
              "reasoningEffort": "high"
            },
            "xhigh": {
              "reasoningEffort": "xhigh"
            }
          }
        }
      }
    }
  },
  "model": "icepick/icepick-01"
}
"#;
    assert_eq!(text, expected);
}
/// As 0.3.2 wrote it, after both models had run.
const BOTH: &str = r#"{
  "provider": {"icepick": {
    "name": "Icepick",
    "options": {"baseURL": "http://127.0.0.1:8933/v1"},
    "models": {
      "qwen4-q4": {"name": "Qwen4-35B-A3B Heretic v3", "limit": {"context": 65536, "output": 8192}},
      "muse-q4": {"name": "Muse-Glimmer-1.5-30B-Unbound by nokeep", "limit": {"context": 131072, "output": 16384}}
    }
  }},
  "agent": {"mine": {"model": "icepick/muse-q4"}},
  "model": "icepick/qwen4-q4"
}"#;
#[test]
fn one_entry_takes_the_place_of_those_for_each_model() {
    let text = patch(BOTH, &wanted(true)).unwrap();
    let all = read(&text);
    let models = all["provider"]["icepick"]["models"].as_object().unwrap();
    assert_eq!(models.keys().collect::<Vec<_>>(), ["icepick-01"]);
    assert_eq!((&all["model"], &all["agent"]["mine"]["model"]), (&json!(OURS), &json!(OURS)));
    assert_eq!(patch(&text, &wanted(true)).unwrap(), text, "the second time changes nothing");
    // The name of the very first versions too.
    let first = read(&patch(&BOTH.replace("Qwen4-35B-A3B Heretic v3", "Qwen4 35B"), &wanted(true)).unwrap());
    assert_eq!(first["provider"]["icepick"]["models"].get("qwen4-q4"), None);
    // Not by default any more: nothing is left that points to us but the agent of the user.
    let not = read(&patch(BOTH, &wanted(false)).unwrap());
    assert_eq!((not.get("model"), &not["agent"]["mine"]["model"]), (None, &json!(OURS)));
}
#[test]
fn an_entry_that_the_user_changed_stays() {
    for (ours, own) in [
        ("Muse-Glimmer-1.5-30B-Unbound by nokeep\"", "My model\""),
        ("\"output\": 16384}", "\"output\": 16384}, \"options\": {\"temperature\": 0}"),
    ] {
        let before = BOTH.replace(ours, own);
        assert_ne!(before, BOTH);
        let all = read(&patch(&before, &wanted(true)).unwrap());
        let models = &all["provider"]["icepick"]["models"];
        assert_eq!(models["muse-q4"], read(&before)["provider"]["icepick"]["models"]["muse-q4"]);
        assert_eq!(all["agent"]["mine"]["model"], "icepick/muse-q4");
        assert_eq!((models.get("qwen4-q4"), &all["model"]), (None, &json!(OURS)));
    }
}
#[test]
fn everything_else_stays_when_icepick_is_added() {
    for as_default in [true, false] {
        let text = patch(FULL, &wanted(as_default)).unwrap();
        for part in UNTOUCHED {
            assert!(text.contains(part), "lost {part:?} in\n{text}");
        }
        let all = read(&text);
        assert_eq!(all["provider"]["icepick"]["options"]["baseURL"], ADDRESS);
        assert_eq!(all["agent"]["helper"]["model"], "other/large");
        assert_eq!(all.get("model"), Some(&json!(if as_default { OURS } else { "other/large" })));
        assert_eq!(
            patch(&text, &wanted(as_default)).unwrap(),
            text,
            "the second time changes nothing"
        );
    }
}
#[test]
fn own_changes_inside_our_entry_stay() {
    let own = r#"{
  "provider": {
    "icepick": {
      "name": "My GPU",
      "options": { "baseURL": "http://127.0.0.1:1/v1", "timeout": false }, // slow line
      "models": { "icepick-01": { "name": "Q", "limit": { "context": 1 }, "options": { "temperature": 0 } }, "mine": {} }
    }
  }
}"#;
    let text = patch(own, &wanted(false)).unwrap();
    assert!(text.contains("// slow line"), "{text}");
    let icepick = &read(&text)["provider"]["icepick"];
    assert_eq!(
        (&icepick["name"], &icepick["options"]["timeout"]),
        (&json!("My GPU"), &json!(false))
    );
    assert_eq!(icepick["options"]["baseURL"], ADDRESS);
    let model = &icepick["models"]["icepick-01"];
    assert_eq!((&model["name"], &model["options"]["temperature"]), (&json!("Q"), &json!(0)));
    assert_eq!(model["limit"], json!({"context": 65_536, "output": 8192}));
    assert!(icepick["models"].get("mine").is_some());
}
#[test]
fn comments_line_ends_and_empty_files() {
    for text in [
        "",
        " \n",
        "// only a comment",
        "{}",
        "{/* keep */}",
        "{\r\n// keep\r\n}",
        "{\"a\":\"é,}漢\" // comma, brace }\n}",
        "{\"a\":1,/* ,} */}",
        "{\"a\":1}",
    ] {
        let after = patch(text, &wanted(true)).unwrap();
        assert_eq!(read(&after)["model"], OURS, "{after}");
        for comment in ["// only a comment", "/* keep */", "// keep", "// comma, brace }", "/* ,} */"] {
            assert_eq!(after.contains(comment), text.contains(comment), "{after}");
        }
        assert_eq!(patch(&after, &wanted(true)).unwrap(), after);
    }
    let windows = patch("{\r\n  \"a\": 1\r\n}\r\n", &wanted(true)).unwrap();
    assert_eq!(windows.matches('\n').count(), windows.matches("\r\n").count(), "{windows:?}");
}
#[test]
fn the_same_value_in_other_words_stays() {
    let text = patch("", &wanted(true))
        .unwrap()
        .replace("icepick/icepick", "\\u0069cepick\\/icepick")
        .replace(": 8192", " :8192");
    assert_eq!(patch(&text, &wanted(true)).unwrap(), text);
}
#[test]
fn short_contexts_have_short_answers() {
    let short = Wanted {
        context: 4096,
        ..wanted(false)
    };
    let limit = &read(&patch("", &short).unwrap())["provider"]["icepick"]["models"]["icepick-01"]["limit"];
    assert_eq!(*limit, json!({"context": 4096, "output": 4096}));
}
#[test]
fn another_model_updates_limits_and_reasoning_variants() {
    let muse = |as_default| Wanted {
        ai: Ai::Muse,
        context: 131_072,
        ..wanted(as_default)
    };
    let own = |wanted: Wanted<'static>| Wanted {
        model_before: model_of_any(br#"{"model": "other/large"}"#),
        ..wanted
    };
    let before = "// keep my comment\n{\n  \"model\": \"other/large\"\n}\n";
    let first = patch(before, &own(wanted(false))).unwrap();
    assert!(first.contains("// keep my comment"), "{first}");
    let qwen_model = &read(&first)["provider"]["icepick"]["models"]["icepick-01"];
    assert_eq!(read(&first)["model"], "other/large");
    assert_eq!(qwen_model["reasoning"], json!(true));
    assert_eq!(qwen_model.get("options"), None, "no hardcoded top-level reasoningEffort");
    assert_eq!(
        qwen_model["variants"],
        json!({
            "off": { "reasoningEffort": "none" },
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" },
        })
    );
    assert_eq!(qwen_model["variants"].get("medium"), None);

    let first_default = patch(r#"{"model": "other/large"}"#, &own(wanted(true))).unwrap();
    let second = patch(&first_default, &own(muse(true))).unwrap();
    let all = read(&second);
    assert_eq!(all["model"], OURS);
    let muse_model = &all["provider"]["icepick"]["models"]["icepick-01"];
    assert_eq!(muse_model["limit"], json!({"context": 131_072, "output": 16_384}));
    assert_eq!(muse_model["reasoning"], json!(true));
    assert_eq!(
        muse_model["variants"],
        json!({
            "low": { "reasoningEffort": "low" },
            "medium": { "reasoningEffort": "medium" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" },
        })
    );
    assert_eq!(muse_model["variants"].get("off"), None);
    assert_eq!(patch(&second, &own(wanted(true))).unwrap(), first_default, "and back");

    // Switching with comments and user default preserved.
    let muse_kept = patch(&first, &own(muse(false))).unwrap();
    assert!(muse_kept.contains("// keep my comment"), "{muse_kept}");
    assert_eq!(read(&muse_kept)["model"], "other/large");
    assert_eq!(patch(&muse_kept, &own(wanted(false))).unwrap(), first);

    // Not by default any more: the own one of the user comes back.
    for ai in [wanted(false), muse(false)] {
        assert_eq!(read(&patch(&second, &own(ai)).unwrap())["model"], "other/large");
    }
}
#[test]
fn not_the_default_any_more() {
    let ours = patch("", &wanted(true)).unwrap();
    assert_eq!(read(&patch(&ours, &wanted(false)).unwrap()).get("model"), None);
    let before = Wanted {
        model_before: model_of_any(br#"{"model": "other/large"}"#),
        ..wanted(false)
    };
    assert_eq!(read(&patch(&ours, &before).unwrap())["model"], "other/large");
    // The user chose another model since then.
    let own = ours.replace(OURS, "other/new");
    assert_eq!(patch(&own, &before).unwrap(), own);
    let icepicks = [
        &br#"{"model": "icepick/x"}"#[..],
        br#"{"model": "icepick-dev/x"}"#,
        br#"{"model": {"providerID": "icepick", "model": "x"}}"#,
    ];
    for copy in icepicks.into_iter().chain([&b"{"[..], b"{}"]) {
        assert_eq!(model_of_any(copy), None);
    }
}
#[test]
fn files_with_mistakes_are_refused_and_not_quoted() {
    for text in [
        r#"{"provider":{},"\u0070rovider":{}}"#,
        r#"{"provider":[]}"#,
        r#"{"provider":{"icepick":null}}"#,
        r#"{"provider":{"icepick":{"options":false}}}"#,
        r#"{"provider":{"icepick":{"models":{"qwen4-q4":[]}}}}"#,
        r#"{"enabled_providers":"user-secret"}"#,
        "[]",
        "null",
        "{unquoted:1}",
        "{'single':1}",
        "{\"a\":1 \"b\":2}",
        "{\"a\":+1}",
        "{\"a\":0xff}",
        "{\"user-secret\": }",
        "{\"a\": \"user-secret",
    ] {
        let error = patch(text, &wanted(true)).unwrap_err().to_string();
        assert!(!error.contains("user-secret") && !error.contains("unquoted"), "{error}");
    }
}
#[test]
fn a_list_that_shuts_icepick_out_is_named() {
    for (text, name) in [
        (r#"{"disabled_providers": ["icepick"]}"#, "disabled_providers"),
        (r#"{"enabled_providers": []}"#, "enabled_providers"),
        (r#"{"enabled_providers": ["other"]}"#, "enabled_providers"),
    ] {
        let error = patch(text, &wanted(true)).unwrap_err().to_string();
        assert!(error.contains(name), "{error}");
    }
    patch(
        r#"{"disabled_providers": ["other"], "enabled_providers": ["icepick"]}"#,
        &wanted(true),
    )
    .unwrap();
}

/// A computer with OpenCode on it.
struct Computer {
    dir: tempfile::TempDir,
}
impl Computer {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("opencode")).unwrap();
        for edition in [&ICEPICK, &DEV] {
            fs::create_dir(dir.path().join(edition.id)).unwrap();
        }
        Self { dir }
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }
    fn connect(&self, key: &str, as_default: bool) -> Result<Option<PathBuf>> {
        self.connect_from(&ICEPICK, key, as_default)
    }
    fn settings(&self, edition: &'static Edition) -> Settings {
        Settings {
            edition,
            folder: Some(self.path("opencode")),
            chosen: Some(self.path("model.json")),
            key_file: self.path(edition.id).join("opencode.key"),
        }
    }
    fn back(&self, edition: &'static Edition) {
        let settings = self.settings(edition);
        twice(|| settings.back()).unwrap();
    }
    /// What a new session opens with, as OpenCode 2.6 finds it.
    fn opens_with(&self) -> Value {
        let file = settings_file(&self.path("opencode"));
        let all = read(&fs::read_to_string(file).unwrap());
        let picked = || {
            let all: Value = serde_json::from_slice(&fs::read(self.path("model.json")).ok()?).ok()?;
            let first = all["recent"].get(0)?;
            Some(json!(format!(
                "{}/{}",
                first["providerID"].as_str()?,
                first["modelID"].as_str()?
            )))
        };
        all.get("model").cloned().or_else(picked).unwrap_or_default()
    }
    fn connect_from(&self, edition: &'static Edition, key: &str, as_default: bool) -> Result<Option<PathBuf>> {
        self.connect_named(edition, key, as_default, "", false)
    }
    fn connect_named(
        &self,
        edition: &'static Edition,
        key: &str,
        as_default: bool,
        name: &str,
        create_dir: bool,
    ) -> Result<Option<PathBuf>> {
        let settings = self.settings(edition);
        let address = format!("http://127.0.0.1:{}/v1", edition.port);
        twice(|| settings.connect(&address, &Secret::new(key), (Ai::Qwen, 65_536), as_default, name, create_dir))
    }
    fn names(&self) -> Vec<String> {
        let all = fs::read_dir(self.path("opencode")).unwrap();
        let mut all: Vec<_> = all.map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        all.sort();
        all
    }
}

#[test]
fn without_opencode_nothing_is_written() {
    let computer = Computer::new();
    fs::remove_dir(computer.path("opencode")).unwrap();
    assert_eq!(computer.connect(KEY, true), Ok(None));
    assert!(!computer.path("opencode").exists() && !computer.path("icepick/opencode.key").exists());
}
#[test]
fn the_file_that_opencode_reads_last_is_used() {
    let computer = Computer::new();
    assert_eq!(
        computer.connect(KEY, true).unwrap(),
        Some(computer.path("opencode/opencode.jsonc"))
    );
    assert_eq!(computer.names(), [BEFORE, "opencode.jsonc"], "nothing to copy");

    let computer = Computer::new();
    fs::write(computer.path("opencode/opencode.json"), "{}").unwrap();
    assert_eq!(
        computer.connect(KEY, true).unwrap(),
        Some(computer.path("opencode/opencode.json"))
    );
    fs::write(computer.path("opencode/opencode.jsonc"), "{}").unwrap();
    assert_eq!(
        computer.connect(KEY, true).unwrap(),
        Some(computer.path("opencode/opencode.jsonc"))
    );
}
#[test]
fn the_first_file_is_kept_and_the_key_is_only_in_its_own_file() {
    let computer = Computer::new();
    let (file, copy) = (
        computer.path("opencode/opencode.jsonc"),
        computer.path("opencode/opencode.jsonc.before-icepick"),
    );
    fs::write(&file, FULL).unwrap();
    #[cfg(unix)]
    fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(0o640)).unwrap();
    let mode = mode_of(&file).unwrap();
    computer.connect(KEY, true).unwrap();
    let first = fs::read_to_string(&file).unwrap();
    assert!(!first.contains(KEY));
    let key_file = computer.path("icepick/opencode.key");
    assert_eq!(
        read(&first)["provider"]["icepick"]["options"]["apiKey"],
        format!("{{file:{}}}", key_file.display().to_string().replace('\\', "/"))
    );
    assert_eq!(fs::read_to_string(&key_file).unwrap(), KEY);
    assert_eq!([&file, &copy, &key_file].map(|f| mode_of(f).unwrap()), [mode, 0o600, 0o600]);
    assert_eq!(fs::read_to_string(&copy).unwrap(), FULL);

    // Another key and another default later: the copy is still the file from before Icepick.
    computer.connect("sk-ip-made-up-second", false).unwrap();
    assert_eq!(fs::read_to_string(&key_file).unwrap(), "sk-ip-made-up-second");
    assert_eq!(
        read(&fs::read_to_string(&file).unwrap()).get("model"),
        Some(&json!("other/large"))
    );
    assert_eq!(fs::read_to_string(&copy).unwrap(), FULL);
    assert_eq!(
        computer.names(),
        ["model-before-icepick.json", "opencode.jsonc", "opencode.jsonc.before-icepick"]
    );
}
#[test]
fn the_model_of_the_user_comes_back() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.json");
    fs::write(&file, r#"{"model": "other/large"}"#).unwrap();
    computer.connect(KEY, true).unwrap();
    assert_eq!(read(&fs::read_to_string(&file).unwrap())["model"], OURS);
    computer.connect(KEY, false).unwrap();
    assert_eq!(read(&fs::read_to_string(&file).unwrap())["model"], "other/large");
}
/// Each start and each stop, and between them the user goes on using OpenCode.
#[test]
fn after_the_gpu_the_model_is_the_one_from_before_this_start() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.jsonc");
    let write = |model: &str| {
        fs::write(
            &file,
            format!("{{\n  // mine\n  \"model\": {model}, // the best\n  \"x\": 1\n}}\n"),
        )
        .unwrap()
    };
    let in_parts = r#"{"providerID":"other","model":"large","variant":"high"}"#;
    for model in [r#""other/large""#, r#""other/new""#, in_parts] {
        write(model);
        let before = read(&fs::read_to_string(&file).unwrap());
        for _ in 0..2 {
            computer.connect(KEY, true).unwrap();
            assert_eq!(computer.opens_with(), OURS);
            // For example another port while it is on.
            computer.connect(KEY, true).unwrap();
            computer.back(&ICEPICK);
            assert_eq!(computer.opens_with(), before["model"]);
            let text = fs::read_to_string(&file).unwrap();
            assert!(text.contains("  // mine\n") && text.contains(", // the best\n"), "{text}");
            assert!(read(&text)["provider"].get("icepick").is_some(), "it can still be picked");
            computer.back(&ICEPICK);
            assert_eq!(fs::read_to_string(&file).unwrap(), text, "the second time changes nothing");
        }
    }
    // Chosen while the GPU was on.
    computer.connect(KEY, true).unwrap();
    write(r#""other/meanwhile""#);
    computer.back(&ICEPICK);
    assert_eq!(computer.opens_with(), "other/meanwhile");
}
/// Most people never write a model into the file. They pick one in the window of OpenCode.
#[test]
fn after_the_gpu_the_model_picked_in_opencode_counts_again() {
    let computer = Computer::new();
    let model = |p: &str, m: &str| json!({"providerID": p, "modelID": m});
    let (large, small) = (model("other", "large"), model("other", "small"));
    let (ours, dev) = (model("icepick", API_MODEL), model("icepick-dev", API_MODEL));
    let pick = |recent: Value| {
        let all = json!({"recent": recent, "favorite": [ours], "variant": {"other/large": "high"}, "more": 1});
        fs::write(computer.path("model.json"), all.to_string()).unwrap();
        all
    };
    let picked = || read(&fs::read_to_string(computer.path("model.json")).unwrap());
    let all = pick(json!([large, small]));
    computer.connect(KEY, true).unwrap();
    assert_eq!(computer.opens_with(), OURS);
    computer.back(&ICEPICK);
    assert_eq!((computer.opens_with(), picked()), (json!("other/large"), all));
    // Ours was picked there too, and Icepick is not even the default one.
    pick(json!([ours, dev, small, large]));
    computer.connect(KEY, false).unwrap();
    assert_eq!(computer.opens_with(), OURS);
    computer.back(&ICEPICK);
    assert_eq!(computer.opens_with(), "other/small");
    let mut now = picked();
    assert_eq!(now["recent"].take(), json!([small, large, ours, dev]));
    assert_eq!(
        (&now["favorite"], &now["more"]),
        (&json!([ours]), &json!(1)),
        "nothing else has changed"
    );
    // A model in the file comes first, so the list does not matter.
    let all = pick(json!([ours, large]));
    let file = r#"{"model": "other/x", "provider": {"icepick": {}}}"#;
    fs::write(computer.path("opencode/opencode.jsonc"), file).unwrap();
    computer.back(&ICEPICK);
    assert_eq!(picked(), all);
}
/// Icepick 0.4 left its model there when the GPU stopped, and wrote nothing down but the first file.
#[test]
fn the_first_launch_of_a_newer_icepick_gives_the_model_back() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.jsonc");
    for (stuck, edition) in [
        (OURS, &ICEPICK),
        ("icepick/muse-q4", &ICEPICK),
        ("icepick-dev/icepick-01", &DEV),
    ] {
        let text = json!({"model": stuck, "provider": {edition.id: {}}}).to_string();
        fs::write(&file, text).unwrap();
        // The copy of Dev is from a time when the other one was the default.
        for (copy, model) in [("icepick-dev", OURS), ("icepick", "other/large")] {
            let copy = computer.path(&format!("opencode/opencode.jsonc.before-{copy}"));
            fs::write(copy, json!({"model": model}).to_string()).unwrap();
        }
        computer.back(edition);
        assert_eq!(computer.opens_with(), "other/large", "{stuck}");
    }
}
#[test]
fn nothing_to_give_back_changes_nothing() {
    let computer = Computer::new();
    computer.back(&ICEPICK);
    assert_eq!(computer.names(), [""; 0]);
    let file = computer.path("opencode/opencode.jsonc");
    // Also a mistake in the file is not our business then.
    for text in [
        "",
        r#"{"model": "other/large"}"#,
        r#"{"model": "icepick-dev/icepick-01"}"#,
        "{,",
    ] {
        fs::write(&file, text).unwrap();
        computer.back(&ICEPICK);
        assert_eq!(
            (fs::read_to_string(&file).unwrap().as_str(), computer.names().len()),
            (text, 1)
        );
    }
    fs::write(&file, r#"{"model": "icepick/icepick-01",,}"#).unwrap();
    let error = computer.settings(&ICEPICK).back().unwrap_err().to_string();
    assert!(error.contains("mistake in line 1"), "{error}");
    fs::remove_dir_all(computer.path("opencode")).unwrap();
    computer.back(&ICEPICK);
}
/// Both write into the same file, and each one knows only its own entry.
#[test]
fn both_editions_live_side_by_side() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.jsonc");
    let now = || read(&fs::read_to_string(&file).unwrap());
    fs::write(&file, FULL).unwrap();
    computer.connect(KEY, true).unwrap();
    let usual = now();

    // The first time, and as long as nobody switches it on, the model of the user stays the one that opens.
    computer
        .connect_from(&DEV, "sk-ip-made-up-dev", DEV.opencode_default)
        .unwrap();
    let mut both = now();
    assert_eq!(both["model"], OURS);
    let dev = both["provider"].as_object_mut().unwrap().remove("icepick-dev").unwrap();
    assert_eq!(both, usual, "nothing else has changed");
    assert_eq!(
        (&dev["name"], &dev["options"]["baseURL"]),
        (&json!("Icepick Dev"), &json!("http://127.0.0.1:8934/v1"))
    );
    let key = computer
        .path("icepick-dev/opencode.key")
        .display()
        .to_string()
        .replace('\\', "/");
    assert_eq!(dev["options"]["apiKey"], format!("{{file:{key}}}"));
    assert_eq!(fs::read_to_string(computer.path("icepick/opencode.key")).unwrap(), KEY);

    // Switched on and off again. The other Icepick can be off by then, so what comes back is what the user had before both.
    computer.connect_from(&DEV, KEY, true).unwrap();
    assert_eq!(now()["model"], "icepick-dev/icepick-01");
    computer.connect(KEY, false).unwrap();
    assert_eq!(
        now()["model"],
        "icepick-dev/icepick-01",
        "that is not the business of the other one"
    );
    computer.connect_from(&DEV, KEY, false).unwrap();
    assert_eq!(now().get("model"), Some(&json!("other/large")));
    let copies = [
        "model-before-icepick.json",
        "opencode.jsonc",
        "opencode.jsonc.before-icepick",
        "opencode.jsonc.before-icepick-dev",
    ];
    assert_eq!(computer.names(), copies);
}
#[cfg(unix)]
#[test]
fn both_can_write_at_the_same_moment() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.json");
    for _ in 0..20 {
        fs::write(&file, r#"{"model": "other/large"}"#).unwrap();
        std::thread::scope(|scope| {
            for edition in [&ICEPICK, &DEV] {
                let computer = &computer;
                scope.spawn(move || computer.connect_from(edition, KEY, edition.opencode_default).unwrap());
            }
        });
        let all = read(&fs::read_to_string(&file).unwrap());
        assert_eq!(all["provider"].as_object().unwrap().len(), 2, "{all}");
        assert_eq!(all["model"], "other/large");
    }
}
#[test]
fn icepick_dev_leaves_the_entry_of_the_old_program_alone() {
    let dev = Wanted {
        edition: &DEV,
        ..wanted(false)
    };
    let (before, mut after) = (read(FULL), read(&patch(FULL, &dev).unwrap()));
    assert!(after["provider"].as_object_mut().unwrap().remove("icepick-dev").is_some());
    assert_eq!(after, before);
}
#[test]
fn nothing_is_written_when_nothing_changes() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.jsonc");
    fs::write(&file, FULL).unwrap();
    computer.connect(KEY, true).unwrap();
    // Every write is a rename, so an unchanged folder means that there was none.
    let folders = ["opencode", "icepick"].map(|f| computer.path(f));
    let times = || folders.clone().map(|f| fs::metadata(f).unwrap().modified().unwrap());
    let before = times();
    assert_eq!(computer.connect(KEY, true).unwrap(), Some(file));
    assert_eq!(times(), before);
}
#[test]
fn a_file_with_a_mistake_stays_and_the_error_says_where() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.json");
    for broken in [
        &b"{\n  \"provider\": {\n    \"x\": \"user-secret\n}"[..],
        b"{\"a\": \"\xff\"}",
        b"[1]",
    ] {
        fs::write(&file, broken).unwrap();
        let error = computer.connect(KEY, true).unwrap_err().to_string();
        assert!(error.contains("opencode.json") && !error.contains("user-secret"), "{error}");
        assert_eq!(fs::read(&file).unwrap(), broken);
        assert_eq!(computer.names(), ["opencode.json"]);
        assert!(!computer.path("icepick/opencode.key").exists());
    }
}
#[test]
fn a_change_of_another_program_is_not_overwritten() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.json");
    fs::write(&file, "theirs").unwrap();
    for read_before in [Some(&b"{}"[..]), None] {
        replace(&file, read_before, "ours").unwrap_err();
        assert_eq!(fs::read_to_string(&file).unwrap(), "theirs");
    }
    replace(&file, Some(b"theirs"), "ours").unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "ours");
}
#[cfg(unix)]
#[test]
fn a_link_to_the_file_stays_a_link() {
    let computer = Computer::new();
    let (link, real) = (computer.path("opencode/opencode.json"), computer.path("dotfiles.json"));
    fs::write(&real, "{ /* mine */ }").unwrap();
    std::os::unix::fs::symlink("../dotfiles.json", &link).unwrap();
    assert_eq!(computer.connect(KEY, true).unwrap(), Some(link.clone()));
    assert_eq!(fs::read_link(&link).unwrap(), Path::new("../dotfiles.json"));
    let text = fs::read_to_string(&real).unwrap();
    assert!(text.contains("/* mine */") && text.contains(OURS), "{text}");

    fs::remove_file(&real).unwrap();
    computer.connect(KEY, true).unwrap_err();
    assert!(link.is_symlink() && !real.exists());
}
#[test]
fn a_path_that_opencode_would_misread_is_refused() {
    key_reference(Path::new("/Users/me/Library/Application Support/Icepick/opencode.key")).unwrap();
    key_reference(Path::new("/home/{me}/opencode.key")).unwrap_err();
}
#[test]
fn custom_display_name_updates_provider_and_model_without_hijacking_default() {
    let before = r#"{
  "model": "anthropic/claude-sonnet-4",
  "provider": {
    "icepick": {
      "name": "Old Name",
      "models": { "icepick-01": { "name": "Old Model" } }
    }
  }
}"#;
    let custom = Wanted {
        display_name: Some("Private 5090"),
        ..wanted(false)
    };
    let text = patch(before, &custom).unwrap();
    let all = read(&text);
    assert_eq!(all["model"], "anthropic/claude-sonnet-4");
    assert_eq!(all["provider"]["icepick"]["name"], "Private 5090");
    assert_eq!(all["provider"]["icepick"]["models"]["icepick-01"]["name"], "Private 5090");
    assert_eq!(patch(&text, &custom).unwrap(), text, "second write is a no-op");

    // Empty display_name still respects the existing names in the file.
    let kept = read(&patch(&text, &wanted(false)).unwrap());
    assert_eq!(kept["provider"]["icepick"]["name"], "Private 5090");
    assert_eq!(kept["provider"]["icepick"]["models"]["icepick-01"]["name"], "Private 5090");
}
#[test]
fn explicit_setup_creates_missing_config_dir_and_uses_key_file() {
    let computer = Computer::new();
    fs::remove_dir(computer.path("opencode")).unwrap();
    assert_eq!(computer.connect_named(&ICEPICK, KEY, false, "My 5090", false), Ok(None));
    assert!(!computer.path("opencode").exists());

    let written = computer
        .connect_named(&ICEPICK, KEY, false, "  My 5090  ", true)
        .unwrap()
        .expect("config file created");
    assert_eq!(written, computer.path("opencode/opencode.jsonc"));
    let raw = fs::read_to_string(&written).unwrap();
    assert!(!raw.contains(KEY), "raw key must stay in opencode.key");
    let all = read(&raw);
    assert_eq!(all.get("model"), None, "provider-only does not set default model");
    assert_eq!(all["provider"]["icepick"]["name"], "My 5090");
    assert_eq!(all["provider"]["icepick"]["models"]["icepick-01"]["name"], "My 5090");
    let key_file = computer.path("icepick/opencode.key");
    assert_eq!(
        all["provider"]["icepick"]["options"]["apiKey"],
        format!("{{file:{}}}", key_file.display().to_string().replace('\\', "/"))
    );
    assert_eq!(fs::read_to_string(&key_file).unwrap(), KEY);
}
#[test]
fn inspect_reports_unconfigured_configured_and_default_states() {
    let computer = Computer::new();
    let folder = computer.path("opencode");
    let before = inspect_for(&ICEPICK, Some(&folder)).unwrap();
    assert_eq!(
        (before.config_exists, before.configured, before.is_default),
        (false, false, false)
    );
    assert_eq!(before.config_path, Some(folder.join("opencode.jsonc")));

    computer.connect_named(&ICEPICK, KEY, false, "Private 5090", true).unwrap();
    let provider_only = inspect_for(&ICEPICK, Some(&folder)).unwrap();
    assert_eq!(
        (
            provider_only.config_exists,
            provider_only.configured,
            provider_only.is_default,
            provider_only.configured_name.as_deref()
        ),
        (true, true, false, Some("Private 5090"))
    );
    let dev_view = inspect_for(&DEV, Some(&folder)).unwrap();
    assert!(!dev_view.configured && !dev_view.is_default);

    computer.connect_named(&ICEPICK, KEY, true, "Private 5090", true).unwrap();
    let as_default = inspect_for(&ICEPICK, Some(&folder)).unwrap();
    assert!(as_default.configured && as_default.is_default);
}

fn model_of_any(content: &[u8]) -> Option<Value> {
    model_of(content, None)
}
#[test]
fn historical_backup_does_not_restore_a_removed_custom_provider() {
    let computer = Computer::new();
    let file = computer.path("opencode/opencode.jsonc");
    let backup = computer.path("opencode/opencode.jsonc.before-icepick");
    // Historical backup had a custom provider that an earlier Icepick removed from the live file.
    fs::write(
        &backup,
        r#"{"model": "retired/qwen4", "provider": {"retired": {"options": {"baseURL": "http://127.0.0.1:8933/v1"}}}}"#,
    )
    .unwrap();
    fs::write(
        &file,
        r#"{"model": "icepick/icepick-01", "provider": {"icepick": {"options": {"baseURL": "http://127.0.0.1:8933/v1"}}}}"#,
    )
    .unwrap();
    computer.back(&ICEPICK);
    assert_eq!(read(&fs::read_to_string(&file).unwrap()).get("model"), None);

    // A built-in provider not declared in the backup's `provider` map still restores cleanly.
    fs::write(&backup, r#"{"model": "anthropic/claude-sonnet"}"#).unwrap();
    fs::write(
        &file,
        r#"{"model": "icepick/icepick-01", "provider": {"icepick": {"options": {"baseURL": "http://127.0.0.1:8933/v1"}}}}"#,
    )
    .unwrap();
    computer.back(&ICEPICK);
    assert_eq!(
        read(&fs::read_to_string(&file).unwrap()).get("model"),
        Some(&json!("anthropic/claude-sonnet"))
    );
}
