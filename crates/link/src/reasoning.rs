//! On-the-fly reasoning effort injection and safety normalization for chat and responses requests.
//!
//! Preserves the original request byte-for-byte (`None`) whenever no change is needed so line-delta
//! caching and KV prefix reuse stay exact.
use icepick_model::{Ai, Effort};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use std::borrow::Cow;

fn raw_field<'de, D: Deserializer<'de>>(d: D) -> Result<Option<&'de RawValue>, D::Error> {
    <&'de RawValue>::deserialize(d).map(Some)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Chat,
    Responses,
}

#[derive(Deserialize)]
struct Top<'a> {
    #[serde(borrow, default, deserialize_with = "raw_field")]
    reasoning_effort: Option<&'a RawValue>,
    #[serde(borrow, default, deserialize_with = "raw_field")]
    reasoning: Option<&'a RawValue>,
    #[serde(borrow, default, deserialize_with = "raw_field")]
    chat_template_kwargs: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct TemplateKwargs<'a> {
    #[serde(borrow, default, deserialize_with = "raw_field")]
    enable_thinking: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct Reasoning<'a> {
    #[serde(borrow, default, deserialize_with = "raw_field")]
    effort: Option<&'a RawValue>,
}

fn endpoint(path: &str) -> Option<Endpoint> {
    let path = path.split('?').next().unwrap_or(path);
    if path.ends_with("/chat/completions") {
        Some(Endpoint::Chat)
    } else if path.ends_with("/responses") {
        Some(Endpoint::Responses)
    } else {
        None
    }
}

/// Applies per-model safety normalization or live default reasoning effort to a request body.
/// Returns `None` when the request should pass through byte-for-byte unchanged.
pub fn apply(path: &str, body: &[u8], ai: Ai, default_effort: Effort) -> Option<Vec<u8>> {
    let kind = endpoint(path)?;
    let text = std::str::from_utf8(body).ok()?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }
    let top: Top = serde_json::from_str(trimmed).ok()?;

    if let Some(kwargs) = top.chat_template_kwargs
        && let Ok(parsed) = serde_json::from_str::<TemplateKwargs>(kwargs.get())
        && parsed.enable_thinking.is_some_and(|raw| raw.get() != "null")
    {
        return None;
    }

    let effective = ai.resolve_effort(default_effort);
    let inject = (effective != ai.facts().usual_effort).then(|| effective.api_value());

    match kind {
        Endpoint::Chat => apply_chat(text, trimmed, top.reasoning_effort, ai, inject),
        Endpoint::Responses => apply_responses(text, trimmed, top.reasoning, ai, inject),
    }
}

fn apply_chat(
    all: &str,
    root: &str,
    reasoning_effort: Option<&RawValue>,
    ai: Ai,
    inject: Option<&'static str>,
) -> Option<Vec<u8>> {
    if let Some(raw) = reasoning_effort {
        if raw.get() == "null" {
            let api = inject?;
            return Some(replace_raw(all, raw, &format!("\"{api}\"")));
        }
        let val = serde_json::from_str::<Cow<'_, str>>(raw.get()).ok()?;
        let fixed = ai.normalize_request_effort(&val)?;
        return Some(replace_raw(all, raw, &format!("\"{fixed}\"")));
    }
    let api = inject?;
    Some(insert_field(all, root, &format!(r#""reasoning_effort":"{api}""#)))
}

fn apply_responses(all: &str, root: &str, reasoning: Option<&RawValue>, ai: Ai, inject: Option<&'static str>) -> Option<Vec<u8>> {
    if let Some(raw) = reasoning {
        if raw.get() == "null" {
            let api = inject?;
            return Some(replace_raw(all, raw, &format!(r#"{{"effort":"{api}"}}"#)));
        }
        let obj = raw.get();
        if !obj.starts_with('{') || !obj.ends_with('}') {
            return None;
        }
        let parsed: Reasoning = serde_json::from_str(obj).ok()?;
        if let Some(effort_raw) = parsed.effort {
            if effort_raw.get() == "null" {
                let api = inject?;
                return Some(replace_raw(all, effort_raw, &format!("\"{api}\"")));
            }
            let val = serde_json::from_str::<Cow<'_, str>>(effort_raw.get()).ok()?;
            let fixed = ai.normalize_request_effort(&val)?;
            return Some(replace_raw(all, effort_raw, &format!("\"{fixed}\"")));
        }
        let api = inject?;
        return Some(insert_field(all, obj, &format!(r#""effort":"{api}""#)));
    }
    let api = inject?;
    Some(insert_field(all, root, &format!(r#""reasoning":{{"effort":"{api}"}}"#)))
}

fn replace_raw(all: &str, raw: &RawValue, replacement: &str) -> Vec<u8> {
    let raw = raw.get();
    let start = raw.as_ptr() as usize - all.as_ptr() as usize;
    let end = start + raw.len();
    let mut out = Vec::with_capacity(all.len() - raw.len() + replacement.len());
    out.extend_from_slice(&all.as_bytes()[..start]);
    out.extend_from_slice(replacement.as_bytes());
    out.extend_from_slice(&all.as_bytes()[end..]);
    out
}

fn insert_field(all: &str, obj: &str, field: &str) -> Vec<u8> {
    let start = obj.as_ptr() as usize - all.as_ptr() as usize;
    let inner = &obj[1..obj.len() - 1];
    let trimmed = inner.trim_end();
    let at = start + 1 + trimmed.len();
    let mut out = Vec::with_capacity(all.len() + field.len() + 1);
    out.extend_from_slice(&all.as_bytes()[..at]);
    if !trimmed.trim_start().is_empty() {
        out.push(b',');
    }
    out.extend_from_slice(field.as_bytes());
    out.extend_from_slice(&all.as_bytes()[at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn after(path: &str, body: &str, ai: Ai, effort: Effort) -> Option<String> {
        apply(path, body.as_bytes(), ai, effort).map(|v| String::from_utf8(v).unwrap())
    }

    #[test]
    fn usual_effort_and_other_paths_stay_byte_for_byte_unchanged() {
        let chat = r#"{"model":"icepick-01","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(after("/v1/chat/completions", chat, Ai::Qwen, Effort::High), None);
        assert_eq!(after("/v1/chat/completions", chat, Ai::Muse, Effort::Low), None);
        assert_eq!(after("/v1/messages", chat, Ai::Qwen, Effort::Off), None);
        assert_eq!(after("/v1/models", chat, Ai::Qwen, Effort::Off), None);
        assert_eq!(after("/v1/chat/completions", "[1,2,3]", Ai::Qwen, Effort::Off), None);
        assert_eq!(after("/v1/chat/completions", "not json", Ai::Qwen, Effort::Off), None);
    }

    #[test]
    fn injects_live_default_effort_on_chat_and_responses() {
        let chat = r#"{"z":1,"messages":[{"role":"user","content":"hi"}]}"#;
        let off = after("/v1/chat/completions?foo=1", chat, Ai::Qwen, Effort::Off).unwrap();
        assert_eq!(
            off,
            r#"{"z":1,"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"}"#
        );
        let low = after("/v1/chat/completions", chat, Ai::Qwen, Effort::Low).unwrap();
        assert_eq!(
            low,
            r#"{"z":1,"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}"#
        );
        let muse_med = after("/v1/chat/completions", chat, Ai::Muse, Effort::Medium).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&muse_med).unwrap()["reasoning_effort"],
            "medium"
        );

        // Empty JSON object works too.
        assert_eq!(
            after("/v1/chat/completions", "{}", Ai::Qwen, Effort::XHigh).unwrap(),
            r#"{"reasoning_effort":"xhigh"}"#
        );

        // Responses endpoint injects reasoning object or merges into existing one.
        let resp = r#"{"model":"icepick-01","input":"hi"}"#;
        let out = after("/v1/responses", resp, Ai::Qwen, Effort::Off).unwrap();
        assert_eq!(out, r#"{"model":"icepick-01","input":"hi","reasoning":{"effort":"none"}}"#);

        let with_summary = r#"{"model":"icepick-01","reasoning":{"summary":"auto"},"input":"hi"}"#;
        let merged = after("/v1/responses", with_summary, Ai::Muse, Effort::High).unwrap();
        assert_eq!(
            merged,
            r#"{"model":"icepick-01","reasoning":{"summary":"auto","effort":"high"},"input":"hi"}"#
        );

        let empty_reasoning = r#"{"reasoning":{},"input":"hi"}"#;
        assert_eq!(
            after("/v1/responses", empty_reasoning, Ai::Muse, Effort::XHigh).unwrap(),
            r#"{"reasoning":{"effort":"xhigh"},"input":"hi"}"#
        );
    }

    #[test]
    fn client_effort_wins_and_invalid_values_are_normalized() {
        // Explicit valid effort passes unchanged even when default differs.
        let low = r#"{"model":"icepick-01","reasoning_effort":"low","messages":[]}"#;
        assert_eq!(after("/v1/chat/completions", low, Ai::Qwen, Effort::XHigh), None);
        let none = r#"{"model":"icepick-01","reasoning_effort":"none","messages":[]}"#;
        assert_eq!(after("/v1/chat/completions", none, Ai::Qwen, Effort::Low), None);

        // Qwen does not accept "medium" -> normalize only that value to "high".
        let qwen_med = r#"{"z": 1, "reasoning_effort": "medium", "messages": []}"#;
        assert_eq!(
            after("/v1/chat/completions", qwen_med, Ai::Qwen, Effort::High).unwrap(),
            r#"{"z": 1, "reasoning_effort": "high", "messages": []}"#
        );
        let qwen_resp_med = r#"{"reasoning":{"summary":"auto","effort":"MEDIUM"},"input":"hi"}"#;
        assert_eq!(
            after("/v1/responses", qwen_resp_med, Ai::Qwen, Effort::High).unwrap(),
            r#"{"reasoning":{"summary":"auto","effort":"high"},"input":"hi"}"#
        );

        // Muse maps "off"/"none" -> "low".
        for bad in ["off", "none", "NONE"] {
            let req = format!(r#"{{"reasoning_effort":"{bad}","messages":[]}}"#);
            assert_eq!(
                after("/v1/chat/completions", &req, Ai::Muse, Effort::High).unwrap(),
                r#"{"reasoning_effort":"low","messages":[]}"#
            );
            let resp = format!(r#"{{"reasoning":{{"effort":"{bad}"}},"input":"hi"}}"#);
            assert_eq!(
                after("/v1/responses", &resp, Ai::Muse, Effort::High).unwrap(),
                r#"{"reasoning":{"effort":"low"},"input":"hi"}"#
            );
        }
        // Muse accepts "medium" untouched.
        let muse_med = r#"{"reasoning_effort":"medium","messages":[]}"#;
        assert_eq!(after("/v1/chat/completions", muse_med, Ai::Muse, Effort::High), None);
    }

    #[test]
    fn explicit_enable_thinking_in_chat_template_kwargs_is_respected() {
        for flag in ["false", "true"] {
            let body = format!(r#"{{"model":"icepick-01","messages":[],"chat_template_kwargs":{{"enable_thinking":{flag}}}}}"#);
            assert_eq!(after("/v1/chat/completions", &body, Ai::Qwen, Effort::Off), None);
            assert_eq!(after("/v1/chat/completions", &body, Ai::Qwen, Effort::Low), None);
        }
        // Other chat_template_kwargs without enable_thinking still get default effort.
        let other = r#"{"model":"icepick-01","messages":[],"chat_template_kwargs":{"foo":1}}"#;
        let out = after("/v1/chat/completions", other, Ai::Qwen, Effort::Low).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&out).unwrap()["reasoning_effort"], json!("low"));
    }

    #[test]
    fn null_effort_field_is_replaced_without_duplicates() {
        let chat = r#"{"reasoning_effort":null,"messages":[]}"#;
        assert_eq!(after("/v1/chat/completions", chat, Ai::Qwen, Effort::High), None);
        assert_eq!(
            after("/v1/chat/completions", chat, Ai::Qwen, Effort::Low).unwrap(),
            r#"{"reasoning_effort":"low","messages":[]}"#
        );
        let resp = r#"{"reasoning":{"effort":null},"input":"hi"}"#;
        assert_eq!(
            after("/v1/responses", resp, Ai::Muse, Effort::High).unwrap(),
            r#"{"reasoning":{"effort":"high"},"input":"hi"}"#
        );
    }
}
