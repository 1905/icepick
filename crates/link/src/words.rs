//! Text from the machine, for people. It comes from a stranger's computer and can contain keys.

const LONGEST: usize = 500;

/// One line without control characters and without anything that looks like a key.
/// `key` is the one that the machine knows, whatever it looks like.
pub fn clean(line: &str, key: &str) -> String {
    let line = if key.is_empty() {
        line.to_owned()
    } else {
        line.replace(key, "…")
    };
    let line: String = line
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(LONGEST)
        .collect();
    line.trim_end().split(' ').map(field).collect::<Vec<_>>().join(" ")
}
/// The part of a link after `?` can be a signature.
fn field(text: &str) -> String {
    let query = text.find("://").and_then(|at| text[at..].find('?').map(|q| at + q));
    let (shown, cut) = query.map_or((text, ""), |q| (&text[..q], "?…"));
    let part = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
    let mut out = String::new();
    let mut rest = shown;
    while let Some(first) = rest.chars().next() {
        let same = part(first);
        let end = rest.find(|c| part(c) != same).unwrap_or(rest.len());
        out.push_str(if same && is_key(&rest[..end]) { "…" } else { &rest[..end] });
        rest = &rest[end..];
    }
    out + cut
}
/// Known beginnings, and any long run of letters and digits. The checksum of a file is hidden too, which harms nobody.
fn is_key(word: &str) -> bool {
    const BEGINNINGS: [&str; 9] = ["sk-", "eyJ", "hf_", "rpa_", "ghp_", "gho_", "ghs_", "github_pat_", "AKIA"];
    let long = |run: &str| run.len() >= 32 && run.bytes().any(|b| b.is_ascii_digit());
    word.len() >= 12 && BEGINNINGS.iter().any(|b| word.starts_with(b)) || word.split(['_', '-', '.']).any(long)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_disappear_and_normal_text_stays() {
        let hex = "0123456789abcdef0123456789abcdef";
        for (line, want) in [
            ("api key: my own key!", "api key: …"),
            ("Authorization: Bearer sk-ip-A1b2C3d4E5f6", "Authorization: Bearer …"),
            (
                "weur:eyJhbGciOi.eyJidWNrZXQi.c2lnbmF0dXJl,apac:eyJhbGciOi.x.y",
                "weur:…,apac:…",
            ),
            ("token=hf_abcdefghijkl \"rpa_ABCDEFGH1234\"", "token=… \"…\""),
            (
                "GET https://a.example/m.gguf?X-Amz-Signature=abc 200",
                "GET https://a.example/m.gguf?… 200",
            ),
            (&format!("sum {hex}{hex}"), "sum …"),
            (
                "load Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf in 7.2 s",
                "load Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf in 7.2 s",
            ),
            ("what? ask 5090\x1b[31m: größe\n", "what? ask 5090 [31m: größe"),
        ] {
            assert_eq!(clean(line, "my own key!"), want);
        }
        assert_eq!(clean(&"é ".repeat(600), "").chars().count(), 499);
    }
}
