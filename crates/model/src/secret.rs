use std::fmt;

/// A key. It never shows up in logs, errors or debug output, and it does not implement `Serialize`.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Self {
        Self(s.into().trim().to_owned())
    }
    /// The only way to the text. Call it where the key leaves the program, nowhere else.
    pub fn expose(&self) -> &str {
        &self.0
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// The last four characters, for people to recognize it. Short keys show nothing.
    pub fn tail(&self) -> String {
        let n = self.0.chars().count();
        if n < 12 {
            String::new()
        } else {
            self.0.chars().skip(n - 4).collect()
        }
    }
}
impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_empty() { "Secret(empty)" } else { "Secret(…)" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn never_shows_the_key() {
        let k = Secret::new(" rpa_1234567890abcd\n");
        assert_eq!(k.expose(), "rpa_1234567890abcd");
        assert_eq!((format!("{k:?}"), k.tail()), ("Secret(…)".into(), "abcd".into()));
        assert_eq!(Secret::new("short").tail(), "");
    }
}
