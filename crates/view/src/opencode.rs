//! Setup sheet for using Icepick with OpenCode (Desktop and CLI).
use crate::Text;
use icepick_model::{API_MODEL, EDITION};

pub const OPENCODE_URL: &str = "https://opencode.ai";

/// The display name shown in OpenCode for the typed or saved setting.
pub fn effective_name(typed: &str) -> String {
    let trimmed = typed.trim();
    if trimmed.is_empty() {
        EDITION.name.to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DesktopAction {
    Open(&'static str),
    Get(&'static str, &'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenCodeView {
    pub title: &'static str,
    pub name_label: &'static str,
    pub name_placeholder: &'static str,
    pub shown_name: String,
    pub preview_model: &'static str,
    pub save_label: &'static str,
    pub saved: bool,
    pub desktop_title: &'static str,
    pub desktop_cue: Text,
    pub desktop_action: DesktopAction,
    pub cli_title: &'static str,
    pub cli_command: String,
    pub cli_cue: Text,
    pub close: &'static str,
}

impl OpenCodeView {
    pub fn of(typed_name: &str, has_desktop: bool, saved: bool) -> Self {
        let shown_name = effective_name(typed_name);
        Self {
            title: "Use with OpenCode",
            name_label: "Name in OpenCode",
            name_placeholder: EDITION.name,
            desktop_cue: Text::from("Click the model selector at the bottom of the chat and pick ")
                .strong(shown_name.clone())
                .plain("."),
            cli_cue: Text::from("Or type ")
                .id("/models")
                .plain(" inside ")
                .id("opencode")
                .plain(" and pick ")
                .strong(shown_name.clone())
                .plain("."),
            shown_name,
            preview_model: API_MODEL,
            save_label: if saved { "Saved" } else { "Save to OpenCode" },
            saved,
            desktop_title: "OpenCode Desktop",
            desktop_action: if has_desktop {
                DesktopAction::Open("Open OpenCode")
            } else {
                DesktopAction::Get("Get OpenCode", OPENCODE_URL)
            },
            cli_title: "OpenCode CLI",
            cli_command: format!("opencode run -m {}/{API_MODEL}", EDITION.id),
            close: "Close",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_name_falls_back_to_edition_name() {
        assert_eq!(effective_name(""), EDITION.name);
        assert_eq!(effective_name("   "), EDITION.name);
        assert_eq!(effective_name("  Private 5090 "), "Private 5090");
    }

    #[test]
    fn view_reflects_desktop_presence_and_saved_state() {
        let no_app = OpenCodeView::of("", false, false);
        assert_eq!(no_app.shown_name, EDITION.name);
        assert_eq!(no_app.save_label, "Save to OpenCode");
        assert_eq!(no_app.desktop_action, DesktopAction::Get("Get OpenCode", OPENCODE_URL));
        assert_eq!(no_app.cli_command, format!("opencode run -m {}/icepick-01", EDITION.id));

        let with_app = OpenCodeView::of("Private 5090", true, true);
        assert_eq!(with_app.shown_name, "Private 5090");
        assert_eq!(with_app.save_label, "Saved");
        assert_eq!(with_app.desktop_action, DesktopAction::Open("Open OpenCode"));
        assert!(with_app.desktop_cue.to_string().contains("Private 5090"));
        assert!(with_app.cli_cue.to_string().contains("/models"));
        assert!(with_app.cli_cue.to_string().contains("Private 5090"));
    }
}
