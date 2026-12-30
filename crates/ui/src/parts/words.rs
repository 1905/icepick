use crate::theme::{self, *};
use gpui::{
    App, Div, ElementId, FontWeight, InteractiveElement, IntoElement, ParentElement, RenderOnce, Rgba, Role, SharedString,
    Stateful, StatefulInteractiveElement, StyledText, Window, div,
};
use icepick_view::{Mark, Text};

/// Plain words that a screen reader finds: GPUI tells it only about elements with a role. `what` names these words on the page.
pub fn said(what: &'static str, text: impl Into<SharedString>) -> Stateful<Div> {
    let text = text.into();
    div()
        .id((ElementId::from("said"), what))
        .role(Role::Label)
        .aria_label(text.clone())
        .child(text)
}

/// Below a name only if there is something to say. Otherwise the name stands alone in the middle of its row.
pub fn news(what: &'static str, text: impl Into<SharedString>) -> Div {
    let text = text.into();
    div().children((!text.is_empty()).then(|| said(what, text)))
}

/// A line of words in which some parts look different. It is one text: it wraps, and it ends with an ellipsis, as a whole.
pub fn words(text: &Text) -> Words {
    Words {
        text: text.clone(),
        strong: PAPER,
    }
}
#[derive(IntoElement)]
pub struct Words {
    text: Text,
    strong: Rgba,
}
impl Words {
    /// The color of the strong parts.
    pub fn strong_color(mut self, color: Rgba) -> Self {
        self.strong = color;
        self
    }
}
impl RenderOnce for Words {
    fn render(self, window: &mut Window, _: &mut App) -> impl IntoElement {
        let style = window.text_style();
        let runs = self.text.0.iter().filter(|part| !part.text.is_empty()).map(|part| {
            let mut run = style.to_run(part.text.len());
            let color = match part.mark {
                Mark::Plain => return run,
                Mark::Strong => self.strong,
                Mark::Provider(p) => theme::provider(p),
                Mark::Id => {
                    run.font.family = MONO.into();
                    PAPER
                }
                Mark::Warning => AMBER,
            };
            if matches!(part.mark, Mark::Strong | Mark::Provider(_)) {
                run.font.weight = FontWeight::SEMIBOLD;
            }
            run.color = color.into();
            run
        });
        StyledText::new(self.text.to_string()).with_runs(runs.collect())
    }
}
