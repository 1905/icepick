//! Small texts for the log and for notes.
use icepick_model::{BudgetHit, Offer};
use icepick_view::format::money;

/// `Lium, South Korea`
pub(crate) fn at(offer: &Offer) -> String {
    match offer.place.label.as_str() {
        "" => offer.provider().to_string(),
        place => format!("{}, {place}", offer.provider()),
    }
}
/// `Daily spending limit reached ($5.12 / $5.00). Raise or clear the limit in Stats.`
pub(crate) fn no_start(hit: BudgetHit) -> String {
    format!(
        "{} spending limit reached ({} / {}). Raise or clear the limit in Stats.",
        hit.name(),
        money(hit.spent()),
        money(hit.limit())
    )
}
/// `Daily spending limit reached ($5.00). Stopping the GPU.`
pub(crate) fn stop_now(hit: BudgetHit) -> String {
    format!(
        "{} spending limit reached ({}). Stopping the GPU.",
        hit.name(),
        money(hit.limit())
    )
}
/// `2:59`, `2:19:02`
pub(crate) fn clock(seconds: i64) -> String {
    let (h, m, s) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}
