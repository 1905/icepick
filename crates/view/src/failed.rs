//! What went wrong, what it means for the money, and what to do.
use crate::{
    Act, Ask, Doubt, Now, Text,
    format::hourly,
    market::{Target, fee},
    settings::log_line,
    stats,
};
use icepick_model::{Command, EDITION, Failed, Failure, Offer, Provider, Rental, Snapshot};

/// The console for the affected provider, even if a different GPU is offered for retry.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderHelp {
    pub provider: Provider,
    pub pod: Option<String>,
}
impl From<&Rental> for ProviderHelp {
    fn from(r: &Rental) -> Self {
        Self {
            provider: r.offer.provider(),
            pod: (!r.pod.is_empty()).then(|| r.pod.clone()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FailedView {
    pub title: &'static str,
    pub text: Text,
    pub help: Option<ProviderHelp>,
    /// Exact GPU, provider, hourly rate, and download fee (if any) for Retry / Start best pick.
    pub retry_terms: Option<Text>,
    /// A second way, beside the button in the left column. Nothing is rented: back to the market. Nobody can ask about the GPU
    /// any more: the user can.
    pub choose: Option<(&'static str, Act)>,
    pub log_title: &'static str,
    pub log: Vec<String>,
    pub open_log: &'static str,
}
impl FailedView {
    pub fn of(f: &Failed, s: &Snapshot, now: Now) -> Self {
        Self::build(f, s, now, None)
    }
    /// The desktop shows the pod ID beside Copy. Standalone messages keep it in the instructions.
    pub(crate) fn with_actions(f: &Failed, s: &Snapshot, now: Now) -> Self {
        let help = match (&f.rental, &f.why) {
            (Some(r), _) => Some(ProviderHelp::from(r)),
            (None, Failure::NoMoney) => f.offer.as_ref().map(|o| ProviderHelp {
                provider: o.provider(),
                pod: None,
            }),
            _ => None,
        };
        Self::build(f, s, now, help)
    }
    fn build(f: &Failed, s: &Snapshot, now: Now, help: Option<ProviderHelp>) -> Self {
        let lines = if f.rental.is_some() { 7 } else { 3 };
        let skip = s.log.len().saturating_sub(lines);
        Self {
            title: title(f),
            text: match &f.rental {
                Some(r) => rented(&f.why, r, help.is_none()),
                None => nothing_rented(&f.why, f.offer.as_ref(), Doubt::of(s)),
            },
            help,
            retry_terms: retry_terms(f, s, now),
            choose: match (&f.rental, &f.why) {
                (None, Failure::Start(why)) if is_budget_failure(why) => None,
                (None, _) => Some(("Choose another GPU", Act::Send(Command::Dismiss))),
                (Some(_), Failure::OtherAccount) => Some(("Mark as deleted", Act::Ask(Ask::Forget))),
                _ => None,
            },
            log_title: "Recent log",
            log: s.log.iter().skip(skip).map(|l| log_line(l, now)).collect(),
            open_log: "Open log",
        }
    }
}
fn retry_terms(f: &Failed, s: &Snapshot, now: Now) -> Option<Text> {
    if f.rental.is_some() || stats::enforced_start_block(s, now).is_some() {
        return None;
    }
    if let Failure::Start(why) = &f.why
        && is_budget_failure(why)
    {
        return None;
    }
    let Target::Ready { offer, own } = Target::of(s, None) else {
        return None;
    };
    let prefix = if own { "Retry: " } else { "Best pick: " };
    let mut text = Text::from(format!("{prefix}{} on ", offer.gpu.name)).provider(offer.provider());
    if !offer.place.label.is_empty() {
        text = text.plain(format!(", {}", offer.place.label));
    }
    text = text.plain(" · ").strong(hourly(offer.price));
    if offer.has_download_fee(s.settings.ai) {
        text = text.plain(" · ").warning(fee(offer, s.settings.ai));
    }
    Some(text)
}
pub(crate) fn title(f: &Failed) -> &'static str {
    match f.why {
        Failure::Gone => "GPU was taken",
        Failure::NoMoney => "Insufficient balance",
        Failure::Start(_) => "Start failed",
        Failure::StopUnconfirmed => "Stop not confirmed",
        Failure::Lost => "GPU not responding",
        Failure::Broke(_) => "Model stopped unexpectedly",
        Failure::Leftover => "GPU still running",
        Failure::OtherAccount => "GPU not visible on new key",
    }
}
/// The reason comes from the engine, with or without a full stop.
fn sentence(why: &str) -> String {
    let why = why.trim().trim_end_matches('.');
    if why.is_empty() { String::new() } else { format!("{why}. ") }
}
fn rented(why: &Failure, r: &Rental, inline_id: bool) -> Text {
    let delete = |text: Text| {
        if inline_id && !r.pod.is_empty() {
            text.plain("delete pod ").id(&r.pod).plain(" on the ")
        } else {
            text.plain("delete the pod on the ")
        }
    };
    let (provider, price) = (r.offer.provider(), hourly(r.offer.price));
    match why {
        Failure::StopUnconfirmed => {
            let text = Text::default()
                .provider(provider)
                .plain(" didn't confirm the stop, so the GPU ")
                .strong(format!("may still be running and cost {price}"));
            // Without an id there is nothing to look for by name.
            let text = if r.pod.is_empty() {
                text.plain(format!(
                    ". Try stopping it again. If that fails, look for pod {} on the ",
                    EDITION.id
                ))
            } else {
                delete(text.plain(". Try stopping it again. If that fails, "))
            };
            text.provider(provider)
                .plain(" website. You can't start another GPU until then.")
        }
        Failure::OtherAccount => {
            let text = Text::from("The new ")
                .provider(provider)
                .plain(" key doesn't show this GPU. It may belong to another account, so it ")
                .strong(format!("may still be running and cost {price}"));
            delete(text.plain(". Reconnect the original key, or "))
                .provider(provider)
                .plain(" website and mark it as deleted.")
        }
        Failure::Lost => Text::from("The GPU is still running and ")
            .strong(format!("costs {price}"))
            .plain(". Check your internet connection — if it doesn't reconnect, stop it."),
        Failure::Leftover => Text::from("A GPU from an earlier session is still running and ")
            .strong(format!("costs {price}"))
            .plain(". Stop it before starting another."),
        Failure::Start(why) | Failure::Broke(why) => Text::from(format!("{}The GPU is still on and ", sentence(why)))
            .strong(format!("costs {price}"))
            .plain(". Stop it, then try again."),
        Failure::Gone | Failure::NoMoney => Text::from("The GPU may still be running and ")
            .strong(format!("cost {price}"))
            .plain(". Stop it to be sure."),
    }
}
/// A spending limit blocked the start; retrying or picking another GPU won't help.
fn is_budget_failure(why: &str) -> bool {
    why.contains("spending limit reached")
}
/// `doubt`: only when every provider has answered, nothing costs money for certain.
fn nothing_rented(why: &Failure, offer: Option<&Offer>, doubt: Option<Doubt>) -> Text {
    let free = |text: Text, more: bool| {
        let dot = if more { ". " } else { "." };
        match &doubt {
            None => text
                .strong("No GPU is running")
                .plain(format!(" and nothing costs money{dot}")),
            Some(d) if d.asking => text.strong("Nothing was rented here").plain(dot),
            Some(d) => text
                .strong("Nothing was rented here")
                .plain(format!(", but {}{dot}", d.sentence())),
        }
    };
    match why {
        Failure::Gone => {
            let place = offer.map(|o| o.place.label.as_str()).filter(|p| !p.is_empty());
            let place = place.map(|p| format!(" in {p}")).unwrap_or_default();
            free(format!("That GPU{place} was just taken. ").into(), true).plain("Start the best pick, or choose another.")
        }
        Failure::NoMoney => {
            let who = match offer {
                Some(o) => Text::default().provider(o.provider()),
                None => "The provider".into(),
            };
            free(who.plain(" says your balance is too low for this GPU. "), true)
                .plain("Add funds there, or choose another provider.")
        }
        Failure::Start(why) if is_budget_failure(why) => {
            let text = sentence(why);
            if why.contains("Stats") {
                free(text.into(), false)
            } else {
                free(text.into(), true).plain("Raise or clear the limit in Stats.")
            }
        }
        Failure::Start(why) => free(sentence(why).into(), true).plain("Try again, or choose another GPU."),
        Failure::Broke(why) => free(sentence(why).into(), true).plain("Start again, or choose another GPU."),
        Failure::StopUnconfirmed | Failure::Lost | Failure::Leftover | Failure::OtherAccount => free(Text::default(), false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icepick_fakes::scenes;

    fn whys() -> [Failure; 7] {
        [
            Failure::Gone,
            Failure::NoMoney,
            Failure::Start("The model did not load.".into()),
            Failure::StopUnconfirmed,
            Failure::Lost,
            Failure::Broke("The model ended.".into()),
            Failure::Leftover,
        ]
    }
    #[test]
    fn every_failure_says_what_it_means_for_the_money() {
        for why in whys() {
            let text = rented(&why, &scenes::rental(60), true).to_string();
            assert!(text.contains("cost") && text.contains("$0.63/hr"), "{text}");
            let text = |doubt| nothing_rented(&why, Some(&scenes::offer()), doubt).to_string();
            let certain = text(None);
            assert!(certain.contains("No GPU is running and nothing costs money."), "{certain}");
            let doubt = Doubt {
                who: "Lium didn't respond".into(),
                asking: false,
            };
            let unsure = text(Some(doubt));
            assert!(unsure.contains("Nothing was rented here, but Lium didn't respond, and a GPU may still be running."));
            assert!(
                !certain.contains("..") && !unsure.contains("nothing costs money"),
                "{certain} {unsure}"
            );
        }
    }
    #[test]
    fn a_pod_without_an_id_is_described() {
        let mut r = scenes::rental(60);
        assert!(
            rented(&Failure::StopUnconfirmed, &r, true)
                .to_string()
                .contains("delete pod lm-04169 on the Lium website")
        );
        assert!(!rented(&Failure::StopUnconfirmed, &r, false).to_string().contains(&r.pod));
        assert_eq!(ProviderHelp::from(&r).pod.as_deref(), Some("lm-04169"));
        r.pod.clear();
        assert_eq!(ProviderHelp::from(&r).pod, None);
        assert!(
            rented(&Failure::StopUnconfirmed, &r, true)
                .to_string()
                .contains(&format!("look for pod {} on the Lium website", EDITION.id))
        );
    }
    #[test]
    fn a_reason_ends_with_one_full_stop() {
        assert_eq!(
            (sentence("No answer."), sentence("No answer"), sentence(" ")),
            ("No answer. ".into(), "No answer. ".into(), "".into())
        );
    }
    #[test]
    fn budget_failure_points_to_stats_instead_of_retrying() {
        let with_stats =
            Failure::Start("Daily spending limit reached ($5.00 / $5.00). Raise or clear the limit in Stats.".into());
        let text = nothing_rented(&with_stats, None, None).to_string();
        assert!(text.contains("Raise or clear the limit in Stats."), "{text}");
        assert!(!text.contains("Try again") && !text.contains("choose another GPU"), "{text}");
        assert!(!text.ends_with(' '), "{text:?}");

        let bare = Failure::Start("Monthly spending limit reached ($50.00 / $50.00).".into());
        let text = nothing_rented(&bare, None, None).to_string();
        assert!(text.ends_with("Raise or clear the limit in Stats."), "{text}");
        assert!(!text.contains("Try again") && !text.contains("choose another GPU"), "{text}");

        let mut s = scenes::get("off").expect("off");
        let failed = Failed {
            why: with_stats,
            offer: None,
            rental: None,
        };
        s.phase = icepick_model::Phase::Failed(failed.clone());
        let view = FailedView::of(&failed, &s, crate::testing::now());
        assert_eq!(view.choose, None);
        assert_eq!(view.retry_terms, None);
    }
    #[test]
    fn retry_terms_show_gpu_hourly_rate_and_download_fee() {
        let mut s = scenes::get("off").expect("off");
        let costly = s
            .market
            .offers
            .iter()
            .find(|o| o.has_download_fee(s.settings.ai))
            .cloned()
            .expect("download fee offer");
        let failed = Failed {
            why: Failure::Start("Image pull timed out".into()),
            offer: Some(costly.clone()),
            rental: None,
        };
        s.phase = icepick_model::Phase::Failed(failed.clone());
        let view = FailedView::of(&failed, &s, crate::testing::now());
        let terms = view.retry_terms.expect("retry terms").to_string();
        assert!(
            terms.contains(&costly.gpu.name) && terms.contains(&hourly(costly.price)) && terms.contains("download fee"),
            "{terms}"
        );

        let gone = scenes::get("failed-gone").expect("failed-gone");
        let icepick_model::Phase::Failed(fg) = &gone.phase else {
            panic!("failed-gone")
        };
        let best_terms = FailedView::of(fg, &gone, crate::testing::now())
            .retry_terms
            .expect("best pick terms")
            .to_string();
        assert!(
            best_terms.starts_with("Best pick: RTX 5090 on Vast, South Korea · $0.45/hr"),
            "{best_terms}"
        );

        let paid = scenes::get("failed-lost").expect("failed-lost");
        let icepick_model::Phase::Failed(fl) = &paid.phase else {
            panic!("failed-lost")
        };
        assert_eq!(FailedView::of(fl, &paid, crate::testing::now()).retry_terms, None);
    }
}
