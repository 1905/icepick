//! The first page of the redesigned window: the GPU that Start would rent with its model, or the one that is on. The two pickers for the
//! model and the GPU are also in the market.
use crate::{
    BudgetNotice, CheckingView, Choice, Doubt, FailedView, Now, Selector, SetupView, SpeedView, Status, StepsView, StoppingView,
    Text, Tone,
    format::{clock, context_short, hourly, money, place, tok_s},
    machine::rented_place,
    market::{Target, fee, nothing_to_pick, what_to_do},
    other_gpus,
    rail::{self, End, MainButton, fit_of},
    sidebar::end_button,
    speed::{self, Actions, Chart, silent_for},
    stats,
};
use icepick_model::{
    Account, Ai, Cloud, Gpu, GpuPreference, Offer, OfferId, Phase, Provider, Ready, Settings, Snapshot, Support, Usd, market,
};

/// Nothing to rent, or nothing measured.
const NOTHING: &str = "—";
const UNMEASURED: &str = "Unmeasured";
const TAGS: &str = "Vision · Abliterated";
/// The end of the scale for prompts, in tokens per second. An RTX 5090 with Qwen reads almost as fast.
const READING_SCALE: f32 = 26_000.0;

/* ---------- What the page is about ---------- */

/// The GPU that is on or starts. Without one, that of the next start.
pub(crate) struct Shown<'a> {
    pub gpu: &'a Gpu,
    pub offer: &'a Offer,
    pub ai: Ai,
}
impl<'a> Shown<'a> {
    pub fn of(s: &'a Snapshot, target: &Target<'a>) -> Option<Self> {
        let (gpu, offer) = match (s.phase.rental(), &s.phase) {
            (Some(r), _) => (r.gpu(), &r.offer),
            (None, Phase::Starting(x)) => (&x.offer.gpu, &x.offer),
            _ => target.offer().map(|o| (&o.gpu, o))?,
        };
        Some(Self { gpu, offer, ai: s.ai() })
    }
}
pub(crate) fn measured_tok_s(ai: Ai, gpu: &Gpu) -> Option<u32> {
    (gpu.support(ai) == Support::Yes).then(|| ai.expected_tok_s(gpu)).flatten()
}
fn speed_of(ai: Ai, gpu: &Gpu) -> String {
    measured_tok_s(ai, gpu).map_or_else(|| NOTHING.into(), |v| tok_s(v as f32))
}
pub(crate) fn per_million(offer: &Offer, ai: Ai) -> Option<Usd> {
    measured_tok_s(ai, &offer.gpu)?;
    offer.usd_per_million_tokens(ai)
}
/// `RunPod Community · Romania`. Only RunPod has two clouds.
fn provider_place(offer: &Offer, accounts: &[Account], rented: bool) -> String {
    let p = offer.provider();
    let account = || accounts.iter().find(|a| a.provider == p && p == Provider::RunPod);
    let cloud = offer
        .id
        .runpod_card()
        .map(|(cloud, _)| cloud)
        .or_else(|| account().map(|a| a.cloud));
    let cloud = match cloud {
        Some(Cloud::Secure) => " Secure",
        Some(Cloud::Community) => " Community",
        None => "",
    };
    let label = &offer.place.label;
    let place = if rented { rented_place(label) } else { place(label, p) };
    format!("{p}{cloud} · {place}")
}

/* ---------- Model ---------- */

#[derive(Clone, Debug, PartialEq)]
pub struct ModelOptionView {
    pub ai: Ai,
    pub name: &'static str,
    pub variant: &'static str,
    pub tags: &'static str,
    /// `32 GB · UD-Q4_K_XL · 65K` on the GPU of the page.
    pub fit_note: String,
    /// What to save when somebody takes it.
    pub settings: Settings,
    pub selected: bool,
}
/// The model of the next start.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSelectorView {
    pub current: Ai,
    pub current_name: &'static str,
    pub current_variant: &'static str,
    pub selected: usize,
    pub options: Vec<ModelOptionView>,
}
impl ModelSelectorView {
    pub fn of(s: &Snapshot, pick: Option<&OfferId>) -> Self {
        let target = Target::of(s, pick);
        let gpu = Shown::of(s, &target).map(|x| x.gpu);
        let current = s.settings.ai;
        let (current_name, current_variant) = names(current);
        let option = |ai| {
            let (name, variant) = names(ai);
            let settings = s.settings.with_ai(ai);
            ModelOptionView {
                ai,
                name,
                variant,
                tags: TAGS,
                fit_note: fit(ai, gpu, settings.context),
                settings,
                selected: ai == current,
            }
        };
        Self {
            current,
            current_name,
            current_variant,
            selected: Ai::ALL.iter().position(|ai| *ai == current).unwrap_or(0),
            options: Ai::ALL.map(option).to_vec(),
        }
    }
}
/// The name of the model without who made it, in two parts: `Qwen4-35B-A3B` and `Heretic v3`, `Muse-Glimmer-1.5-30B` and `Unbound`.
fn names(ai: Ai) -> (&'static str, &'static str) {
    let name = ai.name().split(" by ").next().unwrap_or_default();
    name.split_once(' ').or_else(|| name.rsplit_once('-')).unwrap_or((name, ""))
}
/// What of the model runs on this card. Without a card, what is possible.
fn fit(ai: Ai, gpu: Option<&Gpu>, context: u32) -> String {
    let Some(gpu) = gpu else {
        return format!("24 GB+ · up to {}", context_short(ai.longest_context()));
    };
    fit_of(ai, gpu, ai.context_for_gpu(gpu, context)).unwrap_or_else(|| {
        let why = match gpu.support(ai) {
            Support::TooSmall => "Too small for this model",
            Support::NotYet | Support::Yes => "Not supported yet",
        };
        format!("{} GB · {why}", gpu.vram_gb)
    })
}

/* ---------- GPU ---------- */

#[derive(Clone, Debug, PartialEq)]
pub struct GpuOptionView {
    pub pref: GpuPreference,
    pub name: String,
    /// `32 GB`. Where the best pick decides, its card: `RTX 5090 · 32 GB`.
    pub vram: String,
    /// The best pick among all cards is one of these.
    pub is_best: bool,
    /// The lowest price among the offers that Start may take. Where the best pick decides, its price.
    pub hourly: String,
    pub avg_tps: String,
    pub per_million: String,
    pub available: bool,
    pub selected: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPickerView {
    pub title: String,
    pub provider: Option<Provider>,
    /// Provider, price and speed of the GPU in the title, or why there is none.
    pub subtitle: String,
    pub selected: usize,
    /// Any GPU first, then the cards: the cheapest tokens first, and the ones without an offer last.
    pub options: Vec<GpuOptionView>,
}
impl GpuPickerView {
    /// For the next start, or the GPU that is on.
    pub fn for_dashboard(s: &Snapshot, pick: Option<&OfferId>) -> Self {
        let target = Target::of(s, pick);
        let shown = Shown::of(s, &target).ok_or_else(|| why_not(s, pick, &target).unwrap_or_default());
        let own = matches!(target, Target::Ready { own: true, .. } | Target::Blocked { .. });
        let card = target.offer().filter(|_| own).and_then(|o| GpuPreference::family_of(&o.gpu));
        let title = shown.as_ref().map_or(s.settings.gpu.label(), |x| x.gpu.name.as_str()).into();
        Self::new(s, title, shown, card.unwrap_or(s.settings.gpu))
    }
    /// The filter of the list. A GPU that it hides is not in the title either.
    pub fn for_market(s: &Snapshot, choice: &Choice) -> Self {
        let (pick, want) = (choice.pick.as_ref(), s.settings.gpu);
        let target = Target::of(s, pick);
        let shown = match Shown::of(s, &target) {
            Some(x) if want.matches(x.gpu) => Ok(Shown { ai: s.settings.ai, ..x }),
            Some(_) => best(s, want).map_or_else(
                || Err(nothing_to_pick(s)),
                |offer| {
                    Ok(Shown {
                        gpu: &offer.gpu,
                        offer,
                        ai: s.settings.ai,
                    })
                },
            ),
            None => Err(why_not(s, pick, &target).unwrap_or_default()),
        };
        let title = match &shown {
            Ok(x) if !GpuPreference::CARDS.contains(&want) => format!("{} · {}", want.label(), x.gpu.name),
            _ => want.label().into(),
        };
        Self::new(s, title, shown, want)
    }
    /// `shown`: the GPU in the title, or why there is none.
    fn new(s: &Snapshot, title: String, shown: Result<Shown, String>, selected: GpuPreference) -> Self {
        let options = gpu_options(s, selected);
        Self {
            title,
            provider: shown.as_ref().ok().map(|x| x.offer.provider()),
            subtitle: shown.map_or_else(
                |why| why,
                |x| {
                    format!(
                        "{} · {} · {}",
                        x.offer.provider(),
                        hourly(x.offer.price),
                        speed_of(x.ai, x.gpu)
                    )
                },
            ),
            selected: options.iter().position(|o| o.selected).unwrap_or(0),
            options,
        }
    }
}
fn best(s: &Snapshot, want: GpuPreference) -> Option<&Offer> {
    market::best_for(&s.market.offers, &s.accounts, s.settings.ai, want)
}
fn gpu_options(s: &Snapshot, selected: GpuPreference) -> Vec<GpuOptionView> {
    let ai = s.settings.ai;
    let best_card = best(s, GpuPreference::Any).and_then(|o| GpuPreference::family_of(&o.gpu));
    let mut options = vec![group(s, GpuPreference::Any, selected)];
    // A memory size can be chosen in the settings. Then it stays in the list.
    if selected != GpuPreference::Any && !GpuPreference::CARDS.contains(&selected) {
        options.push(group(s, selected, selected));
    }
    let mut cards: Vec<_> = GpuPreference::CARDS
        .into_iter()
        .filter_map(|pref| {
            let (order, option) = card(s, pref, best_card, selected);
            let keep = (pref.supports(ai) && option.available) || pref == selected;
            keep.then_some((order, option))
        })
        .collect();
    cards.sort_by_key(|(order, _)| *order);
    options.extend(cards.into_iter().map(|(_, option)| option));
    options
}
/// A preference that leaves the card to the best pick.
fn group(s: &Snapshot, pref: GpuPreference, selected: GpuPreference) -> GpuOptionView {
    let (ai, best) = (s.settings.ai, best(s, pref));
    GpuOptionView {
        pref,
        name: pref.label().into(),
        vram: match best {
            Some(o) => name_vram(&o.gpu),
            None if !s.market.asking.is_empty() => "Checking…".into(),
            None => "No offers".into(),
        },
        is_best: false,
        hourly: best.map_or_else(|| NOTHING.into(), |o| hourly(o.price)),
        avg_tps: best.map_or_else(|| NOTHING.into(), |o| speed_of(ai, &o.gpu)),
        per_million: million(best.and_then(|o| per_million(o, ai))),
        available: best.is_some(),
        selected: pref == selected,
    }
}
/// One card, and its place in the list: tokens without a price come after those with one, and a card without an offer comes last.
fn card(
    s: &Snapshot,
    pref: GpuPreference,
    best_card: Option<GpuPreference>,
    selected: GpuPreference,
) -> ((Usd, Usd), GpuOptionView) {
    const LAST: Usd = Usd(i64::MAX);
    let ai = s.settings.ai;
    let offers = eligible(s, pref);
    let cheapest = offers.iter().copied().min_by_key(|o| o.price);
    let value = offers.iter().filter_map(|o| per_million(o, ai)).min();
    let gpu = cheapest.map(|o| o.gpu.clone()).or_else(|| smallest(pref));
    let option = GpuOptionView {
        pref,
        name: pref.label().into(),
        vram: gpu.as_ref().map(|g| format!("{} GB", g.vram_gb)).unwrap_or_default(),
        is_best: best_card == Some(pref),
        hourly: cheapest.map_or_else(|| NOTHING.into(), |o| hourly(o.price)),
        avg_tps: gpu.as_ref().map_or_else(|| NOTHING.into(), |g| speed_of(ai, g)),
        per_million: million(value),
        available: cheapest.is_some(),
        selected: pref == selected,
    };
    ((value.unwrap_or(LAST), cheapest.map_or(LAST, |o| o.price)), option)
}
/// What Start may rent by itself. An offer with a download fee counts only if there is nothing else, as for the best pick.
fn eligible(s: &Snapshot, pref: GpuPreference) -> Vec<&Offer> {
    let ai = s.settings.ai;
    let may = |o: &&Offer| pref.matches(&o.gpu) && market::may_pick(o, &s.accounts, ai);
    let all: Vec<_> = s.market.offers.iter().filter(may).collect();
    let free: Vec<_> = all.iter().copied().filter(|o| !o.has_download_fee(ai)).collect();
    if free.is_empty() { all } else { free }
}
/// The card of this name with the least memory that Icepick runs on.
fn smallest(pref: GpuPreference) -> Option<Gpu> {
    let gpu = |vram_gb| Gpu {
        name: pref.label().into(),
        vram_gb,
        vram_mib: None,
    };
    [24, 32, 48].map(gpu).into_iter().find(|g| pref.matches(g))
}
fn name_vram(gpu: &Gpu) -> String {
    let vram = format!("{} GB", gpu.vram_gb);
    if gpu.name.ends_with(&vram) {
        gpu.name.clone()
    } else {
        format!("{} · {vram}", gpu.name)
    }
}
fn million(price: Option<Usd>) -> String {
    price.map_or_else(|| NOTHING.into(), |p| format!("~{}/1M", money(p)))
}

/* ---------- Spending limit ---------- */

/// How much of the limit is used: that of the day, or that of the month if only that is set.
#[derive(Clone, Debug, PartialEq)]
pub struct TodayBudgetView {
    pub label: &'static str,
    pub spent: String,
    pub limit: String,
    /// 0 to 1.
    pub ratio: f32,
    pub tone: Tone,
}
impl TodayBudgetView {
    /// `None`: there is no limit.
    pub fn of(s: &Snapshot, now: Now) -> Option<Self> {
        let limits = stats::limits(s, now);
        let (label, limit, row) = match (s.settings.daily_budget, s.settings.monthly_budget) {
            (Some(day), _) => ("Today", day, limits.daily),
            (None, Some(month)) => ("This month", month, limits.monthly),
            (None, None) => return None,
        };
        Some(Self {
            label,
            spent: row.spent,
            limit: money(limit),
            ratio: row.fraction,
            tone: row.tone,
        })
    }
}

/* ---------- The page ---------- */

#[derive(Clone, Debug, PartialEq)]
pub struct DashboardOff {
    /// Picked by the user in the market: exactly this one or nothing.
    pub is_selected_offer: bool,
    pub badge: &'static str,
    pub provider: Option<Provider>,
    /// Empty without an offer.
    pub provider_place: String,
    pub can_reset_pick: bool,
    pub no_offers: bool,
    pub gpu_name: String,
    pub hourly: String,
    /// Empty without an offer.
    pub hourly_unit: &'static str,
    /// For a million tokens. `None`: nobody has measured this card.
    pub per_million: Option<String>,
    pub fit_line: String,
    pub model_selector: ModelSelectorView,
    pub gpu_picker: GpuPickerView,
    pub start_button: MainButton,
    pub uncertain: Option<RentalWarning>,
    pub trouble: Option<String>,
    /// Why Start does nothing or what it costs on top.
    pub status_note: Option<(Text, Tone)>,
    pub today_budget: Option<TodayBudgetView>,
}
impl DashboardOff {
    fn of(s: &Snapshot, pick: Option<&OfferId>, now: Now) -> Self {
        let target = Target::of(s, pick);
        let (own, offer, ai) = (pick.is_some(), target.offer(), s.settings.ai);
        let fit = fit(ai, offer.map(|o| &o.gpu), s.settings.context);
        let loading = matches!(target, Target::Nothing) && s.market.offers.is_empty() && !s.market.asking.is_empty();
        let no_offers = !own && s.market.offers.is_empty() && !loading;
        Self {
            is_selected_offer: own,
            badge: match offer {
                _ if own => "Selected offer",
                Some(_) => "Best pick",
                None if loading => "",
                None => "No offers",
            },
            provider: offer.map(Offer::provider),
            provider_place: offer.map(|o| provider_place(o, &s.accounts, false)).unwrap_or_default(),
            can_reset_pick: own,
            no_offers,
            gpu_name: match offer {
                Some(o) => o.gpu.name.clone(),
                None if loading => "CHECKING OFFERS...".into(),
                None => "NO GPU AVAILABLE".into(),
            },
            hourly: offer.map(|o| money(o.price)).unwrap_or_default(),
            hourly_unit: if offer.is_some() { "/hr" } else { "" },
            per_million: offer.and_then(|o| per_million(o, ai)).map(|p| format!("~{}", money(p))),
            fit_line: format!("{TAGS} · {fit}"),
            model_selector: ModelSelectorView::of(s, pick),
            gpu_picker: GpuPickerView::for_dashboard(s, pick),
            start_button: rail::button(s, &target, now),
            uncertain: Doubt::of(s).map(|d| RentalWarning {
                text: format!("{} · {}", Doubt::MORE, d.who),
                providers: s.unsure.iter().map(|u| u.provider).collect(),
            }),
            trouble: crate::market::news(s)
                .filter(|(_, tone)| *tone == Tone::Amber && s.unsure.is_empty())
                .map(|(text, _)| text.to_string()),
            status_note: note(s, pick, &target, now),
            today_budget: TodayBudgetView::of(s, now),
        }
    }
}
/// Why Start does nothing. `None`: it rents this one.
fn why_not(s: &Snapshot, pick: Option<&OfferId>, target: &Target) -> Option<String> {
    match (target, pick) {
        (Target::Ready { .. }, _) => None,
        (Target::Blocked { offer, why }, _) => Some(what_to_do(*why, offer.provider())),
        (Target::Gone, _) => Some("GPU was taken".into()),
        // Its provider is being asked, so it can still be there.
        (Target::Nothing, Some(own)) if s.market.asking.contains(&own.provider) => Some(format!("Checking {}…", own.provider)),
        (Target::Nothing, _) => Some(nothing_to_pick(s)),
    }
}
fn note(s: &Snapshot, pick: Option<&OfferId>, target: &Target, now: Now) -> Option<(Text, Tone)> {
    let limit = stats::enforced_start_block(s, now).and_then(|_| stats::rail_budget_notice(s, now));
    let start = match (limit, target) {
        (Some(limit), _) => Some((limit.text, limit.tone)),
        (None, Target::Ready { offer, .. }) => {
            let ai = s.settings.ai;
            offer.has_download_fee(ai).then(|| (fee(offer, ai), Tone::Amber))
        }
        // The picker names the providers being checked. Keep any billing warning separate.
        (None, Target::Nothing) if s.market.offers.is_empty() => None,
        (None, Target::Blocked { .. }) => why_not(s, pick, target).map(|why| (why, Tone::Amber)),
        (None, _) => why_not(s, pick, target).map(|why| (why, Tone::Plain)),
    };
    // Money that may run has to be said, whatever else is wrong.
    let risk = other_gpus(s).map(|text| (text, Tone::Amber));
    let (text, tone) = match (start, risk) {
        (Some((why, _)), Some((risk, tone))) if risk.starts_with(&why) => (risk, tone),
        (Some((why, Tone::Plain)), Some((risk, tone))) => (format!("{why} · {risk}"), tone),
        (Some((why, tone)), Some((risk, _))) => (format!("{why} · {risk}"), tone),
        (one, other) => one.or(other)?,
    };
    Some((text.into(), tone))
}

#[derive(Clone, Debug, PartialEq)]
pub struct RentalWarning {
    pub text: String,
    pub providers: Vec<Provider>,
}
impl RentalWarning {
    fn others(s: &Snapshot) -> Option<Self> {
        let first = s.others.first()?;
        let price: Usd = s.others.iter().map(|r| r.offer.price).sum();
        let text = match s.others.len() {
            1 => format!("Second GPU running on {} · {}", first.offer.provider(), hourly(price)),
            n => format!("{n} other GPUs running · {}", hourly(price)),
        };
        let providers = Provider::ALL
            .into_iter()
            .filter(|p| s.others.iter().any(|r| r.offer.provider() == *p))
            .collect();
        Some(Self { text, providers })
    }
}

pub fn console_url(p: Provider) -> &'static str {
    match p {
        Provider::Lium => "https://lium.io/your-pods",
        Provider::Vast => "https://cloud.vast.ai/instances/",
        Provider::RunPod => "https://console.runpod.io/pods",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hardware {
    pub gpu_name: String,
    pub provider: Provider,
    pub provider_place: String,
    pub hourly: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DashboardReady {
    pub others: Option<RentalWarning>,
    /// The model that runs, whatever the settings say now.
    pub model_name: &'static str,
    pub spend: String,
    pub uptime: String,
    /// What the model writes now: `547 tok/s`, `0 tok/s` in a pause, `—` if the machine does not say.
    pub writing_tps: String,
    /// 0 to 1 of the same ceiling as the chart.
    pub writing_ratio: f32,
    /// `"Reading"` when actively measured now or unmeasured; `"Last prompt"` when showing a prior prompt speed.
    pub reading_label: &'static str,
    /// The last prompt of the last five minutes.
    pub reading_tps: String,
    pub reading_ratio: f32,
    pub state: Status,
    /// The last five minutes, as the labels of the chart say.
    pub chart: Chart,
    pub effort: Selector<Settings>,
    pub actions: Actions,
    pub stop_button: MainButton,
    /// `VPN · South Korea`, only while it runs.
    pub vpn_link: Option<String>,
    pub budget: Option<BudgetNotice>,
    /// The idle and hard stops of the active GPU.
    pub end: End,
}
impl DashboardReady {
    fn of(r: &Ready, s: &Snapshot, now: Now) -> Self {
        let (ai, offer) = (r.rental.ai(), &r.rental.offer);
        let speed = SpeedView::of(r, s, now);
        let target = Target::Nothing;
        let fresh = r.samples.last().filter(|_| silent_for(r, now).is_none());
        let writing = fresh.map(|x| x.writing);
        let reading = speed::last_read(r).map(|v| v as f32);
        let reading_live = r.idle_since.is_none() && fresh.is_some_and(|x| x.reading >= 0.5 && x.writing >= 0.5);
        let reading_label = if reading_live || reading.is_none() {
            "Reading"
        } else {
            "Last prompt"
        };
        let part = |v: Option<f32>, of: f32| (v.unwrap_or(0.0) / of).clamp(0.0, 1.0);
        Self {
            others: RentalWarning::others(s),
            model_name: names(ai).0,
            spend: money(r.rental.spent(now.at)),
            uptime: clock(r.rental.seconds(now.at)),
            writing_tps: writing.map_or_else(|| NOTHING.into(), tok_s),
            writing_ratio: part(writing, speed.chart.ceiling),
            reading_label,
            reading_tps: reading.map_or_else(|| UNMEASURED.into(), tok_s),
            reading_ratio: part(reading, READING_SCALE),
            state: speed.state,
            chart: speed.chart,
            effort: speed.effort,
            actions: Actions::redesigned(speed.actions.emphasize),
            stop_button: rail::button(s, &target, now),
            vpn_link: (r.vpn && r.rental.vpn_port().is_some()).then(|| match offer.place.label.trim() {
                "" => "VPN".into(),
                place => format!("VPN · {place}"),
            }),
            budget: stats::rail_budget_notice(s, now),
            end: rail::ready_end(r, now),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DashboardBody {
    Checking(CheckingView),
    Setup(SetupView),
    Off(Box<DashboardOff>),
    Starting(StepsView),
    Ready(Box<DashboardReady>),
    Stopping(StoppingView),
    Failed(FailedView),
}
#[derive(Clone, Debug, PartialEq)]
pub struct DashboardView {
    pub status: (&'static str, Tone),
    pub hardware: Option<Hardware>,
    pub body: DashboardBody,
    /// The button of the pages that have none themselves: cancel the start, stop a GPU that failed, or try again. The sidebar has
    /// none on this page, so without this one a GPU could cost money and nobody could stop it.
    pub action: Option<MainButton>,
    /// Status/auto-stop/other-GPU warning surfaced on Starting, Stopping, Failed, and Checking views.
    pub end: End,
}
impl DashboardView {
    /// `pick` is the offer that the user chose in the market, `None` leaves it to the best pick.
    pub fn of(s: &Snapshot, pick: Option<&OfferId>, now: Now) -> Self {
        let target = Target::of(s, pick);
        let body = match &s.phase {
            Phase::Checking { asked, .. } => DashboardBody::Checking(CheckingView::of(asked, &s.unsure)),
            Phase::Setup => DashboardBody::Setup(SetupView::of(s, now)),
            Phase::Off { .. } => DashboardBody::Off(DashboardOff::of(s, pick, now).into()),
            Phase::Starting(x) => DashboardBody::Starting(StepsView::of(x, now)),
            Phase::Ready(r) => DashboardBody::Ready(DashboardReady::of(r, s, now).into()),
            Phase::Stopping(x) => DashboardBody::Stopping(StoppingView::of(x, now)),
            Phase::Failed(f) => DashboardBody::Failed(FailedView::with_actions(f, s, now)),
        };
        let action = match &s.phase {
            Phase::Ready(_) => None,
            Phase::Failed(_) => Some(rail::button(s, &target, now)),
            _ => end_button(s, pick, now),
        };
        let hardware = match &s.phase {
            Phase::Starting(_) | Phase::Ready(_) => Shown::of(s, &target).map(|x| Hardware {
                gpu_name: x.gpu.name.clone(),
                provider: x.offer.provider(),
                provider_place: provider_place(x.offer, &s.accounts, s.phase.paying()),
                hourly: hourly(x.offer.price),
            }),
            _ => None,
        };
        Self {
            status: crate::sidebar::state(s, now),
            hardware,
            body,
            action,
            end: rail::end(s, &target, now),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Act, Ask, MarketView,
        testing::{now, scene},
    };
    use icepick_fakes::scenes;
    use icepick_model::{Command, Sample, Samples, Unsure};
    use std::sync::Arc;

    fn dash(s: &Snapshot, pick: Option<&OfferId>) -> DashboardView {
        DashboardView::of(s, pick, now())
    }
    fn off(s: &Snapshot, pick: Option<&OfferId>) -> DashboardOff {
        match dash(s, pick).body {
            DashboardBody::Off(v) => *v,
            other => panic!("{other:?}"),
        }
    }
    fn ready(s: &Snapshot) -> DashboardReady {
        match dash(s, None).body {
            DashboardBody::Ready(v) => *v,
            other => panic!("{other:?}"),
        }
    }
    fn gpu(name: &str, vram_gb: u32) -> Gpu {
        Gpu {
            name: name.into(),
            vram_gb,
            vram_mib: None,
        }
    }
    fn offer(id: OfferId, gpu: Gpu, cents: i64, place: &str) -> Offer {
        let mut o = scenes::offer();
        (o.id, o.gpu, o.price, o.place.label) = (id, gpu, Usd::cents(cents), place.into());
        o
    }
    fn lium(reference: &str) -> OfferId {
        OfferId {
            provider: Provider::Lium,
            reference: reference.into(),
        }
    }
    /// The market of the pictures with more cards: two that we measured and one that we did not, and one in the other cloud of RunPod.
    fn cards() -> (Snapshot, OfferId) {
        let mut s = scene("off");
        s.accounts[0].cloud = Cloud::Community;
        s.accounts[0].check = s.accounts[2].check.clone();
        let runpod = OfferId::runpod(Cloud::Community, "NVIDIA GeForce RTX 3090");
        Arc::make_mut(&mut s.market.offers).extend([
            offer(lium("4500"), gpu("RTX PRO 4500", 32), 45, "Frankfurt"),
            offer(lium("a5000"), gpu("RTX A5000", 24), 20, "Ashburn"),
            offer(runpod.clone(), gpu("RTX 3090", 24), 22, "Seattle"),
        ]);
        (s, runpod)
    }
    fn row(v: &GpuPickerView, pref: GpuPreference) -> &GpuOptionView {
        v.options.iter().find(|o| o.pref == pref).expect("a row")
    }
    fn say(o: &GpuOptionView) -> [&str; 5] {
        [&o.name, &o.vram, &o.hourly, &o.avg_tps, &o.per_million]
    }

    #[test]
    fn each_state_has_its_page_and_whoever_pays_can_stop_there() {
        for scene in scenes::all() {
            let (s, name) = (&scene.snapshot, scene.name);
            let v = dash(s, None);
            let own = match (&v.body, &s.phase) {
                (DashboardBody::Off(v), Phase::Off { .. }) => Some(&v.start_button),
                (DashboardBody::Ready(v), Phase::Ready(_)) => Some(&v.stop_button),
                (DashboardBody::Checking(_), Phase::Checking { .. })
                | (DashboardBody::Setup(_), Phase::Setup)
                | (DashboardBody::Starting(_), Phase::Starting(_))
                | (DashboardBody::Stopping(_), Phase::Stopping(_))
                | (DashboardBody::Failed(_), Phase::Failed(_)) => None,
                other => panic!("{name}: {other:?}"),
            };
            assert!(own.is_none() || v.action.is_none(), "{name}: one main button");
            let act = own.or(v.action.as_ref()).and_then(|b| b.act.as_ref());
            let stops = matches!(act, Some(Act::Ask(Ask::Stop) | Act::Send(Command::Stop)));
            let deleting = matches!(s.phase, Phase::Stopping(_));
            assert!(!s.phase.paying() || stops || deleting, "{name}");
        }
        let action = |name: &str| dash(&scene(name), None).action.map(|b| b.label);
        assert_eq!(action("checking"), None);
        assert_eq!(action("checking-known"), Some("Stop GPU"));
        assert_eq!(action("setup"), None);
        assert_eq!(action("starting-rent"), Some("Cancel start"));
        assert_eq!(action("stopping"), None);
        assert_eq!(action("failed-stop"), Some("Stop again"));
        assert_eq!(action("failed-money"), Some("Start best pick"));
    }
    #[test]
    fn off_shows_the_best_pick_that_start_would_rent() {
        let v = off(&scene("off"), None);
        assert_eq!((v.badge, v.is_selected_offer, v.can_reset_pick), ("Best pick", false, false));
        assert_eq!(
            (v.provider, v.provider_place.as_str()),
            (Some(Provider::Vast), "Vast · South Korea")
        );
        assert_eq!(
            (v.gpu_name.as_str(), v.hourly.as_str(), v.hourly_unit),
            ("RTX 5090", "$0.45", "/hr")
        );
        assert_eq!(v.per_million.as_deref(), Some("~$0.21"));
        assert_eq!(v.fit_line, "Vision · Abliterated · 32 GB · UD-Q4_K_XL · 65K");
        assert_eq!(v.start_button.act, Some(Act::Send(Command::Start(None))));
        assert_eq!((v.status_note, v.today_budget), (None, None));
        assert_eq!((v.gpu_picker.title.as_str(), v.gpu_picker.selected), ("RTX 5090", 0));
        assert_eq!(v.gpu_picker.subtitle, "Vast · $0.45/hr · 600 tok/s");
    }
    #[test]
    fn an_offer_from_the_market_stays_until_it_is_reset() {
        let (s, id) = cards();
        let v = off(&s, Some(&id));
        assert_eq!(
            (v.badge, v.is_selected_offer, v.can_reset_pick),
            ("Selected offer", true, true)
        );
        assert_eq!(v.provider_place, "RunPod Community · Seattle");
        assert_eq!((v.gpu_name.as_str(), v.hourly.as_str()), ("RTX 3090", "$0.22"));
        assert_eq!(v.per_million.as_deref(), Some("~$0.23"));
        assert_eq!(v.fit_line, "Vision · Abliterated · 24 GB · UD-Q3_K_XL · 65K");
        assert_eq!(v.start_button.act, Some(Act::Send(Command::Start(Some(id.clone())))));
        // The other cloud, and a place that the provider does not name.
        let mut secure = s.market.offers.iter().find(|o| o.id == id).cloned().expect("it");
        (secure.id, secure.place) = (OfferId::runpod(Cloud::Secure, "NVIDIA GeForce RTX 3090"), Default::default());
        assert_eq!(provider_place(&secure, &s.accounts, false), "RunPod Secure · Any region");
        assert_eq!(provider_place(&secure, &s.accounts, true), "RunPod Secure · Unknown region");

        let gone = off(&s, Some(&lium("gone")));
        assert_eq!((gone.badge, gone.can_reset_pick), ("Selected offer", true));
        assert_eq!(
            (gone.gpu_name.as_str(), gone.hourly.as_str(), gone.hourly_unit),
            ("NO GPU AVAILABLE", "", "")
        );
        assert_eq!((gone.provider, gone.per_million, gone.start_button.act), (None, None, None));
        assert_eq!(gone.status_note, Some(("GPU was taken".into(), Tone::Plain)));
        assert_eq!(gone.gpu_picker.subtitle, "GPU was taken");
    }
    #[test]
    fn checking_is_not_an_empty_market() {
        let v = off(&scene("off-asking"), None);
        assert_eq!((v.badge, v.gpu_name.as_str()), ("", "CHECKING OFFERS..."));
        assert!(!v.no_offers && v.start_button.act.is_none());
        assert_eq!(v.gpu_picker.subtitle, "Checking RunPod, Vast and Lium…");
        assert_eq!(v.status_note, None);
        assert_eq!(v.gpu_picker.options[0].vram, "Checking…");
        let mut s = scene("off-asking");
        s.others = scene("ready-another").others;
        assert_eq!(
            off(&s, None).status_note,
            Some(("Another GPU is running on Vast, $0.45/hr".into(), Tone::Amber))
        );
    }
    #[test]
    fn a_start_that_cannot_be_says_why() {
        let note = |s: &Snapshot, pick: Option<&OfferId>| {
            let v = off(s, pick);
            (
                v.start_button.act.is_some(),
                v.status_note.map(|(text, tone)| (text.to_string(), tone)),
            )
        };
        let no = |text: &str, tone| (false, Some((text.to_owned(), tone)));
        let mut s = scene("off");
        s.settings.daily_budget = Some(Usd::cents(146));
        assert_eq!(note(&s, None), no("Daily limit reached ($1.46)", Tone::Red));
        assert_eq!(off(&s, None).gpu_name, "RTX 5090", "the GPU itself is there");
        s.settings.stop_at_budget = false;
        assert_eq!(note(&s, None), (true, None), "only a warning, the sidebar has it");

        let s = scene("off");
        let broke = s
            .market
            .offers
            .iter()
            .find(|o| o.provider() == Provider::RunPod)
            .expect("one");
        assert_eq!(note(&s, Some(&broke.id)), no("Add funds to RunPod", Tone::Amber));
        assert_eq!(note(&scene("off-none"), None), (false, None));
        assert_eq!(off(&scene("off-none"), None).badge, "No offers");
        let mut asking = scene("off");
        asking.market.asking = vec![Provider::Lium];
        assert_eq!(note(&asking, Some(&lium("later"))), no("Checking Lium…", Tone::Plain));

        let costly = s.market.offers.iter().find(|o| o.place.label == "Thailand").expect("one");
        let fee = Some(("$2.03 download fee".into(), Tone::Amber));
        assert_eq!(
            note(&s, Some(&costly.id)),
            (true, fee),
            "it can start, and costs more than the price says"
        );
    }
    #[test]
    fn a_gpu_that_may_be_on_is_never_kept_quiet() {
        let note = |s: &Snapshot| off(s, None).status_note.map(|(text, tone)| (text.to_string(), tone));
        let mut s = scene("off-unsure");
        let v = off(&s, None);
        let risk = v.uncertain.expect("warning above the hero");
        assert!(risk.text.contains(Doubt::MORE));
        assert_eq!(risk.providers, [Provider::Lium]);
        assert_eq!(v.start_button.act, Some(Act::Ask(Ask::Start)));
        assert_eq!(note(&s), None);
        s.market.offers = Arc::default();
        s.market.failed = vec![(Provider::Lium, "no answer".into())];
        assert!(off(&s, None).uncertain.is_some());
        (s.settings.daily_budget, s.history) = (Some(Usd::cents(100)), scene("off").history);
        assert_eq!(note(&s), Some(("Daily limit reached ($1.00)".into(), Tone::Red)));
        assert!(off(&s, None).uncertain.is_some());
        let mut s = scene("off");
        s.unsure = vec![Unsure {
            provider: Provider::Vast,
            silent: false,
        }];
        assert!(off(&s, None).uncertain.is_some());
        s.others = scene("ready-another").others;
        assert_eq!(
            note(&s),
            Some(("Another GPU is running on Vast, $0.45/hr".into(), Tone::Amber))
        );
    }
    #[test]
    fn the_limit_of_the_day_or_only_that_of_the_month() {
        let mut s = scene("off");
        let v = |s: &Snapshot| TodayBudgetView::of(s, now()).map(|b| (b.label, b.spent, b.limit, b.ratio, b.tone));
        assert_eq!(v(&s), None);
        s.settings.monthly_budget = Some(Usd::cents(1009));
        assert_eq!(v(&s), Some(("This month", "$10.09".into(), "$10.09".into(), 1.0, Tone::Red)));
        s.settings.daily_budget = Some(Usd::cents(584));
        assert_eq!(v(&s), Some(("Today", "$1.46".into(), "$5.84".into(), 0.25, Tone::Ice)));
    }
    #[test]
    fn a_running_gpu_shows_what_was_measured() {
        let v = ready(&scene("ready"));
        let hw = dash(&scene("ready"), None).hardware.expect("active GPU");
        assert_eq!(dash(&scene("starting-download"), None).hardware.as_ref(), Some(&hw));
        assert_eq!((hw.gpu_name.as_str(), v.model_name), ("RTX 5090", "Qwen4-35B-A3B"));
        assert_eq!(
            (hw.provider, hw.provider_place.as_str()),
            (Provider::Lium, "Lium · South Korea")
        );
        assert_eq!(
            [&hw.hourly, &v.spend, &v.uptime],
            ["$0.63/hr", "$1.46", "2:19:02"].map(String::from).each_ref()
        );
        assert_eq!((v.writing_tps.as_str(), v.writing_ratio), ("547 tok/s", 547.0 / 2000.0));
        assert_eq!(
            (v.reading_tps.as_str(), v.reading_ratio),
            ("14.9K tok/s", 14_870.0 / 26_000.0)
        );
        assert_eq!((v.state.text.to_string(), v.chart.columns.len()), ("Generating".into(), 60));
        assert_eq!((v.effort.label, v.effort.selected), ("Reasoning", 2));
        assert_eq!(
            (v.actions.open_opencode, v.actions.setup_opencode),
            ("Open in OpenCode", "Set up OpenCode")
        );
        assert_eq!(
            (v.stop_button.label, v.stop_button.act),
            ("Stop GPU", Some(Act::Ask(Ask::Stop)))
        );
        assert_eq!((v.vpn_link, v.budget), (None, None));
        assert_eq!(v.end.text.to_string(), "Auto-stop: 30m idle if your computer stays awake");
        assert_eq!(ready(&scene("ready-vpn")).vpn_link.as_deref(), Some("VPN · South Korea"));
        assert_eq!(
            ready(&scene("ready-vpn-next")).vpn_link,
            None,
            "it runs only after the next start"
        );
        assert_eq!(ready(&scene("ready-muse")).model_name, "Muse-Glimmer-1.5-30B");
        let two = ready(&scene("ready-another"));
        assert_eq!(two.end, v.end);
        assert!(two.end.more.starts_with("Hard stop "));
        assert_eq!(two.stop_button.label, "Stop Lium GPU");
        let warning = two.others.expect("second GPU");
        assert_eq!(warning.text, "Second GPU running on Vast · $0.45/hr");
        assert_eq!(warning.providers, [Provider::Vast]);
        assert_eq!(v.reading_label, "Reading");
        assert_eq!(ready(&scene("ready-quiet")).reading_label, "Last prompt");
        assert_eq!(
            (
                dash(&scene("ready-silent"), None).status.1,
                ready(&scene("ready-silent")).reading_label
            ),
            (Tone::Amber, "Last prompt")
        );
        assert_eq!(dash(&scene("ready-restarting"), None).status.1, Tone::Amber);
        assert_eq!(ready(&scene("ready-first")).reading_label, "Reading");
    }
    #[test]
    fn a_speed_that_nobody_measured_is_not_invented() {
        let mut s = scene("ready");
        let speeds = |s: &Snapshot| {
            let v = ready(s);
            (v.writing_tps, v.writing_ratio, v.reading_tps, v.reading_ratio)
        };
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        let one = r.samples.last().cloned().expect("a sample");
        let with = |change: &dyn Fn(&mut Sample)| {
            let (mut sample, mut all) = (one.clone(), Samples::default());
            change(&mut sample);
            all.push(sample);
            all
        };
        r.samples = with(&|x| x.reading = 0.0);
        assert_eq!(speeds(&s), ("547 tok/s".into(), 547.0 / 1000.0, "Unmeasured".into(), 0.0));
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.samples = with(&|x| (x.writing, x.reading) = (1675.0, 90_000.0));
        assert_eq!(
            speeds(&s),
            ("1.7K tok/s".into(), 1675.0 / 2000.0, "90.0K tok/s".into(), 1.0),
            "inside the scale"
        );
        let Phase::Ready(r) = &mut s.phase else { panic!("ready") };
        r.samples = Samples::default();
        assert_eq!(speeds(&s), ("—".into(), 0.0, "Unmeasured".into(), 0.0));
        assert_eq!(speeds(&scene("ready-quiet")).0, "0 tok/s");
        assert_eq!(speeds(&scene("ready-silent")).0, "—", "the last report is old");
    }
    #[test]
    fn another_model_brings_its_own_file_context_and_speeds() {
        let mut s = scene("off");
        let model = |s: &Snapshot| off(s, None).model_selector;
        let v = model(&s);
        assert_eq!(
            (v.current, v.current_name, v.current_variant),
            (Ai::Qwen, "Qwen4-35B-A3B", "Heretic v3")
        );
        assert_eq!(v.options.len(), Ai::ALL.len());
        let notes: Vec<_> = v
            .options
            .iter()
            .map(|o| (o.name, o.variant, o.fit_note.as_str(), o.selected))
            .collect();
        assert_eq!(
            notes,
            [
                ("Qwen4-35B-A3B", "Heretic v3", "32 GB · UD-Q4_K_XL · 65K", true),
                ("Muse-Glimmer-1.5-30B", "Unbound", "32 GB · NVFP4T · 131K", false),
            ]
        );
        assert!(v.options.iter().all(|o| o.tags == "Vision · Abliterated"));
        let speed = |s: &Snapshot| {
            let v = off(s, None);
            let any = &v.gpu_picker.options[0];
            (any.avg_tps.clone(), any.per_million.clone(), v.fit_line)
        };
        let fits = |rest: &str| format!("Vision · Abliterated · 32 GB · {rest}");
        assert_eq!(speed(&s), ("600 tok/s".into(), "~$0.21/1M".into(), fits("UD-Q4_K_XL · 65K")));
        s.settings = v.options[1].settings.clone();
        assert_eq!((model(&s).current, model(&s).selected), (Ai::Muse, 1));
        assert_eq!(speed(&s), ("510 tok/s".into(), "~$0.25/1M".into(), fits("NVFP4T · 131K")));
        s.settings = model(&s).options[0].settings.clone();
        assert_eq!(s.settings, scene("off").settings, "there and back");
    }
    #[test]
    fn a_model_says_what_fits_on_the_card_of_the_page() {
        let (s, id) = cards();
        let notes = |s: &Snapshot, pick| {
            ModelSelectorView::of(s, pick)
                .options
                .into_iter()
                .map(|o| o.fit_note)
                .collect::<Vec<_>>()
        };
        assert_eq!(notes(&s, Some(&id)), ["24 GB · UD-Q3_K_XL · 65K", "24 GB · INT4-Q4_K · 131K"]);
        assert_eq!(notes(&scene("setup"), None), ["24 GB+ · up to 131K", "24 GB+ · up to 262K"]);
        // With error correction a card has less memory than its name says.
        let ecc = Gpu {
            vram_mib: Some(23_028),
            ..gpu("RTX 4090", 24)
        };
        assert_eq!(fit(Ai::Qwen, Some(&ecc), 65_536), "24 GB · Too small for this model");
        assert_eq!(fit(Ai::Muse, Some(&ecc), 131_072), "24 GB · INT4-Q4_K · 131K");
    }
    #[test]
    fn the_cards_stand_in_the_order_of_their_value() {
        let (mut s, _) = cards();
        let v = GpuPickerView::for_dashboard(&s, None);
        let say = |i: usize| say(&v.options[i]);
        // Only Any GPU plus measured cards with compatible offers for the current model are shown:
        // unmeasured RTX A5000 and cards with zero offers (RTX PRO 4000, RTX 4090, etc.) stay hidden.
        assert_eq!(v.options.len(), 4);
        assert_eq!(say(0), ["Any GPU", "RTX 3090 · 24 GB", "$0.22/hr", "264 tok/s", "~$0.23/1M"]);
        assert_eq!(say(1), ["RTX 5090", "32 GB", "$0.45/hr", "600 tok/s", "~$0.21/1M"]);
        assert_eq!(say(2), ["RTX 3090", "24 GB", "$0.22/hr", "264 tok/s", "~$0.23/1M"]);
        assert_eq!(say(3), ["RTX PRO 4500", "32 GB", "$0.45/hr", "444 tok/s", "~$0.28/1M"]);
        assert!(v.options.iter().all(|o| o.available));
        assert!(v.options.iter().all(|o| o.avg_tps != "Unmeasured"));

        // Model-incompatible offers (ECC 24 GB RTX 4090 and 16 GB RAM RTX PRO 4000) appear for Muse and hide for Qwen.
        let mut ecc_4090 = offer(lium("ecc4090"), gpu("RTX 4090", 24), 30, "Poland");
        ecc_4090.gpu.vram_mib = Some(23_028);
        let mut low_ram_4000 = offer(lium("low4000"), gpu("RTX PRO 4000", 24), 25, "Netherlands");
        low_ram_4000.host_ram_gb = Some(16);
        Arc::make_mut(&mut s.market.offers).extend([ecc_4090, low_ram_4000]);

        let qwen_names: Vec<_> = GpuPickerView::for_dashboard(&s, None)
            .options
            .into_iter()
            .map(|o| o.name)
            .collect();
        assert_eq!(qwen_names, ["Any GPU", "RTX 5090", "RTX 3090", "RTX PRO 4500"]);

        s.settings = s.settings.with_ai(Ai::Muse);
        let muse_names: Vec<_> = GpuPickerView::for_dashboard(&s, None)
            .options
            .into_iter()
            .map(|o| o.name)
            .collect();
        assert_eq!(
            muse_names,
            ["Any GPU", "RTX 3090", "RTX 5090", "RTX 4090", "RTX PRO 4000", "RTX PRO 4500"]
        );
    }
    #[test]
    fn the_best_mark_is_on_the_card_that_start_would_take() {
        let (mut s, _) = cards();
        let marked = |s: &Snapshot| {
            let v = GpuPickerView::for_dashboard(s, None);
            let best: Vec<_> = v.options.iter().filter(|o| o.is_best).map(|o| o.name.clone()).collect();
            (best, v.title)
        };
        for ai in Ai::ALL {
            s.settings = s.settings.with_ai(ai);
            let (best, title) = marked(&s);
            assert_eq!(best, [title], "{ai:?}");
        }
        // Unmeasured cards are never auto-picked or shown, even if dirt cheap.
        let all = Arc::make_mut(&mut s.market.offers);
        all.iter_mut()
            .filter(|o| o.id == lium("a5000"))
            .for_each(|o| o.price = Usd::cents(9));
        let (best, title) = marked(&s);
        assert_eq!(best, ["RTX 3090"]);
        assert_eq!(title, "RTX 3090");
        assert!(
            GpuPickerView::for_dashboard(&s, None)
                .options
                .iter()
                .all(|o| o.pref != GpuPreference::RtxA5000)
        );
        s.market.offers = Arc::default();
        assert_eq!(marked(&s), (vec![], "Any GPU".into()));
        let v = GpuPickerView::for_dashboard(&s, None);
        assert_eq!(v.options.len(), 1);
        assert_eq!(say(&v.options[0]), ["Any GPU", "No offers", "—", "—", "—"]);
        assert_eq!((v.provider, v.subtitle.as_str()), (None, "No supported GPU available"));
    }
    #[test]
    fn a_price_with_a_download_fee_counts_only_without_another() {
        let mut s = scene("off");
        let all = Arc::make_mut(&mut s.market.offers);
        let fee = all.iter_mut().find(|o| o.has_download_fee(Ai::Qwen)).expect("one");
        fee.price = Usd::cents(20);
        let fee = fee.clone();
        let price = |s: &Snapshot| {
            row(&GpuPickerView::for_dashboard(s, None), GpuPreference::Rtx5090)
                .hourly
                .clone()
        };
        assert_eq!(price(&s), "$0.45/hr");
        s.market.offers = Arc::new(vec![fee]);
        assert_eq!(price(&s), "$0.20/hr");
        // Above the price cap Start takes nothing by itself: hidden when Any is selected, kept as "—" if explicitly selected.
        s.accounts.iter_mut().for_each(|a| a.price_cap = Usd::cents(10));
        let hidden = GpuPickerView::for_dashboard(&s, None);
        assert_eq!(hidden.options.len(), 1);
        assert_eq!(hidden.options[0].pref, GpuPreference::Any);
        s.settings.gpu = GpuPreference::Rtx5090;
        assert_eq!(price(&s), "—");
    }
    #[test]
    fn the_picked_offer_has_the_same_provider_and_price_everywhere() {
        let (s, id) = cards();
        for pick in [None, Some(id.clone()), Some(lium("4500"))] {
            let choice = Choice {
                pick: pick.clone(),
                ..Choice::default()
            };
            let list = MarketView::of(&s, &choice);
            let row = list.offers.iter().find(|o| o.selected).expect("the selected row");
            let (page, filter) = (GpuPickerView::for_dashboard(&s, pick.as_ref()), &list.gpu_picker);
            for v in [&page, filter] {
                assert_eq!(v.provider, Some(row.provider));
                let start = format!("{} · {} · ", row.provider, row.price);
                assert!(v.subtitle.starts_with(&start), "{} is not {start}", v.subtitle);
            }
            assert_eq!(filter.title, format!("Any GPU · {}", page.title));
            assert_eq!(filter.selected, 0, "the filter lets everything through");
            assert_eq!(off(&s, pick.as_ref()).hourly + "/hr", row.price);
        }
        let v = GpuPickerView::for_dashboard(&s, Some(&id));
        assert_eq!(
            (v.title.as_str(), v.subtitle.as_str()),
            ("RTX 3090", "RunPod · $0.22/hr · 264 tok/s")
        );
        assert_eq!(v.options[v.selected].pref, GpuPreference::Rtx3090);
    }
    #[test]
    fn the_filter_of_the_market_names_only_what_it_shows() {
        let (mut s, id) = cards();
        let market = |s: &Snapshot, pick: Option<&OfferId>| {
            let v = GpuPickerView::for_market(
                s,
                &Choice {
                    pick: pick.cloned(),
                    ..Choice::default()
                },
            );
            assert_eq!(v.options.iter().filter(|o| o.selected).count(), 1);
            (v.title, v.subtitle, v.options[v.selected].pref)
        };
        s.settings.gpu = GpuPreference::RtxPro4500;
        let expected = (
            "RTX PRO 4500".into(),
            "Lium · $0.45/hr · 444 tok/s".into(),
            GpuPreference::RtxPro4500,
        );
        assert_eq!(market(&s, None), expected);
        assert_eq!(market(&s, Some(&id)), expected, "the filter hides the picked RTX 3090");
        s.settings.gpu = GpuPreference::Gb24;
        let (title, subtitle, pref) = market(&s, Some(&id));
        assert_eq!((title.as_str(), pref), ("24 GB GPU · RTX 3090", GpuPreference::Gb24));
        assert_eq!(subtitle, "RunPod · $0.22/hr · 264 tok/s");
        s.settings.gpu = GpuPreference::Rtx4090;
        assert_eq!(
            market(&s, None),
            ("RTX 4090".into(), "No RTX 4090 available".into(), GpuPreference::Rtx4090)
        );
        s.accounts[0].check = icepick_model::Check::Refused;
        assert_eq!(
            market(&s, Some(&id)).1,
            "No RTX 4090 available",
            "not what is wrong with the hidden one"
        );
        // While a GPU is on, it is the one with a price.
        let (title, subtitle, _) = market(&scene("ready"), None);
        assert_eq!(
            (title.as_str(), subtitle.as_str()),
            ("Any GPU · RTX 5090", "Lium · $0.63/hr · 600 tok/s")
        );
        // Switching Market's Model selector to Muse while Qwen runs updates the GPU picker caption consistently to Muse's speed.
        let mut mixed = scene("ready");
        mixed.settings = mixed.settings.with_ai(Ai::Muse);
        let v = GpuPickerView::for_market(&mixed, &Choice::default());
        assert_eq!(v.subtitle, "Lium · $0.63/hr · 510 tok/s");
        assert_eq!(row(&v, GpuPreference::Rtx5090).avg_tps, "510 tok/s");
    }
}
