//! The pages behind the Settings button, the first connection, and the sheet for one provider.
use crate::{
    Ask, Icon, Now, Selector, Status, Stepper, Text, Toggle, Tone,
    format::{count, money},
    market::{Target, free_now, prices},
    speed::{Copy, CopyRow, address},
};
use icepick_model::{
    API_MODEL, Account, Ai, Check, Cloud, EDITION, Failure, GpuPreference, KeyReport, LogLine, OfferId, Phase, Provider,
    Settings, Snapshot, Usd, VramTier,
};

/// The names of the pages, in their order.
pub const PAGES: [&str; 3] = ["General", "Providers", "Log"];

/* ---------- General ---------- */

#[derive(Clone, Debug, PartialEq)]
pub struct GeneralView {
    pub stop_title: &'static str,
    pub stop_note: &'static str,
    /// Every option is the complete new settings: they count at once.
    pub idle: (Stepper<Settings>, String),
    pub longest: (Stepper<Settings>, String),
    pub app_title: &'static str,
    /// With when a change counts, if that is not at once.
    pub model: (Selector<Settings>, &'static str),
    /// Preferred GPU family or VRAM tier, with when a change counts if a GPU is paying.
    pub gpu: (Selector<Settings>, &'static str),
    /// Context length selector, with a quiet clamp note when a 24 GB GPU preference caps it.
    pub context: (Selector<Settings>, String),
    pub effort: Selector<Settings>,
    pub port: Field,
    pub opencode_title: &'static str,
    pub opencode_setup: (&'static str, String, &'static str),
    pub opencode: Toggle<Settings>,
    pub api_title: &'static str,
    pub address: CopyRow,
    pub key: CopyRow,
    pub new_key: (&'static str, Ask),
    pub vpn_title: &'static str,
    pub vpn_note: &'static str,
    pub vpn: Toggle<Settings>,
    pub vpn_port: Field,
    pub auto_update: Toggle<Settings>,
}
/// A text field. The window checks the text with [`port`] or takes it as it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub label: &'static str,
    pub value: String,
    pub placeholder: String,
}
impl GeneralView {
    pub fn of(s: &Snapshot, pick: Option<&OfferId>) -> Self {
        let set = &s.settings;
        let target = Target::of(s, pick);
        let offer = s.phase.rental().map(|r| &r.offer).or_else(|| target.offer());
        let cost = |seconds: u32| offer.map(|o| o.price.for_seconds(seconds.into()));
        let line = |known: Option<String>| known.unwrap_or_else(|| "Price unavailable".into());
        let idle = |idle_minutes| Settings {
            idle_minutes,
            ..set.clone()
        };
        let longest = |longest_hours| Settings {
            longest_hours,
            ..set.clone()
        };
        let next_start = if s.phase.paying() { "Applies next start" } else { "" };
        let mut contexts = set.ai.facts().contexts.to_vec();
        if !contexts.contains(&set.context) {
            contexts.push(set.context);
            contexts.sort_unstable();
        }
        let contexts = contexts
            .into_iter()
            .map(|c| (format!("{} tokens", count(c.into())), c))
            .collect();
        Self {
            stop_title: "Auto-stop",
            stop_note: next_start,
            idle: (
                Stepper {
                    label: "Idle timeout",
                    value: set.idle_minutes.to_string(),
                    unit: "min",
                    less: before(&Settings::IDLE_MINUTES, set.idle_minutes).map(idle),
                    more: after(&Settings::IDLE_MINUTES, set.idle_minutes).map(idle),
                },
                line(cost(set.idle_minutes * 60).map(|c| format!("Up to {} idle cost", money(c)))),
            ),
            longest: (
                Stepper {
                    label: "Max session length",
                    value: set.longest_hours.to_string(),
                    unit: if set.longest_hours == 1 { "hour" } else { "hours" },
                    less: before(&Settings::LONGEST_HOURS, set.longest_hours).map(longest),
                    more: after(&Settings::LONGEST_HOURS, set.longest_hours).map(longest),
                },
                // With what the start itself costs.
                line(
                    offer
                        .zip(cost(set.longest_hours * 3600))
                        .map(|(o, c)| format!("Max {} per session", money(c + o.download_cost(set.ai)))),
                ),
            ),
            app_title: "Model & server",
            model: (models(set), if set.ai != s.ai() { next_start } else { "" }),
            gpu: (gpus(set), next_start),
            context: (
                Selector::new("Context", &set.context, contexts, |context| Settings {
                    context,
                    ..set.clone()
                }),
                [next_start, &context_note(set)]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" · "),
            ),
            effort: efforts(set.ai, set, "Reasoning effort"),
            port: Field {
                label: "Local API port",
                value: set.port.to_string(),
                placeholder: EDITION.port.to_string(),
            },
            opencode_title: "OpenCode",
            opencode_setup: (
                "Display name & guide",
                format!(
                    "Shown as {} · {API_MODEL}",
                    crate::opencode::effective_name(&set.opencode_name)
                ),
                "Set up OpenCode",
            ),
            opencode: Toggle {
                label: EDITION.opencode_words,
                line: "Restores your previous model when the GPU stops",
                on: set.opencode_default,
                next: Settings {
                    opencode_default: !set.opencode_default,
                    ..set.clone()
                },
            },
            api_title: "Local API",
            address: address(s),
            key: CopyRow {
                label: "API key",
                shown: format!("Ends in {}", s.icepick_key_tail),
                copy: Copy::Key,
            },
            new_key: ("New key", Ask::NewKey),
            vpn_title: "GPU VPN",
            vpn_note: next_start,
            vpn: Toggle {
                label: "GPU VPN proxy",
                line: "Optional SOCKS5 + HTTP exit proxy through the GPU's encrypted SSH tunnel. No admin password; local and private addresses blocked on the GPU.",
                on: set.vpn,
                next: Settings {
                    vpn: !set.vpn,
                    ..set.clone()
                },
            },
            vpn_port: Field {
                label: "VPN proxy port",
                value: set.vpn_port.to_string(),
                placeholder: EDITION.vpn_port.to_string(),
            },
            auto_update: Toggle {
                label: "Install updates automatically",
                line: "",
                on: set.auto_update,
                next: Settings {
                    auto_update: !set.auto_update,
                    ..set.clone()
                },
            },
        }
    }
}
/// The model of the next start. The left column has it too.
pub(crate) fn models(set: &Settings) -> Selector<Settings> {
    let all = Ai::ALL.map(|ai| (ai.short().into(), ai)).to_vec();
    Selector::new("Model", &set.ai, all, |ai| set.with_ai(ai))
}
/// Preferred GPU family or VRAM tier for automatic selection, scoped to cards supported for the current model.
fn gpus(set: &Settings) -> Selector<Settings> {
    let ai = set.ai;
    let mut options = vec![(GpuPreference::Any.label().into(), GpuPreference::Any)];
    for tier in [GpuPreference::Gb32Plus, GpuPreference::Gb24] {
        if tier.supports(ai) || tier == set.gpu {
            options.push((tier.label().into(), tier));
        }
    }
    for card in GpuPreference::CARDS {
        if card.supports(ai) || card == set.gpu {
            options.push((card.label().into(), card));
        }
    }
    Selector::new("Preferred GPU", &set.gpu, options, |gpu| Settings { gpu, ..set.clone() })
}
fn context_note(set: &Settings) -> String {
    if set.gpu.vram_tier() == Some(VramTier::Gb24) {
        let max = set.ai.max_context_for_tier(VramTier::Gb24);
        if max < set.ai.longest_context() {
            return format!("Max {} on 24 GB", count(max.into()));
        }
    }
    String::new()
}
/// Reasoning effort levels supported by `ai`.
pub(crate) fn efforts(ai: Ai, set: &Settings, label: &'static str) -> Selector<Settings> {
    let now = set.effort(ai);
    let all = ai.facts().efforts.iter().map(|&e| (e.label().into(), e)).collect();
    Selector::new(label, &now, all, |e| set.with_effort(ai, e))
}
/// The next step down. The value itself does not have to be one of the steps.
fn before(steps: &[u32], v: u32) -> Option<u32> {
    steps.iter().rev().find(|x| **x < v).copied()
}
fn after(steps: &[u32], v: u32) -> Option<u32> {
    steps.iter().find(|x| **x > v).copied()
}
/// What the user typed as a port, or what is wrong with it.
pub fn port(text: &str) -> Result<u16, &'static str> {
    text.trim().parse().ok().filter(|p| *p >= 1024).ok_or("Enter 1024 to 65535")
}
/// Validates the local API port, rejecting a collision when GPU VPN is enabled.
pub fn api_port(text: &str, vpn: bool, vpn_port: u16) -> Result<u16, &'static str> {
    let parsed = port(text)?;
    if vpn && parsed == vpn_port {
        return Err("Must differ from VPN proxy port");
    }
    Ok(parsed)
}
/// Validates the GPU VPN proxy port, rejecting a collision with the local API port.
pub fn vpn_port(text: &str, api_port: u16) -> Result<u16, &'static str> {
    let parsed = port(text)?;
    if parsed == api_port {
        return Err("Must differ from Local API port");
    }
    Ok(parsed)
}

/* ---------- Providers ---------- */

#[derive(Clone, Debug, PartialEq)]
pub struct ProvidersView {
    pub cards: Vec<ProviderCard>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SetupView {
    pub title: &'static str,
    pub cards: Vec<ProviderCard>,
    pub note_badge: &'static str,
    pub note_text: String,
}
/// Payment methods a GPU provider accepts for topping up an account.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Payment {
    Card,
    /// Highlighted direct crypto / USDT (no KYC gateway).
    CryptoDirect,
    Crypto,
    CryptoKyc,
}
impl Payment {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Card => "Card",
            Self::CryptoDirect | Self::Crypto => "Crypto / USDT",
            Self::CryptoKyc => "Crypto / USDT (KYC)",
        }
    }
    pub const fn for_provider(p: Provider) -> &'static [Self] {
        match p {
            Provider::RunPod => &[Self::Card, Self::CryptoKyc],
            Provider::Vast => &[Self::Card, Self::Crypto],
            Provider::Lium => &[Self::Card, Self::CryptoDirect],
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderCard {
    pub provider: Provider,
    pub payments: &'static [Payment],
    pub line: Status,
    /// `8 RTX 5090 from $0.50`: opens the market with this provider only.
    pub offers: Option<String>,
    /// `None`: not connected, the card has only a Connect button.
    pub account: Option<AccountView>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AccountView {
    pub balance: String,
    pub tone: Tone,
    /// `lasts about 30 hours`
    pub lasts: String,
    /// The Test button works.
    pub test: bool,
    /// Asks first. The question also says why it is not possible.
    pub remove: Ask,
    /// Why it cannot be removed now, or empty.
    pub locked: &'static str,
}
impl ProvidersView {
    pub fn of(s: &Snapshot, now: Now) -> Self {
        Self {
            cards: Provider::ALL.map(|p| card(s, p, now)).to_vec(),
        }
    }
}
impl SetupView {
    pub fn of(s: &Snapshot, now: Now) -> Self {
        let models = Ai::ALL.map(Ai::short).join(" or ");
        Self {
            title: "Connect a provider",
            cards: Provider::ALL.map(|p| card(s, p, now)).to_vec(),
            note_badge: "Uncensored · abliterated",
            note_text: format!("Runs {models} on a private GPU — no refusals."),
        }
    }
}
fn card(s: &Snapshot, p: Provider, now: Now) -> ProviderCard {
    let account = s.accounts.iter().find(|a| a.provider == p);
    ProviderCard {
        provider: p,
        payments: Payment::for_provider(p),
        line: account.map_or_else(|| Status::new("Not connected", Tone::Plain, None), |a| card_line(a, now)),
        offers: free_now(s, p),
        account: account.map(|a| account_view(s, a)),
    }
}
/// "The key works" is news for so many seconds: long enough to see it. Then the window has to draw the cards again.
pub const JUST_S: i64 = 3;
fn card_line(a: &Account, now: Now) -> Status {
    match &a.check {
        Check::Asking => Status::new(format!("Checking {}…", a.provider), Tone::Plain, Some(Icon::Ring)),
        Check::Refused => Status::new("Key rejected", Tone::Red, None),
        Check::Silent(_) => Status::new(format!("{} didn't respond", a.provider), Tone::Red, None),
        Check::Works { balance, .. } if *balance <= Usd::ZERO => Status::new("Add funds to start", Tone::Amber, None),
        Check::Works { at, .. } if now.since(*at) < JUST_S => Status::new("Key verified", Tone::Mint, Some(Icon::Check)),
        Check::Works { .. } | Check::Never => Status::new(limit(a), Tone::Plain, None),
    }
}
fn limit(a: &Account) -> String {
    match (a.provider, a.cloud) {
        (Provider::RunPod, cloud) => cloud_name(cloud).into(),
        _ => format!("Cap {}/hr", money(a.price_cap)),
    }
}
fn cloud_name(cloud: Cloud) -> &'static str {
    match cloud {
        Cloud::Secure => "Data centers",
        Cloud::Community => "Community",
    }
}
/// Why Icepick needs the key of a provider now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    /// To stop its GPU, also while the rent request is under way.
    Stop,
    /// To find out if a GPU of an earlier session is still on.
    Check,
}
pub(crate) fn need(s: &Snapshot, p: Provider) -> Option<Need> {
    if s.others.iter().any(|r| r.offer.provider() == p) {
        return Some(Need::Stop);
    }
    let renting = match &s.phase {
        Phase::Checking { asked, .. } => return asked.contains(&(p, false)).then_some(Need::Check),
        Phase::Starting(x) => Some(x.offer.provider()),
        phase => phase.rental().map(|r| r.offer.provider()),
    };
    (renting == Some(p)).then_some(Need::Stop)
}
/// How far this money goes at this price, and the color of it.
fn funds(balance: Option<Usd>, price: Option<Usd>) -> (String, Tone) {
    /// Fewer hours are a warning.
    const FEW_HOURS: f64 = 4.0;
    let hours = balance
        .filter(|b| *b > Usd::ZERO)
        .zip(price.filter(|p| *p > Usd::ZERO))
        .map(|(b, p)| b.dollars() / p.dollars());
    let tone = match balance {
        None => Tone::Plain,
        Some(b) if b <= Usd::ZERO => Tone::Red,
        Some(_) if hours.is_some_and(|h| h < FEW_HOURS) => Tone::Amber,
        Some(_) => Tone::Mint,
    };
    let lasts = match hours {
        None => "balance".into(),
        Some(h) if h < 1.0 => "<1 hr at current prices".into(),
        // Rounded down: money that is not there must not be promised.
        Some(h) => {
            let n = h as u64;
            if n == 1 {
                "~1 hr at current prices".into()
            } else {
                format!("~{} hrs at current prices", count(n))
            }
        }
    };
    (lasts, tone)
}
/// The money at this provider, how long it lasts, and the color of both.
fn wallet(s: &Snapshot, a: &Account) -> (String, String, Tone) {
    let running = s
        .phase
        .rental()
        .filter(|r| r.offer.provider() == a.provider)
        .map(|r| r.offer.price);
    let price = running.or_else(|| prices(s, a.provider).min());
    let balance = a.check.balance();
    let (lasts, tone) = funds(balance, price);
    let balance = match (&a.check, balance) {
        (_, Some(b)) => money(b),
        (Check::Asking, _) => "…".into(),
        _ => "–".into(),
    };
    (balance, lasts, tone)
}
/// The money at this provider as the settings show it. Nothing if it is not connected.
pub(crate) fn balance(s: &Snapshot, p: Provider) -> Option<(String, Tone)> {
    let account = s.accounts.iter().find(|a| a.provider == p)?;
    let (balance, _, tone) = wallet(s, account);
    Some((balance, tone))
}
fn account_view(s: &Snapshot, a: &Account) -> AccountView {
    let (balance, lasts, tone) = wallet(s, a);
    AccountView {
        balance,
        tone,
        lasts,
        test: a.check != Check::Asking,
        remove: Ask::Remove(a.provider),
        locked: match need(s, a.provider) {
            Some(Need::Stop) => "GPU running",
            Some(Need::Check) => "Checking…",
            None => "",
        },
    }
}

/* ---------- The sheet for one provider ---------- */

/// What the window knows about the open sheet. The key stays in the text field.
#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    pub provider: Provider,
    /// Something is typed in the field for the key.
    pub typed: bool,
    /// Of the typed key. Back to `Not` with every change of it.
    pub test: Test,
    /// The button was pressed before the provider has answered: a yes connects at once.
    pub wanted: bool,
    pub price_cap: Usd,
    pub cloud: Cloud,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Test {
    #[default]
    Not,
    Running,
    Done(KeyReport),
}
impl Sheet {
    pub fn open(s: &Snapshot, provider: Provider) -> Self {
        let set = s.settings.provider(provider);
        Self {
            provider,
            typed: false,
            test: Test::Not,
            wanted: false,
            price_cap: set.price_cap,
            cloud: set.cloud,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct SheetView {
    pub title: String,
    pub key_label: &'static str,
    pub placeholder: String,
    pub beside: Beside,
    pub below: Below,
    /// The provider refused the typed key: red border.
    pub wrong: bool,
    /// Who connects has enough to do with the key. Later it is under Edit, and here only if the usual limit would hide every GPU.
    pub option: Option<SheetOption>,
    /// The provider can be asked about the typed key.
    pub test: bool,
    /// The button that ends it works. It also asks the provider, if nobody has done that yet.
    pub go: (&'static str, bool),
    /// Optional sign-up link for a provider that is not yet connected.
    pub signup: Option<(&'static str, &'static str)>,
    /// The key and the options can be saved now.
    pub save: bool,
}
/// On the right of the label of the key.
#[derive(Clone, Debug, PartialEq)]
pub enum Beside {
    Nothing,
    /// The page of the provider where the keys are.
    Page(String, &'static str),
    Says(Status),
}
/// Under the key.
#[derive(Clone, Debug, PartialEq)]
pub enum Below {
    Nothing,
    Trouble(Status),
    /// What the key opens: the money and the GPUs.
    Found([Fact; 2]),
}
/// A large value and a quiet line under it.
#[derive(Clone, Debug, PartialEq)]
pub struct Fact {
    pub value: String,
    pub line: String,
    pub tone: Tone,
}
#[derive(Clone, Debug, PartialEq)]
pub enum SheetOption {
    Cloud(Selector<Cloud>),
    Price {
        steps: Stepper<Usd>,
        /// The lowest price now. Amber if the limit is below it.
        lowest: Option<(String, Tone)>,
    },
}
impl SheetView {
    pub fn of(sheet: &Sheet, s: &Snapshot) -> Self {
        let p = sheet.provider;
        let account = s.accounts.iter().find(|a| a.provider == p);
        let works = matches!(sheet.test, Test::Done(KeyReport::Works { .. }));
        let needed = account.filter(|_| sheet.typed).and_then(|a| needs_old_key(s, a));
        let running = sheet.test == Test::Running;
        let test = sheet.typed && needed.is_none() && !running;
        let save = if sheet.typed {
            works && needed.is_none()
        } else {
            account.is_some()
        };
        let waits = running && !sheet.wanted && needed.is_none();
        Self {
            title: format!("{} {p}", if account.is_some() { "Edit" } else { "Connect" }),
            key_label: "API key",
            placeholder: account.map_or_else(
                || format!("Paste your {p} API key"),
                |a| format!("Paste a new API key to replace …{}", a.key_tail),
            ),
            beside: beside(sheet, account.is_some()),
            below: match needed {
                Some(Need::Stop) => trouble(
                    format!("Stop the GPU first — only your current {p} key can stop it."),
                    Tone::Amber,
                ),
                Some(Need::Check) => trouble(
                    format!("Wait for the check to finish — an earlier GPU may still be running on {p}."),
                    Tone::Amber,
                ),
                None => below(sheet),
            },
            wrong: sheet.test == Test::Done(KeyReport::Refused),
            option: Some(option(sheet, s)).filter(|o| account.is_some() || o.is_amber()),
            test,
            go: (if account.is_some() { "Save" } else { "Connect" }, save || test || waits),
            signup: (account.is_none() && p == Provider::Lium)
                .then_some(("Sign up on Lium", "https://lium.io/register?ref=LIUM-0ACHKZFB")),
            save,
        }
    }
    /// Everything that the provider has answered, in one line for a screen reader.
    pub fn said(&self) -> String {
        let beside = match &self.beside {
            Beside::Says(status) => status.text.to_string(),
            Beside::Nothing | Beside::Page(..) => String::new(),
        };
        let below = match &self.below {
            Below::Nothing => String::new(),
            Below::Trouble(status) => status.text.to_string(),
            Below::Found(facts) => facts.each_ref().map(|f| format!("{} {}", f.value, f.line)).join(", "),
        };
        [beside, below]
            .into_iter()
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(": ")
    }
}
impl SheetOption {
    /// The limit is lower than every price now.
    fn is_amber(&self) -> bool {
        matches!(
            self,
            Self::Price {
                lowest: Some((_, Tone::Amber)),
                ..
            }
        )
    }
}
/// Where a provider shows its keys and makes new ones. Each address is in the documents of the provider.
const fn key_page(p: Provider) -> &'static str {
    match p {
        Provider::Lium => "https://lium.io/api-keys",
        Provider::Vast => "https://cloud.vast.ai/manage-keys/",
        Provider::RunPod => "https://console.runpod.io/user/credentials",
    }
}
/// Another key can belong to another account, where our GPU does not exist. A refused key is of no use for that anyway.
fn needs_old_key(s: &Snapshot, a: &Account) -> Option<Need> {
    let strange = matches!(&s.phase, Phase::Failed(f) if f.why == Failure::OtherAccount);
    need(s, a.provider).filter(|_| a.check != Check::Refused && !strange)
}
fn trouble(text: String, tone: Tone) -> Below {
    Below::Trouble(Status::new(text, tone, None))
}
fn beside(sheet: &Sheet, connected: bool) -> Beside {
    let p = sheet.provider;
    match &sheet.test {
        Test::Running => Beside::Says(Status::new(format!("Checking {p}…"), Tone::Plain, Some(Icon::Ring))),
        Test::Done(KeyReport::Works { .. }) => Beside::Says(Status::new("Key verified", Tone::Mint, Some(Icon::Check))),
        Test::Done(KeyReport::Refused) => Beside::Page(format!("Get a {p} API key"), key_page(p)),
        Test::Not if !sheet.typed && !connected => Beside::Page(format!("Get a {p} API key"), key_page(p)),
        _ => Beside::Nothing,
    }
}
fn below(sheet: &Sheet) -> Below {
    let p = sheet.provider;
    match &sheet.test {
        Test::Done(KeyReport::Works {
            balance,
            free_5090,
            cheapest,
        }) => {
            let (lasts, tone) = funds(Some(*balance), *cheapest);
            let empty = *balance <= Usd::ZERO;
            Below::Found([
                Fact {
                    value: money(*balance),
                    line: if empty { "Add funds to start".into() } else { lasts },
                    tone,
                },
                Fact {
                    value: count((*free_5090).into()),
                    line: {
                        let unit = if *free_5090 == 1 { "GPU" } else { "GPUs" };
                        cheapest.map_or_else(|| format!("{unit} available"), |low| format!("{unit} from {}/hr", money(low)))
                    },
                    tone: Tone::Plain,
                },
            ])
        }
        Test::Done(KeyReport::Refused) => trouble(format!("{p} rejected this key. Check that you copied all of it."), Tone::Red),
        Test::Done(KeyReport::Silent(_)) => trouble(format!("{p} didn't respond. Try again in a moment."), Tone::Red),
        Test::Not | Test::Running => Below::Nothing,
    }
}
fn option(sheet: &Sheet, s: &Snapshot) -> SheetOption {
    const LEAST: Usd = Usd::cents(30);
    const MOST: Usd = Usd::cents(300);
    const STEP: Usd = Usd::cents(5);
    if sheet.provider == Provider::RunPod {
        let clouds = [Cloud::Secure, Cloud::Community].map(|c| (cloud_name(c).into(), c)).to_vec();
        return SheetOption::Cloud(Selector::new("Cloud", &sheet.cloud, clouds, |c| c));
    }
    let cap = sheet.price_cap;
    let tested = match &sheet.test {
        Test::Done(KeyReport::Works { cheapest, .. }) => *cheapest,
        _ => None,
    };
    let lowest = tested.or_else(|| prices(s, sheet.provider).min());
    SheetOption::Price {
        steps: Stepper {
            label: "Max price per hour",
            value: money(cap),
            unit: "",
            less: (cap > LEAST).then(|| (cap - STEP).max(LEAST)),
            more: (cap < MOST).then(|| (cap + STEP).min(MOST)),
        },
        lowest: lowest.map(|low| {
            (
                format!("Lowest now {}/hr", money(low)),
                if low > cap { Tone::Amber } else { Tone::Plain },
            )
        }),
    }
}

/// What the name of the model in the API stands for. The terminal says the same.
pub const PICKED: &str = "your selected model";

/* ---------- Log ---------- */

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogView {
    pub title: &'static str,
    /// `Pod lm-04169`. Empty when nothing is rented.
    pub pod: Text,
    pub copy_all: &'static str,
    pub open_folder: &'static str,
    pub lines: Vec<String>,
    pub empty: &'static str,
}
impl LogView {
    pub fn of(s: &Snapshot, now: Now) -> Self {
        Self {
            title: "Log",
            pod: s
                .phase
                .rental()
                .map(|r| Text::from("Pod ").id(r.pod.clone()))
                .unwrap_or_default(),
            copy_all: "Copy all",
            open_folder: "Open log folder",
            lines: s.log.iter().map(|l| log_line(l, now)).collect(),
            empty: if s.log.is_empty() {
                "No session yet. Logs appear once you start a GPU."
            } else {
                ""
            },
        }
    }
}
pub(crate) fn log_line(l: &LogLine, now: Now) -> String {
    format!("{}  {}", now.wall_seconds(l.at), l.text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{now, scene};
    use chrono::TimeDelta;

    #[test]
    fn general_includes_opencode_and_local_api_and_three_settings_tabs() {
        assert_eq!(PAGES, ["General", "Providers", "Log"]);
        let s = scene("off");
        let v = GeneralView::of(&s, None);
        assert_eq!(v.opencode_title, "OpenCode");
        assert_eq!(v.opencode_setup.2, "Set up OpenCode");
        assert_eq!(v.opencode.label, EDITION.opencode_words);
        assert_eq!(v.api_title, "Local API");
        assert_eq!(v.address.shown, s.settings.address());
        assert_eq!(v.key.shown, "Ends in 7e4d");
        assert_eq!(v.new_key, ("New key", Ask::NewKey));
    }
    fn account_of(s: &Snapshot, p: Provider) -> AccountView {
        card(s, p, now()).account.expect("connected")
    }
    fn with_check(check: Check) -> Snapshot {
        let mut s = scene("off");
        s.accounts[2].check = check;
        s
    }
    fn works(cents: i64) -> Check {
        Check::Works {
            balance: Usd::cents(cents),
            at: now().at - TimeDelta::minutes(5),
        }
    }

    #[test]
    fn auto_stop_steps_through_the_presets() {
        let mut s = scene("off");
        let step = |s: &Snapshot| {
            let v = GeneralView::of(s, None);
            let minutes = |x: Option<Settings>| x.map(|x| x.idle_minutes);
            (minutes(v.idle.0.less), minutes(v.idle.0.more))
        };
        assert_eq!(step(&s), (Some(20), Some(45)));
        s.settings.idle_minutes = 5;
        assert_eq!(step(&s), (None, Some(10)));
        s.settings.idle_minutes = 120;
        assert_eq!(step(&s), (Some(90), None));
        s.settings.idle_minutes = 25;
        assert_eq!(step(&s), (Some(20), Some(30)), "a value of the old program");
        s.settings.longest_hours = 1;
        let hours = GeneralView::of(&s, None).longest.0;
        assert_eq!((hours.value.as_str(), hours.unit, hours.less), ("1", "hour", None));
    }
    #[test]
    fn auto_stop_prices_come_from_the_rented_or_the_picked_gpu() {
        let lines = |s: &Snapshot| {
            let v = GeneralView::of(s, None);
            (v.idle.1, v.longest.1)
        };
        // $0.63 is rented.
        assert_eq!(
            lines(&scene("ready")),
            ("Up to $0.32 idle cost".into(), "Max $7.56 per session".into())
        );
        assert_eq!(lines(&scene("setup")).0, "Price unavailable");
    }
    #[test]
    fn the_most_that_a_session_costs_has_the_download_in_it() {
        let mut s = scene("off");
        let mut offer = icepick_fakes::scenes::offer();
        offer.traffic_per_gb = Usd::from_dollars(0.05);
        s.market.offers = std::sync::Arc::new(vec![offer.clone()]);
        // Twelve hours for $7.56, and $1.90 for 38 GB.
        let v = GeneralView::of(&s, Some(&offer.id));
        assert_eq!(v.longest.1, "Max $9.51 per session");
        assert_eq!(v.idle.1, "Up to $0.32 idle cost");
    }
    #[test]
    fn a_context_of_the_old_program_stays() {
        let mut s = scene("off");
        s.settings.context = 49_152;
        let (context, note) = GeneralView::of(&s, None).context;
        assert_eq!(
            (
                context.options.len(),
                context.options[context.selected].0.as_str(),
                note.as_str()
            ),
            (4, "49,152 tokens", "")
        );
    }
    #[test]
    fn preferred_gpu_persists_notes_paying_state_and_clamps_24gb_context_note() {
        let mut s = scene("off");
        let (gpu, line) = GeneralView::of(&s, None).gpu;
        assert_eq!((gpu.label, gpu.selected, line), ("Preferred GPU", 0, ""));
        let labels: Vec<_> = gpu.options.iter().map(|o| o.0.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Any GPU",
                "32 GB+ GPU",
                "24 GB GPU",
                "RTX 5090",
                "RTX PRO 4500",
                "RTX PRO 4000",
                "RTX 3090",
                "RTX 4090",
            ]
        );
        // A legacy saved unmeasured GPU preference stays visible so Settings remains editable until changed.
        let mut legacy = s.clone();
        legacy.settings.gpu = GpuPreference::RtxA6000;
        let legacy_gpu = GeneralView::of(&legacy, None).gpu.0;
        assert_eq!(legacy_gpu.options[legacy_gpu.selected].0, "RTX A6000");
        // Selecting RTX PRO 4000 (24 GB) shows the quiet clamp note on Context.
        let pro4000 = gpu.options.iter().find(|o| o.0 == "RTX PRO 4000").expect("PRO 4000");
        s.settings = pro4000.1.clone();
        assert_eq!(s.settings.gpu, GpuPreference::RtxPro4000);
        assert_eq!(GeneralView::of(&s, None).context.1, "Max 65,536 on 24 GB");
        s.settings = s.settings.with_ai(Ai::Muse);
        assert_eq!(GeneralView::of(&s, None).context.1, "Max 131,072 on 24 GB");
        s.settings.gpu = GpuPreference::Rtx5090;
        assert_eq!(GeneralView::of(&s, None).context.1, "");

        // While a GPU is paying, Preferred GPU notes that changes apply on the next start.
        let mut ready = scene("ready");
        let v = GeneralView::of(&ready, None);
        assert_eq!(v.gpu.1, "Applies next start");
        assert_eq!(v.context.1, v.gpu.1);
        assert_eq!((v.stop_note, v.vpn_note), (v.gpu.1, v.gpu.1));
        ready.settings.gpu = GpuPreference::RtxPro4000;
        assert_eq!(
            GeneralView::of(&ready, None).context.1,
            "Applies next start · Max 65,536 on 24 GB"
        );
    }
    #[test]
    fn the_model_decides_which_contexts_there_are() {
        let mut s = scene("off");
        let contexts = |s: &Snapshot| {
            let (context, _) = GeneralView::of(s, None).context;
            let names: Vec<_> = context.options.iter().map(|o| o.0.clone()).collect();
            (names.join(", "), context.options[context.selected].0.clone())
        };
        let (model, line) = GeneralView::of(&s, None).model;
        let names: Vec<_> = model.options.iter().map(|o| o.0.as_str()).collect();
        assert_eq!(names, ["Qwen4 Heretic", "Muse Glimmer"]);
        assert_eq!((model.selected, line), (0, ""));
        assert_eq!(
            contexts(&s),
            ("32,768 tokens, 65,536 tokens, 131,072 tokens".into(), "65,536 tokens".into())
        );
        s.settings = model.options[1].1.clone();
        assert_eq!((s.settings.ai, GeneralView::of(&s, None).model.0.selected), (Ai::Muse, 1));
        assert_eq!(
            contexts(&s),
            (
                "32,768 tokens, 65,536 tokens, 131,072 tokens, 262,144 tokens".into(),
                "131,072 tokens".into()
            )
        );
    }
    #[test]
    fn the_model_decides_which_efforts_there_are_and_remembers_each() {
        let mut s = scene("off");
        let efforts = |s: &Snapshot| {
            let e = GeneralView::of(s, None).effort;
            let names: Vec<_> = e.options.iter().map(|o| o.0.clone()).collect();
            (names.join(", "), e.options[e.selected].0.clone())
        };
        assert_eq!(efforts(&s), ("Off, Low, High, XHigh".into(), "High".into()));
        s.settings = GeneralView::of(&s, None).effort.options[0].1.clone();
        assert_eq!(efforts(&s).1, "Off");
        // Switch to Muse: Muse has Medium and no Off, defaulting to Low.
        s.settings = GeneralView::of(&s, None).model.0.options[1].1.clone();
        assert_eq!(efforts(&s), ("Low, Medium, High, XHigh".into(), "Low".into()));
        s.settings = GeneralView::of(&s, None).effort.options[3].1.clone();
        assert_eq!(efforts(&s).1, "XHigh");
        // Switch back to Qwen: Qwen's Off is remembered.
        s.settings = GeneralView::of(&s, None).model.0.options[0].1.clone();
        assert_eq!(efforts(&s), ("Off, Low, High, XHigh".into(), "Off".into()));
    }
    #[test]
    fn the_settings_do_not_rename_a_gpu_that_is_on() {
        for (name, runs) in [("ready", Ai::Qwen), ("ready-muse", Ai::Muse)] {
            for ai in Ai::ALL {
                let mut s = scene(name);
                s.settings = s.settings.with_ai(ai);
                let line = GeneralView::of(&s, None).model.1;
                assert_eq!((line == "Applies next start"), ai != runs, "{line}");
                let main = crate::Main::of(&s, &Default::default(), now());
                assert_eq!(main.title(), runs.short());
            }
        }
    }
    #[test]
    fn ports() {
        assert_eq!((port(" 8933 "), port("65535")), (Ok(8933), Ok(65_535)));
        assert!(["", "80", "70000", "abc", "-1"].iter().all(|t| port(t).is_err()));
    }
    #[test]
    fn a_balance_has_a_tone_and_a_time() {
        let say = |check| {
            let a = account_of(&with_check(check), Provider::Lium);
            (a.balance, a.tone, a.lasts)
        };
        // The cheapest RTX 5090 on Lium costs $0.50.
        assert_eq!(
            say(works(1922)),
            ("$19.22".into(), Tone::Mint, "~38 hrs at current prices".into())
        );
        assert_eq!(
            say(works(200)),
            ("$2.00".into(), Tone::Mint, "~4 hrs at current prices".into())
        );
        assert_eq!(
            say(works(199)),
            ("$1.99".into(), Tone::Amber, "~3 hrs at current prices".into())
        );
        assert_eq!(
            say(works(20)),
            ("$0.20".into(), Tone::Amber, "<1 hr at current prices".into())
        );
        assert_eq!(say(works(0)), ("$0.00".into(), Tone::Red, "balance".into()));
        assert_eq!(say(Check::Asking).0, "…");
        assert_eq!(say(Check::Refused), ("–".into(), Tone::Plain, "balance".into()));
    }
    #[test]
    fn a_running_gpu_counts_with_its_own_price() {
        assert_eq!(account_of(&scene("ready"), Provider::Lium).lasts, "~30 hrs at current prices");
    }
    #[test]
    fn the_provider_in_use_is_locked_also_during_the_rent_request() {
        for name in ["starting-rent", "ready", "stopping", "failed-stop"] {
            assert!(!account_of(&scene(name), Provider::Lium).locked.is_empty(), "{name}");
            assert!(account_of(&scene(name), Provider::Vast).locked.is_empty(), "{name}");
        }
        assert!(account_of(&scene("failed-gone"), Provider::Lium).locked.is_empty());
        let locked = Provider::ALL.map(|p| account_of(&scene("checking"), p).locked);
        assert_eq!(locked, ["", "Checking…", "Checking…"], "a GPU there may still be on");
    }
    #[test]
    fn save_needs_a_tested_key_or_no_new_key() {
        let works = KeyReport::Works {
            balance: Usd::cents(500),
            free_5090: 3,
            cheapest: Some(Usd::cents(50)),
        };
        let see = |scene_name: &str, typed, test| {
            let s = scene(scene_name);
            let sheet = Sheet {
                typed,
                test,
                ..Sheet::open(&s, Provider::Lium)
            };
            let v = SheetView::of(&sheet, &s);
            // The button works whenever there is something to do.
            let waits = typed && sheet.test == Test::Running;
            assert_eq!(v.go.1, v.save || v.test || waits, "{scene_name}");
            (v.test, v.save)
        };
        assert_eq!(see("setup", false, Test::Not), (false, false));
        assert_eq!(see("setup", true, Test::Not), (true, false));
        assert_eq!(see("setup", true, Test::Running), (false, false));
        assert_eq!(see("setup", true, Test::Done(KeyReport::Refused)), (true, false));
        assert_eq!(see("setup", true, Test::Done(works.clone())), (true, true));
        assert_eq!(see("off", false, Test::Not), (false, true), "only the price limit changes");
        assert_eq!(see("off", true, Test::Not), (true, false));
    }
    #[test]
    fn the_key_that_stops_the_gpu_cannot_be_replaced() {
        let see = |s: &Snapshot, provider, typed| {
            let sheet = Sheet {
                typed,
                test: Test::Done(KeyReport::Works {
                    balance: Usd::cents(500),
                    free_5090: 3,
                    cheapest: None,
                }),
                ..Sheet::open(s, provider)
            };
            let v = SheetView::of(&sheet, s);
            (v.test, v.save)
        };
        let mut s = scene("ready");
        assert_eq!(see(&s, Provider::Lium, true), (false, false));
        assert_eq!(see(&s, Provider::Lium, false), (false, true), "the price limit can change");
        assert_eq!(see(&s, Provider::Vast, true), (true, true));
        s.accounts[2].check = Check::Refused;
        assert_eq!(see(&s, Provider::Lium, true), (true, true), "the old key is useless");
        let checking = scene("checking");
        let all = Provider::ALL.map(|p| see(&checking, p, true).1);
        assert_eq!(all, [true, false, false], "a GPU there may still be on");
    }
    #[test]
    fn the_button_waits_for_the_answer_once() {
        let s = scene("setup");
        let see = |wanted| {
            let sheet = Sheet {
                typed: true,
                test: Test::Running,
                wanted,
                ..Sheet::open(&s, Provider::Lium)
            };
            SheetView::of(&sheet, &s).go
        };
        assert_eq!((see(false), see(true)), (("Connect", true), ("Connect", false)));
    }
    #[test]
    fn connecting_asks_only_for_the_key() {
        let new = scene("setup");
        let see = |cheapest, balance| {
            let sheet = Sheet {
                typed: true,
                test: Test::Done(KeyReport::Works {
                    balance: Usd::cents(balance),
                    free_5090: 16,
                    cheapest: Some(Usd::cents(cheapest)),
                }),
                ..Sheet::open(&new, Provider::Lium)
            };
            SheetView::of(&sheet, &new)
        };
        let usual = see(56, 93);
        assert_eq!(usual.option, None);
        let Below::Found([money, gpus]) = usual.below else {
            panic!("two facts")
        };
        assert_eq!(
            (money.value.as_str(), money.line.as_str(), money.tone),
            ("$0.93", "~1 hr at current prices", Tone::Amber)
        );
        assert_eq!((gpus.value.as_str(), gpus.line.as_str()), ("16", "GPUs from $0.56/hr"));
        // The usual limit would hide every GPU, so it has to be seen here.
        assert!(matches!(
            see(135, 93).option,
            Some(SheetOption::Price {
                lowest: Some((_, Tone::Amber)),
                ..
            })
        ));
        assert_eq!(
            (see(56, 2000).said()),
            "Key verified: $20.00 ~35 hrs at current prices, 16 GPUs from $0.56/hr"
        );
    }
    #[test]
    fn the_pages_with_the_keys_are_those_of_the_providers() {
        let of = |p| key_page(p).split('/').nth(2).expect("a host");
        assert_eq!(Provider::ALL.map(of), ["console.runpod.io", "cloud.vast.ai", "lium.io"]);
    }
    #[test]
    fn the_price_limit_stays_in_its_range_and_warns() {
        let s = scene("off");
        let see = |cents| {
            let sheet = Sheet {
                price_cap: Usd::cents(cents),
                ..Sheet::open(&s, Provider::Lium)
            };
            let Some(SheetOption::Price { steps, lowest }) = SheetView::of(&sheet, &s).option else {
                panic!("a price")
            };
            (steps.less, steps.more, lowest.expect("offers").1)
        };
        assert_eq!(see(120), (Some(Usd::cents(115)), Some(Usd::cents(125)), Tone::Plain));
        assert_eq!(see(30), (None, Some(Usd::cents(35)), Tone::Amber));
        assert_eq!(see(298), (Some(Usd::cents(293)), Some(Usd::cents(300)), Tone::Plain));
        assert_eq!(see(300).1, None);
    }
}
