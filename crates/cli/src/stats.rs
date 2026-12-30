//! What was spent, on what, and how much of the spending limits is left. The numbers come from `icepick_model::stats`.
use crate::{Fail, Said, World, session::Session, show::table};
use icepick_model::{
    Ai, Period, StopReason, UsageStats, Usd,
    stats::{BreakdownRow, BudgetProgress, BudgetStatus, SessionRow},
};
use icepick_view::{
    Now,
    format::{clock, count, money, percent, plural},
};
use serde_json::{Value, json};

/// The JSON has more of them.
const SHOWN: usize = 10;

pub(crate) async fn stats(world: &World, period: Period) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    // Only then it is certain whether a GPU is on, which costs money too.
    let s = session.checked().await?;
    let now = session.now();
    let stats = UsageStats::compute(&s, period, now.at, (now.zone)(now.at));
    Ok(Said {
        text: text(&stats, s.settings.stop_at_budget, now),
        json: list(&stats, s.settings.stop_at_budget),
    })
}

fn text(s: &UsageStats, stops: bool, now: Now) -> String {
    let price = s
        .realized_usd_per_1m
        .map(|p| format!("Real cost: {} per 1M tokens, idle time included", money(p)));
    let tokens = format!("Tokens: {} written, {} read", count(s.total_written), count(s.total_read));
    let head = [
        format!(
            "{}: {} for {}, {}",
            s.period.label(),
            money(s.total_spent),
            clock(s.total_seconds),
            plural(s.session_count as u64, "session")
        ),
        tokens,
    ];
    let limits = [
        format!("Daily spending limit: {}", limit(s.daily_budget)),
        format!("Monthly spending limit: {}", limit(s.monthly_budget)),
    ];
    let any = s.daily_budget.is_some() || s.monthly_budget.is_some();
    let at = any.then(|| {
        let what = if stops {
            "the running GPU stops, and no new one starts"
        } else {
            "warnings only"
        };
        format!("At a limit: {what}")
    });
    let group = |title: &str, rows: &[BreakdownRow]| {
        let cells: Vec<_> = rows.iter().map(cells).collect();
        titled(title, &cells)
    };
    let recent: Vec<_> = s.recent.iter().take(SHOWN).map(|r| row(r, now)).collect();
    head.into_iter()
        .chain(price)
        .chain(limits)
        .chain(at)
        .chain(group("By GPU:", &s.by_gpu))
        .chain(group("By provider:", &s.by_provider))
        .chain(group("By model:", &s.by_model))
        .chain(titled("Recent sessions:", &recent))
        .collect::<Vec<_>>()
        .join("\n")
}
/// Nothing at all if there are no rows.
fn titled<const N: usize>(title: &str, rows: &[[String; N]]) -> Vec<String> {
    let title = (!rows.is_empty()).then(|| title.to_owned());
    let lines = table(rows).into_iter().map(|line| format!("  {line}"));
    title.into_iter().chain(lines).collect()
}
fn limit(budget: Option<BudgetProgress>) -> String {
    let Some(b) = budget else {
        return "off".into();
    };
    let rest = match b.status {
        BudgetStatus::Reached => "reached".into(),
        _ => format!("{} left", money(b.remaining)),
    };
    format!("{} of {} ({}), {rest}", money(b.spent), money(b.limit), percent(b.ratio))
}
fn per_1m(price: Option<Usd>) -> String {
    price.map(|p| format!("{}/1M", money(p))).unwrap_or_default()
}
fn cells(r: &BreakdownRow) -> [String; 7] {
    [
        r.ai.map_or(r.label.as_str(), |ai| ai.short()).into(),
        money(r.spent),
        format!("{:.0}%", r.share * 100.0),
        clock(r.seconds),
        plural(r.sessions as u64, "session"),
        format!("{} tokens", count(r.written)),
        per_1m(r.realized_usd_per_1m),
    ]
}
fn row(r: &SessionRow, now: Now) -> [String; 8] {
    let most = if r.at_most { "at most " } else { "" };
    let place = r.place.iter().map(|p| format!(", {p}")).collect::<String>();
    let why = if r.live {
        "On now"
    } else {
        r.reason.map_or("", StopReason::label)
    };
    [
        now.day(r.started),
        r.gpu.clone().unwrap_or_else(|| "Unknown GPU".into()),
        format!("{}{place}", r.provider),
        r.ai.map_or("Unknown model", Ai::short).into(),
        format!("{most}{}", money(r.spent)),
        clock(r.seconds),
        format!("{} tokens", count(r.written)),
        why.into(),
    ]
}

fn list(s: &UsageStats, stops: bool) -> Value {
    json!({
        "period": s.period.as_str(),
        "spent": s.total_spent.dollars(),
        "seconds": s.total_seconds,
        "sessions": s.session_count,
        "tokens_written": s.total_written,
        "tokens_read": s.total_read,
        "usd_per_million_tokens": per_million(s.realized_usd_per_1m),
        "daily_budget": s.daily_budget.map(budget),
        "monthly_budget": s.monthly_budget.map(budget),
        "stop_at_budget": stops,
        // The limit that keeps a GPU from starting now: daily or monthly.
        "blocked_by": s.budget_blocked().map(|hit| hit.name().to_lowercase()),
        "days": s.daily_bars.iter().map(|d| json!({
            "date": d.date.to_string(),
            "spent": d.spent.dollars(),
            "seconds": d.seconds,
            "sessions": d.sessions,
            "tokens_written": d.written,
        })).collect::<Vec<_>>(),
        "by_gpu": s.by_gpu.iter().map(|r| group(r, "gpu")).collect::<Vec<_>>(),
        "by_provider": s.by_provider.iter().map(|r| group(r, "provider")).collect::<Vec<_>>(),
        "by_model": s.by_model.iter().map(|r| group(r, "model")).collect::<Vec<_>>(),
        "recent": s.recent.iter().map(one).collect::<Vec<_>>(),
    })
}
/// Four digits: the cost of a million tokens can be some cents.
fn per_million(price: Option<Usd>) -> Option<f64> {
    price.map(|p| (p.dollars() * 10_000.0).round() / 10_000.0)
}
fn budget(b: BudgetProgress) -> Value {
    json!({
        "spent": b.spent.dollars(),
        "limit": b.limit.dollars(),
        "remaining": b.remaining.dollars(),
        "ratio": rounded(b.ratio),
        "status": match b.status {
            BudgetStatus::Ok => "ok",
            BudgetStatus::Warning => "warning",
            BudgetStatus::Reached => "reached",
        },
    })
}
fn rounded(part: f32) -> f64 {
    (f64::from(part) * 1_000.0).round() / 1_000.0
}
/// `what`: the field for the thing that the row is about. The ids are those of the other commands.
fn group(r: &BreakdownRow, what: &str) -> Value {
    let id = match (r.provider, what) {
        (Some(provider), _) => Some(provider.key()),
        (None, "model") => r.ai.map(Ai::id),
        _ => Some(r.label.as_str()),
    };
    json!({
        what: id.map(String::from),
        "name": r.label,
        "spent": r.spent.dollars(),
        "share": rounded(r.share),
        "seconds": r.seconds,
        "sessions": r.sessions,
        "tokens_written": r.written,
        "usd_per_million_tokens": per_million(r.realized_usd_per_1m),
    })
}
fn one(r: &SessionRow) -> Value {
    json!({
        "live": r.live,
        "started": r.started,
        "ended": r.ended,
        "provider": r.provider.key(),
        "gpu": r.gpu,
        "model": r.ai.map(Ai::id),
        "place": r.place,
        "spent": r.spent.dollars(),
        "at_most": r.at_most,
        "seconds": r.seconds,
        "tokens_written": r.written,
        "tokens_read": r.read,
        "usd_per_million_tokens": per_million(r.realized_usd_per_1m),
        "reason": r.reason,
    })
}
