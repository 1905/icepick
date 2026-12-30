//! The commands that only look.
use crate::{Code, Fail, Said, World, args::offer_id, config::cloud_name, report, session::Session};
use icepick_control::{Trouble, connect};
use icepick_model::{Check, EDITION, Filter, GpuPreference, Offer, Provider, Snapshot, market};
use icepick_view::{
    Choice, MarketView,
    format::{context_short, money},
    market::OfferView,
    settings::{GeneralView, LogView, Payment},
};
use serde_json::json;

pub(crate) async fn status(world: &World) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let known = session.checked().await?;
    Ok(report::status(&known, session.now()))
}

pub(crate) async fn providers(world: &World) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let _ = session.checked().await?;
    let s = session.accounts().await;
    const ORDER: [Provider; 3] = [Provider::Lium, Provider::Vast, Provider::RunPod];

    let mut rows = Vec::with_capacity(ORDER.len());
    let mut items = Vec::with_capacity(ORDER.len());
    for p in ORDER {
        let account = s.accounts.iter().find(|a| a.provider == p);
        let prefs = s.settings.provider(p);
        let payments = Payment::for_provider(p);
        let kyc_required = payments.contains(&Payment::CryptoKyc);
        let (status_text, status_json) = match account {
            None => ("not connected", "not_connected"),
            Some(a) => match &a.check {
                Check::Works { .. } | Check::Never => ("connected", "connected"),
                Check::Asking => ("connected (checking)", "checking"),
                Check::Refused => ("connected (key rejected)", "key_rejected"),
                Check::Silent(_) => ("connected (no response)", "no_response"),
            },
        };
        let balance = account.and_then(|a| a.check.balance());
        let balance_text = balance.map_or_else(|| "-".into(), money);
        let cap = account.map_or(prefs.price_cap, |a| a.price_cap);
        let cloud = account.map_or(prefs.cloud, |a| a.cloud);
        let limit_text = if p == Provider::RunPod {
            format!("cloud: {}", cloud_name(cloud))
        } else {
            format!("max {}/hr", money(cap))
        };
        let payment_text = if kyc_required {
            "Card, Crypto/USDT (KYC required)"
        } else {
            "Card, Crypto/USDT"
        };
        rows.push([
            p.key().to_owned(),
            status_text.to_owned(),
            balance_text,
            limit_text,
            payment_text.to_owned(),
        ]);
        items.push(json!({
            "provider": p.key(),
            "name": p.name(),
            "connected": account.is_some(),
            "status": status_json,
            "balance": balance.map(|b| b.dollars()),
            "max_price_per_hour": (p != Provider::RunPod).then_some(cap.dollars()),
            "cloud": (p == Provider::RunPod).then_some(cloud_name(cloud)),
            "payments": ["Card", "Crypto/USDT"],
            "kyc_required": kyc_required,
        }));
    }
    Ok(Said {
        text: table(&rows).join("\n"),
        json: json!({ "providers": items }),
    })
}

pub(crate) async fn offers(world: &World, gpu: Option<GpuPreference>) -> Result<Said, Fail> {
    offers_in(&Session::open(world).await?, gpu).await
}
pub(crate) async fn offers_in(session: &Session, gpu: Option<GpuPreference>) -> Result<Said, Fail> {
    let mut s = session.market().await;
    if s.accounts.is_empty() {
        return Err(Fail::new(Code::Failed, no_provider()));
    }
    if let Some(gpu) = gpu {
        std::sync::Arc::make_mut(&mut s).settings.gpu = gpu;
    }
    let filter = Filter {
        gpu: s.settings.gpu,
        ..Filter::default()
    };
    let choice = Choice {
        filter: filter.clone(),
        pick: None,
    };
    let rows = market::rows(&s.market.offers, &s.accounts, &filter, s.settings.ai);
    let view = MarketView::of(&s, &choice);
    Ok(Said {
        text: offer_table(&s, &rows, &view),
        json: offer_list(&s, &rows, &view),
    })
}
pub(crate) fn no_provider() -> String {
    format!("Connect a provider first: {} connect lium (or vast, runpod)", EDITION.id)
}

fn gpu_cell(offer: &Offer) -> String {
    match offer.host_ram_gb {
        Some(ram) => format!("{} ({} GB, {ram} GB RAM)", offer.gpu.name, offer.gpu.vram_gb),
        None => format!("{} ({} GB)", offer.gpu.name, offer.gpu.vram_gb),
    }
}
fn fit_cell(offer: &Offer, s: &Snapshot) -> String {
    let ai = s.settings.ai;
    let mut parts = Vec::with_capacity(3);
    if let Some(quant) = ai.quant_short(&offer.gpu) {
        parts.push(quant.to_owned());
    }
    parts.push(context_short(ai.context_for_gpu(&offer.gpu, s.settings.context)));
    if let Some(per_m) = offer.usd_per_million_tokens(ai) {
        parts.push(format!("~{}/1M", money(per_m)));
    }
    parts.join(" · ")
}
fn offer_table(s: &Snapshot, market_rows: &[market::Row], view: &MarketView) -> String {
    let row = |(r, o): (&market::Row, &OfferView)| {
        let marks = [o.best.map(String::from), o.fee.clone()]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let start = if o.start_line.is_empty() {
            o.start.clone()
        } else {
            format!("{}, {}", o.start, o.start_line)
        };
        let provider_note = if r.blocked.is_none() {
            o.provider.name().to_owned()
        } else {
            o.line.to_string()
        };
        [
            format!("{} per hour", money(r.offer.price)),
            gpu_cell(&r.offer),
            fit_cell(&r.offer, s),
            start,
            o.title.clone(),
            provider_note,
            offer_id(&o.id),
            marks.join(", "),
        ]
    };
    let rows: Vec<_> = market_rows.iter().zip(&view.offers).map(row).collect();
    let news = view.news.as_ref().map(|(text, _)| text.to_string());
    let head = [view.count.clone()].into_iter().chain(news).collect::<Vec<_>>().join(". ");
    let empty = Some(view.empty.clone()).filter(|e| !e.is_empty());
    [head]
        .into_iter()
        .chain(empty)
        .chain(table(&rows))
        .collect::<Vec<_>>()
        .join("\n")
}
pub(crate) fn table<const N: usize>(rows: &[[String; N]]) -> Vec<String> {
    let width = |column: usize| rows.iter().map(|row| row[column].chars().count()).max().unwrap_or(0);
    let widths: [usize; N] = std::array::from_fn(width);
    let line = |row: &[String; N]| {
        let cells = row.iter().zip(widths).map(|(cell, width)| format!("{cell:<width$}"));
        cells.collect::<Vec<_>>().join("  ").trim_end().to_owned()
    };
    rows.iter().map(line).collect()
}
fn offer_list(s: &Snapshot, rows: &[market::Row], view: &MarketView) -> serde_json::Value {
    let ai = s.settings.ai;
    let offer = |(row, view): (&market::Row, &OfferView)| {
        let context = ai.context_for_gpu(&row.offer.gpu, s.settings.context);
        let usd_per_m = row
            .offer
            .usd_per_million_tokens(ai)
            .map(|u| (u.dollars() * 10_000.0).round() / 10_000.0);
        json!({
            "id": offer_id(&row.offer.id),
            "best": row.best,
            "gpu": row.offer.gpu.name,
            "vram_gb": row.offer.gpu.vram_gb,
            "host_ram_gb": row.offer.host_ram_gb,
            "quant": ai.quant_full(&row.offer.gpu),
            "context": context,
            "expected_tok_s": ai.expected_tok_s(&row.offer.gpu),
            "usd_per_million_tokens": usd_per_m,
            "provider": row.offer.provider().key(),
            "place": row.offer.place.label,
            "price_per_hour": row.offer.price.dollars(),
            "download_fee": row.offer.has_download_fee(ai).then(|| row.offer.download_cost(ai).dollars()),
            "start_seconds": row.start_s,
            "reliability": row.offer.reliability.map(|percent| (f64::from(percent) * 10.0).round() / 10.0),
            "can_start": view.active,
            "note": view.line.to_string(),
        })
    };
    json!({
        "offers": rows.iter().zip(&view.offers).map(offer).collect::<Vec<_>>(),
        "news": view.news.as_ref().map(|(text, _)| text.to_string()),
    })
}

/// The log is in the program that owns the session. Without one there is nothing to read, so none is started.
/// `--path` prints log locations directly from user directories and works even when Icepick isn't running.
pub(crate) async fn log(world: &World, path: bool, tail: Option<usize>) -> Result<Said, Fail> {
    if path {
        let dir = &world.dirs.state;
        let file = dir.join("icepick.log");
        return Ok(Said {
            text: format!("Log file: {}\nLog directory: {}", file.display(), dir.display()),
            json: json!({
                "file": file.to_string_lossy().into_owned(),
                "directory": dir.to_string_lossy().into_owned(),
            }),
        });
    }
    let session = match connect(&world.socket).await {
        Ok(_) => Session::open(world).await?,
        Err(Trouble::NotRunning) => {
            return Ok(Said {
                text: "Icepick isn't running, so there's no log.".into(),
                json: json!({ "pod": null, "lines": [] }),
            });
        }
        Err(e) => return Err(Fail::new(Code::Failed, e.to_string())),
    };
    let s = session.snapshot();
    let view = LogView::of(&s, session.now());
    let pod = s.phase.rental().map(|r| r.pod.clone()).filter(|pod| !pod.is_empty());
    let head = pod.iter().map(|pod| format!("Pod {pod}"));
    let start = tail.map_or(0, |n| s.log.len().saturating_sub(n));
    let lines = &view.lines[start..];
    let json_lines = &s.log[start..];
    let empty = [view.empty]
        .into_iter()
        .filter(|e| !e.is_empty() && lines.is_empty())
        .map(String::from);
    Ok(Said {
        text: head.chain(empty).chain(lines.iter().cloned()).collect::<Vec<_>>().join("\n"),
        json: json!({ "pod": pod, "lines": json_lines }),
    })
}

pub(crate) async fn key(world: &World, show: bool) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.snapshot();
    if !show {
        return Ok(Said {
            text: format!(
                "{}. Run \"{} key --show\" for the full key.",
                GeneralView::of(&s, None).key.shown,
                EDITION.id
            ),
            json: json!({ "ends_with": s.icepick_key_tail }),
        });
    }
    let key = session.key().await?;
    Ok(Said {
        text: key.expose().into(),
        json: json!({ "key": key.expose() }),
    })
}
