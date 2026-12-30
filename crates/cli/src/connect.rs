//! Connect the account of the user at a provider.
use crate::{
    Code, Fail, Said, World,
    config::no_price_cap,
    session::{Session, TAKEN},
};
use icepick_model::{Backend, Check, Cloud, Command, EDITION, KeyReport, Provider, Secret, Snapshot, Usd};
use icepick_view::{
    Ask, SheetView, question,
    settings::{Sheet, Test},
};
use serde_json::json;
use std::time::Duration;

/// `misplaced`: the key stood on the command line, where other programs can read it.
pub(crate) async fn connect(
    world: &World,
    provider: Provider,
    max_price: Option<Usd>,
    cloud: Option<Cloud>,
    misplaced: bool,
) -> Result<Said, Fail> {
    if misplaced {
        let text = format!(
            "Don't pass keys on the command line where other programs can see them. Run \"{} connect {}\" and paste it when prompted.",
            EDITION.id,
            provider.key()
        );
        return Err(Fail::new(Code::WrongUse, text));
    }
    if cloud.is_some() && provider != Provider::RunPod {
        return Err(Fail::new(
            Code::WrongUse,
            format!("--cloud is only supported for runpod, not {}.", provider.key()),
        ));
    }
    if max_price.is_some() {
        no_price_cap(provider, "--cloud")?;
    }
    let key = world
        .terminal
        .secret(&format!("Paste your {provider} API key (input hidden): "))
        .await;
    let key = key.map_err(|e| Fail::new(Code::WrongUse, format!("No key: {e}.")))?;
    if key.is_empty() || key.expose().contains(char::is_whitespace) {
        return Err(Fail::new(Code::WrongUse, "Invalid key. Keys have no spaces."));
    }
    tokio::select! {
        said = save(world, provider, key, max_price, cloud) => said,
        () = world.terminal.interrupted() => Err(Fail::new(Code::Failed, format!("Interrupted. {provider} may not be connected."))),
    }
}
/// The same rule as in the window: the key stays as long as only it can stop a GPU.
pub(crate) async fn disconnect(world: &World, provider: Provider, yes: bool) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.checked().await?;
    let Some(ask) = question(Ask::Remove(provider), &s, session.now()) else {
        return Err(Fail::at(&s, format!("{provider} is not connected.")));
    };
    if ask.yes.is_none() {
        return Err(Fail::at(&s, format!("{}. {}", ask.title, ask.text)));
    }
    session.confirm(&ask, yes).await?;
    session.remote.send(Command::RemoveProvider(provider));
    let gone = |s: &Snapshot| s.accounts.iter().all(|a| a.provider != provider);
    if session.until(TAKEN, gone).await.is_err() {
        // For example because a GPU was found there in the meantime.
        let text = format!("{provider} is still connected. {}.", session.last_log_line());
        return Err(Fail::at(&session.snapshot(), text));
    }
    Ok(Said {
        text: format!("{provider} disconnected and key removed."),
        json: json!({ "provider": provider.key(), "connected": false }),
    })
}
async fn save(
    world: &World,
    provider: Provider,
    key: Secret,
    max_price: Option<Usd>,
    cloud: Option<Cloud>,
) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let report = session.remote.test_key(provider, key.clone()).await;
    let s = session.snapshot();
    let mut settings = s.settings.provider(provider);
    if let Some(cap) = max_price {
        settings.price_cap = cap;
    }
    if let Some(tier) = cloud {
        settings.cloud = tier;
    }
    let sheet = Sheet {
        typed: true,
        test: Test::Done(report.clone()),
        price_cap: settings.price_cap,
        cloud: settings.cloud,
        ..Sheet::open(&s, provider)
    };
    let text = format!("{}.", SheetView::of(&sheet, &s).said().trim_end_matches('.'));
    let KeyReport::Works { balance, free_5090, .. } = report else {
        return Err(Fail::new(Code::Failed, text));
    };
    let (tail, seen) = (key.tail(), s.log.len());
    session.remote.send(Command::SaveProvider {
        provider,
        key: Some(key),
        settings: settings.clone(),
    });
    // The engine asks the provider again. Until it has the answer, the key is on the disk, or the log says why not.
    let saved = session
        .until(Duration::from_secs(25), |s| {
            let account = s.accounts.iter().find(|a| a.provider == provider && a.key_tail == tail);
            account.is_some_and(|a| {
                !matches!(a.check, Check::Never | Check::Asking) && a.price_cap == settings.price_cap && a.cloud == settings.cloud
            })
        })
        .await;
    let log = session.snapshot().log.clone();
    log.iter()
        .skip(seen)
        .for_each(|line| world.terminal.news(&format!("{}.", line.text)));
    if saved.is_err() {
        return Err(Fail::new(
            Code::Failed,
            format!("{provider} is not connected. {}.", session.last_log_line()),
        ));
    }
    let cloud_str = (provider == Provider::RunPod).then_some(match settings.cloud {
        Cloud::Secure => "secure",
        Cloud::Community => "community",
    });
    let cap_usd = (provider != Provider::RunPod).then_some(settings.price_cap.dollars());
    Ok(Said {
        text: format!("{text} Run \"{} offers\" to see available GPUs.", EDITION.id),
        json: json!({
            "provider": provider.key(),
            "balance": balance.dollars(),
            "free_rtx_5090": free_5090,
            "max_price_per_hour": cap_usd,
            "cloud": cloud_str,
        }),
    })
}
