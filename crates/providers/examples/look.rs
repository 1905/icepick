//! Shows what a provider has now and how much money is in the account. It only reads.
//!
//! `LIUM_API_KEY=… cargo run -p icepick-providers --example look -- lium` (or `runpod`, `vast`).
//! Without a key Vast and Lium still list their offers.
use icepick_model::{Offer, Provider, Result, Secret, ports::Providers};
use icepick_providers::Cloud;
use std::collections::BTreeMap;

#[tokio::main]
async fn main() -> Result<(), String> {
    let wanted = std::env::args().nth(1).unwrap_or_default();
    let provider = Provider::ALL.into_iter().find(|p| p.key() == wanted);
    let provider = provider.ok_or("which one: runpod, vast or lium?")?;
    let variable = format!("{}_API_KEY", provider.key().to_uppercase());
    let key = Secret::new(std::env::var(&variable).unwrap_or_default());
    let api = Cloud::new().open(provider, &key);
    if key.is_empty() {
        println!("{provider}: no key in {variable}, so no balance and no pods");
    } else {
        match api.balance().await {
            Ok(balance) => println!("{provider}: {balance} in the account"),
            Err(e) => println!("{provider}: no balance, {e}"),
        }
        match api.pods().await {
            Ok(pods) => println!("{} pods of Icepick", pods.len()),
            Err(e) => println!("no list of pods, {e}"),
        }
    }
    let mut offers = api.offers().await.map_err(|e| e.to_string())?;
    offers.sort_by_key(|o| o.price);
    let mut cards: BTreeMap<&str, usize> = BTreeMap::new();
    for offer in &offers {
        *cards.entry(&offer.gpu.name).or_default() += 1;
    }
    println!("{} offers: {cards:?}", offers.len());
    offers.iter().filter(|o| o.gpu.runs()).for_each(show);
    Ok(())
}

fn show(offer: &Offer) {
    let place = if offer.place.label.is_empty() {
        "place unknown"
    } else {
        &offer.place.label
    };
    let speed = offer.net_mbps.map_or("–".into(), |mbps| format!("{mbps} Mbit/s"));
    let reliability = offer.reliability.map_or("–".into(), |pct| format!("{pct:.1} %"));
    let ram = offer.host_ram_gb.map_or("–".into(), |gb| format!("{gb} GB RAM"));
    let kind = if offer.interruptible { "can be taken back" } else { "" };
    let (price, download, id) = (offer.price, offer.download_cost(icepick_model::Ai::Qwen), &offer.id.reference);
    println!(
        "  {price}/h  {download} per start  {:<18} {:>2} GB  {ram:>10}  {place:<24} {speed:>12} {reliability:>8}  {id}  {kind}",
        offer.gpu.name, offer.gpu.vram_gb
    );
}
