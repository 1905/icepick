//! RunPod, REST v2: <https://docs.runpod.io/api-reference-v2/overview>. It rents a card in one of two clouds and chooses the
//! machine itself, so offers have no place and no line speed.
use crate::{
    MIN_CUDA, SSH_PORT, boot_id, find_rented,
    http::{Failure, Http, RENT_TIMEOUT},
    in_address, names, pod_name, time,
};
use async_trait::async_trait;
use chrono::SecondsFormat;
use futures::future::{try_join, try_join_all};
use icepick_model::{
    Ai, Cloud, Error, Offer, OfferId, Place, Provider, Result, Usd,
    ports::{Order, Plan, Pod, ProviderApi},
};
use reqwest::Method;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Billed beside the card while the pod runs: <https://docs.runpod.io/pods/pricing>.
const DISK_PER_GB_MONTH: f64 = 0.10;
const HOURS_PER_MONTH: f64 = 730.0;
/// Minimum host RAM queried in the catalog so cheaper 24-31 GB hosts stay visible.
const CATALOG_MIN_RAM_GB: u32 = 16;
const MUSE_MIN_RAM_GB: u32 = 16;
const QWEN_MIN_RAM_GB: u32 = 24;
const QWEN_PREFERRED_RAM_GB: u32 = 48;
/// At 1000 pods a page. An answer that never ends must not look like a full list.
const MAX_PAGES: usize = 20;

pub struct RunPod(pub Http);

#[derive(Deserialize)]
struct Catalog {
    gpus: Vec<Card>,
}
#[derive(Deserialize)]
struct Card {
    id: String,
    manufacturer: String,
    memory: f64,
    price: Prices,
    /// `NONE` or missing: all are rented.
    availability: Option<String>,
}
#[derive(Deserialize)]
struct Prices {
    secure: Option<f64>,
    community: Option<f64>,
}
impl Card {
    fn offer(&self, cloud: Cloud) -> Option<Offer> {
        let price = match cloud {
            Cloud::Secure => self.price.secure,
            Cloud::Community => self.price.community,
        };
        let price = price.filter(|p| *p > 0.0)?;
        let free = matches!(self.availability.as_deref(), Some("LOW" | "MEDIUM" | "HIGH"));
        (free && self.manufacturer == "NVIDIA").then(|| Offer {
            id: OfferId::runpod(cloud, &self.id),
            gpu: names::gpu(&self.id, self.memory * 1024.0),
            place: Place::default(),
            price: with_disk(price, Plan::DISK_GB),
            // "No fees for data ingress or egress."
            traffic_per_gb: Usd::ZERO,
            net_mbps: None,
            reliability: None,
            interruptible: false,
            host_ram_gb: None,
        })
    }
}
fn with_disk(price: f64, disk_gb: u32) -> Usd {
    Usd::from_dollars(price + f64::from(disk_gb) * DISK_PER_GB_MONTH / HOURS_PER_MONTH)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Page {
    pods: Vec<RawPod>,
    #[serde(default)]
    pagination: Pagination,
}
#[derive(Default, Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Pagination {
    has_next_page: bool,
    next_cursor: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPod {
    id: String,
    name: String,
    status: String,
    cost: Option<f64>,
    disk: Option<u32>,
    created_at: Option<String>,
    gpu: Option<CardId>,
    runtime: Option<Runtime>,
}
#[derive(Deserialize)]
struct CardId {
    id: String,
}
#[derive(Deserialize)]
struct Runtime {
    #[serde(default)]
    ports: Vec<Port>,
}
#[derive(Deserialize)]
struct Port {
    private: Option<u16>,
    public: Option<u16>,
    ip: Option<String>,
}
impl RawPod {
    /// `None`: not ours, or gone.
    fn pod(self) -> Option<Pod> {
        if self.status == "TERMINATED" {
            return None;
        }
        let ports = self.runtime.into_iter().flat_map(|r| r.ports);
        let ssh = ports
            .filter(|p| p.private == Some(SSH_PORT))
            .find_map(|p| Some((p.ip?, p.public?)));
        Some(Pod {
            boot_id: boot_id(&self.name)?.into(),
            id: self.id,
            running: self.status == "RUNNING",
            ssh,
            price: self
                .cost
                .filter(|cost| *cost > 0.0)
                .map(|cost| with_disk(cost, self.disk.unwrap_or(Plan::DISK_GB)))
                .unwrap_or_default(),
            created: time(self.created_at.as_deref()),
            gpu_name: self.gpu.map(|g| names::short(&g.id)).unwrap_or_default(),
            deleting: false,
        })
    }
}

impl RunPod {
    async fn cards(&self, cloud: Cloud) -> Result<Vec<Offer>, Failure> {
        let call = self.0.call(Method::GET, "/catalog/gpus").query(&[
            ("include", "AVAILABILITY"),
            ("product", "POD"),
            ("cloud", cloud_name(cloud)),
            ("count", "1"),
            ("minCudaVersion", &MIN_CUDA.to_string()),
            ("minRamPerGpu", &CATALOG_MIN_RAM_GB.to_string()),
        ]);
        let catalog: Catalog = self.0.ask(call).await?;
        Ok(catalog.gpus.iter().filter_map(|card| card.offer(cloud)).collect())
    }
    async fn list(&self) -> Result<Vec<RawPod>> {
        let mut pods = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let query: Vec<_> = cursor.iter().map(|c| ("cursor", c)).collect();
            let call = self.0.call(Method::GET, "/pods").query(&query);
            let page: Page = self.0.ask(call).await?;
            pods.extend(page.pods);
            if !page.pagination.has_next_page {
                return Ok(pods);
            }
            cursor = page.pagination.next_cursor;
        }
        Err(Error::Silent("the list of pods at RunPod does not end".into()))
    }
    async fn details(&self, id: &str) -> Result<Option<RawPod>> {
        let path = format!("/pods/{}", in_address(id)?);
        Ok(self.0.find(self.0.call(Method::GET, &path)).await?)
    }
}

fn cloud_name(cloud: Cloud) -> &'static str {
    match cloud {
        Cloud::Secure => "SECURE",
        Cloud::Community => "COMMUNITY",
    }
}

fn request(order: &Order, plan: &Plan, name: &str, min_ram_gb: u32) -> Result<Value> {
    let (cloud, card) = order.offer.id.runpod_card().ok_or(Error::Gone)?;
    let env: BTreeMap<_, _> = plan.env.iter().map(|(k, v)| (k, v)).collect();
    let ports: Vec<String> = plan.ports.iter().map(|p| format!("{p}/tcp")).collect();
    Ok(json!({
        "name": name,
        "cloud": cloud_name(cloud),
        "gpu": {"id": card, "count": 1, "minCudaVersion": MIN_CUDA.to_string(), "minRamPerGpu": min_ram_gb},
        "image": plan.image,
        "entrypoint": plan.entrypoint,
        "cmd": plan.command,
        "env": env,
        "ports": ports,
        "disk": plan.disk_gb,
        // The machine deletes the pod itself. If it cannot, this at least ends the cost: a stopped pod has no volume to pay.
        "stopAt": order.ends.to_rfc3339_opts(SecondsFormat::Secs, true),
    }))
}

/// "All rented" has no code of its own, only words. With 5xx they count only if they say exactly that, because such an answer
/// otherwise proves nothing.
fn sold_out(failure: &Failure) -> bool {
    if failure.status == 402 {
        return false;
    }
    let text = failure.text.to_lowercase();
    let says = |words: &[&str]| words.iter().any(|w| text.contains(w));
    says(&["no instances", "no longer any instances"])
        || (400..500).contains(&failure.status)
            && says(&[
                "capacity",
                "out of stock",
                "not enough free",
                "does not have the resources",
                "insufficient hosts",
                "insufficient capacity",
                "insufficient resources",
            ])
}

#[async_trait]
impl ProviderApi for RunPod {
    fn provider(&self) -> Provider {
        Provider::RunPod
    }
    async fn balance(&self) -> Result<Usd> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Balance {
            balance_amount: f64,
        }
        let balance: Balance = self.0.ask(self.0.call(Method::GET, "/billing/balance")).await?;
        Ok(Usd::from_dollars(balance.balance_amount))
    }
    async fn offers(&self) -> Result<Vec<Offer>> {
        let (mut offers, community) = try_join(self.cards(Cloud::Secure), self.cards(Cloud::Community)).await?;
        offers.extend(community);
        Ok(offers)
    }
    async fn rent(&self, order: &Order, plan: &Plan) -> Result<Pod> {
        let name = pod_name(&order.boot_id)?;
        let ram_tiers: &[u32] = match order.ai {
            Ai::Muse => &[MUSE_MIN_RAM_GB],
            Ai::Qwen => &[QWEN_PREFERRED_RAM_GB, QWEN_MIN_RAM_GB],
        };
        for (attempt, &min_ram_gb) in ram_tiers.iter().enumerate() {
            let body = request(order, plan, &name, min_ram_gb)?;
            let idempotency = if attempt == 0 {
                name.clone()
            } else {
                format!("{name}-ram{min_ram_gb}")
            };
            let call = self
                .0
                .call(Method::POST, "/pods")
                .timeout(RENT_TIMEOUT)
                .header("Idempotency-Key", &idempotency)
                .json(&body);
            match self.0.once::<RawPod>(call, &plan.env).await {
                Ok(pod) => {
                    let id = pod.id.clone();
                    return pod
                        .pod()
                        .ok_or_else(|| Error::MaybeRented(format!("RunPod did not take the name for the pod {id}")));
                }
                Err(f) if sold_out(&f) && attempt + 1 < ram_tiers.len() => continue,
                Err(f) if sold_out(&f) => return Err(Error::Gone),
                Err(f) if f.unclear() => return find_rented(self, &self.0.pace.look, &order.boot_id, f).await,
                Err(f) if f.status == 403 => {
                    return Err(Error::Other(
                        "RunPod does not let this key rent this GPU. Check that the key may create pods.".into(),
                    ));
                }
                Err(f) => return Err(f.into()),
            }
        }
        Err(Error::Gone)
    }
    async fn pods(&self) -> Result<Vec<Pod>> {
        let ours = self.list().await?.into_iter().filter(|p| boot_id(&p.name).is_some());
        // The list leaves out the ports. What it names stays in our answer even if the details are missing.
        let full = ours.map(|listed| async move { Ok::<_, Error>(self.details(&listed.id).await?.unwrap_or(listed)) });
        Ok(try_join_all(full).await?.into_iter().filter_map(RawPod::pod).collect())
    }
    async fn delete(&self, pod: &str, boot_id: &str) -> Result<()> {
        let name = pod_name(boot_id)?;
        match self.details(pod).await? {
            None => return Ok(()),
            Some(found) if found.name != name => return Err(Error::NotOurs),
            Some(_) => {}
        }
        let _: Option<Value> = self.0.find(self.0.call(Method::DELETE, &format!("/pods/{pod}"))).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
