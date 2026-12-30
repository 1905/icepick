//! Vast: <https://docs.vast.ai/api-reference/introduction>. Every offer is one machine, some at two prices:
//! fixed, or as a bid that a higher one can end.
use crate::{
    MIN_CUDA, MIN_MBPS, SSH_PORT, boot_id, find_rented,
    http::{Failure, Http, RENT_TIMEOUT},
    in_address, names, places, pod_name, port,
};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures::future::try_join_all;
use icepick_model::{
    Error, Offer, OfferId, Provider, Result, Usd,
    ports::{Order, Plan, Pod, ProviderApi},
};
use reqwest::Method;
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// At 25 instances a page. An answer that never ends must not look like a full list.
const MAX_PAGES: usize = 40;
/// MiB. The smallest cards that we run on have 24 GB. They report 24,467 or more, and 23,028 with ECC memory on. All 20 GB cards
/// lie below.
const MIN_GPU_RAM_MIB: u32 = 22_500;
/// Marks the reference of an offer that is rented with a bid.
const BID: &str = "/bid";

pub struct Vast(pub Http);

#[derive(Deserialize)]
struct Asks {
    offers: Vec<Value>,
}
#[derive(Deserialize)]
struct Ask {
    id: i64,
    gpu_name: String,
    /// MiB.
    gpu_ram: f64,
    /// RAM of the whole machine in MiB. An instance gets the part that its cards are of all cards there:
    /// <https://docs.vast.ai/guides/instances/docker-environment>.
    cpu_ram: Option<f64>,
    gpu_frac: Option<f64>,
    /// Of the card alone. For a bid it is the lowest one that wins now.
    dph_base: f64,
    /// With the disk that we ask for.
    dph_total: f64,
    inet_down: Option<f64>,
    /// Dollars for each GB that the machine receives, on top of the price.
    inet_down_cost: Option<f64>,
    geolocation: Option<String>,
    reliability2: Option<f64>,
}
impl Ask {
    fn host_ram_gb(&self) -> Option<u32> {
        let mib = self.cpu_ram.filter(|mib| mib.is_finite() && *mib >= 0.0)?;
        let part = self.gpu_frac.filter(|part| *part > 0.0 && *part <= 1.0).unwrap_or(1.0);
        Some((mib * part / 1024.0).round() as u32)
    }
    fn offer(&self, bid: bool) -> Offer {
        let place = self.geolocation.as_deref().unwrap_or_default();
        let (region, country) = place.rsplit_once(',').unwrap_or(("", place));
        Offer {
            id: OfferId {
                provider: Provider::Vast,
                reference: format!("{}{}", self.id, if bid { BID } else { "" }),
            },
            gpu: names::gpu(&self.gpu_name, self.gpu_ram),
            place: places::place(region, country),
            price: Usd::from_dollars(self.dph_total),
            traffic_per_gb: Usd::from_dollars(self.inet_down_cost.unwrap_or_default()),
            net_mbps: self.inet_down.map(|mbps| mbps.round() as u32),
            reliability: self.reliability2.map(|r| (r * 100.0) as f32),
            interruptible: bid,
            host_ram_gb: self.host_ram_gb(),
        }
    }
}

#[derive(Deserialize)]
struct Page {
    instances: Vec<Instance>,
    next_token: Option<String>,
}
/// Most fields are null while the machine starts.
#[derive(Deserialize)]
struct Instance {
    id: i64,
    label: Option<String>,
    actual_status: Option<String>,
    dph_total: Option<f64>,
    gpu_name: Option<String>,
    gpu_ram: Option<f64>,
    public_ipaddr: Option<String>,
    #[serde(default)]
    ports: Value,
    start_date: Option<f64>,
}
impl Instance {
    fn boot_id(&self) -> Option<&str> {
        boot_id(self.label.as_deref()?)
    }
    fn ssh(&self) -> Option<(String, u16)> {
        let host = self.public_ipaddr.as_deref().map(str::trim).filter(|ip| !ip.is_empty())?;
        Some((host.to_owned(), port(&self.ports[format!("{SSH_PORT}/tcp")][0]["HostPort"])?))
    }
    fn pod(&self) -> Option<Pod> {
        let start = self.start_date.and_then(|s| DateTime::from_timestamp(s as i64, 0));
        Some(Pod {
            id: self.id.to_string(),
            boot_id: self.boot_id()?.into(),
            running: self.actual_status.as_deref() == Some("running"),
            ssh: self.ssh(),
            price: Usd::from_dollars(self.dph_total.unwrap_or_default()),
            created: start.unwrap_or_else(Utc::now),
            gpu_name: names::gpu(self.gpu_name.as_deref().unwrap_or_default(), self.gpu_ram.unwrap_or_default()).name,
            deleting: false,
        })
    }
}

/// Which machines can run our image. `verified` (by Vast) and 98 % reliability keep out the ones that often fail.
fn search(bid: bool) -> Value {
    json!({
        "type": if bid { "bid" } else { "on-demand" },
        "rentable": {"eq": true},
        "rented": {"eq": false},
        "verified": {"eq": true},
        "num_gpus": {"eq": 1},
        "gpu_arch": {"eq": "nvidia"},
        "cpu_arch": {"eq": "amd64"},
        "cuda_max_good": {"gte": MIN_CUDA},
        "reliability2": {"gte": 0.98},
        "inet_down": {"gte": MIN_MBPS},
        "direct_port_count": {"gte": 2},
        "disk_space": {"gte": Plan::DISK_GB},
        // The price counts this much disk.
        "allocated_storage": Plan::DISK_GB,
        "order": [["dph_total", "asc"]],
        "limit": 2000,
    })
}

impl Vast {
    async fn asks(&self, search: &Value) -> Result<Vec<Ask>, Failure> {
        let found: Asks = self.0.ask(self.0.call(Method::POST, "/api/v0/bundles/").json(search)).await?;
        // One strange offer must not hide the others.
        Ok(found.offers.into_iter().filter_map(|o| Ask::deserialize(o).ok()).collect())
    }
    /// The offer as it is now. `None`: it is rented, withdrawn or dearer than what the user saw.
    async fn still_there(&self, id: i64, bid: bool, offer: &Offer) -> Result<Option<Ask>, Failure> {
        let mut only = search(bid);
        only["ask_contract_id"] = json!({"eq": id});
        let as_seen = |ask: &Ask| {
            let now = ask.offer(bid);
            ask.id == id && now.price <= offer.price + Usd::cents(1) && now.traffic_per_gb <= offer.traffic_per_gb
        };
        Ok(self.asks(&only).await?.into_iter().find(as_seen))
    }
    async fn instances(&self) -> Result<Vec<Instance>> {
        let mut all = Vec::new();
        let mut next: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let query: Vec<_> = next.iter().map(|token| ("after_token", token)).collect();
            let page: Page = self
                .0
                .ask(self.0.call(Method::GET, "/api/v1/instances/").query(&query))
                .await?;
            all.extend(page.instances);
            next = page.next_token.filter(|token| !token.is_empty());
            if next.is_none() {
                return Ok(all);
            }
        }
        Err(Error::Silent("the list of pods at Vast does not end".into()))
    }
}

fn request(plan: &Plan, name: &str, bid: Option<f64>) -> Value {
    let mut env: Map<String, Value> = plan.env.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    // Vast takes ports as options of Docker among the variables.
    env.extend(plan.ports.iter().map(|p| (format!("-p {p}:{p}"), json!("1"))));
    let args: Vec<&String> = plan.entrypoint.iter().chain(&plan.command).collect();
    let mut body = json!({
        "client_id": "me",
        "label": name,
        "image": plan.image,
        "disk": plan.disk_gb,
        "env": env,
        // The container runs only this command. With `ssh` Vast would first install its own SSH server, and its process
        // would keep our links in its environment.
        "runtype": "args",
        "args": args,
        // Without a free machine: no contract that waits and costs disk.
        "cancel_unavail": true,
    });
    if let Some(bid) = bid {
        body["price"] = json!(bid);
    }
    body
}

/// What a clear no to a rent request means.
fn refusal(failure: Failure) -> Error {
    let text = failure.text.to_lowercase();
    match (failure.status, failure.code.as_str()) {
        (_, "insufficient_credit") => Error::NoMoney,
        (404 | 410, _) | (_, "no_such_ask" | "invalid_price") => Error::Gone,
        _ if ["no_such_ask", "not available", "no longer available"]
            .iter()
            .any(|w| text.contains(w)) =>
        {
            Error::Gone
        }
        // Not about the key: a host can only rent its own machines.
        (403, "invalid_args") => Error::Other(failure.text),
        _ => failure.into(),
    }
}

#[async_trait]
impl ProviderApi for Vast {
    fn provider(&self) -> Provider {
        Provider::Vast
    }
    async fn balance(&self) -> Result<Usd> {
        #[derive(Deserialize)]
        struct User {
            credit: f64,
            /// Below zero: debts.
            balance: Option<f64>,
        }
        let user: User = self.0.ask(self.0.call(Method::GET, "/api/v0/users/current/")).await?;
        Ok(Usd::from_dollars(user.credit + user.balance.unwrap_or_default().min(0.0)))
    }
    async fn offers(&self) -> Result<Vec<Offer>> {
        // Vast leaves out what is too small, the list of cards in `model` the rest. With a key Vast sends all of them, 367 on
        // 27 December 2026. Without one it sends the 64 cheapest and does not say so.
        let lists = [false, true].map(|bid| async move {
            let mut search = search(bid);
            search["gpu_ram"] = json!({"gte": MIN_GPU_RAM_MIB});
            let asks = self.asks(&search).await?;
            Ok::<Vec<Offer>, Failure>(
                asks.iter()
                    .map(|ask| ask.offer(bid))
                    .filter(|offer| offer.gpu.runs())
                    .collect(),
            )
        });
        Ok(try_join_all(lists).await?.concat())
    }
    async fn rent(&self, order: &Order, plan: &Plan) -> Result<Pod> {
        let name = pod_name(&order.boot_id)?;
        let reference = &order.offer.id.reference;
        let id = reference.strip_suffix(BID).unwrap_or(reference);
        let (id, bid) = (id.parse().map_err(|_| Error::Gone)?, reference.ends_with(BID));
        let ask = self.still_there(id, bid, &order.offer).await?.ok_or(Error::Gone)?;

        #[derive(Deserialize)]
        struct Created {
            new_contract: i64,
        }
        let body = request(plan, &name, bid.then_some(ask.dph_base));
        let call = self
            .0
            .call(Method::PUT, &format!("/api/v0/asks/{id}/"))
            .timeout(RENT_TIMEOUT)
            .json(&body);
        match self.0.once::<Created>(call, &plan.env).await {
            Ok(created) => Ok(Pod {
                id: created.new_contract.to_string(),
                boot_id: order.boot_id.clone(),
                running: false,
                ssh: None,
                price: Usd::from_dollars(ask.dph_total),
                created: Utc::now(),
                gpu_name: order.offer.gpu.name.clone(),
                deleting: false,
            }),
            Err(f) if f.unclear() => find_rented(self, &self.0.pace.look, &order.boot_id, f).await,
            Err(f) => Err(refusal(f)),
        }
    }
    async fn pods(&self) -> Result<Vec<Pod>> {
        Ok(self.instances().await?.iter().filter_map(Instance::pod).collect())
    }
    async fn delete(&self, pod: &str, boot_id: &str) -> Result<()> {
        let name = pod_name(boot_id)?;
        // Vast also answers 404 to a wrong key, so the list has to work first. A new instance is not in it yet, but the id is the
        // one that Vast gave us for this session, so it is deleted all the same.
        let instances = self.instances().await?;
        let found = instances.iter().find(|i| i.id.to_string() == pod);
        if found.is_some_and(|i| i.label.as_deref() != Some(&name)) {
            return Err(Error::NotOurs);
        }
        let path = format!("/api/v0/instances/{}/", in_address(pod)?);
        let _: Option<Value> = self.0.find(self.0.call(Method::DELETE, &path)).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
