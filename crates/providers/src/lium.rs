//! Lium: <https://docs.lium.io/developers/api>. A node is one machine; many can be shared, so that we take one of its cards.
//! A pod starts from a template, which holds the secrets of the plan: we make one for each rent request, and it goes with the pod.
use crate::{
    MIN_MBPS, SSH_PORT, boot_id, find_rented,
    http::{Failure, Http, RENT_TIMEOUT},
    in_address, names, places, pod_name, port, time,
};
use async_trait::async_trait;
use chrono::Utc;
use icepick_model::{
    Error, Gpu, Offer, OfferId, Provider, Result, Time, Usd,
    ports::{Order, Plan, Pod, ProviderApi},
};
use reqwest::Method;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Mutex, MutexGuard, PoisonError},
};

const MIN_DISK_KIB: f64 = Plan::DISK_GB as f64 * 1024.0 * 1024.0;
const MIN_RELIABILITY: f64 = 90.0;
/// CUDA 12.8 in the way NVIDIA's driver writes it.
const MIN_CUDA_DRIVER: u32 = 12_080;
/// Marks the reference of the cheaper offer of a node, which the provider can end.
const SPOT: &str = "/spot";
/// Lium asks for it in every template. Our own SSH server has its own port.
const LIUM_SSH_PORT: u16 = 22;

/// With the names of the rent requests that are on their way: their templates are needed, although no pod has them yet.
pub struct Lium(pub Http, Mutex<BTreeSet<String>>);
/// Takes the name away again, however the request ends.
struct Renting<'a>(&'a Lium, &'a str);
impl Drop for Renting<'_> {
    fn drop(&mut self) {
        self.0.renting().remove(self.1);
    }
}

#[derive(Deserialize)]
struct Node {
    id: String,
    machine_name: String,
    price_per_gpu: f64,
    spot_price_per_gpu: Option<f64>,
    /// `secure`, `flex` (can move to other cards and starts again there) or `spot`. Unknown ones are not secure.
    tier: Option<String>,
    /// Somebody has the cheaper offer, so the node takes only more of these.
    #[serde(default)]
    spot_offer_only: bool,
    gpu_count: Option<u32>,
    available_gpu_count: Option<u32>,
    min_gpu_count_for_rental: Option<u32>,
    min_gpu_count_for_ssh_only_rental: Option<u32>,
    effective_download_speed_mbps: Option<f64>,
    disk_health_ok: Option<bool>,
    free_port_count: Option<u32>,
    #[serde(default)]
    frequent_rent_failures: bool,
    node_reliability_pct: Option<f64>,
    reliability_score: Option<f64>,
    location: Option<Location>,
    #[serde(default)]
    specs: Specs,
}
#[derive(Deserialize)]
struct Location {
    country: Option<String>,
    country_code: Option<String>,
    region_name: Option<String>,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Specs {
    gpu: Option<GpuSpecs>,
    ram: Option<Ram>,
    hard_disk: Option<Disk>,
    machine_arch: Option<String>,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct GpuSpecs {
    count: Option<u32>,
    details: Vec<CardSpecs>,
    cuda_driver: Option<u32>,
}
#[derive(Default, Deserialize)]
#[serde(default)]
struct Ram {
    /// KiB.
    total: Option<f64>,
    /// KiB reserved on the host.
    pod_reserve: Option<f64>,
}
#[derive(Deserialize)]
struct CardSpecs {
    /// MiB.
    capacity: Option<f64>,
}
#[derive(Deserialize)]
struct Disk {
    /// KiB.
    free: Option<f64>,
}
impl Node {
    fn reliability(&self) -> Option<f64> {
        self.node_reliability_pct.or(self.reliability_score)
    }
    fn memory_mib(&self) -> Option<f64> {
        self.specs.gpu.as_ref()?.details.first()?.capacity
    }
    /// Available host RAM per GPU in GB from Lium's `specs.ram` (reported in KiB).
    fn host_ram_gb(&self) -> Option<u32> {
        let ram = self.specs.ram.as_ref()?;
        let total_kib = ram.total.filter(|v| v.is_finite() && *v >= 0.0)?;
        let reserve_kib = ram.pod_reserve.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0);
        let avail_kib = (total_kib - reserve_kib).max(0.0);
        let gpu_count = self
            .gpu_count
            .or_else(|| self.specs.gpu.as_ref().and_then(|g| g.count))
            .filter(|&c| c > 0)
            .unwrap_or(1);
        Some(((avail_kib / f64::from(gpu_count)) / (1024.0 * 1024.0)).round() as u32)
    }
    /// Can our image run here on one card? What Lium does not say counts as yes, except the speed.
    fn usable(&self) -> bool {
        let gpu = self.specs.gpu.as_ref();
        let one = |least: Option<u32>| least == Some(1);
        let disk = self.specs.hard_disk.as_ref().and_then(|d| d.free);
        self.available_gpu_count.is_some_and(|free| free >= 1)
            && (one(self.gpu_count) || one(self.min_gpu_count_for_rental) || one(self.min_gpu_count_for_ssh_only_rental))
            && self
                .effective_download_speed_mbps
                .is_some_and(|mbps| mbps >= f64::from(MIN_MBPS))
            && self
                .specs
                .machine_arch
                .as_deref()
                .is_none_or(|arch| matches!(arch, "x86_64" | "amd64"))
            && gpu.and_then(|g| g.cuda_driver).is_none_or(|cuda| cuda >= MIN_CUDA_DRIVER)
            && self.free_port_count.is_none_or(|ports| ports >= 2)
            && self.disk_health_ok != Some(false)
            && disk.is_none_or(|free| free >= MIN_DISK_KIB)
            && self.reliability().is_none_or(|pct| pct >= MIN_RELIABILITY)
            && !self.frequent_rent_failures
    }
    /// A node can have two offers: its own, and a cheaper one that can end at any time.
    fn offers(&self) -> Vec<Offer> {
        let Some(memory) = self.memory_mib().filter(|_| self.usable()) else {
            return Vec::new();
        };
        let gpu = names::gpu(&self.machine_name, memory);
        let secure = self.tier.as_deref() == Some("secure");
        let own = (!self.spot_offer_only).then(|| self.offer("", &gpu, self.price_per_gpu, !secure));
        let spot = self.spot_price_per_gpu.map(|price| self.offer(SPOT, &gpu, price, true));
        own.into_iter().chain(spot).filter(|offer| offer.price > Usd::ZERO).collect()
    }
    fn offer(&self, kind: &str, gpu: &Gpu, price: f64, interruptible: bool) -> Offer {
        Offer {
            id: OfferId {
                provider: Provider::Lium,
                reference: format!("{}{kind}", self.id),
            },
            gpu: gpu.clone(),
            place: self.location.as_ref().map(Location::place).unwrap_or_default(),
            price: Usd::from_dollars(price),
            // Lium bills the pod, volumes and backups: <https://docs.lium.io/pod-users/billing>. We have only the pod.
            traffic_per_gb: Usd::ZERO,
            net_mbps: self.effective_download_speed_mbps.map(|mbps| mbps.round() as u32),
            reliability: self.reliability().map(|pct| pct as f32),
            interruptible,
            host_ram_gb: self.host_ram_gb(),
        }
    }
}
impl Location {
    fn place(&self) -> icepick_model::Place {
        let country = self
            .country_code
            .as_deref()
            .filter(|code| !code.is_empty())
            .or(self.country.as_deref());
        places::place(self.region_name.as_deref().unwrap_or_default(), country.unwrap_or_default())
    }
}

#[derive(Deserialize)]
struct RawPod {
    id: String,
    pod_name: Option<String>,
    status: Option<String>,
    gpu_name: Option<String>,
    ssh_connect_cmd: Option<String>,
    /// An object, or text with an object: `{"2222": 41000}`.
    #[serde(default)]
    ports_mapping: Value,
    price: Option<f64>,
    created_at: Option<String>,
    executor: Option<PodNode>,
}
#[derive(Deserialize)]
struct PodNode {
    executor_ip_address: Option<String>,
}
impl RawPod {
    fn ssh(&self) -> Option<(String, u16)> {
        let node = self.executor.as_ref().and_then(|e| e.executor_ip_address.as_deref());
        // `ssh root@203.0.113.10 -p 31022`
        let command = self.ssh_connect_cmd.as_deref().unwrap_or_default();
        let named = command.split_whitespace().find_map(|word| Some(word.split_once('@')?.1));
        let host = node.filter(|ip| !ip.is_empty()).or(named)?;
        let text = self.ports_mapping.as_str().and_then(|text| serde_json::from_str(text).ok());
        let ports = text.as_ref().unwrap_or(&self.ports_mapping);
        Some((host.to_owned(), port(&ports[SSH_PORT.to_string()])?))
    }
    fn pod(&self) -> Option<Pod> {
        Some(Pod {
            id: self.id.clone(),
            boot_id: boot_id(self.pod_name.as_deref()?)?.into(),
            running: self.status.as_deref() == Some("RUNNING"),
            ssh: self.ssh(),
            price: Usd::from_dollars(self.price.unwrap_or_default()),
            created: time(self.created_at.as_deref()),
            gpu_name: names::short(self.gpu_name.as_deref().unwrap_or_default()),
            // Such a pod can stay in the list for days.
            deleting: self.status.as_deref() == Some("DELETING"),
        })
    }
}

fn template(plan: &Plan, name: &str) -> Value {
    let (image, digest, tag) = split_image(&plan.image);
    let env: BTreeMap<_, _> = plan.env.iter().map(|(k, v)| (k, v)).collect();
    let words: Vec<String> = plan.entrypoint.iter().chain(&plan.command).map(|word| quoted(word)).collect();
    let mut ports = vec![LIUM_SSH_PORT];
    ports.extend(plan.ports.iter().filter(|p| **p != LIUM_SSH_PORT));
    json!({
        "name": name,
        "docker_image": image,
        "docker_image_digest": digest,
        "docker_image_tag": tag,
        "category": "DOCKER",
        "volumes": ["/workspace"],
        "environment": env,
        "entrypoint": "",
        "startup_commands": words.join(" "),
        "internal_ports": ports,
        "is_private": true,
        "container_start_immediately": true,
        "one_time_template": true,
        "is_temporary": true,
    })
}
/// Name, digest and tag. A port of the registry is not a tag.
fn split_image(image: &str) -> (&str, &str, Option<&str>) {
    if let Some((name, digest)) = image.split_once('@') {
        return (name, digest, None);
    }
    match image.rsplit_once(':') {
        Some((name, tag)) if !tag.contains('/') => (name, "", Some(tag)),
        _ => (image, "", None),
    }
}
/// One word of a command line, in the double quotes that Lium shows in its own examples.
fn quoted(word: &str) -> String {
    if !word.is_empty() && word.bytes().all(|b| b.is_ascii_alphanumeric() || b"/._-=:".contains(&b)) {
        return word.into();
    }
    let mut out = String::from("\"");
    for c in word.chars() {
        if "\\\"$`".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out + "\""
}

/// All but the `template_id`.
fn rent_request(order: &Order, plan: &Plan, name: &str) -> Result<Value> {
    // Lium wants a key for its own SSH server. The one of this session is already in the plan.
    let mut keys = plan.env.iter().filter(|(name, _)| name == "ICEPICK_CONNECTION_PUBLIC_KEY");
    let (_, key) = keys
        .next()
        .ok_or_else(|| Error::Other("the start plan has no SSH key for Lium".into()))?;
    Ok(json!({
        "pod_name": name,
        "gpu_count": 1,
        "user_public_key": key,
        "enable_jupyter": false,
        "enable_backups": false,
        "termination_hours": hours(order.ends, Utc::now()),
        // Lium refuses if the price went up by more than a cent.
        "expected_price_per_gpu_hour": order.offer.price.dollars(),
        "rent_as_spot": order.offer.id.reference.ends_with(SPOT),
    }))
}
/// Lium counts whole hours. The last one is not cut off: the engine and the machine end the session on time.
fn hours(ends: Time, now: Time) -> i64 {
    ((ends - now).num_seconds() + 3599).div_euclid(3600).clamp(1, 720)
}

/// What a clear no to a rent request means: <https://docs.lium.io/developers/error-codes>.
fn refusal(failure: Failure) -> Error {
    match (failure.status, failure.code.as_str()) {
        (_, "insufficient_balance") => Error::NoMoney,
        (_, "node_not_found" | "node_rent_in_progress" | "gpu_count_invalid" | "gpu_split_not_allowed") => Error::Gone,
        // `node_unavailable` also comes for every node at once, when a part of Lium itself is down.
        (
            _,
            "node_unavailable"
            | "node_not_verified"
            | "node_paused_by_provider"
            | "provider_banned"
            | "node_below_bandwidth_floor"
            | "price_changed"
            | "image_needs_newer_driver",
        ) => Error::Unavailable(failure.text),
        (404 | 409, "") => Error::Gone,
        (_, "email_not_verified" | "account_balance_invalid") => Error::Other(failure.text),
        _ => failure.into(),
    }
}

impl Lium {
    pub fn new(http: Http) -> Self {
        Self(http, Mutex::default())
    }
    fn renting(&self) -> MutexGuard<'_, BTreeSet<String>> {
        self.1.lock().unwrap_or_else(PoisonError::into_inner)
    }
    async fn rent_node(&self, node: &str, body: &Value, order: &Order, plan: &Plan) -> Result<Pod> {
        #[derive(Deserialize)]
        struct Rented {
            pod_id: String,
        }
        let call = self.0.call(Method::POST, &format!("/executors/{node}/rent"));
        let call = call
            .timeout(RENT_TIMEOUT)
            .header("Idempotency-Key", pod_name(&order.boot_id)?)
            .json(body);
        match self.0.once::<Rented>(call, &plan.env).await {
            Ok(rented) => Ok(Pod {
                id: rented.pod_id,
                boot_id: order.boot_id.clone(),
                running: false,
                ssh: None,
                price: order.offer.price,
                created: Utc::now(),
                gpu_name: order.offer.gpu.name.clone(),
                deleting: false,
            }),
            Err(f) if f.unclear() || maybe_rented(&f) => find_rented(self, &self.0.pace.look, &order.boot_id, f).await,
            Err(f) => Err(refusal(f)),
        }
    }
    async fn delete_template(&self, id: &str) {
        let gone: Result<Option<Value>, Failure> = self.0.find(self.0.call(Method::DELETE, &format!("/templates/{id}"))).await;
        if let Err(f) = gone {
            tracing::warn!("a template stays behind at Lium: {}", f.text);
        }
    }
    async fn templates(&self) -> Result<Vec<Template>, Failure> {
        self.0.ask(self.0.call(Method::GET, "/templates")).await
    }
    /// After a template request without a clear answer.
    async fn delete_templates_named(&self, name: &str) {
        match self.templates().await {
            Ok(all) => {
                for template in all.iter().filter(|t| t.name.as_deref() == Some(name)) {
                    self.delete_template(&template.id).await;
                }
            }
            Err(f) => tracing::warn!("a template may stay behind at Lium: {}", f.text),
        }
    }
}
#[derive(Deserialize)]
struct Template {
    id: String,
    name: Option<String>,
}

/// These sound like a no, but an earlier copy of the request can still succeed.
fn maybe_rented(failure: &Failure) -> bool {
    matches!(
        failure.code.as_str(),
        "idempotency_outcome_unknown" | "idempotency_in_progress" | "own_rent_in_progress"
    )
}
#[async_trait]
impl ProviderApi for Lium {
    fn provider(&self) -> Provider {
        Provider::Lium
    }
    async fn balance(&self) -> Result<Usd> {
        #[derive(Deserialize)]
        struct User {
            balance: f64,
        }
        let user: User = self.0.ask(self.0.call(Method::GET, "/users/me")).await?;
        Ok(Usd::from_dollars(user.balance))
    }
    async fn offers(&self) -> Result<Vec<Offer>> {
        // Without the slow ones the answer is less than half as long.
        let call = self
            .0
            .call(Method::GET, "/executors")
            .query(&[("min_download_mbps", MIN_MBPS)]);
        let nodes: Vec<Value> = self.0.ask(call).await?;
        // One strange node must not hide the others.
        let nodes = nodes.into_iter().filter_map(|node| Node::deserialize(node).ok());
        Ok(nodes.flat_map(|node| node.offers()).collect())
    }
    async fn rent(&self, order: &Order, plan: &Plan) -> Result<Pod> {
        let name = pod_name(&order.boot_id)?;
        let reference = &order.offer.id.reference;
        let node = in_address(reference.strip_suffix(SPOT).unwrap_or(reference))?;
        let mut body = rent_request(order, plan, &name)?;
        self.renting().insert(name.clone());
        let _renting = Renting(self, &name);
        let call = self.0.call(Method::POST, "/templates").json(&template(plan, &name));
        let template: Template = match self.0.once(call, &plan.env).await {
            Ok(template) => template,
            Err(f) => {
                if f.unclear() {
                    self.delete_templates_named(&name).await;
                }
                return Err(refusal(f));
            }
        };
        body["template_id"] = json!(template.id);
        let rented = self.rent_node(node, &body, order, plan).await;
        if rented.is_err() {
            // Also if the pod may still appear: nobody waits for it any more, and the template holds secrets.
            self.delete_template(&template.id).await;
        }
        rented
    }
    async fn pods(&self) -> Result<Vec<Pod>> {
        let pods: Vec<RawPod> = match self.0.ask(self.0.call(Method::GET, "/pods")).await {
            // What Lium says to an account without money and without pods.
            Err(f) if f.code == "BALANCE_REQUIRED" => Vec::new(),
            pods => pods?,
        };
        Ok(pods.iter().filter_map(RawPod::pod).collect())
    }
    async fn delete(&self, pod: &str, boot_id: &str) -> Result<()> {
        let name = pod_name(boot_id)?;
        // Lium compares the name itself and deletes nothing if it differs.
        let call = self
            .0
            .call(Method::DELETE, &format!("/pods/{}", in_address(pod)?))
            .query(&[("expected_name", name)]);
        match self.0.find::<Value>(call).await {
            Err(f) if f.status == 409 => Err(Error::NotOurs),
            gone => Ok(gone.map(|_| ())?),
        }
    }
    /// A program that ends between the template and the pod cannot delete the template, and it holds the secrets of the plan.
    async fn tidy(&self, keep: &[String]) -> Result<()> {
        // In this order: a template that is made from now on is not in the list, and one that has a pod by now is spared.
        let templates = self.templates().await?;
        let pods = self.pods().await?;
        let needed = |id: &str| keep.iter().any(|k| k == id) || pods.iter().any(|p| p.boot_id == id && !p.deleting);
        for Template { id, name } in templates {
            let Some(name) = name.filter(|n| boot_id(n).is_some_and(|boot| !needed(boot))) else {
                continue;
            };
            if !self.renting().contains(&name) {
                self.delete_template(&id).await;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
