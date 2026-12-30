//! Machines that load an image, download a model and get ready, on the clock of the test.
use crate::cloud::{FakeCloud, FakePod, Health};
use async_trait::async_trait;
use chrono::TimeDelta;
use icepick_model::{
    Ai, Download, Effort, Machine, Sample, Secret, Settings, Step, Time, Totals,
    ports::{Clock, Error, Launcher, Line, Order, Plan, Pod, Report, Result},
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};

/// Seconds after the rental at which each step begins, like the real run of version 0.1.
const STEPS: [(i64, Step); 4] = [
    (25, Step::CheckGpu),
    (30, Step::Download),
    (158, Step::Load),
    (165, Step::Ready),
];

#[derive(Default)]
struct World {
    offline: bool,
    port_in_use: bool,
    plan_error: Option<Error>,
    /// An agent that does not say how long it was idle.
    old_agent: bool,
    busy: bool,
    broken: Option<String>,
    /// The engine starts again on a machine that was ready.
    restarting: bool,
    last_work: Option<Time>,
    totals: Totals,
    lines: u32,
    connects: u32,
    /// The Icepick key of every start whose folder is on the disk.
    starts: BTreeMap<String, Secret>,
    /// The model and the context that each machine was told to load.
    models: BTreeMap<String, (Ai, u32)>,
    /// Live default reasoning effort set on the active proxy line for each start.
    efforts: BTreeMap<String, Effort>,
    /// Local VPN port requested at plan time for each start (`None` when started without VPN).
    vpns: BTreeMap<String, Option<u16>>,
    /// Local VPN port passed on the most recent `connect` call for each start.
    connect_vpns: BTreeMap<String, Option<u16>>,
    /// Simulates a pod whose agent did not bind 127.0.0.1:8082 (`report.vpn == false`).
    vpn_unavailable: bool,
}
pub struct FakeLauncher {
    cloud: Arc<FakeCloud>,
    clock: Arc<dyn Clock>,
    world: Arc<Mutex<World>>,
}
impl FakeLauncher {
    pub fn new(cloud: Arc<FakeCloud>, clock: Arc<dyn Clock>) -> Arc<Self> {
        Arc::new(Self {
            cloud,
            clock,
            world: Arc::default(),
        })
    }
    fn port_free(&self, settings: &Settings) -> Result<()> {
        if self.world.lock().unwrap().port_in_use {
            return Err(Error::Other(format!("port {} is used by another program", settings.port)));
        }
        Ok(())
    }
    fn set(&self, change: impl FnOnce(&mut World)) {
        change(&mut self.world.lock().unwrap());
    }
    /// No way from here to the machine. The providers still answer.
    pub fn offline(&self, offline: bool) {
        self.set(|w| w.offline = offline);
    }
    /// The model ends on a machine that was fine.
    pub fn break_model(&self, why: &str) {
        self.set(|w| w.broken = Some(why.into()));
    }
    /// The engine ended, and our program on the machine starts it again. `false`: it is back.
    pub fn restarting(&self, restarting: bool) {
        self.set(|w| w.restarting = restarting);
    }
    pub fn port_in_use(&self, in_use: bool) {
        self.set(|w| w.port_in_use = in_use);
    }
    pub fn plan_error(&self, error: Option<Error>) {
        self.set(|w| w.plan_error = error);
    }
    pub fn old_agent(&self) {
        self.set(|w| w.old_agent = true);
    }
    /// A tool begins a long request, or its answer is complete.
    pub fn work(&self, busy: bool) {
        let now = self.clock.now();
        self.set(|w| {
            (w.busy, w.last_work) = (busy, Some(now));
            w.totals.written += 1000;
        });
    }
    /// The marks of all starts whose keys are still on this computer.
    pub fn folders(&self) -> Vec<String> {
        self.world.lock().unwrap().starts.keys().cloned().collect()
    }
    /// What the machine of this start runs, and with how much context.
    pub fn model(&self, boot_id: &str) -> Option<(Ai, u32)> {
        self.world.lock().unwrap().models.get(boot_id).copied()
    }
    /// Live reasoning effort currently applied on the proxy line for this start.
    pub fn effort(&self, boot_id: &str) -> Option<Effort> {
        self.world.lock().unwrap().efforts.get(boot_id).copied()
    }
    /// Local VPN port planned for this start (`None` if started without VPN).
    pub fn vpn(&self, boot_id: &str) -> Option<u16> {
        self.world.lock().unwrap().vpns.get(boot_id).copied().flatten()
    }
    /// Local VPN port used by the most recent `connect` call for this start.
    pub fn connected_vpn(&self, boot_id: &str) -> Option<u16> {
        self.world.lock().unwrap().connect_vpns.get(boot_id).copied().flatten()
    }
    pub fn vpn_unavailable(&self, unavailable: bool) {
        self.set(|w| w.vpn_unavailable = unavailable);
    }
    /// The keys of a start that nobody knows any more.
    pub fn add_folder(&self, boot_id: &str) {
        self.set(|w| {
            w.starts.insert(boot_id.into(), Secret::default());
        });
    }
    /// Open lines, and how many were ever asked for.
    pub fn lines(&self) -> (u32, u32) {
        let world = self.world.lock().unwrap();
        (world.lines, world.connects)
    }
}
#[async_trait]
impl Launcher for FakeLauncher {
    async fn plan(&self, order: &Order, settings: &Settings, icepick_key: &Secret) -> Result<Plan> {
        self.clock.sleep(Duration::from_secs(1)).await;
        if settings.vpn && settings.vpn_port == settings.port {
            return Err(Error::Other(format!(
                "The GPU VPN port ({}) cannot be the same as the local API port ({}).",
                settings.vpn_port, settings.port
            )));
        }
        self.port_free(settings)?;
        if let Some(e) = self.world.lock().unwrap().plan_error.clone() {
            return Err(e);
        }
        self.set(|w| {
            w.starts.insert(order.boot_id.clone(), icepick_key.clone());
            w.models.insert(order.boot_id.clone(), (settings.ai, settings.context));
            w.vpns
                .insert(order.boot_id.clone(), settings.vpn.then_some(settings.vpn_port));
        });
        let mut env = vec![("ICEPICK_API_KEY".into(), icepick_key.expose().into())];
        if settings.vpn {
            env.push(("ICEPICK_VPN".into(), "1".into()));
        }
        Ok(Plan {
            image: settings.image.clone().unwrap_or_else(|| "icepick:fake".into()),
            entrypoint: vec![],
            command: vec![],
            env,
            ports: vec![22],
            disk_gb: 80,
        })
    }
    async fn connect(&self, pod: &Pod, settings: &Settings) -> Result<Box<dyn Line>> {
        self.set(|w| w.connects += 1);
        loop {
            self.clock.sleep(Duration::from_secs(1)).await;
            self.port_free(settings)?;
            let there = self.cloud.pod(&pod.boot_id).ok_or(Error::Gone)?;
            if there.health == Health::NoImage {
                return Err(Error::Other("the machine could not load our program: broken link".into()));
            }
            let line = FakeLine::new(self, &there);
            if there.pod.ssh == pod.ssh && line.seconds() >= STEPS[0].0 && line.answers(&there) {
                self.set(|w| {
                    w.efforts.insert(pod.boot_id.clone(), settings.effort(settings.ai));
                    w.connect_vpns
                        .insert(pod.boot_id.clone(), settings.vpn.then_some(settings.vpn_port));
                });
                return Ok(Box::new(line));
            }
        }
    }
    async fn icepick_key(&self, boot_id: &str) -> Option<Secret> {
        self.world.lock().unwrap().starts.get(boot_id).cloned()
    }
    async fn starts(&self) -> Vec<String> {
        self.folders()
    }
    async fn forget(&self, boot_id: &str) {
        self.set(|w| {
            w.starts.remove(boot_id);
        });
    }
}

struct FakeLine {
    boot_id: String,
    address: Option<(String, u16)>,
    created: Time,
    cloud: Arc<FakeCloud>,
    clock: Arc<dyn Clock>,
    world: Arc<Mutex<World>>,
}
impl FakeLine {
    fn new(of: &FakeLauncher, to: &FakePod) -> Self {
        of.set(|w| w.lines += 1);
        Self {
            boot_id: to.pod.boot_id.clone(),
            address: to.pod.ssh.clone(),
            created: to.pod.created,
            cloud: of.cloud.clone(),
            clock: of.clock.clone(),
            world: of.world.clone(),
        }
    }
    fn seconds(&self) -> i64 {
        (self.clock.now() - self.created).num_seconds()
    }
    fn answers(&self, there: &FakePod) -> bool {
        let up = match there.health {
            Health::Dead | Health::Pending => false,
            Health::StopsAnswering(at) => self.seconds() < at,
            _ => true,
        };
        up && there.pod.ssh == self.address && !self.world.lock().unwrap().offline
    }
}
impl Drop for FakeLine {
    fn drop(&mut self) {
        self.world.lock().unwrap().lines -= 1;
    }
}
#[async_trait]
impl Line for FakeLine {
    async fn report(&self) -> Result<Report> {
        self.clock.sleep(Duration::from_millis(50)).await;
        let there = self.cloud.pod(&self.boot_id).filter(|p| self.answers(p));
        let there = there.ok_or_else(|| Error::Silent("the machine does not answer".into()))?;
        let (now, seconds, world) = (self.clock.now(), self.seconds(), self.world.lock().unwrap());
        let step = STEPS
            .iter()
            .rev()
            .find(|(at, _)| *at <= seconds)
            .map_or(Step::Connect, |s| s.1);
        let restarting = world.restarting && step == Step::Ready;
        let step = if restarting { Step::Load } else { step };
        let since = world
            .last_work
            .unwrap_or(self.created)
            .max(self.created + TimeDelta::seconds(STEPS[3].0));
        let total = world
            .models
            .get(&self.boot_id)
            .map(|m| m.0)
            .unwrap_or_default()
            .download_for_gpu(&there.offer.gpu);
        let done = total * (seconds - STEPS[1].0).clamp(0, 128) as u64 / 128;
        Ok(Report {
            boot_id: self.boot_id.clone(),
            step,
            detail: if restarting {
                "llama-server exited: signal: 9".into()
            } else {
                String::new()
            },
            download: (step == Step::Download).then_some(Download {
                done,
                total,
                bytes_per_s: total / 128,
                checking: false,
            }),
            failure: match &there.health {
                Health::Fails(text) if step >= Step::Load => Some(text.clone()),
                _ => world.broken.clone(),
            },
            machine: Machine {
                gpu_name: there.offer.gpu.name.clone(),
                ..Machine::default()
            },
            sample: Sample {
                at: now,
                writing: if world.busy { 540.0 } else { 0.0 },
                reading: 0.0,
                busy: world.busy,
                totals: world.totals,
                gpu_load: Some(if there.health == Health::Busy || world.busy {
                    97.0
                } else {
                    0.0
                }),
                gpu_memory_mb: None,
                power_w: None,
                temperature_c: None,
                cpu_load: None,
                memory_mb: None,
                disk_mb: None,
                net_kb_s: None,
            },
            idle_seconds: (!world.old_agent && !restarting).then(|| {
                if world.busy {
                    0
                } else {
                    (now - since).num_seconds().max(0) as u64
                }
            }),
            vpn: !world.vpn_unavailable && world.vpns.get(&self.boot_id).copied().flatten().is_some(),
        })
    }
    async fn log_tail(&self, lines: usize) -> Result<Vec<String>> {
        Ok(["loading the model", "the model server ended"]
            .into_iter()
            .take(lines)
            .map(String::from)
            .collect())
    }
    async fn alive(&self) -> bool {
        self.cloud.pod(&self.boot_id).is_some_and(|p| self.answers(&p))
    }
    async fn close(&self) {
        self.clock.sleep(Duration::from_millis(100)).await;
        self.world.lock().unwrap().starts.remove(&self.boot_id);
    }
    fn set_effort(&self, effort: Effort) {
        self.world.lock().unwrap().efforts.insert(self.boot_id.clone(), effort);
    }
}
