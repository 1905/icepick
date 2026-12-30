//! Our program on the rented machine, and the private line to it.
//!
//! [`SshLauncher::plan`](Launcher::plan) says what the machine must start, [`connect`](Launcher::connect) makes the line.
#![cfg_attr(test, allow(clippy::unwrap_used))]

mod agent;
mod boot;
mod cut;
mod http;
mod image;
mod keys;
mod line;
mod near;
mod pictures;
mod programs;
mod reasoning;
#[cfg_attr(unix, path = "road/unix.rs")]
#[cfg_attr(windows, path = "road/windows.rs")]
mod road;
mod words;

use agent::Agent;
use async_trait::async_trait;
use icepick_model::{
    Effort, Error, Result, Secret, Settings,
    ports::{Launcher, Line, Order, Plan, Pod, Report},
};
use keys::Keys;
use line::State;
use road::Road;
use std::{path::PathBuf, sync::Arc};
use tokio::{
    sync::{Mutex, watch},
    task::JoinHandle,
};
use tokio_util::sync::{CancellationToken, DropGuard};

pub use image::{DEFAULT, DEFAULT_AMPERE_ADA, image_for_arch};

pub struct SshLauncher {
    /// One folder per start, with its keys.
    dir: PathBuf,
    engine: image::Shelf,
    far: line::Far,
}
impl SshLauncher {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            engine: image::Shelf::default(),
            far: line::Far::default(),
        }
    }
}
#[async_trait]
impl Launcher for SshLauncher {
    /// Everything that can fail on this computer fails here, before a GPU is rented: the port, the internet, the engine, OpenSSH.
    ///
    /// The plan goes to the provider and to the owner of the machine. Assume that a curious owner reads all of it, and also
    /// everything on the running machine:
    /// - the private SSH key that the machine shows: pretend to be this machine, for this start only;
    /// - the Icepick key: ask the model on this machine. It opens nothing on this computer, but stays the same until the user makes a
    ///   new one;
    /// - the questions and answers of the user while the model works on them. Encryption ends on the machine. No plan can change that.
    ///
    /// The addresses of the engine and of the model are public and the same for everybody. Never in it: the key of the provider, our
    /// private SSH key, a name of the user.
    async fn plan(&self, order: &Order, settings: &Settings, icepick_key: &Secret) -> Result<Plan> {
        let Some(profile) = order.offer.gpu.profile() else {
            return Err(Error::Other(format!(
                "The start is not possible: {} is not supported.",
                order.offer.gpu.name
            )));
        };
        let model_override = std::env::var("ICEPICK_MODEL_OVERRIDE").ok();
        let (model_id, ctx) =
            boot::resolve_model_and_ctx(settings.ai, &order.offer.gpu, settings.context, model_override.as_deref())?;
        check_vpn_port(settings)?;
        let api_port = line::free_port(settings.port).await?;
        if settings.vpn {
            let _vpn_port = line::free_port(settings.vpn_port).await?;
        }
        drop(api_port);
        let digest = image::resolve(profile.arch, settings.image.as_deref());
        let image = self.engine.boot(&digest).await?;
        let keys = Keys::make(&self.dir, &order.boot_id, icepick_key).await?;
        Ok(boot::plan(
            order,
            settings,
            boot::Parts {
                image,
                keys,
                icepick_key,
                model_id,
                ctx,
            },
        ))
    }
    /// Waits as long as it takes until our program on the machine answers: the caller sets the limit and drops the future.
    /// Comes back early only with an error that waiting cannot repair.
    async fn connect(&self, pod: &Pod, settings: &Settings) -> Result<Box<dyn Line>> {
        check_vpn_port(settings)?;
        let address = pod
            .ssh
            .clone()
            .ok_or_else(|| Error::Silent("the provider has not given an address yet".into()))?;
        let keys = Keys::open(&self.dir, &pod.boot_id)?;
        let line = Arc::new(line::Line {
            far: self.far.clone(),
            boot_id: pod.boot_id.clone(),
            address,
            port: settings.port,
            vpn_port: settings.vpn.then_some(settings.vpn_port),
            keys: keys.dir.clone(),
        });
        let agent = Arc::new(Agent::new(
            Road::new(&line)?,
            keys.icepick.clone(),
            settings.ai,
            settings.effort(settings.ai),
        ));
        let line = SshLine::open(line, agent, keys);
        line.first_answer().await?;
        Ok(Box::new(line))
    }
    async fn icepick_key(&self, boot_id: &str) -> Option<Secret> {
        Keys::open(&self.dir, boot_id).ok().map(|keys| keys.icepick)
    }
    async fn starts(&self) -> Vec<String> {
        keys::all(&self.dir)
    }
    async fn forget(&self, boot_id: &str) {
        keys::forget(&self.dir, boot_id);
    }
}

struct SshLine {
    agent: Arc<Agent>,
    keys: Keys,
    state: watch::Receiver<State>,
    keeper: Mutex<Option<JoinHandle<()>>>,
    stop: CancellationToken,
    /// Ends `ssh` when the line is dropped. The keys stay, so that a later run can connect again.
    _stop: DropGuard,
}
impl SshLine {
    fn open(line: Arc<line::Line>, agent: Arc<Agent>, keys: Keys) -> Self {
        let (now, state) = watch::channel(State::Down(Error::Silent(line::SILENT.into())));
        let stop = CancellationToken::new();
        let (its_agent, its_stop) = (agent.clone(), stop.clone());
        let keeper = tokio::spawn(async move { line.keep(&its_agent, now, its_stop).await });
        Self {
            agent,
            keys,
            state,
            keeper: Mutex::new(Some(keeper)),
            _stop: stop.clone().drop_guard(),
            stop,
        }
    }
    async fn first_answer(&self) -> Result<()> {
        let mut state = self.state.clone();
        loop {
            match &*state.borrow_and_update() {
                State::Up => return Ok(()),
                State::Down(Error::Silent(_)) => {}
                State::Down(e) | State::Over(e) => return Err(e.clone()),
            }
            if state.changed().await.is_err() {
                return Err(closed());
            }
        }
    }
    fn up(&self) -> Result<()> {
        match &*self.state.borrow() {
            _ if self.stop.is_cancelled() => Err(closed()),
            State::Up => Ok(()),
            State::Down(e) | State::Over(e) => Err(e.clone()),
        }
    }
}
fn check_vpn_port(settings: &Settings) -> Result<()> {
    if !settings.vpn {
        return Ok(());
    }
    if settings.vpn_port == 0 {
        return Err(Error::Other(
            "The GPU VPN port cannot be 0. Choose another port in the settings.".into(),
        ));
    }
    if settings.vpn_port == settings.port {
        return Err(Error::Other(format!(
            "The GPU VPN port ({}) cannot be the same as the local API port ({}). Choose another port in the settings.",
            settings.vpn_port, settings.port
        )));
    }
    Ok(())
}
fn closed() -> Error {
    Error::Other("The connection was closed".into())
}
#[async_trait]
impl Line for SshLine {
    async fn report(&self) -> Result<Report> {
        self.up()?;
        self.agent.report(chrono::Utc::now()).await
    }
    async fn log_tail(&self, lines: usize) -> Result<Vec<String>> {
        self.up()?;
        self.agent.log_tail(lines).await
    }
    async fn alive(&self) -> bool {
        self.up().is_ok()
    }
    /// Waits until `ssh` is gone and the port is free, then forgets the requests and deletes the keys of this start: nobody can connect to it again.
    async fn close(&self) {
        self.stop.cancel();
        if let Some(keeper) = self.keeper.lock().await.take() {
            let _ = keeper.await;
        }
        self.agent.road.close().await;
        self.agent.forget_requests();
        self.keys.forget();
    }
    fn set_effort(&self, effort: Effort) {
        self.agent.set_effort(effort);
    }
}

// The machine of the tests is an `sshd` of this computer.
#[cfg(all(test, unix))]
mod tests;
#[cfg(all(test, windows))]
#[path = "tests/windows.rs"]
mod tests;
