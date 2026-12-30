use crate::{Error, Result, line, metrics::LiveSpeed, watchdog};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use icepick_proto::{DownloadProgress, GoTime, Gpu, Host, Llama as LlamaMetrics, Stage, Status, Timings};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{oneshot, watch},
    time::{Instant, timeout},
};
use tokio_util::sync::CancellationToken;

pub type Exit = oneshot::Receiver<Result<()>>;
#[async_trait]
pub trait Tunnel: Send + Sync {
    async fn start(&self, boot: CancellationToken, life: CancellationToken) -> Result<Exit>;
}
/// Private SSH starts in bootstrap. No public tunnel process is needed.
pub struct PrivateConnection;
#[async_trait]
impl Tunnel for PrivateConnection {
    async fn start(&self, _boot: CancellationToken, life: CancellationToken) -> Result<Exit> {
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            life.cancelled().await;
            let _ = tx.send(Ok(()));
        });
        Ok(rx)
    }
}
#[async_trait]
pub trait GpuCheck: Send + Sync {
    async fn check(&self, cancel: CancellationToken) -> Result<()>;
}
#[async_trait]
pub trait Download: Send + Sync {
    async fn run(&self, cancel: CancellationToken, on_progress: &(dyn Fn(DownloadProgress) + Sync)) -> Result<()>;
}
/// Runs next to the download. It reports nothing and cannot fail a start.
#[async_trait]
pub trait Warmup: Send + Sync {
    async fn run(&self, cancel: CancellationToken);
    /// Drops what the warm-up left for the real server. True if there was a warm-up, once.
    fn forget(&self) -> bool;
}
#[async_trait]
pub trait Llama: Send + Sync {
    async fn start(&self) -> Result<Exit>;
    async fn wait_healthy(&self, cancel: CancellationToken) -> Result<()>;
    /// Kills the one that was started last. Its `Exit` says when it is gone.
    fn kill(&self);
    /// The last thing that it said, if that was just now.
    fn last_words(&self) -> String;
}
#[async_trait]
pub trait Metrics: Send + Sync {
    async fn llama(&self) -> Result<LlamaMetrics>;
    async fn gpu(&self) -> Result<Gpu>;
    async fn host(&self) -> Result<Host>;
    fn live(&self) -> LiveSpeed;
    /// If the log of the engine shows work in this time.
    fn worked(&self, within: Duration) -> bool;
}
#[async_trait]
pub trait Killer: Send + Sync {
    async fn kill_self(&self, cancel: CancellationToken) -> Result<()>;
}
/// The longest a stopped warm-up can hold up the load. Normally the process ends at once.
const WARMUP_STOP: Duration = Duration::from_secs(2);
/// Somebody who asks gets no values that are older than 5 s: from this age on they are read again.
const FRESH: Duration = Duration::from_secs(4);
/// The longest that an answer waits for new values. A hanging nvidia-smi must not block it.
const FRESH_WAIT: Duration = Duration::from_secs(1);
/// An engine that ends after it was ready is started again on the same machine: the model is there, so this takes seconds.
#[derive(Debug, Clone)]
pub struct Again {
    /// So often within this time, then the machine is given up.
    pub times: usize,
    pub within: Duration,
    /// Before the second and the third time. The first one comes at once.
    pub pause: Duration,
    /// The card has to answer the engine within this time, or starting again cannot help. Normally it takes a second, but a driver may
    /// need a moment after a crash.
    pub card: Duration,
    /// And the engine has to be ready within this time. Normally it takes 5 to 15 seconds. A new machine takes about four minutes.
    pub load: Duration,
    /// An engine that answers nothing for so long hangs, and is killed.
    pub hangs: Duration,
}
impl Default for Again {
    fn default() -> Self {
        let s = Duration::from_secs;
        Self {
            times: 3,
            within: s(600),
            pause: s(2),
            card: s(30),
            load: s(240),
            hangs: s(20),
        }
    }
}
pub struct Deps {
    pub tunnel: Arc<dyn Tunnel>,
    pub gpu_check: Arc<dyn GpuCheck>,
    pub download: Arc<dyn Download>,
    pub warmup: Arc<dyn Warmup>,
    pub llama: Arc<dyn Llama>,
    pub metrics: Arc<dyn Metrics>,
    pub killer: Arc<dyn Killer>,
}
pub struct RunnerConfig {
    pub boot_id: String,
    pub timings: Timings,
    pub model: String,
    pub ctx: i64,
    pub idle: Duration,
    pub expires_at: DateTime<Utc>,
    pub boot_timeout: Duration,
    pub tick: Duration,
    pub fail_grace: Duration,
    pub again: Again,
}
struct State {
    status: Status,
    watchdog: watchdog::State,
    stage_at: Option<Instant>,
    /// Counts the engines of this machine, so that nobody takes a new one for the one before.
    engine: u32,
    /// It hung, so we killed it.
    killed: Option<u32>,
    /// What the engines before this one have read and written. Each one counts from 0, and a total that falls would look like work.
    before: (i64, i64),
    /// When the values of the machine were read, and if the server was ready then.
    read: Option<(Instant, bool)>,
}
pub struct Runner {
    d: Deps,
    cfg: RunnerConfig,
    state: Mutex<State>,
    start: Instant,
    gpu_ok: AtomicBool,
    told_ready: AtomicBool,
    refreshing: tokio::sync::Mutex<()>,
    /// Why the watchdog has given the engine up.
    given_up: watch::Sender<Option<String>>,
}
impl Runner {
    pub fn new(d: Deps, cfg: RunnerConfig) -> Arc<Self> {
        let status = Status {
            boot_id: cfg.boot_id.clone(),
            stage: Stage::Boot,
            model: cfg.model.clone(),
            ctx: cfg.ctx,
            expires_at: GoTime::from_utc(cfg.expires_at),
            timings: cfg.timings.clone(),
            ..Default::default()
        };
        Arc::new(Self {
            d,
            cfg,
            state: Mutex::new(State {
                status,
                watchdog: watchdog::State::new(Utc::now()),
                stage_at: None,
                engine: 0,
                killed: None,
                before: (0, 0),
                read: None,
            }),
            start: Instant::now(),
            gpu_ok: AtomicBool::new(false),
            told_ready: AtomicBool::new(false),
            refreshing: tokio::sync::Mutex::new(()),
            given_up: watch::Sender::new(None),
        })
    }
    pub fn vpn_listens(&self) {
        self.state.lock().unwrap().status.vpn = true;
    }
    /// For those who ask the engine through us.
    pub fn engine(&self) -> line::Engine {
        let s = self.state.lock().unwrap();
        match s.status.stage {
            Stage::Ready => line::Engine::Ready,
            Stage::Load if s.watchdog.was_ready() => line::Engine::StartsAgain,
            _ => line::Engine::Away,
        }
    }
    pub fn status(&self) -> Status {
        let mut s = self.state.lock().unwrap().status.clone();
        s.uptime_s = self.start.elapsed().as_secs() as i64;
        s
    }
    /// The status for somebody who asks. Between the ticks of the watchdog the machine is read only
    /// from here, so it costs nothing while nobody asks.
    pub async fn fresh_status(self: &Arc<Self>) -> Status {
        let ready = self.state.lock().unwrap().status.stage == Stage::Ready;
        // Somebody waits for this answer to use the model. It does not wait for new values.
        let first = ready && !self.told_ready.swap(true, Ordering::AcqRel);
        if !self.is_fresh(ready) {
            let runner = self.clone();
            let refresh = tokio::spawn(async move { runner.refresh(ready, first).await });
            if !first {
                let _ = tokio::time::timeout(FRESH_WAIT, refresh).await;
            }
        }
        let mut s = self.status();
        if let Some(llama) = &mut s.llama {
            let live = self.d.metrics.live();
            llama.live_gen_tps = live.gen_tps;
            llama.live_prompt_tps = live.prompt_tps;
        }
        s
    }
    fn is_fresh(&self, ready: bool) -> bool {
        let read = self.state.lock().unwrap().read;
        read.is_some_and(|(at, was_ready)| at.elapsed() < FRESH && (was_ready || !ready))
    }
    /// Reads the machine once, also when several ask at the same time.
    ///
    /// During the start only the files of the host: on a card that nobody uses, nvidia-smi can make
    /// the driver switch the card on and off again, and the model load could have to wait for that.
    /// The GPU values are those of the watchdog then.
    ///
    /// The counters of the server stay with the watchdog too. Only the first time they are read
    /// here, so that they do not come up to 30 s after the start.
    async fn refresh(&self, ready: bool, first: bool) {
        let _one = self.refreshing.lock().await;
        if self.is_fresh(ready) {
            return;
        }
        let at = Instant::now();
        let metrics = &self.d.metrics;
        let (host, gpu, llama) = tokio::join!(
            metrics.host(),
            async {
                match ready {
                    true => Some(metrics.gpu().await.ok()),
                    false => None,
                }
            },
            async {
                match first {
                    true => metrics.llama().await.ok(),
                    false => None,
                }
            }
        );
        let mut s = self.state.lock().unwrap();
        s.read = Some((at, ready));
        s.status.host = host.ok();
        if let Some(gpu) = gpu {
            s.status.gpu = gpu;
        }
        if let Some(llama) = llama {
            s.status.llama = Some(s.in_all(llama));
        }
    }
    fn set_stage(&self, stage: Stage, detail: String) {
        let mut s = self.state.lock().unwrap();
        Self::change_stage(&mut s, stage, detail);
    }
    fn change_stage(s: &mut State, stage: Stage, detail: String) {
        let now = Instant::now();
        // The times of the start stay as they were when the engine starts again.
        let first = s.status.timings.ready_at.is_zero();
        if let Some(at) = s.stage_at.filter(|_| first) {
            let seconds = (now - at).as_secs_f64();
            match s.status.stage {
                Stage::Tunnel => s.status.timings.tunnel_s = seconds,
                Stage::Gpu => s.status.timings.gpu_check_s = seconds,
                Stage::Download => s.status.timings.download_s = seconds,
                Stage::Verify => s.status.timings.verify_s = seconds,
                Stage::Load => s.status.timings.load_s = seconds,
                _ => {}
            }
        }
        if stage == Stage::Ready && first {
            s.status.timings.ready_at = GoTime::from_utc(Utc::now());
        }
        s.stage_at = Some(now);
        s.status.stage = stage;
        s.status.stage_detail = detail;
        tracing::info!(service="icepick-agent", stage=stage.as_str(),detail=%s.status.stage_detail,"stage");
    }
    // Boot, watchdog and grace are owned futures. Returning drops them together;
    // there are no detached stage workers that can keep starting processes.
    pub async fn run(self: Arc<Self>, cancel: CancellationToken) -> Result<()> {
        let life = cancel.child_token();
        let _life_guard = life.clone().drop_guard();
        let boot = self.boot(life);
        let watch = self.watch();
        let grace = tokio::time::sleep(self.cfg.fail_grace);
        tokio::pin!(boot, watch, grace);
        let mut failed = false;
        let reason = loop {
            tokio::select! {
                biased;
                _=cancel.cancelled()=>return Err(Error::Cancelled),
                reason=&mut watch=>break reason,
                error=&mut boot, if !failed=> {
                    failed=true; self.set_stage(Stage::Failed,error.to_string());
                    tracing::error!(service="icepick-agent", error=%error,grace_s=self.cfg.fail_grace.as_secs_f64(),"boot failed, terminating after grace");
                    grace.as_mut().reset(Instant::now()+self.cfg.fail_grace);
                },
                _=&mut grace,if failed=>break "failed",
            }
        };
        {
            let mut s = self.state.lock().unwrap();
            s.status.kill_reason = reason.into();
            let detail = s.status.stage_detail.clone();
            Self::change_stage(&mut s, Stage::Terminating, detail);
        }
        // The boot deadline must never cancel deletion.
        let killed = self.d.killer.kill_self(CancellationToken::new());
        tokio::select! { biased; _=cancel.cancelled()=>Err(Error::Cancelled), result=killed=>{ if let Err(e)=result {tracing::error!(service="icepick-agent", error=%e,"kill self");} Ok(()) } }
    }
    async fn boot(&self, life: CancellationToken) -> Error {
        let boot = life.child_token();
        let _guard = boot.clone().drop_guard();
        let deadline = Instant::now() + self.cfg.boot_timeout;
        self.set_stage(Stage::Tunnel, String::new());
        let mut tunnel = match tokio::time::timeout_at(deadline, self.d.tunnel.start(boot.clone(), life.clone())).await {
            Ok(Ok(exit)) => exit,
            Ok(Err(e)) => return Error::msg(format!("tunnel: {e}")),
            Err(_) => return self.boot_timeout(),
        };
        tokio::select! { biased;
            result=&mut tunnel=>Error::msg(format!("cloudflared exited: {}",exit_text(result))),
            error=async {
                let llama=match tokio::time::timeout_at(deadline,self.prepare(boot.clone())).await {
                    Ok(Ok(exit))=>exit,Ok(Err(e))=>return e,Err(_)=>return self.boot_timeout(),
                };
                boot.cancel();
                self.keep(llama,&life).await
            }=>error,
        }
        // Tunnel failure is selected before dropping/cancelling the stage future.
    }
    fn boot_timeout(&self) -> Error {
        Error::msg(format!(
            "{}: boot timeout {:?} during {}: context deadline exceeded",
            self.status().stage.as_str(),
            self.cfg.boot_timeout,
            self.status().stage.as_str()
        ))
    }
    async fn prepare(&self, boot: CancellationToken) -> Result<Exit> {
        self.set_stage(Stage::Gpu, String::new());
        self.d
            .gpu_check
            .check(boot.clone())
            .await
            .map_err(|e| Error::msg(format!("gpu: {e}")))?;
        self.gpu_ok.store(true, Ordering::Release);
        self.set_stage(Stage::Download, String::new());
        // The warm-up lives only as long as the download. Once stopped, it gets a moment to
        // give its GPU memory back.
        let stop = boot.child_token();
        let warmup = self.d.warmup.run(stop.clone());
        let on_progress = |p: DownloadProgress| {
            let mut s = self.state.lock().unwrap();
            if p.verifying && s.status.stage == Stage::Download {
                Self::change_stage(&mut s, Stage::Verify, String::new());
            } else if !p.verifying && s.status.stage == Stage::Verify {
                Self::change_stage(&mut s, Stage::Download, String::new());
            }
            if !p.source.is_empty() {
                s.status.timings.download_source = p.source.clone();
            }
            if p.total > 0 && p.bytes == p.total && p.mbps > 0.0 {
                s.status.timings.download_mbps = p.mbps;
            }
            s.status.download = p;
        };
        let download = self.d.download.run(boot.clone(), &on_progress);
        tokio::pin!(warmup, download);
        let mut warm = false;
        loop {
            tokio::select! { biased;
                result = &mut download => {
                    result.map_err(|e| Error::msg(format!("download: {e}")))?;
                    break;
                }
                () = &mut warmup, if !warm => warm = true,
            }
        }
        if !warm {
            stop.cancel();
            let _ = tokio::time::timeout(WARMUP_STOP, warmup).await;
        }
        self.set_stage(Stage::Load, String::new());
        let exited = loop {
            let mut exited = self.d.llama.start().await.map_err(|e| Error::msg(format!("load: {e}")))?;
            let result = tokio::select! { biased;
                result=&mut exited=>exit_text(result),
                healthy=self.d.llama.wait_healthy(boot.clone())=>{
                    healthy.map_err(|e|Error::msg(format!("load: {e}")))?;
                    break exited;
                }
            };
            let error = format!("llama-server exited while loading: {result}");
            // The prepared cache or a warm-up that still held GPU memory can be the reason.
            if !self.d.warmup.forget() {
                return Err(Error::msg(format!("load: {error}")));
            }
            tracing::warn!(service="icepick-agent", %error, "second try without the gpu warm-up");
        };
        {
            let mut s = self.state.lock().unwrap();
            s.watchdog.set_ready(Utc::now());
            Self::change_stage(&mut s, Stage::Ready, String::new());
        }
        Ok(exited)
    }
    /// Starts the engine again whenever it ends. Comes back when that cannot help any more, with the reason.
    async fn keep(&self, mut engine: Exit, life: &CancellationToken) -> Error {
        let again = &self.cfg.again;
        let mut given_up = self.given_up.subscribe();
        let mut starts = VecDeque::new();
        loop {
            let end = tokio::select! { biased;
                result = &mut engine => exit_text(result),
                why = given_up.wait_for(Option::is_some) => {
                    return Error::msg(why.ok().and_then(|w| w.clone()).unwrap_or_default());
                }
            };
            let mut why = self.ended(&end);
            engine = loop {
                starts.retain(|at: &Instant| at.elapsed() < again.within);
                if starts.len() >= again.times {
                    return Error::msg(why);
                }
                if !starts.is_empty() {
                    tokio::time::sleep(again.pause).await;
                }
                starts.push_back(Instant::now());
                tracing::warn!(service="icepick-agent", why=%why, "the engine starts again");
                match self.start_again(&why, life).await {
                    Ok(Ok(engine)) => break engine,
                    Ok(Err(e)) => why = e.to_string(),
                    Err(e) => return e,
                }
            };
        }
    }
    /// From here on the engine is away. Says why, with its last words.
    fn ended(&self, end: &str) -> String {
        // The numbers of its last seconds are lost, its log is not.
        let worked = self.d.metrics.worked(self.cfg.tick);
        let mut s = self.state.lock().unwrap();
        if worked {
            s.watchdog.worked(Utc::now());
        }
        let why = if s.killed == Some(s.engine) {
            "llama-server did not answer any more".into()
        } else {
            self.with_last_words(format!("llama-server exited: {end}"))
        };
        s.engine += 1;
        s.stands_still();
        s.before = s
            .status
            .llama
            .as_ref()
            .map_or((0, 0), |l| (l.prompt_tokens_total, l.gen_tokens_total));
        Self::change_stage(&mut s, Stage::Load, why.clone());
        why
    }
    fn with_last_words(&self, end: String) -> String {
        match self.d.llama.last_words() {
            last if last.is_empty() => end,
            last => format!("{end}: {last}"),
        }
    }
    /// The outer error: trying once more cannot help.
    async fn start_again(&self, why: &str, life: &CancellationToken) -> Result<Result<Exit>> {
        let again = &self.cfg.again;
        // The same question as at the start, with the CUDA of the engine itself. Without a card the engine would run on the
        // processor, a hundred times too slow, and say that it is ready.
        let card = self.d.gpu_check.check(life.child_token());
        match timeout(again.card, card).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Ok(Err(Error::msg(format!("gpu: {e} ({why})")))),
            Err(_) => {
                return Err(Error::msg(format!("gpu: it does not answer any more ({why})")));
            }
        }
        let mut engine = match self.d.llama.start().await {
            Ok(engine) => engine,
            Err(e) => return Ok(Err(Error::msg(format!("load: {e}")))),
        };
        let healthy = timeout(again.load, self.d.llama.wait_healthy(life.child_token()));
        tokio::select! { biased;
            result = &mut engine => {
                let end = format!("load: llama-server exited while loading: {}", exit_text(result));
                return Ok(Err(Error::msg(self.with_last_words(end))));
            }
            healthy = healthy => {
                if !matches!(healthy, Ok(Ok(()))) {
                    self.d.llama.kill();
                    return Err(Error::msg(format!("load: not ready again after {:?} ({why})", again.load)));
                }
            }
        }
        self.set_stage(Stage::Ready, String::new());
        Ok(Ok(engine))
    }
    async fn watch(&self) -> &'static str {
        let mut tick = tokio::time::interval(self.cfg.tick.max(Duration::from_millis(1)));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last = Instant::now();
        loop {
            tick.tick().await;
            let since = last.elapsed();
            last = Instant::now();
            if let Some(reason) = self.tick(since).await {
                return reason;
            }
        }
    }
    /// `since`: the time since the last one.
    async fn tick(&self, since: Duration) -> Option<&'static str> {
        let now = Utc::now();
        let at = Instant::now();
        let (ready, engine) = {
            let s = self.state.lock().unwrap();
            (s.status.stage == Stage::Ready, s.engine)
        };
        let llama = if ready { self.d.metrics.llama().await.ok() } else { None };
        let gpu = if self.gpu_ok.load(Ordering::Acquire) {
            self.d.metrics.gpu().await.ok()
        } else {
            None
        };
        let host = self.d.metrics.host().await.ok();
        let silent = ready && llama.is_none();
        let worked = silent && self.d.metrics.worked(since);
        let (decision, here) = {
            let mut s = self.state.lock().unwrap();
            // Otherwise it has ended or started since we asked, and its numbers do not count.
            if ready && s.engine == engine {
                let llama = llama.map(|l| s.in_all(l));
                s.watchdog.observe(match &llama {
                    Some(l) => watchdog::Sample {
                        at: now,
                        ok: true,
                        worked: false,
                        processing: l.requests_processing,
                        deferred: l.requests_deferred,
                        prompt_tokens: l.prompt_tokens_total,
                        gen_tokens: l.gen_tokens_total,
                    },
                    None => watchdog::Sample {
                        at: now,
                        worked,
                        ..Default::default()
                    },
                });
                match llama {
                    Some(_) => s.status.llama = llama,
                    None => s.stands_still(),
                }
            }
            let decision = s.watchdog.decide(
                now,
                &watchdog::Config {
                    idle: self.cfg.idle,
                    expires_at: self.cfg.expires_at,
                },
            );
            s.status.gpu = gpu;
            s.status.host = host;
            s.read = Some((at, ready));
            s.status.metrics_failures = s.watchdog.failed_samples();
            s.status.idle_s = s.watchdog.idle_for(now).as_secs() as i64;
            s.status.kill_in_s = decision.kill_in().as_secs() as i64;
            if s.status.stage != Stage::Terminating {
                s.status.kill_reason = decision.reason().as_str().into();
            }
            let here = s.status.stage == Stage::Ready && s.engine == engine;
            (decision, here)
        };
        match decision {
            // A new engine gets the chance to give numbers again.
            watchdog::Decision::Kill {
                reason: watchdog::Reason::Blind,
            } if !here => {}
            // As a failure, which the app sees for two minutes: at Lium only the app can end the machine.
            watchdog::Decision::Kill {
                reason: watchdog::Reason::Blind,
            } => {
                let minutes = self.cfg.idle.as_secs() / 60;
                self.give_up(format!(
                    "llama-server gave no numbers and showed no work for {minutes} minutes"
                ));
            }
            watchdog::Decision::Kill { reason } => return Some(reason.as_str()),
            watchdog::Decision::Wait { .. } if silent && !worked => self.end_if_it_hangs(engine).await,
            watchdog::Decision::Wait { .. } => {}
        }
        None
    }
    /// The numbers wait for the main loop of the engine, `/health` does not. If that is silent too and the log shows no work, nobody
    /// is there any more. Then it is killed, and [`Runner::keep`] starts the next one.
    async fn end_if_it_hangs(&self, engine: u32) {
        let limit = self.cfg.again.hangs;
        let health = self.d.llama.wait_healthy(CancellationToken::new());
        if matches!(timeout(limit, health).await, Ok(Ok(()))) || self.d.metrics.worked(limit) {
            return;
        }
        let mut s = self.state.lock().unwrap();
        if s.status.stage != Stage::Ready || s.engine != engine {
            return;
        }
        if s.killed.replace(engine) == Some(engine) {
            // Not even SIGKILL ends it: it waits for the driver.
            drop(s);
            return self.give_up("gpu: llama-server hangs in the driver and cannot be ended".into());
        }
        self.d.llama.kill();
    }
    fn give_up(&self, why: String) {
        self.given_up.send_if_modified(|given_up| {
            let first = given_up.is_none();
            given_up.get_or_insert(why);
            first
        });
    }
}
impl State {
    /// The numbers of this engine, on top of those before it.
    fn in_all(&self, mut llama: LlamaMetrics) -> LlamaMetrics {
        llama.prompt_tokens_total += self.before.0;
        llama.gen_tokens_total += self.before.1;
        llama
    }
    /// Without numbers the totals stay, and nothing else is known.
    fn stands_still(&mut self) {
        self.status.llama = self.status.llama.take().map(|l| LlamaMetrics {
            prompt_tokens_total: l.prompt_tokens_total,
            gen_tokens_total: l.gen_tokens_total,
            ..Default::default()
        });
    }
}
fn exit_text(result: std::result::Result<Result<()>, oneshot::error::RecvError>) -> String {
    match result {
        Ok(Ok(())) => "<nil>".into(),
        Ok(Err(e)) => e.to_string(),
        Err(_) => "exit monitor closed".into(),
    }
}
#[async_trait]
impl Metrics for crate::metrics::Collector {
    async fn llama(&self) -> Result<LlamaMetrics> {
        Self::llama(self).await
    }
    async fn gpu(&self) -> Result<Gpu> {
        Self::gpu(self).await
    }
    async fn host(&self) -> Result<Host> {
        Self::host(self).await
    }
    fn live(&self) -> LiveSpeed {
        Self::live(self)
    }
    fn worked(&self, within: Duration) -> bool {
        Self::worked(self, within)
    }
}
#[async_trait]
impl Killer for crate::selfkill::RetryKiller {
    async fn kill_self(&self, cancel: CancellationToken) -> Result<()> {
        Self::kill_self(self, cancel).await
    }
}

#[cfg(test)]
mod again_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use std::sync::atomic::AtomicUsize;
    fn start(d: Deps, c: RunnerConfig) -> (Arc<Runner>, CancellationToken, tokio::task::JoinHandle<Result<()>>) {
        let r = Runner::new(d, c);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(r.clone().run(cancel.clone()));
        (r, cancel, task)
    }
    async fn failed(d: Deps, c: RunnerConfig, needle: &str) {
        let (r, _, task) = start(d, c);
        wait_done(task).await.unwrap();
        let s = r.status();
        assert_eq!(s.stage, Stage::Terminating);
        assert!(s.stage_detail.contains(needle), "{} missing {needle}", s.stage_detail);
        assert_eq!(s.kill_reason, "failed");
    }
    #[tokio::test]
    async fn happy_path() {
        let k = Arc::new(FakeKiller::default());
        let (r, c, task) = start(fake_deps(k.clone()), cfg());
        wait_stage(&r, Stage::Ready).await;
        tokio::time::sleep(Duration::from_millis(15)).await;
        let s = r.status();
        assert_eq!(s.model, "qwen4-q4");
        assert_eq!(s.download.bytes, 5);
        assert!(s.llama.is_some());
        assert!(s.gpu.is_some());
        assert!(s.host.is_none());
        assert_eq!(k.calls.load(Ordering::SeqCst), 0);
        c.cancel();
        assert!(matches!(wait_done(task).await, Err(Error::Cancelled)));
    }
    #[tokio::test]
    async fn status_timings_record_stage_seconds() {
        let (r, c, task) = start(fake_deps(Arc::new(FakeKiller::default())), cfg());
        let s = wait_stage(&r, Stage::Ready).await;
        assert!(!s.timings.ready_at.is_zero());
        assert!(s.timings.gpu_check_s >= 0.0);
        c.cancel();
        let _ = wait_done(task).await;
    }
    /// Milliseconds from the start until the model load starts, with this warm-up and a 60 ms download.
    async fn load_after(warmup: FakeWarmup) -> u128 {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.warmup = Arc::new(warmup);
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| {
                Box::pin(async {
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    Ok(())
                })
            }),
        });
        let at = Instant::now();
        let (r, c, task) = start(d, cfg());
        while r.status().stage != Stage::Ready {
            assert!(at.elapsed() < Duration::from_secs(10), "never ready");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let ms = at.elapsed().as_millis();
        c.cancel();
        let _ = wait_done(task).await;
        ms
    }
    #[tokio::test]
    async fn warmup_runs_beside_the_download_and_ends_with_it() {
        // Done early: it adds nothing.
        let quick = FakeWarmup {
            run: Box::new(|_| Box::pin(tokio::time::sleep(Duration::from_millis(50)))),
            blame: AtomicUsize::new(0),
        };
        assert!(load_after(quick).await < 1000);
        // Too slow: it is told to stop when the download ends, and the load waits for that only.
        let stopped = Arc::new(AtomicBool::new(false));
        let seen = stopped.clone();
        let slow = FakeWarmup {
            run: Box::new(move |c| {
                let seen = seen.clone();
                Box::pin(async move {
                    c.cancelled().await;
                    seen.store(true, Ordering::SeqCst);
                })
            }),
            blame: AtomicUsize::new(0),
        };
        assert!(load_after(slow).await < 1000);
        assert!(stopped.load(Ordering::SeqCst));
    }
    #[tokio::test(start_paused = true)]
    async fn a_warmup_that_does_not_stop_cannot_block_the_load() {
        let stuck = FakeWarmup {
            run: Box::new(|_| Box::pin(std::future::pending())),
            blame: AtomicUsize::new(0),
        };
        let ms = load_after(stuck).await;
        assert!((2000..3000).contains(&ms), "{ms}");
    }
    #[tokio::test]
    async fn a_failed_download_does_not_wait_for_the_warmup() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.warmup = Arc::new(FakeWarmup {
            run: Box::new(|_| Box::pin(std::future::pending())),
            blame: AtomicUsize::new(0),
        });
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| Box::pin(async { Err(Error::msg("sha mismatch")) })),
        });
        let at = Instant::now();
        failed(d, cfg(), "sha mismatch").await;
        assert!(at.elapsed() < Duration::from_secs(1));
    }
    #[tokio::test]
    async fn download_fails() {
        let k = Arc::new(FakeKiller::default());
        let mut d = fake_deps(k.clone());
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| Box::pin(async { Err(Error::msg("sha mismatch")) })),
        });
        failed(d, cfg(), "sha mismatch").await;
        assert_eq!(k.calls.load(Ordering::SeqCst), 1);
    }
    #[tokio::test]
    async fn download_hangs_hits_boot_timeout() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| Box::pin(std::future::pending())),
        });
        let mut c = cfg();
        c.boot_timeout = Duration::from_millis(30);
        failed(d, c, "boot timeout").await;
    }
    #[tokio::test]
    async fn never_healthy() {
        let k = Arc::new(FakeKiller::default());
        let mut d = fake_deps(k.clone());
        d.llama = Arc::new(FakeLlama {
            start: Box::new(|| Box::pin(async { Ok(timed_exit(Duration::from_secs(30), "late")) })),
            healthy: Box::new(|_| Box::pin(std::future::pending())),
        });
        let mut c = cfg();
        c.boot_timeout = Duration::from_millis(30);
        failed(d, c, "boot timeout").await;
        assert_eq!(k.calls.load(Ordering::SeqCst), 1);
    }
    #[tokio::test]
    async fn llama_exits_after_ready() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.llama = Arc::new(FakeLlama {
            start: Box::new(|| Box::pin(async { Ok(timed_exit(Duration::from_millis(25), "bad exit")) })),
            healthy: Box::new(|_| Box::pin(async { Ok(()) })),
        });
        failed(d, cfg(), "llama-server exited: bad exit").await;
    }
    #[tokio::test]
    async fn no_gpu_fails_before_download() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.gpu_check = Arc::new(FakeGpu {
            check: Box::new(|_| Box::pin(async { Err(Error::msg("no CUDA")) })),
        });
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| Box::pin(async { panic!("download before GPU") })),
        });
        failed(d, cfg(), "gpu: no CUDA").await;
    }
    #[tokio::test]
    async fn llama_exits_while_loading() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.llama = Arc::new(FakeLlama {
            start: Box::new(|| Box::pin(async { Ok(timed_exit(Duration::from_millis(10), "OOM")) })),
            healthy: Box::new(|_| Box::pin(std::future::pending())),
        });
        failed(d, cfg(), "exited while loading: OOM").await;
    }
    /// Loads that end `bad` times before one works, after a warm-up. Returns the number of loads.
    async fn loads(bad: usize, want: Stage) -> usize {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.warmup = Arc::new(FakeWarmup {
            run: Box::new(|_| Box::pin(async {})),
            blame: AtomicUsize::new(1),
        });
        let count = Arc::new(AtomicUsize::new(0));
        let (n, m) = (count.clone(), count.clone());
        d.llama = Arc::new(FakeLlama {
            start: Box::new(move || {
                let last = n.fetch_add(1, Ordering::SeqCst) >= bad;
                Box::pin(async move {
                    let after = if last { 60_000 } else { 5 };
                    Ok(timed_exit(Duration::from_millis(after), "no memory"))
                })
            }),
            healthy: Box::new(move |_| {
                let good = m.load(Ordering::SeqCst) > bad;
                Box::pin(async move {
                    if !good {
                        std::future::pending::<()>().await;
                    }
                    Ok(())
                })
            }),
        });
        let (r, c, task) = start(d, cfg());
        wait_stage(&r, want).await;
        c.cancel();
        let _ = wait_done(task).await;
        count.load(Ordering::SeqCst)
    }
    #[tokio::test]
    async fn a_load_that_fails_after_a_warmup_gets_one_more_try() {
        assert_eq!(loads(1, Stage::Ready).await, 2);
        assert_eq!(loads(5, Stage::Failed).await, 2);
    }
    async fn tunnel_failure() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.tunnel = Arc::new(FakeTunnel {
            start: Box::new(|_, _| Box::pin(async { Ok(timed_exit(Duration::from_millis(2), "tunnel died")) })),
        });
        d.download = Arc::new(FakeDownload {
            run: Box::new(|c, _| {
                Box::pin(async move {
                    c.cancelled().await;
                    Err(Error::Cancelled)
                })
            }),
        });
        failed(d, cfg(), "cloudflared exited: tunnel died").await;
    }
    #[tokio::test]
    async fn tunnel_exit_during_download() {
        tunnel_failure().await;
    }
    #[tokio::test]
    async fn tunnel_exit_is_the_reported_cause() {
        for _ in 0..30 {
            tunnel_failure().await;
        }
    }
    #[tokio::test]
    async fn stage_detail_bad_host_markers() {
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| Box::pin(async { Err(Error::msg("host: download too slow: 2 MB/s")) })),
        });
        failed(d, cfg(), "download: host: download too slow:").await;
    }
    #[tokio::test]
    async fn expires_during_download() {
        let k = Arc::new(FakeKiller::default());
        let mut d = fake_deps(k.clone());
        d.download = Arc::new(FakeDownload {
            run: Box::new(|_, _| Box::pin(std::future::pending())),
        });
        let mut c = cfg();
        c.expires_at = Utc::now() + chrono::TimeDelta::milliseconds(30);
        let (r, _, task) = start(d, c);
        wait_done(task).await.unwrap();
        assert_eq!(r.status().kill_reason, "expired");
        assert_eq!(k.calls.load(Ordering::SeqCst), 1);
    }
    #[tokio::test]
    async fn expired_at_start() {
        let k = Arc::new(FakeKiller::default());
        let mut c = cfg();
        c.expires_at = Utc::now() - chrono::TimeDelta::seconds(1);
        let (r, _, task) = start(fake_deps(k.clone()), c);
        wait_done(task).await.unwrap();
        assert_eq!(r.status().kill_reason, "expired");
        assert_eq!(k.calls.load(Ordering::SeqCst), 1);
    }
    #[tokio::test]
    async fn idle_kill_once() {
        let k = Arc::new(FakeKiller::default());
        let mut c = cfg();
        c.idle = Duration::from_millis(40);
        let (r, _, task) = start(fake_deps(k.clone()), c);
        wait_done(task).await.unwrap();
        assert_eq!(r.status().kill_reason, "idle");
        assert_eq!(k.calls.load(Ordering::SeqCst), 1);
    }
    #[tokio::test]
    async fn busy_not_killed() {
        let k = Arc::new(FakeKiller::default());
        let mut d = fake_deps(k.clone());
        let n = std::sync::atomic::AtomicI64::new(0);
        d.metrics = Arc::new(FakeMetrics {
            llama: Box::new(move || {
                Ok(LlamaMetrics {
                    prompt_tokens_total: n.fetch_add(1, Ordering::SeqCst),
                    ..Default::default()
                })
            }),
        });
        let mut cfg = cfg();
        cfg.idle = Duration::from_millis(40);
        let (r, c, task) = start(d, cfg);
        wait_stage(&r, Stage::Ready).await;
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(k.calls.load(Ordering::SeqCst), 0);
        c.cancel();
        let _ = wait_done(task).await;
    }
    /// Counts how often the machine is read. The numbers it gives are those counts.
    #[derive(Default)]
    struct Counting {
        llama: AtomicUsize,
        gpu: AtomicUsize,
        host: AtomicUsize,
        gpu_takes: Duration,
    }
    impl Counting {
        fn calls(&self) -> [usize; 3] {
            [&self.llama, &self.gpu, &self.host].map(|n| n.load(Ordering::SeqCst))
        }
    }
    #[async_trait]
    impl Metrics for Counting {
        async fn llama(&self) -> Result<LlamaMetrics> {
            let n = self.llama.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(LlamaMetrics {
                gen_tokens_total: n as i64,
                ..Default::default()
            })
        }
        async fn gpu(&self) -> Result<Gpu> {
            tokio::time::sleep(self.gpu_takes).await;
            let n = self.gpu.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(Gpu {
                power_w: Some(n as f64),
                ..Default::default()
            })
        }
        async fn host(&self) -> Result<Host> {
            let n = self.host.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(Host {
                threads: Some(n as i64),
                ..Default::default()
            })
        }
        fn live(&self) -> LiveSpeed {
            LiveSpeed {
                gen_tps: Some(400.0),
                prompt_tps: None,
            }
        }
        fn worked(&self, _: Duration) -> bool {
            false
        }
    }
    /// A runner whose watchdog ticked once at the start and not again during the test.
    async fn asked(metrics: Counting, download: Duration) -> (Arc<Runner>, Arc<Counting>, CancellationToken) {
        let metrics = Arc::new(metrics);
        let mut d = fake_deps(Arc::new(FakeKiller::default()));
        d.metrics = metrics.clone();
        d.download = Arc::new(FakeDownload {
            run: Box::new(move |_, _| {
                Box::pin(async move {
                    tokio::time::sleep(download).await;
                    Ok(())
                })
            }),
        });
        let mut c = cfg();
        c.tick = Duration::from_secs(3000);
        c.boot_timeout = Duration::from_secs(3000);
        let (r, cancel, _) = start(d, c);
        tokio::time::sleep(Duration::from_millis(1)).await;
        (r, metrics, cancel)
    }
    async fn seconds(n: f64) {
        tokio::time::sleep(Duration::from_secs_f64(n)).await;
    }
    #[tokio::test(start_paused = true)]
    async fn the_machine_is_read_only_when_somebody_asks() {
        let (r, m, _stop) = asked(Counting::default(), Duration::ZERO).await;
        assert_eq!(r.status().stage, Stage::Ready);
        let boot = m.calls();
        seconds(600.0).await;
        assert_eq!(m.calls(), boot, "nobody asked");
        // The first answer starts the reading, and gets the counters of the server once.
        r.fresh_status().await;
        seconds(0.1).await;
        let [llama, gpu, host] = m.calls();
        assert_eq!([llama, gpu, host], [boot[0] + 1, boot[1] + 1, boot[2] + 1]);
        // Somebody asks every second for a minute.
        for _ in 0..60 {
            let before = m.calls();
            let s = r.fresh_status().await;
            let now = m.calls();
            assert_eq!(s.gpu.unwrap().power_w, Some(now[1] as f64));
            assert_eq!(s.host.unwrap().threads, Some(now[2] as i64));
            assert_eq!(s.llama.unwrap().live_gen_tps, Some(400.0));
            assert!(now[1] - before[1] <= 1);
            seconds(1.0).await;
        }
        let [llama_now, gpu_now, _] = m.calls();
        assert_eq!(llama_now, llama, "the engine is left alone");
        assert!((14..=15).contains(&(gpu_now - gpu)), "{}", gpu_now - gpu);
        // After a pause the next answer has new values already.
        seconds(100.0).await;
        let s = r.fresh_status().await;
        assert_eq!(s.gpu.unwrap().power_w, Some(gpu_now as f64 + 1.0));
    }
    #[tokio::test(start_paused = true)]
    async fn many_who_ask_share_one_reading() {
        let slow = Counting {
            gpu_takes: Duration::from_millis(80),
            ..Default::default()
        };
        let (r, m, _stop) = asked(slow, Duration::ZERO).await;
        r.fresh_status().await;
        seconds(10.0).await;
        let before = m.calls()[1];
        let ask = || r.fresh_status();
        let (a, b, c) = tokio::join!(ask(), ask(), ask());
        for s in [a, b, c] {
            assert_eq!(s.gpu.unwrap().power_w, Some(before as f64 + 1.0));
        }
        assert_eq!(m.calls()[1], before + 1);
    }
    #[tokio::test(start_paused = true)]
    async fn asking_does_not_disturb_the_start() {
        let slow = Counting {
            gpu_takes: Duration::from_millis(500),
            ..Default::default()
        };
        let (r, m, _stop) = asked(slow, Duration::from_secs(100)).await;
        seconds(1.0).await;
        let gpu = m.calls()[1];
        for _ in 0..30 {
            let s = r.fresh_status().await;
            assert_eq!(s.stage, Stage::Download);
            assert_eq!(s.host.unwrap().threads, Some(m.calls()[2] as i64));
            seconds(3.0).await;
        }
        assert!(m.calls()[2] >= 15, "the host is read during the download");
        assert_eq!(m.calls()[1], gpu, "the card is not");
        seconds(10.0).await;
        // The answer that says "ready" does not wait for nvidia-smi, the next one has its values.
        let at = Instant::now();
        let s = r.fresh_status().await;
        assert_eq!((s.stage, at.elapsed()), (Stage::Ready, Duration::ZERO));
        seconds(1.0).await;
        let s = r.fresh_status().await;
        assert_eq!(s.gpu.unwrap().power_w, Some(gpu as f64 + 1.0));
        assert_eq!(s.llama.unwrap().gen_tokens_total, 1);
    }
    #[tokio::test(start_paused = true)]
    async fn a_hanging_card_does_not_block_the_answer() {
        let stuck = Counting {
            gpu_takes: Duration::from_secs(3600),
            ..Default::default()
        };
        let (r, m, _stop) = asked(stuck, Duration::ZERO).await;
        r.fresh_status().await;
        for _ in 0..5 {
            seconds(5.0).await;
            let at = Instant::now();
            assert_eq!(r.fresh_status().await.stage, Stage::Ready);
            assert!(at.elapsed() <= FRESH_WAIT);
        }
        assert_eq!(m.calls()[1], 0, "one call hangs, and no second one starts");
    }
}
