//! Rent a GPU: say the price, ask, start, and wait until the model answers.
use crate::{
    Code, Fail, Said, Terminal, World, report,
    session::{Miss, Session, TAKEN},
};
use futures::StreamExt;
use icepick_model::{Ai, Backend, Command, EDITION, Effort, GpuPreference, OfferId, Phase, Snapshot, Usd, market};
use icepick_view::{
    Act, Ask, Doubt, Now, RailView, StepsView, StoppingView, Tone,
    format::{hourly, money},
    question,
    steps::{StepRow, StepState, Timer},
};
use std::{sync::Arc, time::Duration};

/// A clock on the screen moves once a second.
const TICK: Duration = Duration::from_secs(1);

pub(crate) async fn up(
    world: &World,
    yes: bool,
    wanted: Option<OfferId>,
    ai: Option<Ai>,
    effort: Option<Effort>,
    vpn: Option<bool>,
    gpu: Option<GpuPreference>,
) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.free().await?;
    if let Some(on) = offer_of(&s.phase) {
        if wanted.as_ref().is_some_and(|id| *id != on) {
            return Err(another(&s, &session));
        }
        same_model(&s, ai)?;
        same_vpn(&s, vpn)?;
        same_gpu(&s, gpu)?;
        if let Some(effort) = effort {
            validate_effort(s.ai(), effort)?;
            session.set_effort(s.ai(), effort).await?;
        }
        world
            .terminal
            .news("A GPU is already running or starting. No new GPU rented.");
    } else {
        let target_ai = ai.unwrap_or(s.settings.ai);
        if let Some(effort) = effort {
            validate_effort(target_ai, effort)?;
        }
        let effective_vpn = vpn.unwrap_or(s.settings.vpn);
        if effective_vpn && s.settings.vpn_port == s.settings.port {
            return Err(Fail::new(
                Code::WrongUse,
                format!(
                    "VPN port ({}) cannot be the same as local API port ({}).",
                    s.settings.vpn_port, s.settings.port
                ),
            ));
        }
        let command = session.agree(yes, wanted.as_ref(), ai, vpn, gpu).await?;
        if let Some(effort) = effort {
            session.set_effort(target_ai, effort).await?;
        }
        session.start(command).await?;
    }
    session.follow().await
}
pub(crate) fn validate_effort(ai: Ai, effort: Effort) -> Result<(), Fail> {
    let supported = ai.facts().efforts;
    if supported.contains(&effort) {
        return Ok(());
    }
    let list = supported.iter().map(|e| e.as_str()).collect::<Vec<_>>().join(", ");
    Err(Fail::new(
        Code::WrongUse,
        format!(
            "{} does not support {} reasoning effort. Use {list}.",
            ai.name(),
            effort.as_str()
        ),
    ))
}
/// The offer that is rented, or that a start is about to rent.
pub(crate) fn offer_of(phase: &Phase) -> Option<OfferId> {
    match phase {
        Phase::Starting(x) => Some(x.offer.id.clone()),
        phase => phase.rental().map(|r| r.offer.id.clone()),
    }
}
pub(crate) fn another(s: &Snapshot, session: &Session) -> Fail {
    let on = RailView::of(s, None, session.now()).place;
    Fail::at(s, format!("Another GPU is on: {on}. Stop it first: {} down", EDITION.id))
}

/// A GPU keeps its model until it is off.
pub(crate) fn same_model(s: &Snapshot, wanted: Option<Ai>) -> Result<(), Fail> {
    match wanted.filter(|ai| *ai != s.ai()) {
        None => Ok(()),
        Some(ai) => Err(Fail::at(
            s,
            format!(
                "GPU is running {}, not {}. Stop it first: {} down",
                s.ai().id(),
                ai.id(),
                EDITION.id
            ),
        )),
    }
}
/// GPU VPN is fixed when the pod boots; switching requires restarting the GPU.
fn same_vpn(s: &Snapshot, wanted: Option<bool>) -> Result<(), Fail> {
    let Some(wanted) = wanted else { return Ok(()) };
    let running = match &s.phase {
        Phase::Ready(r) => r.vpn || r.rental.vpn_port().is_some(),
        phase => phase.rental().is_some_and(|r| r.vpn_port().is_some()),
    };
    if wanted == running {
        return Ok(());
    }
    let state = if running { "with" } else { "without" };
    Err(Fail::at(
        s,
        format!("GPU is running {state} GPU VPN. Stop it first: {} down", EDITION.id),
    ))
}
/// A running GPU keeps its card until it is stopped.
fn same_gpu(s: &Snapshot, wanted: Option<GpuPreference>) -> Result<(), Fail> {
    let Some(pref) = wanted else { return Ok(()) };
    let running = match &s.phase {
        Phase::Starting(x) => Some(&x.offer.gpu),
        phase => phase.rental().map(|r| r.gpu()),
    };
    match running {
        Some(gpu) if !pref.matches(gpu) => Err(Fail::at(
            s,
            format!(
                "GPU is running {}, not {}. Stop it first: {} down",
                gpu.name,
                pref.label(),
                EDITION.id
            ),
        )),
        _ => Ok(()),
    }
}

impl Session {
    /// The state from which a start is possible. A GPU that is on, or on its way, stays as it is.
    pub async fn free(&self) -> Result<Arc<Snapshot>, Fail> {
        let s = self.checked().await?;
        // It does not hold up a start, but the user should know.
        if let Some(doubt) = Doubt::of(&s).filter(|doubt| !doubt.asking) {
            self.world.terminal.news(&format!("{}.", doubt.sentence()));
        }
        let quiet = |s: &Snapshot| !matches!(s.phase, Phase::Stopping(_));
        // The engine ends every stop, one way or the other, after little more than three minutes at the latest.
        let s = self.until(Duration::from_secs(240), quiet).await.map_err(|_| self.lost())?;
        match &s.phase {
            Phase::Failed(f) if f.rental.is_some() => Err(Fail::of(f, &s, self.now())),
            Phase::Failed(_) => {
                // A start that went wrong before. Behind it is the market.
                self.remote.send(Command::Dismiss);
                let open = |s: &Snapshot| !matches!(s.phase, Phase::Failed(_));
                self.until(TAKEN, open).await.map_err(|_| self.lost())
            }
            _ => Ok(s),
        }
    }
    /// Says what a start would rent, and asks. The price that was agreed to is the price of the start.
    async fn agree(
        &self,
        yes: bool,
        wanted: Option<&OfferId>,
        ai: Option<Ai>,
        vpn: Option<bool>,
        gpu: Option<GpuPreference>,
    ) -> Result<Command, Fail> {
        loop {
            let (command, deal) = self.deal(wanted, ai, vpn, gpu).await?;
            if yes {
                self.world.terminal.news(&format!("Renting {deal}"));
                return Ok(command);
            }
            if !self.world.terminal.live() {
                let text = format!("Would rent {deal} Non-interactive terminal; pass --yes to confirm.");
                return Err(Fail::new(Code::WrongUse, text));
            }
            if !self.world.terminal.yes(&format!("{deal} Rent it?")).await {
                return Err(Fail::new(Code::Failed, "Nothing is rented."));
            }
            if self.deal(wanted, ai, vpn, gpu).await?.1 == deal {
                return Ok(command);
            }
            self.world.terminal.news("Offers changed while waiting.");
        }
    }
    async fn deal(
        &self,
        wanted: Option<&OfferId>,
        ai: Option<Ai>,
        vpn: Option<bool>,
        gpu: Option<GpuPreference>,
    ) -> Result<(Command, String), Fail> {
        let s = self.market().await;
        deal(&s, wanted, ai, vpn, gpu, self.now())
    }
    /// Saves the default reasoning effort for `ai` and waits until the owner reflects it.
    pub async fn set_effort(&self, ai: Ai, effort: Effort) -> Result<(), Fail> {
        let s = self.snapshot();
        if s.settings.effort(ai) == effort {
            return Ok(());
        }
        self.remote.send(Command::SaveSettings(s.settings.with_effort(ai, effort)));
        self.until(TAKEN, |s| s.settings.effort(ai) == effort)
            .await
            .map(|_| ())
            .map_err(|miss| match miss {
                Miss::Late => Fail::at(&self.snapshot(), "Could not update reasoning effort."),
                Miss::Ended => self.lost(),
            })
    }
    /// Comes back when the engine has begun.
    pub async fn start(&self, command: Command) -> Result<(), Fail> {
        let wanted = match &command {
            Command::Start(wanted) | Command::StartWith(_, wanted) | Command::StartOptions { offer: wanted, .. } => {
                wanted.clone()
            }
            _ => None,
        };
        self.remote.send(command);
        let s = self
            .until(TAKEN, |s| !matches!(s.phase, Phase::Off { .. }))
            .await
            .map_err(|miss| match miss {
                Miss::Late => Fail::at(&self.snapshot(), format!("Nothing is rented. {}.", self.last_log_line())),
                // The request may have left.
                Miss::Ended => Fail {
                    code: Code::MayCost,
                    ..self.lost()
                },
            })?;
        match offer_of(&s.phase) {
            // Another command was faster.
            Some(on) if wanted.is_some_and(|id| id != on) => Err(another(&s, self)),
            _ => Ok(()),
        }
    }
    /// Shows the steps until the model answers, or until it is clear that it will not.
    async fn follow(&self) -> Result<Said, Fail> {
        let (mut updates, mut tick) = (self.remote.updates(), tokio::time::interval(TICK));
        let mut progress = Progress::new(&*self.world.terminal);
        loop {
            let s = tokio::select! {
                s = updates.next() => s.ok_or_else(|| self.lost())?,
                _ = tick.tick() => self.snapshot(),
                () = self.world.terminal.interrupted() => {
                    if self.cancel().await? {
                        let end = self.stop().await?;
                        return Err(Fail::new(Code::Failed, format!("Start cancelled. {}", end.text)));
                    }
                    self.snapshot()
                }
            };
            match &s.phase {
                Phase::Starting(x) => {
                    let view = StepsView::of(x, self.now());
                    progress.show(&view.steps, &view.timer, &view.note);
                }
                Phase::Stopping(x) => {
                    let view = StoppingView::of(x, self.now());
                    progress.show(&view.steps, &view.timer, &view.note);
                }
                Phase::Ready(_) => return Ok(report::status(&s, self.now())),
                Phase::Failed(f) => return Err(Fail::of(f, &s, self.now())),
                Phase::Off { .. } | Phase::Setup => {
                    let text = format!("Start was stopped elsewhere. {}", report::status(&s, self.now()).text);
                    return Err(Fail::new(Code::Failed, text));
                }
                Phase::Checking { .. } => {}
            }
        }
    }
    /// After Ctrl+C: should the start end too?
    async fn cancel(&self) -> Result<bool, Fail> {
        let Some(ask) = question(Ask::Stop, &self.snapshot(), self.now()) else {
            return Ok(false);
        };
        let (terminal, ask) = (&self.world.terminal, format!("{} {}", ask.title, ask.text));
        let answer = async {
            if !terminal.live() {
                return None;
            }
            tokio::select! {
                yes = terminal.yes(&ask) => Some(yes),
                () = terminal.interrupted() => None,
            }
        };
        answer.await.ok_or_else(|| {
            let text = format!(
                "Start continues in the background, and the GPU costs money. Run \"{us} up\" to watch or \"{us} down\" to stop it.",
                us = EDITION.id
            );
            Fail::new(Code::MayCost, text)
        })
    }
}

/// What a start would rent, for how much, and the command for it. `ai`, `vpn`, and `gpu` override settings for one start only.
pub(crate) fn deal(
    s: &Snapshot,
    wanted: Option<&OfferId>,
    ai: Option<Ai>,
    vpn: Option<bool>,
    gpu: Option<GpuPreference>,
    now: Now,
) -> Result<(Command, String), Fail> {
    // Without the doubt, which has the place of the price in the left column. The user has read it before.
    let mut settings = s.settings.with_ai(ai.unwrap_or(s.settings.ai));
    if let Some(gpu) = gpu {
        settings.gpu = gpu;
    }
    let certain = Snapshot {
        unsure: vec![],
        settings,
        ..s.clone()
    };
    let s = &certain;
    if let Some(hit) = icepick_model::stats::enforced_budget_hit(&s.history, None, &s.settings, now.at, (now.zone)(now.at)) {
        return Err(Fail::new(
            Code::Failed,
            format!(
                "{} spending limit reached ({} / {}). Raise or clear the limit in Stats.",
                hit.name(),
                money(hit.spent()),
                money(hit.limit())
            ),
        ));
    }
    let rail = RailView::of(&certain, wanted, now);
    let Some(Act::Send(Command::Start(pick))) = rail.button.act else {
        let place = if wanted.is_some() {
            format!(" {}.", rail.place)
        } else {
            String::new()
        };
        let why = if s.accounts.is_empty() {
            crate::show::no_provider()
        } else {
            rail.end.text.to_string()
        };
        return Err(Fail::new(Code::Failed, format!("Nothing is rented.{place} {why}.")));
    };
    let model = ai.map_or_else(String::new, |ai| format!(" Model: {}.", ai.credit()));
    let command = match (ai, vpn, gpu) {
        (_, Some(_), _) | (_, _, Some(_)) => Command::StartOptions {
            offer: pick,
            ai,
            vpn,
            gpu,
        },
        (Some(ai), None, None) => Command::StartWith(ai, pick),
        (None, None, None) => Command::Start(pick),
    };
    let rest = if wanted.is_none() { next_best(s) } else { String::new() };
    Ok((
        command,
        format!("{}, {}. {}.{model}{rest}", rail.place, rail.end.text, rail.end.more),
    ))
}
/// "Best pick" goes on with the next one if the first is gone, so its price belongs to the question.
fn next_best(s: &Snapshot) -> String {
    let others = market::fallbacks_for(&s.market.offers, &s.accounts, s.settings.ai, s.settings.gpu)
        .into_iter()
        .skip(1);
    let (prices, fees): (Vec<_>, Vec<_>) = others.map(|o| (o.price, o.download_cost(s.settings.ai))).unzip();
    let Some(price) = prices.into_iter().max() else {
        return String::new();
    };
    let fee = fees.into_iter().max().filter(|fee| *fee >= Usd::cents(1));
    let fee = fee
        .map(|fee| format!(" and a download fee of up to {}", money(fee)))
        .unwrap_or_default();
    format!(" If unavailable, the next best offer is used, up to {}{fee}.", hourly(price))
}

/// The steps: one line that changes in a terminal, one line for each step elsewhere.
pub(crate) struct Progress<'a> {
    terminal: &'a dyn Terminal,
    note: String,
    /// Steps of this GPU that were printed. Some come again and again, and are news only once.
    said: Vec<String>,
}
impl<'a> Progress<'a> {
    pub fn new(terminal: &'a dyn Terminal) -> Self {
        Self {
            terminal,
            note: String::new(),
            said: vec![],
        }
    }
    pub fn show(&mut self, steps: &[StepRow], timer: &Timer, note: &str) {
        if self.note != note {
            note.clone_into(&mut self.note);
            // For example the next GPU after one that did not work.
            self.said.clear();
            if !note.is_empty() {
                self.terminal.news(note);
            }
        }
        if self.terminal.live() {
            return self.terminal.step(&step_line(steps, timer));
        }
        let step = steps.iter().find(|r| r.state == StepState::Now).map(|r| r.name.to_string());
        if let Some(step) = step.filter(|step| !self.said.contains(step)) {
            self.terminal.news(&step);
            self.said.push(step);
        }
    }
}
/// `Load the image. 0:16 of about 3:30`, `Download the model, 60%, 22.1 of 36.2 GB, 283 MB/s, 0:50 left. 1:59 of about 3:00`
pub(crate) fn step_line(steps: &[StepRow], timer: &Timer) -> String {
    let mut parts = vec![];
    if let Some(row) = steps.iter().find(|r| r.state == StepState::Now) {
        parts.push(row.name.to_string());
        // Without a download the right side is the clock of this step, and one clock is enough.
        if let Some(download) = &row.download {
            parts.extend([row.right.clone(), download.got.clone(), download.left.clone()]);
        }
    }
    let parts = parts.join(", ");
    let silent = if timer.tone == Tone::Amber {
        format!(". {}", timer.state)
    } else {
        String::new()
    };
    format!("{parts}. {} {}{silent}", timer.big, timer.unit)
}
