//! Stop the GPU, and believe it only when the provider has confirmed it.
use crate::{
    Code, Fail, Said, World,
    outcome::at_work,
    report,
    session::{Miss, Session, TAKEN},
    up::Progress,
};
use futures::StreamExt;
use icepick_model::{Backend, Command, EDITION, Phase, Time};
use icepick_view::{
    Ask, StoppingView,
    format::{clock, money},
    question,
};
use std::time::Duration;
use tokio::time::{Instant, interval};

pub(crate) async fn down(world: &World) -> Result<Said, Fail> {
    // Without a session nobody knows whether a GPU is on.
    let session = Session::open(world).await.map_err(|fail| Fail {
        code: Code::MayCost,
        text: format!("{} Icepick can't check if a GPU is on.", fail.text),
    })?;
    session.down().await
}

/// The user has looked at the website: the GPU that the new key does not show, or that has another name now, is gone.
pub(crate) async fn forget(world: &World, yes: bool) -> Result<Said, Fail> {
    let session = Session::open(world).await?;
    let s = session.checked().await?;
    let nothing = "Nothing to forget. Use --forget only when a new provider key can't see a running GPU, or the GPU was renamed.";
    let Some(ask) = question(Ask::Forget, &s, session.now()) else {
        return Err(Fail::at(&s, nothing));
    };
    session.confirm(&ask, yes).await?;
    session.remote.send(Command::Forget);
    let taken = session
        .until(TAKEN, |s| question(Ask::Forget, s, session.now()).is_none())
        .await;
    taken.map_err(|miss| match miss {
        // The provider only did not confirm the stop yet. Icepick still sees that GPU.
        Miss::Late => Fail::at(&session.snapshot(), nothing),
        Miss::Ended => session.lost(),
    })?;
    let s = session.certain().await?;
    Ok(report::status(&s, session.now()).in_words("Stopped watching that GPU. No other GPU is on."))
}

impl Session {
    pub async fn down(&self) -> Result<Said, Fail> {
        if let Phase::Checking { known: Some(_), .. } = &self.snapshot().phase {
            // The check does not have to end first.
            return self.stop().await;
        }
        let s = self.certain().await?;
        if at_work(&s.phase) {
            return self.stop().await;
        }
        Ok(report::status(&s, self.now()).in_words("GPU is already off. Nothing costs money."))
    }
    /// Also cancels a start, and repeats a stop that was not confirmed.
    pub async fn stop(&self) -> Result<Said, Fail> {
        /// The engine takes the command at once, and gives up on the provider after three minutes.
        const LIMIT: Duration = Duration::from_secs(300);
        let (before, begun) = (self.snapshot(), Instant::now());
        let mut updates = self.remote.updates();
        self.remote.send(Command::Stop);
        let (mut progress, mut tick, mut taken) = (Progress::new(&*self.world.terminal), interval(Duration::from_secs(1)), false);
        while begun.elapsed() < LIMIT {
            let s = tokio::select! {
                s = updates.next() => s.ok_or_else(|| self.lost())?,
                _ = tick.tick() => self.snapshot(),
                () = self.world.terminal.interrupted() => {
                    let text = format!(
                        "Stop continues in the background. Until the provider confirms, the GPU may still cost money. \
                         Run \"{} status\".",
                        EDITION.id
                    );
                    return Err(Fail::new(Code::MayCost, text));
                }
            };
            taken |= s.phase != before.phase;
            match &s.phase {
                Phase::Stopping(x) => {
                    let view = StoppingView::of(x, self.now());
                    progress.show(&view.steps, &view.timer, &view.note);
                }
                phase if !at_work(phase) => {
                    let off = format!("The GPU is off. {}", cost(phase, since(&before.phase)));
                    // The other providers were asked in the meantime.
                    let s = self.certain().await.map_err(|fail| Fail {
                        text: format!("{off} {}", fail.text),
                        ..fail
                    })?;
                    return Ok(report::status(&s, self.now()).in_words(off));
                }
                Phase::Failed(f) if taken => return Err(Fail::of(f, &s, self.now())),
                _ => {}
            }
        }
        let text = format!(
            "Stop not confirmed, so the GPU may still cost money. {}.",
            self.last_log_line()
        );
        Err(Fail::new(Code::MayCost, text))
    }
}
fn since(phase: &Phase) -> Option<Time> {
    match phase {
        Phase::Starting(x) => Some(x.since),
        phase => phase.rental().map(|r| r.since),
    }
}
/// The last session is this one only if it ended after this one began.
fn cost(phase: &Phase, since: Option<Time>) -> String {
    match phase {
        Phase::Off { last: Some(last) } if since.is_none_or(|since| last.ended >= since) => {
            let most = if last.at_most { "At most " } else { "" };
            format!(
                "{most}{} for {} on {}.",
                money(last.spent),
                clock(last.seconds),
                last.provider
            )
        }
        _ => "Nothing was rented.".into(),
    }
}
