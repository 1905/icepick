//! The one task that owns the state. Everything slow runs beside it and comes back as an event, so a command always counts at once.
use crate::{
    Parts, limits,
    message::{Answer, Effect, Event, Now, Question, Timer},
    state::{Saved, State},
};
use futures::FutureExt;
use icepick_model::{
    Command, Provider, Secret, Snapshot,
    ports::{Error, Line, ProviderApi, Result},
};
use std::{collections::BTreeMap, future::Future, panic::AssertUnwindSafe, sync::Arc, time::Duration};
use tokio::{
    sync::{mpsc, oneshot, watch},
    task::{AbortHandle, JoinSet},
    time::Instant,
};

pub(crate) struct Worker {
    parts: Arc<Parts>,
    state: State,
    born: Instant,
    apis: BTreeMap<Provider, Arc<dyn ProviderApi>>,
    lines: BTreeMap<u64, Slot>,
    /// Dropped together with the worker: then every task ends, as if the computer went off.
    tasks: JoinSet<Message>,
    files: Turn,
    /// Not in the same row as the files: a keychain can wait for the user.
    keys: Turn,
    tools: Turn,
    shown: watch::Sender<Arc<Snapshot>>,
    key: watch::Sender<Secret>,
}
enum Slot {
    Connecting(AbortHandle),
    /// With the question that is on its way.
    Up(Arc<dyn Line>, Option<AbortHandle>),
}
enum Message {
    Event(Box<Event>),
    Line(u64, Result<Box<dyn Line>>),
    Nothing,
}

impl Worker {
    pub fn new(parts: Arc<Parts>, saved: Saved, apis: BTreeMap<Provider, Arc<dyn ProviderApi>>) -> Self {
        let born = Instant::now();
        let now = clocks(&parts, born);
        let (state, effects) = State::launch(saved, now);
        let mut worker = Self {
            shown: watch::Sender::new(Arc::new(state.snapshot())),
            key: watch::Sender::new(state.key_now().clone()),
            parts,
            state,
            born,
            apis,
            lines: BTreeMap::new(),
            tasks: JoinSet::new(),
            files: Turn::default(),
            keys: Turn::default(),
            tools: Turn::default(),
        };
        effects.into_iter().for_each(|e| worker.perform(e));
        worker
    }
    pub fn watch(&self) -> (watch::Receiver<Arc<Snapshot>>, watch::Receiver<Secret>) {
        (self.shown.subscribe(), self.key.subscribe())
    }
    /// Ends when nobody can send a command any more.
    pub async fn run(mut self, mut commands: mpsc::UnboundedReceiver<Command>) {
        loop {
            let message = tokio::select! {
                command = commands.recv() => match command {
                    Some(command) => Message::Event(Event::Command(command).into()),
                    None => return,
                },
                Some(done) = self.tasks.join_next() => done.unwrap_or(Message::Nothing),
            };
            match message {
                Message::Event(event) => self.handle(*event),
                Message::Line(number, line) => self.connected(number, line),
                Message::Nothing => {}
            }
        }
    }
    fn handle(&mut self, event: Event) {
        let now = clocks(&self.parts, self.born);
        if matches!(event, Event::Timer(Timer::Market)) {
            // One reader is the engine itself.
            self.state.handle(now, Event::Watched(self.shown.receiver_count() > 1));
        }
        for effect in self.state.handle(now, event) {
            self.perform(effect);
        }
        let new = self.state.snapshot();
        self.shown.send_if_modified(|old| {
            let changed = **old != new;
            if changed {
                *old = Arc::new(new);
            }
            changed
        });
        self.key.send_if_modified(|old| {
            let changed = old != self.state.key_now();
            old.clone_from(self.state.key_now());
            changed
        });
    }

    fn perform(&mut self, effect: Effect) {
        let parts = self.parts.clone();
        match effect {
            Effect::Ask {
                provider,
                question,
                number,
            } => {
                let api = self.api(provider);
                self.event(async move {
                    let answer = match question {
                        Question::Pods => Answer::Pods(within(limits::ASK, async { api?.pods().await }).await),
                        Question::Balance => Answer::Balance(within(limits::ASK, async { api?.balance().await }).await),
                        Question::Offers => Answer::Offers(within(limits::ASK, async { api?.offers().await }).await),
                    };
                    Event::Answer {
                        provider,
                        number,
                        answer,
                    }
                });
            }
            Effect::Plan { order, settings, key } => self.event(async move {
                let plan = within(limits::PLAN, parts.launcher.plan(&order, &settings, &key)).await;
                Event::Planned {
                    boot_id: order.boot_id,
                    plan,
                }
            }),
            Effect::Rent { order, plan } => {
                let api = self.api(order.offer.provider());
                self.event(async move {
                    // No time limit: a request that has left can always rent something, so its answer counts.
                    let pod = guarded(async { api?.rent(&order, &plan).await }).await;
                    Event::Rented { order, pod }
                });
            }
            Effect::Delete { provider, pod, boot_id } => {
                let api = self.api(provider);
                self.event(async move {
                    let result = within(limits::DELETE, async { api?.delete(&pod, &boot_id).await }).await;
                    Event::Deleted { boot_id, result }
                });
            }
            Effect::Connect { line, pod, settings } => {
                let task =
                    async move { Message::Line(line, within(limits::CONNECT, parts.launcher.connect(&pod, &settings)).await) };
                self.lines.insert(line, Slot::Connecting(self.tasks.spawn(task)));
            }
            Effect::Report(line) => self.report(line),
            Effect::Close { line, tail } => self.close(line, tail),
            Effect::Drop(line) => drop(self.drop_line(line)),
            Effect::Effort(line, effort) => {
                if let Some(Slot::Up(line, _)) = self.lines.get(&line) {
                    line.set_effort(effort);
                }
            }
            Effect::Forget(boot_id) => self.quiet(async move {
                parts.launcher.forget(&boot_id).await;
                None
            }),
            Effect::Starts => self.event(async move { Event::Starts(parts.launcher.starts().await) }),
            Effect::Tidy(provider, keep) => {
                let api = self.api(provider);
                let work = async move { within(limits::DELETE, async { api?.tidy(&keep).await }).await };
                self.quiet(async move { noted(&format!("Icepick could not clean up at {provider}"), work).await });
            }
            Effect::Running(rental) => {
                let turn = self.files.after(async move {
                    let result = within(limits::ASK, parts.store.set_running(rental.as_ref())).await;
                    let boot_id = rental.map(|r| r.boot_id);
                    Event::Written { boot_id, result }
                });
                self.event(turn);
            }
            Effect::History(closed) => {
                let write = async move { within(limits::ASK, parts.store.add_closed(&closed)).await };
                let turn = self.files.after(noted("The cost of the session is not saved", write));
                self.quiet(turn);
            }
            Effect::Settings(settings) => {
                let write = async move { within(limits::ASK, parts.store.save_settings(&settings)).await };
                let turn = self.files.after(noted("The settings are not saved", write));
                self.quiet(turn);
            }
            Effect::Key(provider, key) => {
                match &key {
                    Some(key) => self.apis.insert(provider, parts.providers.open(provider, key)),
                    None => self.apis.remove(&provider),
                };
                let write = async move { parts.vault.set_provider_key(provider, key).await };
                let turn = self.keys.after(noted("The change of the provider key is not saved", write));
                self.quiet(turn);
            }
            Effect::NewKey => {
                let turn = self
                    .keys
                    .after(async move { Event::NewKey(guarded(parts.vault.new_icepick_key()).await) });
                self.event(turn);
            }
            Effect::OpenCode {
                settings,
                key,
                create_dir,
            } => {
                let turn = self.tools.after(noted("OpenCode is not set up", async move {
                    let (address, main) = (settings.address(), settings.opencode_default);
                    let model = (settings.ai, settings.context);
                    parts
                        .tools
                        .opencode(&address, &key, model, main, &settings.opencode_name, create_dir)
                        .await
                }));
                self.quiet(turn);
            }
            Effect::OpenCodeBack => {
                let back = async move { parts.tools.opencode_back().await };
                let turn = self.tools.after(noted("OpenCode does not get your model back", back));
                self.quiet(turn);
            }
            Effect::After(time, timer) => self.event(async move {
                parts.clock.sleep(time).await;
                Event::Timer(timer)
            }),
        }
    }
    fn event(&mut self, work: impl Future<Output = Event> + Send + 'static) {
        self.tasks.spawn(async move { Message::Event(work.await.into()) });
    }
    /// Only trouble is news.
    fn quiet(&mut self, work: impl Future<Output = Option<Event>> + Send + 'static) {
        self.tasks
            .spawn(async move { work.await.map_or(Message::Nothing, |event| Message::Event(event.into())) });
    }
    fn api(&self, provider: Provider) -> Result<Arc<dyn ProviderApi>> {
        let missing = || Error::Other(format!("{provider} is not connected"));
        self.apis.get(&provider).cloned().ok_or_else(missing)
    }

    fn connected(&mut self, line: u64, result: Result<Box<dyn Line>>) {
        // Not wanted any more: dropping it closes it.
        if !self.lines.contains_key(&line) {
            return;
        }
        let result = match result {
            Ok(up) => {
                if let Some(run) = &self.state.run {
                    up.set_effort(self.state.settings.effort(run.limits.ai));
                }
                self.lines.insert(line, Slot::Up(up.into(), None));
                Ok(())
            }
            Err(e) => {
                self.lines.remove(&line);
                Err(e)
            }
        };
        self.handle(Event::Connected { line, result });
    }
    fn report(&mut self, number: u64) {
        let Some(Slot::Up(line, report)) = self.lines.get_mut(&number) else {
            return;
        };
        let line = line.clone();
        *report = Some(self.tasks.spawn(async move {
            let report = within(limits::REPORT, line.report()).await;
            let alive = report.is_ok()
                || within(limits::REPORT, async { Ok(line.alive().await) })
                    .await
                    .unwrap_or(false);
            Message::Event(Box::new(Event::Reported {
                line: number,
                report,
                alive,
            }))
        }));
    }
    fn drop_line(&mut self, number: u64) -> Option<Arc<dyn Line>> {
        match self.lines.remove(&number)? {
            Slot::Connecting(task) => {
                task.abort();
                None
            }
            Slot::Up(line, report) => {
                report.inspect(AbortHandle::abort);
                Some(line)
            }
        }
    }
    fn close(&mut self, number: u64, tail: bool) {
        let line = self.drop_line(number);
        self.event(async move {
            let mut words = vec![];
            if let Some(line) = line {
                if tail {
                    words = within(limits::CLOSE, line.log_tail(8)).await.unwrap_or_default();
                }
                let closing = async {
                    line.close().await;
                    Ok(())
                };
                // Money is more important than a clean end of the line.
                let _: Result<()> = within(limits::CLOSE, closing).await;
            }
            Event::Closed {
                line: number,
                tail: words,
            }
        });
    }
}

fn clocks(parts: &Parts, born: Instant) -> Now {
    let wall = parts.clock.now();
    Now {
        wall,
        awake: born.elapsed(),
        offset: parts.clock.offset(wall),
    }
}

/// A part of the program that panics must not leave the session without an answer.
async fn guarded<T>(work: impl Future<Output = Result<T>>) -> Result<T> {
    let broken = |_| Err(Error::Silent("a part of Icepick broke".into()));
    AssertUnwindSafe(work).catch_unwind().await.unwrap_or_else(broken)
}
pub(crate) async fn within<T>(limit: Duration, work: impl Future<Output = Result<T>>) -> Result<T> {
    let late = |_| Err(Error::Silent(format!("nothing after {} s", limit.as_secs())));
    tokio::time::timeout(limit, guarded(work)).await.unwrap_or_else(late)
}
async fn noted<T>(what: &str, work: impl Future<Output = Result<T>>) -> Option<Event> {
    let trouble = |e| Event::Note(format!("{what}: {e}"));
    guarded(work).await.err().map(trouble)
}

/// Work that must happen in the order in which it was asked for: each piece waits for the one before.
struct Turn(oneshot::Receiver<()>);
impl Default for Turn {
    fn default() -> Self {
        Self(oneshot::channel().1)
    }
}
impl Turn {
    fn after<F: Future>(&mut self, work: F) -> impl Future<Output = F::Output> + use<F> {
        let (done, next) = oneshot::channel();
        let before = std::mem::replace(&mut self.0, next);
        async move {
            // The end of the piece before drops its sender. Nothing is ever sent.
            let _: std::result::Result<(), _> = before.await;
            let output = work.await;
            drop(done);
            output
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[tokio::test(start_paused = true)]
    async fn there_is_always_an_answer() {
        let broken = async { panic!("a bug in a provider") };
        assert!(matches!(within::<()>(limits::ASK, broken).await, Err(Error::Silent(_))));
        assert!(matches!(
            within::<()>(limits::ASK, std::future::pending()).await,
            Err(Error::Silent(_))
        ));
        assert_eq!(within(limits::ASK, async { Ok(1) }).await, Ok(1));
    }
    #[tokio::test(start_paused = true)]
    async fn a_slow_write_is_not_overtaken() {
        let (mut turn, done, mut tasks) = (Turn::default(), Arc::new(Mutex::new(vec![])), JoinSet::new());
        for (name, seconds) in [("slow", 5), ("quick", 0), ("last", 1)] {
            let done = done.clone();
            tasks.spawn(turn.after(async move {
                tokio::time::sleep(Duration::from_secs(seconds)).await;
                done.lock().expect("a lock").push(name);
            }));
        }
        tasks.join_all().await;
        assert_eq!(*done.lock().expect("a lock"), ["slow", "quick", "last"]);
    }
}
