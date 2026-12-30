//! Connect to the machine, follow it until it is ready, and watch it as long as it is on.
use crate::{
    limits::*,
    message::{Effect, Question, Timer},
    run::{Follow, Line, Run, Stage, Then, Trouble},
    state::State,
    words,
};
use chrono::TimeDelta;
use icepick_model::{
    Failed, Failure, Phase, Ready, Rental, Samples, Secret, Settings, Starting, Step, StopReason, Time,
    ports::{Error, Pod, Report, Result},
};
use std::time::Duration;

impl State {
    /// `running` names this GPU: it was on when the program ended.
    pub(crate) fn look_for(&mut self, rental: Rental, key: Option<Secret>) {
        let key = key.unwrap_or_else(|| self.key.clone());
        // The settings may have another model or VPN choice by now; follow the rental's own limits.
        let mut settings = self.settings.with_ai(rental.ai());
        match rental.vpn_port() {
            Some(vpn_port) => {
                settings.vpn = true;
                settings.vpn_port = vpn_port;
            }
            None => {
                settings.vpn = false;
            }
        }
        let mut run = Run::new(rental, settings, key, Stage::Looking, self.now);
        run.remembered = true;
        let place = words::at(&run.rental.offer);
        let stopping = run.rental.stopping;
        self.run = Some(run);
        if stopping {
            self.say(format!("Going on with the stop of the GPU on {place}."));
            self.end(Then::Off, StopReason::Recovered);
        } else {
            self.say(format!("Is the GPU on {place} still on?"));
            self.show_rental();
        }
        self.next_beat();
    }
    pub(crate) fn follow(&mut self, pod: Pod, found: bool) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        (run.absent, run.news) = (0, now.awake);
        run.stage = Stage::Following(Box::new(Follow {
            began: now.awake,
            found,
            pod,
            line: None,
            next_connect: now.awake,
            heard: now,
            answered: false,
            foreign: None,
            kept: None,
            checking: false,
        }));
        if found {
            self.phase = starting_again(&run.rental, now.wall);
        } else if let Phase::Starting(s) = &mut self.phase {
            s.rental = Some(run.rental.clone());
            s.heard = now.wall;
            advance(s, Step::Image, now.wall);
        }
        self.connect();
    }
    /// As soon as the provider names the address. The line itself waits until the machine answers.
    pub(crate) fn connect(&mut self) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        let Stage::Following(f) = &mut run.stage else { return };
        let Some(address) = f.pod.ssh.clone().filter(|_| f.line.is_none() && now.awake >= f.next_connect) else {
            return;
        };
        self.counter += 1;
        f.line = Some(Line {
            number: self.counter,
            up: false,
            address,
            asked: None,
            next_report: now.awake,
        });
        self.out.push(Effect::Connect {
            line: self.counter,
            pod: f.pod.clone(),
            settings: run.settings.clone(),
        });
    }
    pub(crate) fn connected(&mut self, number: u64, result: Result<()>) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        let Stage::Following(f) = &mut run.stage else { return };
        let Some(line) = f.line.as_mut().filter(|l| l.number == number) else {
            return;
        };
        let Err(e) = result else {
            line.up = true;
            if let Phase::Starting(s) = &mut self.phase
                && advance(s, Step::Connect, now.wall)
            {
                self.say("Connected.");
            }
            return self.report();
        };
        f.line = None;
        f.next_connect = now.awake + 3 * BEAT_FAST;
        match e {
            Error::Silent(_) | Error::Refused => {}
            Error::Gone => run.next_look = now.awake,
            // Waiting does not help. The GPU was fine before, so it stays.
            e if f.found || f.answered => {
                f.next_connect = now.awake + 2 * BEAT;
                self.say(format!("No connection to the GPU: {e}"));
                self.lose();
            }
            e => {
                let trouble = Trouble::start(e.to_string());
                // The same with two machines: the reason is on this computer, and another GPU would not help.
                if run.before.as_ref() == Some(&trouble.failure) {
                    run.next.clear();
                }
                self.trouble(trouble);
            }
        }
    }
    fn restarting(&self) -> bool {
        matches!(&self.phase, Phase::Ready(ready) if ready.restarting)
    }
    fn report(&mut self) {
        let now = self.now;
        let fast = matches!(self.phase, Phase::Starting(_)) || self.restarting();
        if let Some(line) = self
            .run
            .as_mut()
            .and_then(Run::line)
            .filter(|l| l.up && l.asked.is_none() && now.awake >= l.next_report)
        {
            line.asked = Some(now.wall);
            line.next_report = now.awake + if fast { BEAT_FAST } else { BEAT };
            self.out.push(Effect::Report(line.number));
        }
    }
    pub(crate) fn reported(&mut self, number: u64, report: Result<Report>, alive: bool) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        let Stage::Following(f) = &mut run.stage else { return };
        let Some(line) = f.line.as_mut().filter(|l| l.number == number) else {
            return;
        };
        // One from before this computer slept says nothing about now.
        let old = line.asked.take().is_some_and(|at| now.wall - at > on_wall(UNSEEN));
        // Another machine at the same address is no answer.
        let Some(report) = report.ok().filter(|r| r.boot_id == run.rental.boot_id && !old) else {
            if !alive {
                (f.line, f.next_connect) = (None, now.awake);
                self.out.push(Effect::Drop(number));
            }
            return;
        };
        let before = std::mem::replace(&mut f.heard, now);
        f.answered = true;
        (run.absent, run.news, run.alive) = (0, now.awake, now.wall);
        run.tokens.see(report.sample.totals);
        if let Some(text) = &report.failure {
            return self.trouble(Trouble::machine(format!("The last one failed: {text}"), text));
        }
        if let Phase::Failed(_) = &self.phase {
            self.phase = f
                .kept
                .take()
                .map_or_else(|| starting_again(&run.rental, now.wall), Phase::Ready);
            self.show_rental();
            self.say("The GPU answers again.");
        }
        match &mut self.phase {
            Phase::Ready(ready) => {
                let (was, reason) = (ready.restarting, report.detail.clone());
                update(ready, report, before.wall, now.wall);
                match (was, ready.restarting) {
                    (false, true) if reason.is_empty() => self.say("The engine is restarting."),
                    (false, true) => self.say(format!("The engine is restarting: {reason}")),
                    (true, false) => self.say("The engine is ready again."),
                    _ => {}
                }
            }
            Phase::Starting(_) if report.step == Step::Ready => self.ready(report),
            Phase::Starting(_) => self.progress(report),
            _ => {}
        }
    }
    fn progress(&mut self, report: Report) {
        let now = self.now;
        let Some(run) = &mut self.run else { return };
        let (Stage::Following(f), Phase::Starting(s)) = (&mut run.stage, &mut self.phase) else {
            return;
        };
        (s.heard, s.silent) = (now.wall, false);
        let news = advance(s, report.step, now.wall);
        s.download = report.download.filter(|_| s.step == Step::Download);
        // Before the model loads, we leave the GPU idle ourselves.
        let foreign = report.step == Step::Download && report.sample.gpu_load.is_some_and(|load| load > FOREIGN_LOAD);
        f.foreign = foreign.then(|| f.foreign.unwrap_or(now.awake));
        if f.foreign.is_some_and(|since| now.awake - since >= FOREIGN_WORK) {
            return self.trouble(Trouble::machine(
                "The last one was busy with other work.",
                "The GPU was busy with the work of somebody else.",
            ));
        }
        match (news, report.step) {
            (true, Step::Download) => self.say("Downloading the model."),
            (true, Step::Load) => self.say("Loading the model onto the GPU."),
            _ => {}
        }
    }
    fn ready(&mut self, report: Report) {
        let now = self.now.wall;
        let (Some(run), Phase::Starting(s)) = (&mut self.run, &self.phase) else {
            return;
        };
        run.next.clear();
        let found = matches!(&run.stage, Stage::Following(f) if f.found);
        let idle = idle_said(&report, now).unwrap_or(now);
        let mut samples = Samples::default();
        let (started, busy) = (s.since, report.sample.busy);
        samples.push(report.sample);
        self.phase = Phase::Ready(Ready {
            rental: run.rental.clone(),
            machine: report.machine,
            samples,
            idle_since: (!busy).then_some(idle),
            idle_minutes: run.limits.idle_minutes,
            ends: run.limits.ends,
            restarting: false,
            vpn: report.vpn,
        });
        self.say(if found {
            "Ready.".into()
        } else {
            format!("Ready after {}.", words::clock((now - started).num_seconds().max(0)))
        });
    }
    /// The machine cannot be used: give it back, then take the next best or say why.
    pub(crate) fn trouble(&mut self, mut trouble: Trouble) {
        let why = if let Failure::Start(text) = &trouble.failure {
            text
        } else {
            &trouble.note
        };
        self.say(why.clone());
        let was_ready = match self.run.as_ref().map(|r| &r.stage) {
            Some(Stage::Following(f)) => matches!(self.phase, Phase::Ready(_)) || f.kept.is_some(),
            _ => false,
        };
        if let (true, Failure::Start(text)) = (was_ready, &trouble.failure) {
            trouble.failure = Failure::Broke(text.clone());
        }
        self.end(Then::Next(trouble), StopReason::Failed);
    }
    /// Keep the GPU, keep trying, and say that it costs money.
    pub(crate) fn lose(&mut self) {
        let Some(run) = &mut self.run else { return };
        let failed = Phase::Failed(Failed {
            why: Failure::Lost,
            offer: Some(run.rental.offer.clone()),
            rental: Some(run.rental.clone()),
        });
        let strange = matches!(&self.phase, Phase::Failed(f) if f.why == Failure::OtherAccount);
        if self.phase == failed || strange {
            return;
        }
        if let (Phase::Ready(ready), Stage::Following(f)) = (std::mem::replace(&mut self.phase, failed), &mut run.stage) {
            f.kept = Some(ready);
        }
        self.say("No connection to the GPU. It may still cost money. Icepick keeps trying.");
    }

    /// A new port or reasoning effort counts at once without restarting the GPU.
    pub(crate) fn settings_changed(&mut self, old: &Settings) {
        let (now, new) = (self.now.awake, self.settings.clone());
        if let Some(run) = &mut self.run {
            let ai = run.limits.ai;
            let effort = new.effort(ai);
            if run.settings.effort(ai) != effort {
                run.settings = run.settings.with_effort(ai, effort);
                if let Stage::Following(f) = &run.stage
                    && let Some(line) = &f.line
                {
                    self.out.push(Effect::Effort(line.number, effort));
                }
            }
            if old.port != new.port {
                run.settings.port = new.port;
                if let Stage::Following(f) = &mut run.stage
                    && let Some(line) = f.line.take()
                {
                    f.next_connect = now;
                    self.out.push(Effect::Drop(line.number));
                }
                self.connect();
            }
        }
        let read = |s: &Settings| (s.port, s.ai, s.context, s.opencode_default);
        if read(old) != read(&new) || old.opencode_name != new.opencode_name {
            self.open_code(false);
        }
        if self.settings.stop_at_budget
            && let Some(run) = &self.run
            && !matches!(run.stage, Stage::Ending(_))
        {
            let active = matches!(run.stage, Stage::Renting | Stage::Looking | Stage::Following(_));
            if let Some(hit) = self.budget_hit(active.then_some(&run.rental)) {
                if active {
                    self.say(words::stop_now(hit));
                    self.end(Then::Off, hit.reason());
                } else {
                    self.drop_run();
                    self.out.push(Effect::Running(None));
                    let text = words::no_start(hit);
                    self.say(text.clone());
                    self.fail(Failure::Start(text), None);
                }
            }
        }
    }
    /// Saves the chosen OpenCode display name and writes `opencode.jsonc` (creating its folder if missing).
    pub(crate) fn setup_opencode(&mut self, name: String) {
        let name = name.trim().to_owned();
        if self.settings.opencode_name != name {
            self.settings.opencode_name = name;
            self.out.push(Effect::Settings(self.settings.clone()));
        }
        self.open_code(true);
    }
    /// OpenCode opens with our model only as long as it answers. Before and after that the user's own one is there.
    pub(crate) fn tools_follow(&mut self) {
        let answers = match self.phase {
            // Nobody knows yet if there is a GPU, or the one from before this launch is being connected.
            Phase::Checking { .. } => return,
            Phase::Starting(_) if self.tools_have_it.is_none() => return,
            Phase::Ready(_) => true,
            _ => false,
        };
        if self.tools_have_it.replace(answers) == Some(answers) {
            return;
        }
        if answers {
            self.open_code(false);
        } else {
            self.out.push(Effect::OpenCodeBack);
        }
    }
    /// While a GPU is on, tools need the key, the model and the context that it was started with.
    fn open_code(&mut self, create_dir: bool) {
        let (ai, context, key) = match &self.run {
            Some(run) => (run.limits.ai, run.limits.context, run.key.clone()),
            None => (self.settings.ai, self.settings.context, self.key.clone()),
        };
        let settings = Settings {
            ai,
            context,
            opencode_default: self.settings.opencode_default && matches!(self.phase, Phase::Ready(_)),
            ..self.settings.clone()
        };
        self.out.push(Effect::OpenCode {
            settings,
            key,
            create_dir,
        });
    }
}

/// Every second or every five seconds, as long as there is a GPU.
impl State {
    pub(crate) fn next_beat(&mut self) {
        if let Some(run) = &self.run {
            let fast =
                matches!(self.phase, Phase::Checking { .. } | Phase::Starting(_) | Phase::Stopping(_)) || self.restarting();
            let timer = Timer::Beat(run.rental.boot_id.clone());
            self.out.push(Effect::After(if fast { BEAT_FAST } else { BEAT }, timer));
        }
    }
    pub(crate) fn beat(&mut self, boot_id: &str) {
        let same = |s: &Self| s.run.as_ref().is_some_and(|r| r.rental.boot_id == boot_id);
        if !same(self) {
            return;
        }
        self.charge();
        match self.run.as_ref().map(|r| &r.stage) {
            Some(Stage::Following(_)) => self.beat_following(),
            Some(Stage::Ending(_)) => self.beat_ending(),
            Some(Stage::Looking) => self.beat_looking(),
            Some(Stage::Planning { .. }) => {
                self.grow_silent();
                self.may_rent();
            }
            _ => self.grow_silent(),
        }
        if same(self) {
            self.next_beat();
        }
    }
    /// Asks the provider for the pod, at most this often.
    pub(crate) fn look(&mut self, every: Duration) {
        let now = self.now.awake;
        let Some(run) = &mut self.run else { return };
        run.next_look = run.next_look.min(now + every);
        if now >= run.next_look {
            run.next_look = now + every;
            let provider = run.provider();
            self.ask(provider, Question::Pods);
        }
    }
    fn grow_silent(&mut self) {
        if let Phase::Starting(s) = &mut self.phase {
            s.silent = self.run.as_ref().is_some_and(|r| self.now.awake - r.news > SILENT);
        }
    }
    /// Why the GPU has to stop now, with the line for the log.
    fn due(&self) -> Option<(StopReason, String)> {
        let (now, run) = (self.now.wall, self.run.as_ref()?);
        if now >= run.limits.ends {
            return Some((StopReason::TimeLimit, "The longest time for a session is over.".into()));
        }
        let minutes = run.limits.idle_minutes;
        if let Stage::Following(f) = &run.stage
            && let Some(since) = f.idle_since(&self.phase)
            && now - since >= TimeDelta::minutes(minutes.into())
        {
            return Some((
                StopReason::Idle,
                format!("No request for {minutes} minutes, so the GPU stops."),
            ));
        }
        let hit = self.enforced_budget_hit(Some(&run.rental))?;
        Some((hit.reason(), words::stop_now(hit)))
    }
    pub(crate) fn stop_if_due(&mut self) {
        if let Some((why, text)) = self.due() {
            self.say(text);
            self.end(Then::Off, why);
        }
    }
    /// It had to stop, and its provider does not list it any more: it ended while nobody looked. The delete makes sure of that.
    pub(crate) fn found_off(&mut self) {
        let (Some((why, _)), Some(run)) = (self.due(), &self.run) else {
            return;
        };
        let why = match why {
            // It did not run for as long as this sum says.
            StopReason::DailyBudget | StopReason::MonthlyBudget => StopReason::Recovered,
            why => why,
        };
        self.say(format!("{} ended the GPU, or it stopped itself.", run.provider()));
        self.end(Then::Off, why);
    }
    fn beat_looking(&mut self) {
        let silent = matches!(self.phase, Phase::Failed(_));
        // Nobody can follow the GPU without the list, but a delete can work all the same. So the limits count here too.
        if silent && self.run.as_ref().is_some_and(|r| !r.rental.pod.is_empty()) && self.due().is_some() {
            return self.stop_if_due();
        }
        self.look(if silent { 2 * BEAT } else { 2 * BEAT_FAST });
    }
    fn beat_following(&mut self) {
        let now = self.now;
        let due = self.due().is_some();
        let Some(run) = &mut self.run else { return };
        let (provider, unseen) = (run.provider(), run.unseen(now.wall));
        let Stage::Following(f) = &mut run.stage else { return };
        if due && !unseen {
            return self.stop_if_due();
        }
        if due && !std::mem::replace(&mut f.checking, true) {
            // It may have ended long ago. The answer decides, and without one it stops as well.
            self.ask(provider, Question::Pods);
        }
        let Some(run) = &self.run else { return };
        let Stage::Following(f) = &run.stage else { return };
        let (answered, waited, quiet) = (f.answered, now.awake - f.began, now.awake - f.heard.awake);
        // A GPU that was on for longer than a start takes must answer soon.
        let old = f.found && now.wall - run.rental.since > TimeDelta::seconds(FIRST_ANSWER.as_secs() as i64);
        let starting = matches!(self.phase, Phase::Starting(_));
        if starting && old && !answered && waited > LOST || matches!(self.phase, Phase::Ready(_)) && quiet > LOST {
            self.lose();
        } else if starting && !answered && !f.pod.running && f.pod.ssh.is_none() && waited > NOT_STARTED {
            let provider = run.provider();
            return self.trouble(Trouble::machine(
                "The last one was never started.",
                format!(
                    "{provider} did not start the GPU within {} minutes.",
                    NOT_STARTED.as_secs() / 60
                ),
            ));
        } else if starting && (!answered && waited > FIRST_ANSWER || answered && quiet > NO_ANSWER) {
            return self.trouble(Trouble::machine("The last one did not answer.", "The GPU did not answer."));
        } else if starting && waited > READY {
            return self.trouble(Trouble::machine(
                "The last one was not ready in time.",
                format!("The GPU was not ready after {} minutes.", READY.as_secs() / 60),
            ));
        }
        self.grow_silent();
        if !answered {
            self.look(if waited < 2 * SILENT { 2 * BEAT_FAST } else { BEAT });
        } else if quiet > 3 * BEAT {
            self.look(6 * BEAT);
        } else {
            self.look(PRICE_LOOK);
        }
        self.connect();
        self.report();
    }
}

fn starting_again(rental: &Rental, now: Time) -> Phase {
    Phase::Starting(Starting {
        offer: rental.offer.clone(),
        ai: rental.ai(),
        rental: Some(rental.clone()),
        since: rental.since,
        step: Step::Connect,
        step_since: now,
        took: vec![],
        download: None,
        heard: now,
        silent: false,
        attempt: 1,
        note: Some("This GPU was still on.".into()),
    })
}
/// Steps only go forward. A step that we did not see took no time.
fn advance(s: &mut Starting, to: Step, now: Time) -> bool {
    if to <= s.step {
        return false;
    }
    s.took.push((s.step, (now - s.step_since).num_seconds().max(0)));
    let skipped = Step::ALL.into_iter().filter(|step| s.step < *step && *step < to);
    s.took.extend(skipped.map(|step| (step, 0)));
    (s.step, s.step_since) = (to, now);
    true
}
fn idle_said(report: &Report, now: Time) -> Option<Time> {
    report
        .idle_seconds
        .map(|s| now - TimeDelta::seconds(s.min(i32::MAX as u64) as i64))
}
/// `before`: our last look.
fn update(ready: &mut Ready, report: Report, before: Time, now: Time) {
    // Our program on the machine goes back to the load step for that. One that does not start the engine again never does.
    ready.restarting = report.step != Step::Ready;
    let worked = ready.samples.last().is_some_and(|last| last.totals != report.sample.totals);
    ready.idle_since = if report.sample.busy {
        None
    } else {
        // The machine looks only every 30 seconds. What we saw ourselves is newer.
        let ours = ready.idle_since.filter(|_| !worked).unwrap_or(before);
        let since = idle_said(&report, now).map_or(ours, |said| said.max(ours));
        // Rounding must not make the clock in the window jump.
        let old = ready.idle_since.filter(|old| (since - *old).num_seconds().abs() <= 3);
        Some(old.unwrap_or(since))
    };
    ready.machine = report.machine;
    ready.vpn = report.vpn;
    ready.samples.push(report.sample);
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use icepick_fakes::scenes;
    use icepick_model::{Machine, Sample};

    fn at(seconds: i64) -> Time {
        scenes::now() + TimeDelta::seconds(seconds)
    }
    #[test]
    fn steps_go_forward_and_take_time() {
        let mut s = scenes::starting(0);
        assert!(advance(&mut s, Step::Image, at(9)));
        assert!(!advance(&mut s, Step::Image, at(12)) && !advance(&mut s, Step::Rent, at(12)));
        assert!(advance(&mut s, Step::Download, at(40)));
        let took = [(Step::Rent, 9), (Step::Image, 31), (Step::Connect, 0), (Step::CheckGpu, 0)];
        assert_eq!((s.step, s.step_since, s.took.as_slice()), (Step::Download, at(40), &took[..]));
    }

    fn report(seconds: i64, busy: bool, written: u64, idle_seconds: Option<u64>) -> Report {
        let mut sample: Sample = scenes::samples(60, false).last().unwrap().clone();
        (sample.at, sample.busy, sample.totals.written) = (at(seconds), busy, written);
        Report {
            boot_id: String::new(),
            step: Step::Ready,
            detail: String::new(),
            download: None,
            failure: None,
            machine: Machine::default(),
            sample,
            idle_seconds,
            vpn: false,
        }
    }
    /// The machine looks at its counters every 30 seconds, we look every five.
    #[test]
    fn the_idle_time_is_the_newest_that_anybody_saw() {
        let Phase::Ready(mut r) = scenes::ready(100, 60, Some(50)) else {
            panic!("ready")
        };
        let mut look = |seconds, busy, written, idle| {
            update(&mut r, report(seconds, busy, written, idle), at(seconds - 5), at(seconds));
            r.idle_since
        };
        assert_eq!(look(0, true, 10, Some(0)), None);
        assert_eq!(look(5, false, 20, Some(25)), Some(at(0)), "it was busy when we looked last");
        assert_eq!(look(10, false, 20, Some(8)), Some(at(0)), "two seconds are rounding");
        assert_eq!(
            look(15, false, 20, Some(5)),
            Some(at(10)),
            "the machine saw work that we did not"
        );
        assert_eq!(
            look(300, false, 30, Some(290)),
            Some(at(295)),
            "the counters moved since our last look"
        );
        assert_eq!(look(400, false, 30, None), Some(at(295)), "an old agent says nothing");
    }
}
