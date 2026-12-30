//! Keeps the computer awake while Icepick watches a GPU: only a computer that is awake stops a GPU that is idle.
//! The display may go dark, and a lid that is closed wins.
use icepick_model::Backend;
#[cfg(windows)]
use request::Awake;
use std::time::Duration;
use tokio::time::sleep;
#[cfg(unix)]
use tool::Awake;

/// Never ends. `trouble` hears it once if this computer does not have the tool.
pub(crate) async fn while_needed(backend: &dyn Backend, trouble: impl Fn(&str)) {
    let mut awake = Awake::default();
    loop {
        // Not over the updates: a reader of them keeps the market fresh.
        if !awake.keep(backend.snapshot().has_work()) {
            trouble("This computer may sleep on its own, which prevents Icepick from stopping an idle GPU.");
            return std::future::pending().await;
        }
        sleep(Duration::from_secs(5)).await;
    }
}

#[cfg(windows)]
mod request {
    use std::{sync::mpsc, thread};

    /// Windows stays awake for a thread that asked for it, until the thread ends. So this one only waits, and the computer may
    /// sleep again even if Icepick is killed.
    #[derive(Default)]
    pub struct Awake(Option<mpsc::Sender<()>>);
    impl Awake {
        /// `false`: it does not work here.
        pub fn keep(&mut self, needed: bool) -> bool {
            if needed != self.0.is_some() {
                self.0 = if needed { ask() } else { None };
            }
            self.0.is_some() == needed
        }
    }
    fn ask() -> Option<mpsc::Sender<()>> {
        let ((hold, held), (say, said)) = (mpsc::channel(), mpsc::channel());
        let wait = move || {
            let asked = keepawake::Builder::default()
                .idle(true)
                .reason("A rented GPU is on")
                .app_name(icepick_model::EDITION.name)
                .create();
            let _ = say.send(asked.is_ok());
            // Ends when nobody holds the other side.
            let _: Result<(), _> = held.recv();
            drop(asked);
        };
        thread::Builder::new().name("awake".into()).spawn(wait).ok()?;
        said.recv().unwrap_or(false).then_some(hold)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn runs_only_while_it_is_needed() {
            let mut awake = Awake::default();
            for needed in [false, true, true, false, true] {
                assert!(awake.keep(needed));
                assert_eq!(awake.0.is_some(), needed);
            }
        }
    }
}

#[cfg(unix)]
mod tool {
    use std::{io, process::Stdio};
    use tokio::process::{Child, Command};

    /// A tool of the system that keeps it awake as long as the program behind it runs. `cat` ends when nobody holds its input any
    /// more, so the computer may sleep again even if Icepick is killed.
    const TOOL: &[&str] = if cfg!(target_os = "macos") {
        &["caffeinate", "-i", "cat"]
    } else {
        &[
            "systemd-inhibit",
            "--what=idle",
            "--who=Icepick",
            "--why=A rented GPU is on",
            "cat",
        ]
    };

    pub struct Awake {
        tool: &'static [&'static str],
        running: Option<Child>,
    }
    impl Default for Awake {
        fn default() -> Self {
            Self::with(TOOL)
        }
    }
    impl Awake {
        fn with(tool: &'static [&'static str]) -> Self {
            Self { tool, running: None }
        }
        /// `false`: it does not work here.
        pub fn keep(&mut self, needed: bool) -> bool {
            match &mut self.running {
                // Its input closes with it, and then it ends by itself.
                Some(_) if !needed => self.running = None,
                Some(child) => return matches!(child.try_wait(), Ok(None)),
                None if needed => self.running = self.start().ok(),
                None => {}
            }
            self.running.is_some() == needed
        }
        fn start(&self) -> io::Result<Child> {
            let mut tool = Command::new(self.tool[0]);
            tool.args(&self.tool[1..]).stdin(Stdio::piped());
            tool.stdout(Stdio::null()).stderr(Stdio::null()).spawn()
        }
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used)]
    mod tests {
        use super::*;
        use std::time::Duration;
        use tokio::time::sleep;

        #[cfg(target_os = "linux")]
        async fn ends(pid: u32) -> bool {
            // A process that has ended and was not looked after yet has no command line any more.
            let gone = || std::fs::read(format!("/proc/{pid}/cmdline")).map_or(true, |line| line.is_empty());
            for _ in 0..100 {
                if gone() {
                    return true;
                }
                sleep(Duration::from_millis(20)).await;
            }
            false
        }
        #[cfg(target_os = "linux")]
        #[tokio::test]
        async fn runs_only_while_it_is_needed() {
            let mut awake = Awake::with(&["sh", "-c", "cat; exit 0"]);
            assert!(awake.keep(false) && awake.running.is_none());
            assert!(awake.keep(true));
            let first = awake.running.as_ref().unwrap().id().unwrap();
            sleep(Duration::from_millis(50)).await;
            assert!(
                awake.keep(true) && awake.running.as_ref().unwrap().id() == Some(first),
                "one is enough"
            );
            assert!(awake.keep(false) && ends(first).await);
            // Also when the whole program is gone.
            assert!(awake.keep(true));
            let second = awake.running.as_ref().unwrap().id().unwrap();
            drop(awake);
            assert!(ends(second).await);
        }
        #[tokio::test]
        async fn a_computer_without_the_tool_is_known() {
            assert!(!Awake::with(&["icepick-has-no-such-tool"]).keep(true));
            // It is there, but it does not work: for example systemd-inhibit without a running systemd.
            let mut broken = Awake::with(&["false"]);
            broken.keep(true);
            sleep(Duration::from_millis(300)).await;
            assert!(!broken.keep(true));
        }
    }
}
