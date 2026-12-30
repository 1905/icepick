//! The place where the user reads and answers. Results go to stdout, everything else to stderr.
use async_trait::async_trait;
use icepick_model::Secret;
use icepick_system::{Hidden, Interrupts, live_line, width};
use std::{
    io::{self, IsTerminal, Read, Write, stderr, stdin, stdout},
    sync::atomic::{AtomicBool, Ordering},
};
use tokio::sync::Mutex;

#[async_trait]
pub trait Terminal: Send + Sync {
    /// Somebody can read and answer here. Otherwise it is a script, a file, or an agent.
    fn live(&self) -> bool;
    fn result(&self, text: &str);
    fn news(&self, text: &str);
    /// A line that takes the place of the one before. Only for a live terminal.
    fn step(&self, line: &str);
    /// Only a clear yes is a yes.
    async fn yes(&self, question: &str) -> bool;
    /// From the keyboard without showing it, or all of stdin.
    async fn secret(&self, question: &str) -> io::Result<Secret>;
    /// The next Ctrl+C. Before the first call Ctrl+C just ends the program.
    async fn interrupted(&self);
}

#[derive(Default)]
pub(crate) struct Console {
    /// A step stands in the last line.
    open: AtomicBool,
    interrupts: Mutex<Option<Interrupts>>,
}
impl Console {
    /// `print!` would panic when nobody reads any more.
    fn write(&self, mut to: impl Write, text: &str) {
        let clear = if self.open.swap(false, Ordering::Relaxed) {
            "\r\x1b[2K"
        } else {
            ""
        };
        let _ = write!(stderr(), "{clear}");
        let _ = write!(to, "{text}").and_then(|()| to.flush());
    }
}
#[async_trait]
impl Terminal for Console {
    fn live(&self) -> bool {
        stdin().is_terminal() && stderr().is_terminal()
    }
    fn result(&self, text: &str) {
        self.write(stdout(), &format!("{text}\n"));
    }
    fn news(&self, text: &str) {
        self.write(stderr(), &format!("{text}\n"));
    }
    fn step(&self, line: &str) {
        // A line that wraps cannot be cleared.
        live_line();
        let width = width().unwrap_or(80).max(20);
        let line: String = line.chars().take(width - 1).collect();
        self.write(stderr(), &format!("\r\x1b[2K{line}"));
        self.open.store(true, Ordering::Relaxed);
    }
    async fn yes(&self, question: &str) -> bool {
        self.write(stderr(), &format!("{question} [y/N] "));
        let answer = read(|| {
            let mut line = String::new();
            stdin().read_line(&mut line).map(|_| line)
        });
        let answer = answer.await.unwrap_or_default();
        matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
    }
    async fn secret(&self, question: &str) -> io::Result<Secret> {
        if !stdin().is_terminal() {
            let all = read(|| {
                let mut all = String::new();
                stdin().take(64 * 1024).read_to_string(&mut all).map(|_| all)
            });
            return all.await.map(Secret::new);
        }
        self.write(stderr(), question);
        let hidden = Hidden::start()?;
        let line = tokio::select! {
            line = read(|| {
                let mut line = String::new();
                stdin().read_line(&mut line).map(|_| line)
            }) => line,
            () = self.interrupted() => Err(io::ErrorKind::Interrupted.into()),
        };
        drop(hidden);
        self.write(stderr(), "\n");
        line.map(Secret::new)
    }
    async fn interrupted(&self) {
        let mut interrupts = self.interrupts.lock().await;
        if interrupts.is_none() {
            *interrupts = Interrupts::new().ok();
        }
        match &mut *interrupts {
            Some(interrupts) => interrupts.next().await,
            None => std::future::pending().await,
        }
    }
}
async fn read(work: impl FnOnce() -> io::Result<String> + Send + 'static) -> io::Result<String> {
    tokio::task::spawn_blocking(work).await.map_err(io::Error::other)?
}
