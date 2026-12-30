//! The ways to the agent on the machine: more `ssh`, whose input and output are the connection. One is for the status, one for the model.
//!
//! The `ssh` of Windows cannot listen on a socket file, and a port of this computer is open to its other users: one of them could
//! take it and hear our key. Nobody else can reach the input and output of a program that we started. Only for a machine with an older
//! agent the questions to the model go over such a port, straight to the engine.
use crate::{
    http,
    line::{Far, Line, State, last_words},
};
use hyper::{
    Request,
    client::conn::http1::{SendRequest, handshake},
    header::{AUTHORIZATION, HOST, HeaderValue},
};
use hyper_util::rt::TokioIo;
use icepick_model::{Error, Result, Secret};
use std::{
    io,
    net::Ipv4Addr,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicU16, Ordering::Relaxed},
    },
    time::Duration,
};
use tokio::{
    io::Join,
    net::TcpStream,
    process::{ChildStdin, ChildStdout},
    sync::Mutex,
    task::JoinHandle,
    time::{sleep, timeout},
};
use tokio_util::sync::{CancellationToken, DropGuard};

/// For the answer to one question.
const ANSWER: Duration = Duration::from_secs(5);
/// For a new `ssh`: it asks the machine five times back and forth before it is ready.
const CONNECT: Duration = Duration::from_secs(10);

/// One `ssh` that is ready for questions.
struct Wire {
    ask: SendRequest<String>,
    /// Ends after `ask` is gone, and then the `ssh` is gone too.
    ssh: JoinHandle<()>,
}
pub struct Road {
    line: Arc<Line>,
    /// Stays open from one question to the next.
    wire: Mutex<Option<Wire>>,
    /// The `ssh` for the model, also those that have just been told to end.
    models: Mutex<Vec<JoinHandle<()>>>,
    /// The port of this computer that leads to the engine.
    engine: AtomicU16,
}
/// The `ssh` of a connection ends when this is dropped.
pub type Held = DropGuard;
/// The input and the output of an `ssh`.
type Pipe = Join<ChildStdout, ChildStdin>;
impl Road {
    pub fn new(line: &Arc<Line>) -> Result<Self> {
        Ok(Self {
            line: line.clone(),
            wire: Mutex::default(),
            models: Mutex::default(),
            engine: AtomicU16::default(),
        })
    }
    /// What the `ssh` of the line does for it: a free port, another one each time.
    pub fn forwards(&self, far: &Far) -> Vec<String> {
        let free = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).and_then(|door| door.local_addr());
        self.engine.store(free.map_or(0, |address| address.port()), Relaxed);
        let port = self.engine.load(Relaxed);
        vec!["-L".into(), format!("127.0.0.1:{port}:127.0.0.1:{}", far.model)]
    }
    /// The agent answers over another `ssh`, so this waits until the one of the line listens too.
    pub async fn line_is_open(&self) {
        while self.engine().await.is_err() {
            sleep(Duration::from_millis(200)).await;
        }
    }
    /// A connection straight to the engine.
    pub async fn engine(&self) -> io::Result<TcpStream> {
        TcpStream::connect((Ipv4Addr::LOCALHOST, self.engine.load(Relaxed))).await
    }
    /// A connection to the agent that stays open, and what must live as long as it does.
    pub async fn agent(&self) -> io::Result<(Pipe, Held)> {
        let mut models = self.models.lock().await;
        models.retain(|ssh| !ssh.is_finished());
        let (pipe, stop, ssh) = self.pipe().await.map_err(io::Error::other)?;
        models.push(ssh);
        Ok((pipe, stop.drop_guard()))
    }
    /// Waits until its `ssh` is gone: it works in the folder with the keys, and Windows deletes no folder that is in use.
    pub async fn close(&self) {
        let close = async {
            if let Some(Wire { ask, ssh }) = self.wire.lock().await.take() {
                drop(ask);
                let _ = ssh.await;
            }
            for ssh in self.models.lock().await.drain(..) {
                let _ = ssh.await;
            }
        };
        let _ = timeout(ANSWER, close).await;
    }
    /// The status, and for 200 at most `limit` bytes.
    pub async fn get(&self, path: &str, key: &Secret, limit: usize) -> Result<(u16, Vec<u8>)> {
        let mut slot = self.wire.lock().await;
        // Out of its place as long as nobody knows that it still works.
        if let Some(mut wire) = slot.take()
            && let Ok(answer) = ask(&mut wire.ask, path, key, limit).await
        {
            *slot = Some(wire);
            return Ok(answer);
        }
        let mut wire = timeout(CONNECT, self.connect()).await.unwrap_or_else(|_| Err(late()))?;
        let answer = ask(&mut wire.ask, path, key, limit).await?;
        *slot = Some(wire);
        Ok(answer)
    }
    async fn connect(&self) -> Result<Wire> {
        let (pipe, stop, ssh) = self.pipe().await?;
        let (ask, talk) = handshake(TokioIo::new(pipe)).await.map_err(|_| gone())?;
        tokio::spawn(async move {
            let _ = talk.await;
            stop.cancel();
        });
        Ok(Wire { ask, ssh })
    }
    /// A connection to the agent: the input and output of an `ssh`, what ends it, and what is done when it is gone.
    async fn pipe(&self) -> Result<(Pipe, CancellationToken, JoinHandle<()>)> {
        let machine = self.line.machine().await.map_err(|end| match end {
            State::Down(e) | State::Over(e) => e,
            State::Up => gone(),
        })?;
        let to = ["-W".into(), format!("127.0.0.1:{}", self.line.far.agent)];
        let started = self.line.start(machine, &to, Stdio::piped).await;
        let (mut ssh, pass) = started.map_err(|_| gone())?;
        let (Some(input), Some(output)) = (ssh.stdin.take(), ssh.stdout.take()) else {
            return Err(gone());
        };
        tokio::spawn(last_words(ssh.stderr.take()));
        let stop = CancellationToken::new();
        let stopped = stop.clone();
        let ssh = tokio::spawn(async move {
            tokio::select! {
                () = stopped.cancelled() => {}
                _ = pass => {}
                _ = ssh.wait() => {}
            }
            let _ = ssh.kill().await;
        });
        Ok((tokio::io::join(output, input), stop, ssh))
    }
}
async fn ask(wire: &mut SendRequest<String>, path: &str, key: &Secret, limit: usize) -> Result<(u16, Vec<u8>)> {
    let question = async {
        let mut bearer = HeaderValue::from_str(&format!("Bearer {}", key.expose())).map_err(|_| gone())?;
        bearer.set_sensitive(true);
        let ask = Request::get(path).header(HOST, "machine").header(AUTHORIZATION, bearer);
        wire.ready().await.map_err(|_| gone())?;
        let answer = wire
            .send_request(ask.body(String::new()).map_err(|_| gone())?)
            .await
            .map_err(|_| gone())?;
        match answer.status().as_u16() {
            200 => Ok((200, http::body(answer.map(reqwest::Body::wrap).into(), limit).await?)),
            other => Ok((other, vec![])),
        }
    };
    timeout(ANSWER, question).await.unwrap_or_else(|_| Err(late()))
}
fn gone() -> Error {
    Error::Silent("no connection".into())
}
fn late() -> Error {
    Error::Silent("it takes too long".into())
}
