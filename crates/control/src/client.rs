//! The side of every other program: the session of the owner, as if it were here.
use crate::words::{Answer, Ask, LONGEST_ANSWER, read, write};
use async_trait::async_trait;
use futures::{SinkExt, StreamExt, stream::BoxStream};
use icepick_model::{Backend, Command, KeyReport, Provider, Secret, Snapshot};
use icepick_system::Visit;
use std::{
    io::{self, ErrorKind},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{
    runtime::Handle,
    sync::{mpsc, watch},
    time::timeout,
};
use tokio_util::codec::{Framed, LinesCodec};

/// For answers that the owner has at hand.
const PATIENCE: Duration = Duration::from_secs(10);

#[derive(Debug, thiserror::Error)]
pub enum Trouble {
    #[error("Icepick is not running.")]
    NotRunning,
    #[error("{0} is running and has another version. Quit it first. A GPU that is on stays on, and the next Icepick finds it.")]
    OtherVersion(String),
    #[error("The running Icepick does not answer: {0}.")]
    Silent(String),
}
impl From<io::Error> for Trouble {
    fn from(e: io::Error) -> Self {
        match e.kind() {
            // Without an owner there is no socket, or nobody behind it.
            ErrorKind::NotFound | ErrorKind::ConnectionRefused => Trouble::NotRunning,
            _ => Trouble::Silent(e.to_string()),
        }
    }
}

/// The session of the running Icepick. When that program ends, [`updates`](Backend::updates) end too: from then on the last
/// snapshot is old and commands go nowhere.
pub struct Remote {
    socket: PathBuf,
    shown: watch::Receiver<Arc<Snapshot>>,
    commands: mpsc::UnboundedSender<Command>,
    runtime: Handle,
}

/// Comes back with the present snapshot. Works on the Tokio runtime of the caller.
pub async fn connect(socket: &Path) -> Result<Remote, Trouble> {
    let mut line = Line::open(socket).await?;
    line.say(Ask::Watch).await?;
    let first = timeout(PATIENCE, line.hear()).await;
    let Answer::Snapshot(first) = first.map_err(|_| Trouble::Silent("it took too long".into()))?? else {
        return Err(line.other_version());
    };
    let (show, shown) = watch::channel(first);
    let (commands, inbox) = mpsc::unbounded_channel();
    tokio::spawn(follow(line, show, inbox));
    Ok(Remote {
        socket: socket.into(),
        shown,
        commands,
        runtime: Handle::current(),
    })
}
/// Ends with the connection, or when nobody needs it any more. Commands that were sent before still leave.
async fn follow(mut line: Line, show: watch::Sender<Arc<Snapshot>>, mut commands: mpsc::UnboundedReceiver<Command>) {
    loop {
        tokio::select! {
            answer = line.hear() => match answer {
                Ok(Answer::Snapshot(snapshot)) => drop(show.send_replace(snapshot)),
                _ => return,
            },
            command = commands.recv() => {
                let Some(command) = command else { return };
                if line.say(Ask::Send(command)).await.is_err() {
                    return;
                }
            }
        }
    }
}

struct Line {
    line: Framed<Visit, LinesCodec>,
    /// The process that has the session.
    owner: Option<u32>,
}
impl Line {
    async fn open(socket: &Path) -> Result<Self, Trouble> {
        // A key must not go to a program of somebody else that took the place of the socket: `visit` looks.
        let (visit, owner) = icepick_system::visit(socket).await?;
        Ok(Self {
            line: Framed::new(visit, LinesCodec::new_with_max_length(LONGEST_ANSWER)),
            owner,
        })
    }
    async fn say(&mut self, ask: Ask) -> Result<(), Trouble> {
        let text = write(ask).map_err(io::Error::from)?;
        self.line.send(text).await.map_err(|e| Trouble::Silent(e.to_string()))
    }
    /// Can be dropped at any time without a loss.
    async fn hear(&mut self) -> Result<Answer, Trouble> {
        match self.line.next().await {
            Some(Ok(text)) => read(&text).ok_or_else(|| self.other_version()),
            Some(Err(e)) => Err(Trouble::Silent(e.to_string())),
            None => Err(Trouble::Silent("it ended".into())),
        }
    }
    fn other_version(&self) -> Trouble {
        Trouble::OtherVersion(
            self.owner
                .map_or("Another Icepick".into(), |pid| format!("Another Icepick (process {pid})")),
        )
    }
}
/// One question on its own connection. It blocks for a moment, because [`Backend`] gives a key without `async`.
fn ask_now(socket: &Path, ask: Ask) -> io::Result<Secret> {
    let line = format!("{}\n", write(ask)?);
    match read(&icepick_system::ask_now(socket, &line, PATIENCE, LONGEST_ANSWER)?) {
        Some(Answer::Secret(secret)) => Ok(secret),
        _ => Err(ErrorKind::InvalidData.into()),
    }
}
async fn test_key(socket: &Path, provider: Provider, key: Secret) -> Result<KeyReport, Trouble> {
    let mut line = Line::open(socket).await?;
    line.say(Ask::TestKey { provider, key }).await?;
    // The owner has its own time limit for the provider.
    match line.hear().await? {
        Answer::Key(report) => Ok(report),
        _ => Err(line.other_version()),
    }
}

#[async_trait]
impl Backend for Remote {
    fn snapshot(&self) -> Arc<Snapshot> {
        self.shown.borrow().clone()
    }
    fn updates(&self) -> BoxStream<'static, Arc<Snapshot>> {
        let mut shown = self.shown.clone();
        shown.mark_changed();
        let next = |mut shown: watch::Receiver<Arc<Snapshot>>| async move {
            shown.changed().await.ok()?;
            let snapshot = shown.borrow_and_update().clone();
            Some((snapshot, shown))
        };
        futures::stream::unfold(shown, next).boxed()
    }
    fn send(&self, command: Command) {
        // Fails only after the owner ended, and then the updates have ended too.
        let _ = self.commands.send(command);
    }
    async fn test_key(&self, provider: Provider, key: Secret) -> KeyReport {
        let socket = self.socket.clone();
        // The caller may live in another runtime, where our sockets do not work.
        let work = self.runtime.spawn(async move { test_key(&socket, provider, key).await });
        match work.await {
            Ok(Ok(report)) => report,
            Ok(Err(e)) => KeyReport::Silent(e.to_string()),
            Err(_) => KeyReport::Silent("the test was interrupted".into()),
        }
    }
    /// Empty if the owner does not answer.
    fn icepick_key(&self) -> Secret {
        ask_now(&self.socket, Ask::IcepickKey).unwrap_or_default()
    }
}
