//! The side of the program that owns the session.
use crate::words::{Answer, Ask, LONGEST_ASK, read, write};
use futures::{SinkExt, StreamExt};
use icepick_model::{Backend, Error, Result};
use icepick_system::{Door, Guest as Stream};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokio::{
    task::{JoinHandle, JoinSet},
    time::{Instant, sleep, timeout},
};
use tokio_util::codec::{Framed, LinesCodec, LinesCodecError};

/// Whoever connects says at once what it wants.
const FIRST_WORD: Duration = Duration::from_secs(10);

/// Dropping it closes the socket and all connections.
pub struct Server {
    socket: PathBuf,
    guests: Arc<Mutex<Guests>>,
    accept: JoinHandle<()>,
}
struct Guests {
    here: usize,
    /// The last one came or left.
    since: Instant,
}
impl Server {
    /// How long nobody has been connected. `None`: somebody is.
    pub fn quiet(&self) -> Option<Duration> {
        let guests = self.guests.lock().unwrap_or_else(PoisonError::into_inner);
        (guests.here == 0).then(|| guests.since.elapsed())
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.accept.abort();
        let _ = fs::remove_file(&self.socket);
    }
}

/// Works on the Tokio runtime of the caller, until the [`Server`] is dropped.
/// The caller has the lock of the session. So a socket that is already there has no owner any more, and is replaced.
pub fn serve(backend: Arc<dyn Backend>, socket: &Path) -> Result<Server> {
    let door = Door::open(socket).map_err(|e| Error::Other(format!("Icepick cannot listen on {}: {e}", socket.display())))?;
    let guests = Arc::new(Mutex::new(Guests {
        here: 0,
        since: Instant::now(),
    }));
    Ok(Server {
        socket: socket.into(),
        accept: tokio::spawn(accept(door, backend, guests.clone())),
        guests,
    })
}

async fn accept(door: Door, backend: Arc<dyn Backend>, guests: Arc<Mutex<Guests>>) {
    let mut talks = JoinSet::new();
    loop {
        tokio::select! {
            guest = door.guest() => match guest {
                Ok(Some(stream)) => {
                    let (backend, guest) = (backend.clone(), Guest::new(&guests));
                    talks.spawn(async move {
                        let _guest = guest;
                        // An error is a guest that went away.
                        let _: std::result::Result<(), LinesCodecError> = talk(&*backend, stream).await;
                    });
                }
                Ok(None) => tracing::warn!("another user of this computer tried to control Icepick"),
                Err(e) => {
                    // For example too many open files.
                    tracing::warn!("a connection to the control socket failed: {e}");
                    sleep(Duration::from_secs(1)).await;
                }
            },
            Some(_) = talks.join_next() => {}
        }
    }
}

async fn talk(backend: &dyn Backend, stream: Stream) -> std::result::Result<(), LinesCodecError> {
    let mut line = Framed::new(stream, LinesCodec::new_with_max_length(LONGEST_ASK));
    let Ok(Some(first)) = timeout(FIRST_WORD, line.next()).await else {
        return Ok(());
    };
    let answer = match read(&first?) {
        Some(Ask::Watch) => return watch(backend, line).await,
        Some(Ask::TestKey { provider, key }) => Answer::Key(backend.test_key(provider, key).await),
        Some(Ask::IcepickKey) => Answer::Secret(backend.icepick_key()),
        Some(Ask::Send(_)) | None => Answer::NotUnderstood,
    };
    say(&mut line, answer).await
}
async fn watch(backend: &dyn Backend, mut line: Framed<Stream, LinesCodec>) -> std::result::Result<(), LinesCodecError> {
    let mut updates = backend.updates();
    loop {
        tokio::select! {
            snapshot = updates.next() => match snapshot {
                Some(snapshot) => say(&mut line, Answer::Snapshot(snapshot)).await?,
                None => return Ok(()),
            },
            ask = line.next() => match ask {
                Some(ask) => match read(&ask?) {
                    Some(Ask::Send(command)) => backend.send(command),
                    _ => return say(&mut line, Answer::NotUnderstood).await,
                },
                None => return Ok(()),
            },
        }
    }
}
async fn say(line: &mut Framed<Stream, LinesCodec>, answer: Answer) -> std::result::Result<(), LinesCodecError> {
    let text = write(answer).map_err(io::Error::from)?;
    line.send(text).await
}

/// Counts one connection as long as it lives.
struct Guest(Arc<Mutex<Guests>>);
impl Guest {
    fn new(guests: &Arc<Mutex<Guests>>) -> Self {
        count(guests, 1);
        Self(guests.clone())
    }
}
impl Drop for Guest {
    fn drop(&mut self) {
        count(&self.0, -1);
    }
}
fn count(guests: &Mutex<Guests>, change: isize) {
    let mut guests = guests.lock().unwrap_or_else(PoisonError::into_inner);
    guests.here = guests.here.saturating_add_signed(change);
    guests.since = Instant::now();
}
