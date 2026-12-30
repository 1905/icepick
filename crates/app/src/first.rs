//! One window at a time. A second start only brings the first window to the front.
//!
//! This is only the bell at its door. Who owns the session is another question, and the lock of `store` answers it.
use futures::channel::mpsc;
use icepick_system::{Door, ask_now, private_folder};
use std::{io, path::Path, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const NAME: &str = "window.sock";
const RING: &str = "show\n";
const HEARD: &str = "ok\n";
const PATIENCE: Duration = Duration::from_secs(2);

/// `true`: another Icepick has a window and shows it now.
pub fn wake(state: &Path) -> bool {
    ask_now(&state.join(NAME), RING, PATIENCE, HEARD.len()).is_ok_and(|answer| answer == HEARD)
}

/// One item for each time somebody rings. Only after [`wake`] found nobody: what lies there from an earlier run is removed.
pub fn listen(state: &Path) -> io::Result<mpsc::UnboundedReceiver<()>> {
    private_folder(state)?;
    let door = Door::open(&state.join(NAME))?;
    let (rings, heard) = mpsc::unbounded();
    tokio::spawn(async move {
        while !rings.is_closed() {
            let mut guest = match door.guest().await {
                Ok(Some(guest)) => guest,
                Ok(None) => continue,
                Err(_) => {
                    tokio::time::sleep(PATIENCE).await;
                    continue;
                }
            };
            let rings = rings.clone();
            tokio::spawn(tokio::time::timeout(PATIENCE, async move {
                let mut word = [0; RING.len()];
                guest.read_exact(&mut word).await?;
                if word == RING.as_bytes() && rings.unbounded_send(()).is_ok() {
                    guest.write_all(HEARD.as_bytes()).await?;
                }
                io::Result::Ok(())
            }));
        }
    });
    Ok(heard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    async fn wake_from_another_program(state: &Path) -> bool {
        let state = state.to_owned();
        tokio::task::spawn_blocking(move || wake(&state)).await.unwrap()
    }
    #[tokio::test]
    async fn a_second_start_rings_at_the_first_one() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!wake_from_another_program(dir.path()).await, "nobody is there");
        // Left behind by a crash.
        drop(Door::open(&dir.path().join(NAME)).unwrap());
        assert!(!wake_from_another_program(dir.path()).await, "nobody listens");

        let mut rings = listen(dir.path()).unwrap();
        for _ in 0..2 {
            assert!(wake_from_another_program(dir.path()).await);
            assert_eq!(rings.next().await, Some(()));
        }
    }
    #[tokio::test]
    async fn a_program_that_ends_does_not_say_ok() {
        let dir = tempfile::tempdir().unwrap();
        drop(listen(dir.path()).unwrap());
        assert!(!wake_from_another_program(dir.path()).await);
    }
    #[tokio::test]
    async fn noise_does_not_open_a_window() {
        let dir = tempfile::tempdir().unwrap();
        let mut rings = listen(dir.path()).unwrap();
        let (mut noise, _) = icepick_system::visit(&dir.path().join(NAME)).await.unwrap();
        noise.write_all(b"GET / HTTP/1.1\n\n").await.unwrap();
        let mut answer = vec![];
        let _ = noise.read_to_end(&mut answer).await;
        assert!(answer.is_empty() && rings.try_recv().is_err());
    }
}
