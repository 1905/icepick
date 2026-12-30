//! The private line: the `ssh` of this computer, kept alive.
//!
//! `ssh` never connects to the machine itself. We open that connection and pass the bytes on, over a port of this computer that
//! only one `ssh` can use once. So `ssh` ends when we end, however that happens: the system closes our side, and `ssh` has
//! nobody to talk to. No list of processes is needed. It also shows us the first words of the machine, before any `ssh` starts.
use crate::{agent::Agent, keys, near, programs};
use icepick_model::{Error, Result};
use std::{
    io::{self, ErrorKind},
    net::Ipv4Addr,
    path::PathBuf,
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, copy_bidirectional},
    net::{TcpListener, TcpStream},
    process::{Child, ChildStderr, Command},
    sync::watch,
    time::{sleep, timeout},
};
use tokio_util::sync::CancellationToken;

/// For one answer: a TCP connection, the greeting of the machine, the call of `ssh`.
const PATIENCE: Duration = Duration::from_secs(5);
const PAUSE: Duration = Duration::from_secs(1);
/// `start.sh` sends this word, the mark of the start and a reason, if the image cannot be loaded.
const IMAGE_FAILED: &str = "icepick-image-failed";
pub const SILENT: &str = "the machine cannot be reached";

/// Who we are on the machine and what listens there. The image fixes this, only tests differ.
#[derive(Clone)]
pub struct Far {
    pub user: String,
    pub model: u16,
    pub agent: u16,
    pub vpn: u16,
    /// `ssh` asks a quiet machine this often if it is still there, and ends after four questions without an answer.
    pub ask_every_s: u32,
}
impl Default for Far {
    fn default() -> Self {
        Self {
            user: "root".into(),
            model: 8080,
            agent: 8081,
            vpn: 8082,
            ask_every_s: 5,
        }
    }
}
#[derive(Clone, Debug)]
pub enum State {
    Up,
    /// Not up now, but it is being tried again and again.
    Down(Error),
    /// Trying again cannot help.
    Over(Error),
}
/// Everything about one line that does not change.
pub struct Line {
    pub far: Far,
    pub boot_id: String,
    pub address: (String, u16),
    pub port: u16,
    /// Local loopback port forwarded to `127.0.0.1:<far.vpn>` when GPU VPN is enabled for this rental.
    pub vpn_port: Option<u16>,
    /// The folder with the keys.
    pub keys: PathBuf,
}
/// The machine after its greeting.
pub struct Machine {
    stream: TcpStream,
    greeting: Vec<u8>,
}

impl Line {
    /// Runs until `stop`, or until trying again cannot help. No `ssh` is left when it returns.
    pub async fn keep(&self, agent: &Arc<Agent>, state: watch::Sender<State>, stop: CancellationToken) {
        loop {
            let Some(machine) = stop.run_until_cancelled(self.reach()).await else {
                return;
            };
            let end = match machine {
                Ok(machine) => self.carry(machine, agent, &state, &stop).await,
                Err(end) => end,
            };
            if stop.is_cancelled() {
                return;
            }
            tracing::debug!("the line is down: {end:?}");
            let over = matches!(end, State::Over(_));
            state.send_replace(end);
            if over || stop.run_until_cancelled(sleep(PAUSE)).await.is_none() {
                return;
            }
        }
    }
    async fn reach(&self) -> Result<Machine, State> {
        free_port(self.port).await.map_err(State::Down)?;
        if let Some(vpn_port) = self.vpn_port {
            drop(free_port(vpn_port).await.map_err(State::Down)?);
        }
        self.machine().await
    }
    /// Opens the connection and waits for the greeting of the SSH server. While the image loads there is none.
    pub async fn machine(&self) -> Result<Machine, State> {
        let quiet = |()| State::Down(Error::Silent(SILENT.into()));
        let hello = async {
            let mut stream = TcpStream::connect((self.address.0.as_str(), self.address.1)).await?;
            stream.set_nodelay(true)?;
            let mut greeting = Vec::new();
            while !greeting.contains(&b'\n') && greeting.len() < 512 {
                if stream.read_buf(&mut greeting).await? == 0 {
                    break;
                }
            }
            io::Result::Ok(Machine { stream, greeting })
        };
        let machine = timeout(PATIENCE, hello)
            .await
            .map_err(|_| quiet(()))?
            .map_err(|_: io::Error| quiet(()))?;
        if machine.greeting.starts_with(b"SSH-") {
            return Ok(machine);
        }
        // Nothing proves who says this. It is only shown, and the start is over.
        let text = String::from_utf8_lossy(&machine.greeting);
        let reason = text
            .strip_prefix(IMAGE_FAILED)
            .and_then(|t| t.trim().strip_prefix(&self.boot_id));
        Err(reason.map_or_else(
            || quiet(()),
            |why| {
                State::Over(Error::Other(format!(
                    "The machine could not load our program: {}",
                    crate::words::clean(why.trim(), "")
                )))
            },
        ))
    }
    /// Runs one `ssh` over the open connection, until one of the two ends. Then `ssh` is gone.
    async fn carry(&self, machine: Machine, agent: &Arc<Agent>, state: &watch::Sender<State>, stop: &CancellationToken) -> State {
        let mut what = vec!["-N".into(), "-T".into()];
        what.extend(agent.road.forwards(&self.far));
        if let Some(vpn_port) = self.vpn_port {
            what.push("-L".into());
            what.push(format!("127.0.0.1:{vpn_port}:127.0.0.1:{}", self.far.vpn));
        }
        let (mut ssh, pass) = match self.start(machine, &what, Stdio::null).await {
            Ok(started) => started,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return State::Over(Error::Other(format!(
                    "Icepick needs OpenSSH on this computer: there is no ssh.{}",
                    programs::GET_SSH
                )));
            }
            Err(e) => return State::Down(Error::Other(format!("The connection could not be started: {}", e.kind()))),
        };
        let said = tokio::spawn(last_words(ssh.stderr.take()));
        let mark = async {
            agent.road.line_is_open().await;
            let both = loop {
                let (report, both) = tokio::join!(agent.report(chrono::Utc::now()), agent.is_far_end());
                if report.is_ok() {
                    break both;
                }
                sleep(Duration::from_millis(200)).await;
            };
            let door = match free_port(self.port).await {
                Ok(door) => door,
                Err(e) => return e,
            };
            state.send_replace(State::Up);
            near::serve(agent.clone(), door, both).await;
            Error::Silent(SILENT.into())
        };
        tokio::select! {
            () = stop.cancelled() => {}
            _ = ssh.wait() => {}
            // The other side hung up. `ssh` sees that too and says why.
            _ = pass => { let _ = timeout(Duration::from_secs(2), ssh.wait()).await; }
            end = mark => {
                let _ = ssh.kill().await;
                return State::Down(end);
            }
        }
        let _ = ssh.kill().await;
        let said = said.await.unwrap_or_default();
        tracing::debug!("ssh ended: {}", said.trim());
        reason(&said)
    }
    /// One `ssh` for `what`, and the work that passes its bytes on to the machine. `ends`: its input and output.
    pub async fn start(
        &self,
        mut machine: Machine,
        what: &[String],
        ends: fn() -> Stdio,
    ) -> io::Result<(Child, impl Future<Output = io::Result<(u64, u64)>> + use<>)> {
        let door = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let ssh = self.ssh(door.local_addr()?.port(), what, ends).spawn()?;
        let pass = async move {
            let (mut near, _) = timeout(PATIENCE, door.accept()).await??;
            drop(door);
            near.set_nodelay(true)?;
            near.write_all(&machine.greeting).await?;
            copy_bidirectional(&mut near, &mut machine.stream).await
        };
        Ok((ssh, pass))
    }
    /// Only our key, only the machine that we know, nothing from the settings of the user.
    fn ssh(&self, door: u16, what: &[String], ends: fn() -> Stdio) -> Command {
        let mut ssh = Command::new(programs::ssh("ssh"));
        ssh.current_dir(&self.keys).args(["-F", "/dev/null", "-i", keys::CLIENT]);
        for option in [
            "BatchMode=yes",
            "IdentitiesOnly=yes",
            "IdentityAgent=none",
            "PreferredAuthentications=publickey",
            "StrictHostKeyChecking=yes",
            "UpdateHostKeys=no",
            &format!("UserKnownHostsFile={}", keys::KNOWN_HOSTS),
            "GlobalKnownHostsFile=/dev/null",
            &format!("HostKeyAlias={}", keys::alias(&self.boot_id)),
            "ControlPath=none",
            "ConnectTimeout=10",
            "ExitOnForwardFailure=yes",
            "StreamLocalBindUnlink=yes",
            // A request has the whole conversation in it: a third of the bytes are a third of the waiting on a long way.
            "Compression=yes",
            &format!("ServerAliveInterval={}", self.far.ask_every_s),
            "ServerAliveCountMax=4",
            "LogLevel=ERROR",
        ] {
            ssh.args(["-o", option]);
        }
        ssh.args(what);
        ssh.args(["-p", &door.to_string(), "-l", &self.far.user, "127.0.0.1"]);
        icepick_system::hide(&mut ssh)
            .env_remove("SSH_AUTH_SOCK")
            .stdin(ends())
            .stdout(ends())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        ssh
    }
}
/// The port, for this computer only. An `ssh` of an older Icepick that was just stopped can hold it for a moment.
pub async fn free_port(port: u16) -> Result<TcpListener> {
    for _ in 0..20 {
        match TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await {
            Ok(door) => return Ok(door),
            Err(e) if e.kind() == ErrorKind::AddrInUse => sleep(Duration::from_millis(100)).await,
            Err(e) => {
                return Err(Error::Other(format!(
                    "Port {port} of this computer cannot be used: {}. Choose another one in the settings.",
                    e.kind()
                )));
            }
        }
    }
    Err(Error::Other(format!(
        "Port {port} of this computer is used by another program. Close that program or choose another port in the settings."
    )))
}
/// Reads all the time, so that `ssh` never waits for us, and keeps the end.
pub async fn last_words(from: Option<ChildStderr>) -> String {
    let (mut kept, mut part) = (Vec::new(), [0; 1024]);
    if let Some(mut from) = from {
        while let Ok(n @ 1..) = from.read(&mut part).await {
            kept.extend_from_slice(&part[..n]);
            kept.drain(..kept.len().saturating_sub(4096));
        }
    }
    String::from_utf8_lossy(&kept).into_owned()
}
fn reason(said: &str) -> State {
    if said.contains("Host key verification failed") {
        let text = "Another machine answers at the address of this GPU, so Icepick did not connect";
        State::Over(Error::Other(text.into()))
    } else if said.contains("Permission denied (") {
        State::Over(Error::Other("The machine does not accept our key".into()))
    } else {
        State::Down(Error::Silent(
            "the connection to the machine is broken and is being made again".into(),
        ))
    }
}

/// What makes a long way to the machine short. Neither can be seen in an answer, only in the time that it takes.
#[cfg(test)]
mod tests {
    use super::*;

    fn line(to: u16) -> Line {
        Line {
            far: Far::default(),
            boot_id: "0123456789abcdef".into(),
            address: ("127.0.0.1".into(), to),
            port: 0,
            vpn_port: None,
            keys: PathBuf::new(),
        }
    }
    #[test]
    fn ssh_compresses() {
        let ssh = line(0).ssh(1, &[], Stdio::null);
        let args: Vec<_> = ssh.as_std().get_args().collect();
        assert!(args.windows(2).any(|a| a == ["-o", "Compression=yes"]), "{args:?}");
    }
    #[tokio::test]
    async fn a_small_packet_to_the_machine_does_not_wait_for_the_one_before() {
        let far = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let line = line(far.local_addr().unwrap().port());
        let greet = async {
            let (mut near, _) = far.accept().await.unwrap();
            near.write_all(b"SSH-2.0-test\r\n").await.unwrap();
            near
        };
        let (machine, _near) = tokio::join!(line.machine(), greet);
        assert!(machine.expect("a greeting").stream.nodelay().unwrap());
    }
}
