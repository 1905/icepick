//! A rented machine on this computer: a real `sshd` with the settings of the image, a stand-in for model and agent, and a cable to
//! it that tests can cut.
use super::*;
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Child, Command, Stdio},
};
use tokio::{
    io::{AsyncWriteExt, copy_bidirectional},
    net::{TcpListener, TcpStream},
};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, path, query_param},
};

pub const BOOT: &str = "0123456789abcdef";
pub const OUR_KEY: &str = "sk-ip-A1b2C3d4E5f6G7h8";

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Through,
    /// Hangs up.
    Closed,
    /// Holds the connection and passes nothing on.
    Frozen,
    Says(&'static str),
}
pub struct World {
    pub settings: Settings,
    home: TempDir,
    far: line::Far,
    address: u16,
    cable: watch::Sender<Mode>,
    sshd: Child,
    _servers: [MockServer; 3],
}
impl Drop for World {
    fn drop(&mut self) {
        let _ = self.sshd.kill();
        let _ = self.sshd.wait();
    }
}
impl World {
    /// `None` and a message if this computer has no `sshd`.
    pub async fn new() -> Option<Self> {
        Self::with(|_| ()).await
    }
    /// A machine booted with `ICEPICK_VPN=1`: `sshd` permits forwarding to `far.vpn`, and `/api/status` reports `"vpn": true`.
    pub async fn with_vpn() -> Option<Self> {
        Self::build(true, |_| ()).await
    }
    /// `change` gets the folder of the server before it starts.
    pub async fn with(change: impl FnOnce(&Path)) -> Option<Self> {
        Self::build(false, change).await
    }
    async fn build(vpn_enabled: bool, change: impl FnOnce(&Path)) -> Option<Self> {
        let Some(program) = ["/usr/sbin/sshd", "/usr/local/sbin/sshd", "/opt/homebrew/sbin/sshd"]
            .into_iter()
            .find(|p| Path::new(p).exists())
        else {
            eprintln!("skipped: there is no sshd on this computer");
            return None;
        };
        let home = tempfile::tempdir().unwrap();
        let made = Keys::make(&home.path().join("our lines"), BOOT, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        let server = home.path().join("server");
        fs::create_dir(&server).unwrap();
        fs::write(server.join("host"), BASE64.decode(made.host.expose()).unwrap()).unwrap();
        fs::write(server.join("authorized_keys"), &made.public).unwrap();
        change(&server);
        fs::set_permissions(server.join("host"), fs::Permissions::from_mode(0o600)).unwrap();
        let (model, agent, vpn) = (
            MockServer::start().await,
            MockServer::start().await,
            MockServer::start().await,
        );
        let port = |s: &MockServer| s.address().port();
        serve(&model, &agent, &vpn, vpn_enabled).await;
        let user = String::from_utf8(Command::new("id").arg("-un").output().unwrap().stdout)
            .unwrap()
            .trim()
            .to_owned();
        let sshd_port = free_port();
        let permit_vpn = if vpn_enabled {
            format!(" 127.0.0.1:{}", port(&vpn))
        } else {
            String::new()
        };
        // The lines of `docker/pod/start.sh` in the image, with the ports and the user of this test.
        let config = format!(
            "Port {sshd_port}\nListenAddress 127.0.0.1\nHostKey {dir}/host\nPidFile none\nAuthorizedKeysFile {dir}/authorized_keys\n\
             PermitRootLogin prohibit-password\nPubkeyAuthentication yes\nPasswordAuthentication no\nKbdInteractiveAuthentication no\n\
             UsePAM {pam}\nStrictModes no\nAllowUsers {user}\nAllowTcpForwarding local\nPermitOpen 127.0.0.1:{} 127.0.0.1:{}{permit_vpn}\n\
             AllowAgentForwarding no\nX11Forwarding no\nPermitTTY no\nForceCommand /bin/false\n",
            port(&model),
            port(&agent),
            dir = server.display(),
            pam = if user == "root" { "yes" } else { "no" },
        );
        fs::write(server.join("config"), config).unwrap();
        let mut sshd = Command::new(program);
        let sshd = sshd
            .arg("-D")
            .arg("-f")
            .arg(server.join("config"))
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        until("sshd listens", async || {
            TcpStream::connect(("127.0.0.1", sshd_port)).await.is_ok()
        })
        .await;
        let (cable, mode) = watch::channel(Mode::Through);
        let plug = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = plug.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((near, _)) = plug.accept().await {
                tokio::spawn(wire(near, sshd_port, mode.clone()));
            }
        });
        let far = line::Far {
            user,
            model: port(&model),
            agent: port(&agent),
            vpn: port(&vpn),
            ask_every_s: 1,
        };
        let mut settings = super::settings();
        settings.vpn = vpn_enabled;
        settings.vpn_port = free_port();
        Some(Self {
            settings,
            home,
            far,
            address,
            cable,
            sshd,
            _servers: [model, agent, vpn],
        })
    }
    pub fn cable(&self, mode: Mode) {
        self.cable.send_replace(mode);
    }
    pub fn pod(&self) -> Pod {
        pod(self.address)
    }
    /// A new one each time, as after a restart of the program.
    pub fn launcher(&self) -> SshLauncher {
        launcher(self.home.path(), self.far.clone())
    }
    pub fn keys(&self) -> PathBuf {
        self.home.path().join("our lines").join(BOOT)
    }
    /// How many `ssh` processes use the port of this test.
    pub fn ssh(&self) -> usize {
        let forward = format!(":127.0.0.1:{} ", self.far.model);
        let found = Command::new("pgrep")
            .args(["-f", "-x", &format!("ssh .*{forward}.*")])
            .output()
            .unwrap();
        String::from_utf8(found.stdout).unwrap().lines().count()
    }
    /// Everything that [`from_description`] needs in another process.
    pub fn describe(&self) -> String {
        let line::Far { user, model, agent, .. } = &self.far;
        format!(
            "{}|{user}|{model}|{agent}|{}|{}",
            self.home.path().display(),
            self.address,
            self.settings.port
        )
    }
}
pub fn from_description(text: &str) -> (SshLauncher, Pod, Settings) {
    let part: Vec<_> = text.split('|').collect();
    let port = |n: usize| part[n].parse().unwrap();
    let far = line::Far {
        user: part[1].into(),
        model: port(2),
        agent: port(3),
        vpn: 8082,
        ask_every_s: 1,
    };
    (
        launcher(Path::new(part[0]), far),
        pod(port(4)),
        Settings {
            port: port(5),
            ..Settings::default()
        },
    )
}
fn launcher(home: &Path, far: line::Far) -> SshLauncher {
    SshLauncher {
        far,
        ..SshLauncher::new(home.join("our lines"))
    }
}
fn pod(port: u16) -> Pod {
    at("127.0.0.1", port)
}
pub fn at(host: &str, port: u16) -> Pod {
    Pod {
        id: "pod-1".into(),
        boot_id: BOOT.into(),
        running: true,
        ssh: Some((host.into(), port)),
        price: Usd::cents(63),
        created: icepick_fakes::now(),
        gpu_name: "RTX 5090".into(),
        deleting: false,
    }
}
pub fn new_key(dir: &Path, name: &str) {
    fs::remove_file(dir.join(name)).unwrap();
    let made = Command::new("ssh-keygen")
        .args(["-q", "-t", "ed25519", "-N", "", "-f"])
        .arg(dir.join(name))
        .status();
    assert!(made.unwrap().success());
}
async fn serve(model: &MockServer, agent: &MockServer, vpn: &MockServer, vpn_enabled: bool) {
    let text = |t: &str| ResponseTemplate::new(200).set_body_string(t);
    Mock::given(path("/v1/models"))
        .respond_with(text("the model"))
        .mount(model)
        .await;
    Mock::given(path("/vpn-check"))
        .respond_with(text("vpn exit ok"))
        .mount(vpn)
        .await;
    let status =
        serde_json::json!({"boot_id": BOOT, "stage": "ready", "idle_s": 3, "vpn": vpn_enabled, "llama": {"gen_tps": 412.5}});
    Mock::given(path("/api/status"))
        .respond_with(ResponseTemplate::new(200).set_body_json(status))
        .mount(agent)
        .await;
    let log = Mock::given(path("/api/logs"))
        .and(query_param("n", "2"))
        .and(header("Authorization", format!("Bearer {OUR_KEY}").as_str()));
    log.respond_with(text(&format!("one\ntwo with {OUR_KEY}\nthree\n")))
        .mount(agent)
        .await;
}
/// One connection over the cable.
async fn wire(mut near: TcpStream, to: u16, mut mode: watch::Receiver<Mode>) {
    let now = *mode.borrow_and_update();
    match now {
        Mode::Closed => {}
        Mode::Says(text) => {
            let _ = near.write_all(text.as_bytes()).await;
        }
        Mode::Frozen => {
            let _ = mode.changed().await;
        }
        Mode::Through => {
            let mut far = TcpStream::connect(("127.0.0.1", to)).await.unwrap();
            tokio::select! {
                _ = copy_bidirectional(&mut near, &mut far) => {}
                _ = mode.changed() => {}
            }
            if *mode.borrow() == Mode::Frozen {
                let _ = mode.changed().await;
            }
        }
    }
}
