//! The ways to the agent and to the engine on the machine: two sockets in a folder that only this user can open. The `ssh` of the line listens there.
use crate::{
    http,
    line::{Far, Line},
};
use icepick_model::{Error, Result, Secret};
use std::{fs::Permissions, io, os::unix::fs::PermissionsExt, path::PathBuf, sync::Arc, time::Duration};
use tempfile::TempDir;
use tokio::net::UnixStream;

/// Nothing has to live beside a connection here.
pub struct Held;
pub struct Road {
    web: reqwest::Client,
    socket: PathBuf,
    engine: PathBuf,
    _folder: TempDir,
}
impl Road {
    pub fn new(_: &Arc<Line>) -> Result<Self> {
        let folder = tempfile::Builder::new()
            .prefix("icepick-")
            .permissions(Permissions::from_mode(0o700))
            .tempdir();
        let folder = folder.map_err(|e| Error::Other(format!("The connection needs a temporary folder: {}", e.kind())))?;
        let socket = folder.path().join("agent");
        let web = reqwest::Client::builder()
            .unix_socket(socket.as_path())
            .no_proxy()
            .timeout(Duration::from_secs(5));
        // A connection that is kept would be dead after a break of the line.
        let web = web
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|_| Error::Other("the system has no usable TLS".into()))?;
        Ok(Self {
            web,
            engine: folder.path().join("engine"),
            socket,
            _folder: folder,
        })
    }
    /// What the `ssh` of the line does for it.
    pub fn forwards(&self, far: &Far) -> Vec<String> {
        let to = |socket: &PathBuf, port| ["-L".into(), format!("{}:127.0.0.1:{port}", socket.display())];
        [to(&self.engine, far.model), to(&self.socket, far.agent)].concat()
    }
    /// An answer of the agent comes over the `ssh` of the line, so it says enough.
    pub async fn line_is_open(&self) {}
    /// A connection to the agent that stays open, and what must live as long as it does.
    pub async fn agent(&self) -> io::Result<(UnixStream, Held)> {
        Ok((UnixStream::connect(&self.socket).await?, Held))
    }
    /// A connection straight to the engine.
    pub async fn engine(&self) -> io::Result<UnixStream> {
        UnixStream::connect(&self.engine).await
    }
    /// Of the agent and of the engine.
    #[cfg(test)]
    pub fn sockets(&self) -> [&std::path::Path; 2] {
        [&self.socket, &self.engine]
    }
    /// It ends with the `ssh` of the line.
    pub async fn close(&self) {}
    /// The status, and for 200 at most `limit` bytes.
    pub async fn get(&self, path: &str, key: &Secret, limit: usize) -> Result<(u16, Vec<u8>)> {
        let ask = self.web.get(format!("http://machine{path}")).bearer_auth(key.expose());
        let answer = ask.send().await.map_err(|e| http::silent(&e))?;
        match answer.status().as_u16() {
            200 => Ok((200, http::body(answer, limit).await?)),
            other => Ok((other, vec![])),
        }
    }
}
