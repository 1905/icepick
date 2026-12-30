//! One way to ask a provider: time limits, pauses, and errors without secrets.
use icepick_model::{Error, Provider, Secret};
use reqwest::{Method, RequestBuilder, Response, header::RETRY_AFTER};
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(20);
/// Renting takes longer at the provider, and a lost answer is hard to sort out.
pub const RENT_TIMEOUT: Duration = Duration::from_secs(60);
const LONGEST_WAIT: Duration = Duration::from_secs(10);

/// Follows no redirect, so a key never reaches another address. RunPod and Lium answer 403 without a User-Agent.
pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent("gpu-rental/1.0")
        .connect_timeout(Duration::from_secs(10))
        .timeout(TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("the TLS library starts")
}

/// How long to wait. Tests wait less.
#[derive(Clone, Copy)]
pub struct Pace {
    /// Before a read is sent again.
    pub again: [Duration; 2],
    /// Before each look for a pod whose rent request got no clear answer.
    pub look: [Duration; 5],
}
impl Default for Pace {
    fn default() -> Self {
        Self {
            again: [1, 3].map(Duration::from_secs),
            look: [2, 3, 5, 10, 15].map(Duration::from_secs),
        }
    }
}

pub struct Http {
    client: reqwest::Client,
    provider: Provider,
    base: String,
    key: Secret,
    pub pace: Pace,
}
impl Http {
    pub fn new(client: reqwest::Client, provider: Provider, base: &str, key: Secret) -> Self {
        Self {
            client,
            provider,
            base: base.into(),
            key,
            pace: Pace::default(),
        }
    }
    pub fn call(&self, method: Method, path: &str) -> RequestBuilder {
        let call = self.client.request(method, format!("{}{path}", self.base));
        match self.provider {
            // Vast and Lium show their offers to everybody.
            _ if self.key.is_empty() => call,
            Provider::Lium => call.header("X-API-Key", self.key.expose()),
            Provider::RunPod | Provider::Vast => call.bearer_auth(self.key.expose()),
        }
    }
    /// For what may be repeated without harm: reads and deletes.
    pub async fn ask<T: DeserializeOwned>(&self, call: RequestBuilder) -> Result<T, Failure> {
        for pause in self.pace.again {
            let Some(copy) = call.try_clone() else { break };
            match self.once(copy, &[]).await {
                Err(f) if f.passing() => tokio::time::sleep(f.wait.unwrap_or(pause)).await,
                done => return done,
            }
        }
        self.once(call, &[]).await
    }
    /// Like [`Http::ask`]. `None`: the provider does not know it (any more).
    pub async fn find<T: DeserializeOwned>(&self, call: RequestBuilder) -> Result<Option<T>, Failure> {
        match self.ask(call).await {
            Err(f) if f.status == 404 => Ok(None),
            found => found.map(Some),
        }
    }
    /// Sends it one time. Providers may repeat a request in their answer, so the values of `env` never get into an error.
    pub async fn once<T: DeserializeOwned>(&self, call: RequestBuilder, env: &[(String, String)]) -> Result<T, Failure> {
        let response = call.send().await.map_err(|e| self.lost(&e))?;
        let (status, wait) = (response.status(), wait(&response));
        let body = response.bytes().await.map_err(|e| self.lost(&e))?;
        // A delete is answered without a body.
        let json = serde_json::from_slice(if body.is_empty() { b"null" } else { &body });
        let refused = json.as_ref().is_ok_and(|v: &Value| v["success"] == false);
        if status.is_success() && !refused {
            return json.and_then(T::deserialize).map_err(|_| Failure {
                status: status.as_u16(),
                text: format!("{} sent an answer that Icepick does not understand", self.provider),
                ..Failure::default()
            });
        }
        let (code, said) = reason(json.ok(), &body);
        let clean = |text| redact(text, self.key.expose(), env);
        let said: String = clean(said).chars().take(300).collect();
        Err(Failure {
            // Vast can say no with 200.
            status: if status.is_success() { 400 } else { status.as_u16() },
            text: if said.is_empty() {
                format!("{} answered with status {}", self.provider, status.as_u16())
            } else {
                format!("{} says: {said}", self.provider)
            },
            code: clean(code),
            unsent: false,
            wait,
        })
    }
    /// The text of the library names addresses, so it is not used.
    fn lost(&self, e: &reqwest::Error) -> Failure {
        let provider = self.provider;
        Failure {
            // A key with characters that no request can carry.
            status: if e.is_builder() { 401 } else { 0 },
            text: if e.is_timeout() {
                format!("{provider} did not answer in time")
            } else if e.is_connect() {
                format!("{provider} cannot be reached")
            } else {
                format!("the connection to {provider} broke")
            },
            unsent: e.is_connect() || e.is_builder(),
            ..Failure::default()
        }
    }
}

/// Why there is no useful answer.
#[derive(Debug, Default)]
pub struct Failure {
    /// 0: no answer at all.
    pub status: u16,
    /// The provider's own word for the reason, if it sends one.
    pub code: String,
    /// For people, without secrets.
    pub text: String,
    /// It never reached the provider.
    unsent: bool,
    /// How long the provider asks us to wait.
    wait: Option<Duration>,
}
impl Failure {
    /// Nobody can tell whether the provider did what we asked. A clear no is 4xx, except a time limit (408).
    pub fn unclear(&self) -> bool {
        !self.unsent && (self.status == 408 || !(400..500).contains(&self.status))
    }
    /// It can work a moment later.
    fn passing(&self) -> bool {
        matches!(self.status, 0 | 408 | 429 | 500..)
    }
}
impl From<Failure> for Error {
    fn from(f: Failure) -> Self {
        match f.status {
            401 | 403 => Error::Refused,
            402 => Error::NoMoney,
            _ if f.unclear() || f.passing() => Error::Silent(f.text),
            _ => Error::Other(f.text),
        }
    }
}

fn wait(response: &Response) -> Option<Duration> {
    let seconds = response.headers().get(RETRY_AFTER)?.to_str().ok()?.parse().ok()?;
    Some(Duration::from_secs(seconds).min(LONGEST_WAIT))
}

/// The code and the message of an error. RunPod follows RFC 9457, Vast sends `error` and `msg`, Lium an object `error`,
/// and all of them sometimes only text.
fn reason(json: Option<Value>, body: &[u8]) -> (String, String) {
    let Some(json) = json else {
        let text = String::from_utf8_lossy(body);
        let page = text.trim_start().starts_with('<');
        return (String::new(), if page { String::new() } else { text.trim().to_owned() });
    };
    let first = |places: &[&str]| {
        let mut texts = places.iter().filter_map(|p| json.pointer(p)?.as_str());
        texts.find(|t| !t.is_empty()).unwrap_or_default().to_owned()
    };
    (
        first(&["/error/code", "/code", "/error"]),
        first(&[
            "/errors/0",
            "/error/message",
            "/detail/0/msg",
            "/detail",
            "/msg",
            "/message",
            "/error",
        ]),
    )
}

/// Shorter values are settings, not secrets, and would tear holes into the text.
const SHORTEST_SECRET: usize = 12;
/// Removes secrets from the words of a provider, also if they are cut off.
fn redact(mut text: String, key: &str, env: &[(String, String)]) -> String {
    let secrets = env.iter().map(|(_, value)| value.as_str()).chain([key]);
    for secret in secrets.filter(|s| s.len() >= SHORTEST_SECRET) {
        text = text.replace(secret, "[removed]");
        let pieces: Vec<String> = text
            .split(|c: char| !c.is_ascii_alphanumeric() && !"+/._~-".contains(c))
            .map(|piece| piece.trim_matches('.'))
            .filter(|piece| piece.len() >= SHORTEST_SECRET && secret.contains(piece))
            .map(str::to_owned)
            .collect();
        for piece in pieces {
            text = text.replace(&piece, "[removed]");
        }
    }
    text
}

#[cfg(test)]
mod tests;
