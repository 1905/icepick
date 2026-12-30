//! The near end of the line: it listens on the port of this computer and passes every request to our program on the machine, over one connection
//! that stays open. A request that is nearly the same as an earlier one goes without what is the same.
//!
//! The far end is `crates/icepick-agent/src/line.rs` of icepick, and its head says what both agree on. Why it is like this:
//! docs/architecture.md. Requests are kept in memory only, and no text of them may get into a log.
use crate::{agent::Agent, cut, image::sha256, pictures, reasoning};
use futures::{StreamExt, stream};
use http_body_util::{BodyExt, BodyStream, Full, Limited, StreamBody, combinators::UnsyncBoxBody};
use hyper::{
    HeaderMap, Method, Request, Response, Version,
    body::{Body, Bytes, Frame, Incoming},
    client::conn::http2::{self, SendRequest},
    header::{self, HeaderName, HeaderValue},
    http::request::Parts,
    server::conn::http1,
    service::service_fn,
};
use hyper_util::rt::{TokioExecutor, TokioIo};
use std::{
    collections::VecDeque,
    io,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};
use tokio::{
    io::copy_bidirectional,
    net::{TcpListener, TcpStream},
    sync::Mutex,
    task::JoinSet,
    time::{sleep, timeout},
};

/// A smaller body fits into the first packets anyway.
const SMALL: usize = 4 << 10;
/// A larger one passes through and is not kept.
const MAX_BODY: usize = 32 << 20;
const MAX_BODIES: usize = 32;
const MAX_KEPT: usize = 64 << 20;
/// For a new connection to our program on the machine.
const PATIENCE: Duration = Duration::from_secs(10);

const BODY: HeaderName = HeaderName::from_static("icepick-body");
const FROM: HeaderName = HeaderName::from_static("icepick-from");
const ROUND_TRIP: HeaderName = HeaderName::from_static("icepick-round-trip");
const LINE: HeaderName = HeaderName::from_static("icepick-line");
/// They belong to one connection, not to the message.
const HOP: [HeaderName; 7] = [
    header::CONNECTION,
    HeaderName::from_static("keep-alive"),
    HeaderName::from_static("proxy-connection"),
    header::TRANSFER_ENCODING,
    header::UPGRADE,
    header::TE,
    header::EXPECT,
];

type Data = UnsyncBoxBody<Bytes, hyper::Error>;

/// The newest request bodies that the machine has too. The oldest goes first.
#[derive(Default)]
pub struct Kept {
    bodies: VecDeque<(String, Bytes)>,
    bytes: usize,
}
impl Kept {
    fn put(&mut self, hash: String, body: Bytes) {
        if self.bodies.iter().any(|(h, _)| *h == hash) {
            return;
        }
        self.bytes += body.len();
        self.bodies.push_back((hash, body));
        while self.bodies.len() > MAX_BODIES || self.bytes > MAX_KEPT {
            let Some((_, old)) = self.bodies.pop_front() else { return };
            self.bytes -= old.len();
        }
    }
    /// The way to build `body` from a kept one that needs the fewest new bytes.
    fn nearest(&self, body: &[u8]) -> Option<(String, cut::Cut)> {
        // Of equal ones the newest.
        let best = self.bodies.iter().max_by_key(|(_, old)| cut::alike(old, body))?;
        let mut found = (best.0.clone(), cut::cut(&best.1, body));
        // Start and end say little when the client changes the start every time.
        for (hash, old) in self.bodies.iter().rev().take(3) {
            if found.1.new.len() <= SMALL {
                break;
            }
            let next = cut::cut(old, body);
            if next.new.len() < found.1.new.len() {
                found = (hash.clone(), next);
            }
        }
        Some(found)
    }
}

/// The open connection to our program on the machine.
#[derive(Clone)]
struct Wire {
    ask: SendRequest<Data>,
    /// The shortest one so far, in ms.
    round_trip: Arc<AtomicU32>,
}
struct Near {
    agent: Arc<Agent>,
    /// Our program on the machine is the far end. An older one is not, and gets the bytes of the client as they are.
    both: bool,
    wire: Mutex<Option<Wire>>,
}

/// Answers on `door` until it is dropped. All connections end with it.
pub async fn serve(agent: Arc<Agent>, door: TcpListener, both: bool) {
    let near = Arc::new(Near {
        agent,
        both,
        wire: Mutex::default(),
    });
    let mut work = JoinSet::new();
    let first = near.clone();
    // Before somebody asks, so that the first question does not wait for it.
    work.spawn(async move {
        if first.both
            && let Some(mut wire) = first.wire().await
        {
            for _ in 0..2 {
                wire.measure().await;
            }
        }
    });
    loop {
        tokio::select! {
            client = door.accept() => match client {
                Ok((client, _)) => { work.spawn(near.clone().talk(client)); }
                Err(_) => sleep(Duration::from_millis(100)).await,
            },
            Some(_) = work.join_next() => {}
        }
    }
}

impl Near {
    async fn talk(self: Arc<Self>, mut client: TcpStream) {
        let _ = client.set_nodelay(true);
        if self.both && self.wire().await.is_some() {
            let answer = service_fn(|request| self.clone().pass(request));
            let mut server = http1::Builder::new();
            server.auto_date_header(false).title_case_headers(true);
            let _ = server.serve_connection(TokioIo::new(client), answer).await;
        } else if let Ok(mut engine) = self.agent.road.engine().await {
            let _ = copy_bidirectional(&mut client, &mut engine).await;
        }
    }
    /// The open connection, or a new one if that has ended.
    async fn wire(&self) -> Option<Wire> {
        let mut slot = self.wire.lock().await;
        if slot.as_ref().is_none_or(|wire| wire.ask.is_closed()) {
            *slot = timeout(PATIENCE, self.connect()).await.ok().flatten();
        }
        slot.clone()
    }
    async fn connect(&self) -> Option<Wire> {
        let (stream, held) = self.agent.road.agent().await.ok()?;
        let (ask, talk) = http2::handshake(TokioExecutor::new(), TokioIo::new(stream)).await.ok()?;
        tokio::spawn(async move {
            let _held = held;
            let _ = talk.await;
        });
        let mut wire = Wire {
            ask,
            round_trip: Arc::new(u32::MAX.into()),
        };
        // Only an answer shows that somebody is there.
        wire.measure().await.then_some(wire)
    }
    /// One request of a client. An error closes its connection, as `ssh` does when the engine or the machine is gone.
    async fn pass(self: Arc<Self>, request: Request<Incoming>) -> io::Result<Response<Incoming>> {
        let (mut head, body) = request.into_parts();
        let target = head.uri.path_and_query().map_or("/", |p| p.as_str()).to_owned();
        head.uri = format!("http://machine/line{target}").parse().map_err(|_| gone())?;
        head.version = Version::HTTP_2;
        clean(&mut head.headers);
        // Only for somebody who has the key: another user of this computer could learn from the time what was asked before.
        let body = if head.method == Method::POST && self.agent.knows(&head.headers) {
            match gather(body).await? {
                Ok(whole) => {
                    let whole = match self.for_the_model(&target, &head.headers, &whole).await {
                        Some(new) => {
                            head.headers.insert(header::CONTENT_LENGTH, new.len().into());
                            new.into()
                        }
                        None => whole,
                    };
                    if whole.len() > SMALL {
                        return self.short(head, whole).await;
                    }
                    full(whole)
                }
                Err(large) => large,
            }
        } else {
            body.boxed_unsync()
        };
        self.send(head, body).await
    }
    /// The request with pictures and reasoning effort as this model expects them. `None`: as it is.
    async fn for_the_model(&self, path: &str, key: &HeaderMap, whole: &Bytes) -> Option<Vec<u8>> {
        let mut changed = None;
        if pictures::may_be_in(whole)
            && let Some(sees) = self.sees(key).await
        {
            let pictured = if !sees {
                pictures::left_out(whole)
            } else {
                let (whole, made) = (whole.clone(), self.agent.made.clone());
                // To open a large one takes a tenth of a second.
                tokio::task::spawn_blocking(move || pictures::smaller(&whole, &made))
                    .await
                    .ok()
                    .flatten()
            };
            if pictured.is_some() {
                changed = pictured;
            }
        }
        let (ai, effort) = self.agent.reasoning();
        let current = changed.as_deref().unwrap_or(whole);
        if let Some(reasoned) = reasoning::apply(path, current, ai, effort) {
            changed = Some(reasoned);
        }
        changed
    }
    /// If the model on the machine reads pictures. `None`: the engine does not answer now, and it will say so to the client too.
    async fn sees(&self, key: &HeaderMap) -> Option<bool> {
        if let Some(known) = self.agent.sees.get() {
            return Some(*known);
        }
        let mut ask = Request::get("http://machine/line/v1/models").body(()).ok()?;
        for name in [header::AUTHORIZATION, HeaderName::from_static("x-api-key")] {
            if let Some(value) = key.get(&name) {
                ask.headers_mut().insert(name, value.clone());
            }
        }
        let answer = self.send(ask.into_parts().0, full(Bytes::new())).await.ok()?;
        let answer = (answer.status() == 200).then(|| Limited::new(answer.into_body(), 256 << 10))?;
        let models: serde_json::Value = serde_json::from_slice(&answer.collect().await.ok()?.to_bytes()).ok()?;
        let can = models.pointer("/models/0/capabilities")?.as_array()?;
        Some(*self.agent.sees.get_or_init(|| can.iter().any(|c| c == "multimodal")))
    }
    /// Sends only what is new in `whole`, if the machine has something like it.
    async fn short(&self, mut head: Parts, whole: Bytes) -> io::Result<Response<Incoming>> {
        head.headers.remove(header::CONTENT_LENGTH);
        let plain = head.clone();
        let hash = sha256(&whole);
        head.headers.insert(BODY, value(&hash)?);
        let nearest = self.agent.kept().nearest(&whole);
        if let Some((old, cut)) = nearest {
            tracing::debug!("{} of the {} bytes of a request are new", cut.new.len(), whole.len());
            let mut short = head.clone();
            short.headers.insert(FROM, value(&format!("{old} {}", cut.parts))?);
            let answer = self.send(short, full(cut.new.into())).await?;
            if !wants_all(&answer) {
                self.agent.kept().put(hash, whole);
                return Ok(answer);
            }
            // It has started again and knows nothing any more.
            self.agent.forget_requests();
        }
        let answer = self.send(head, full(whole.clone())).await?;
        if !wants_all(&answer) {
            self.agent.kept().put(hash, whole);
            return Ok(answer);
        }
        self.send(plain, full(whole)).await
    }
    async fn send(&self, head: Parts, body: Data) -> io::Result<Response<Incoming>> {
        let mut request = Request::from_parts(head, body);
        for _ in 0..2 {
            let mut wire = self.wire().await.ok_or_else(gone)?;
            request.headers_mut().insert(ROUND_TRIP, wire.round_trip.load(Relaxed).into());
            match wire.ask.try_send_request(request).await {
                Ok(answer) if answer.headers().get(LINE).is_some_and(|v| v == "closed") => break,
                Ok(mut answer) => {
                    *answer.version_mut() = Version::HTTP_11;
                    return Ok(answer);
                }
                // Nothing of it has left if we get it back: the connection had ended before.
                Err(mut e) => match e.take_message() {
                    Some(back) => request = back,
                    None => break,
                },
            }
        }
        Err(gone())
    }
}
impl Wire {
    /// Asks if somebody is there, and how long that takes.
    async fn measure(&mut self) -> bool {
        let Ok(ask) = Request::get("http://machine/line").body(full(Bytes::new())) else {
            return false;
        };
        let begun = Instant::now();
        let answer = timeout(PATIENCE, self.ask.send_request(ask)).await;
        let here = matches!(answer, Ok(Ok(answer)) if answer.status() == 200);
        if here {
            let ms = begun.elapsed().as_millis() as u32;
            self.round_trip.fetch_min(ms, Relaxed);
        }
        here
    }
}
fn wants_all(answer: &Response<Incoming>) -> bool {
    answer.headers().contains_key(LINE)
}
fn gone() -> io::Error {
    io::ErrorKind::ConnectionReset.into()
}
fn value(text: &str) -> io::Result<HeaderValue> {
    HeaderValue::from_str(text).map_err(|_| gone())
}
fn full(body: Bytes) -> Data {
    Full::new(body).map_err(|never| match never {}).boxed_unsync()
}
/// Takes out what belongs to the connection of the client, and what only the two ends say to each other.
fn clean(headers: &mut HeaderMap) {
    let listed: Vec<HeaderName> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .filter_map(|name| name.trim().parse().ok())
        .collect();
    for name in HOP.iter().chain(&listed).chain(&[BODY, FROM, ROUND_TRIP, LINE]) {
        headers.remove(name);
    }
}
/// The whole body, or all of it as a stream if it is too large to be kept.
async fn gather(mut body: Incoming) -> io::Result<Result<Bytes, Data>> {
    if body.size_hint().lower() > MAX_BODY as u64 {
        return Ok(Err(body.boxed_unsync()));
    }
    let mut all = Vec::with_capacity(body.size_hint().lower() as usize);
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.map_err(|_| gone())?.into_data() {
            all.extend_from_slice(&data);
        }
        if all.len() > MAX_BODY {
            let start = stream::iter([Ok(Frame::data(all.into()))]);
            return Ok(Err(StreamBody::new(start.chain(BodyStream::new(body))).boxed_unsync()));
        }
    }
    Ok(Ok(all.into()))
}

#[cfg(all(test, unix))]
mod tests;
