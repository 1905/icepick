//! The far end of the line to the user's computer. The near end is `crates/link/src/near.rs` in the root desktop/CLI workspace, and both follow this:
//!
//! `/line/<path>` is `<path>` of the engine, with the same method, headers, status and answer. `GET /line` says that we can do it.
//! - `icepick-body: <sha256>` is the hash of the whole body. We keep that body, so that a later one can be built from it.
//! - `icepick-from: <sha256> 0+81000 ~2500 83000+900` builds a body: copy 81,000 bytes from the start of the kept one, take 2,500 that
//!   came, copy 900 from 83,000. If we cannot do that, the answer has `icepick-line: whole`, and the whole body has to come.
//! - `icepick-line: closed` in an answer: the engine did not answer.
//! - While the engine starts again, the answer is HTTP 503 with a JSON error, as the engine itself says it while it loads. Clients ask again
//!   by themselves then. After a closed connection some do not: OpenCode gives up a title or a summary, and it cannot know when to come back.
//! - `icepick-round-trip: <ms>`: how far away the user is.
//!
//! Bodies are kept in memory only, and no text of them may get into a log.
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{any, get},
};
use bytes::{Bytes, BytesMut};
use futures_util::{Stream, StreamExt, stream};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::{TokioExecutor, TokioIo, TokioTimer},
    server::conn::auto,
    service::TowerToHyperService,
};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};
use tokio::{net::TcpListener, time::Instant};

/// The near end sends nothing larger with a hash. It passes through without being kept.
const MAX_BODY: usize = 32 << 20;
/// A little more than the near end keeps, so that we seldom miss what it still has.
const MAX_BODIES: usize = 48;
const MAX_KEPT: usize = 96 << 20;
/// So much may be on its way before we confirm it. With the usual 64 KB to 1 MB a picture would wait for many round trips.
const WINDOW: u32 = 32 << 20;
/// The engine closes a quiet connection after 5 s. We drop it earlier, so that no question meets a closed door.
const ENGINE_IDLE: Duration = Duration::from_secs(4);

/// Collects the pieces of an answer on a long way. `false` passes every piece on as it comes.
const COLLECT: bool = true;
/// From this distance on, in ms.
const FAR: u32 = 60;
const LONGEST_GAP: Duration = Duration::from_millis(30);

/// In seconds, for the client. The engine needs 5 to 15 s, and many clients ask only two more times.
const COME_BACK: &str = "5";

const BODY: HeaderName = HeaderName::from_static("icepick-body");
const FROM: HeaderName = HeaderName::from_static("icepick-from");
const ROUND_TRIP: HeaderName = HeaderName::from_static("icepick-round-trip");
const LINE: HeaderName = HeaderName::from_static("icepick-line");
/// They belong to one connection, not to the message.
const HOP: [HeaderName; 5] = [
    header::CONNECTION,
    HeaderName::from_static("keep-alive"),
    header::TRANSFER_ENCODING,
    header::UPGRADE,
    header::TE,
];

/// What our program knows about the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// It was never ready, or it does not come back.
    Away,
    Ready,
    StartsAgain,
}
struct Far {
    engine: Client<HttpConnector, Body>,
    address: String,
    key: String,
    kept: Mutex<Kept>,
    now: Box<dyn Fn() -> Engine + Send + Sync>,
}

pub fn router(engine: &str, key: String, now: impl Fn() -> Engine + Send + Sync + 'static) -> Router {
    let mut connect = HttpConnector::new();
    connect.set_nodelay(true);
    let engine_client = Client::builder(TokioExecutor::new())
        .pool_timer(TokioTimer::new())
        .pool_idle_timeout(ENGINE_IDLE)
        .build(connect);
    let far = Far {
        engine: engine_client,
        address: engine.into(),
        key,
        kept: Mutex::default(),
        now: Box::new(now),
    };
    Router::new()
        .route("/line", get(|| async { "1" }))
        .route("/line/", any(pass))
        .route("/line/{*path}", any(pass))
        .with_state(Arc::new(far))
}

/// Serves HTTP/1.1 and HTTP/2 on one port. `axum::serve` cannot set the window, and leaves small packets waiting.
pub async fn serve(listener: TcpListener, app: Router) -> std::io::Result<()> {
    let mut server = auto::Builder::new(TokioExecutor::new());
    server
        .http2()
        .initial_stream_window_size(WINDOW)
        .initial_connection_window_size(WINDOW);
    loop {
        let stream = match listener.accept().await {
            Ok((stream, _)) => stream,
            Err(e) => {
                tracing::warn!(service="icepick-agent", error=%e, "accept");
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let (server, app) = (server.clone(), TowerToHyperService::new(app.clone()));
        tokio::spawn(async move {
            let _ = server.serve_connection(TokioIo::new(stream), app).await;
        });
    }
}

async fn pass(State(far): State<Arc<Far>>, request: Request) -> Response {
    let (mut head, body) = request.into_parts();
    let path = head.uri.path_and_query().map_or("", |p| p.as_str());
    let path = path.strip_prefix("/line").unwrap_or_default();
    let Ok(uri) = format!("http://{}{path}", far.address).parse() else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    head.uri = uri;
    head.version = axum::http::Version::HTTP_11;
    let away = head.headers.remove(ROUND_TRIP);
    let (from, hash) = (head.headers.remove(FROM), head.headers.remove(BODY));
    let body = if from.is_none() && hash.is_none() {
        body
    } else {
        let Some(whole) = far.whole(&head.headers, from, hash, body).await else {
            return say("whole");
        };
        head.headers.remove(header::CONTENT_LENGTH);
        Body::from(whole)
    };
    // Only now: the near end believes that we keep every body that got an answer.
    if (far.now)() == Engine::StartsAgain {
        return starts_again();
    }
    let Ok(answer) = far.engine.request(Request::from_parts(head, body)).await else {
        return match (far.now)() {
            Engine::Away => say("closed"),
            // It has just ended, and we are the first who notice.
            Engine::Ready | Engine::StartsAgain => starts_again(),
        };
    };
    let (mut head, body) = answer.into_parts();
    for name in HOP {
        head.headers.remove(name);
    }
    let body = match gap(away.as_ref(), &head.headers) {
        Some(gap) => Body::from_stream(collect(Body::new(body).into_data_stream(), gap)),
        None => Body::new(body),
    };
    Response::from_parts(head, body)
}
/// For the near end, never for a client.
fn say(what: &'static str) -> Response {
    let line = [(LINE, HeaderValue::from_static(what))];
    (StatusCode::BAD_GATEWAY, line).into_response()
}

/// For the client.
fn starts_again() -> Response {
    let head = [
        (header::CONTENT_TYPE, "application/json; charset=utf-8"),
        (header::RETRY_AFTER, COME_BACK),
    ];
    let why = r#"{"error":{"code":503,"message":"The engine is starting again. Try again in a few seconds.","type":"unavailable_error"}}"#;
    (StatusCode::SERVICE_UNAVAILABLE, head, why).into_response()
}

impl Far {
    /// The body that the client sent, or `None` if the near end has to send all of it.
    async fn whole(
        &self,
        headers: &HeaderMap,
        from: Option<HeaderValue>,
        hash: Option<HeaderValue>,
        body: Body,
    ) -> Option<Bytes> {
        // Without this somebody could learn from the time if a text was here before.
        if !knows(headers, &self.key) {
            return None;
        }
        let hash = hash?.to_str().ok()?.to_owned();
        let came = to_bytes(body, MAX_BODY).await.ok()?;
        let whole = match from {
            None => came,
            Some(from) => {
                let (base, parts) = from.to_str().ok()?.split_once(' ')?;
                let base = self.kept().get(base)?;
                build(&base, parts, came)?
            }
        };
        if hex::encode(Sha256::digest(&whole)) != hash {
            return None;
        }
        self.kept().put(hash, whole.clone());
        Some(whole)
    }
    fn kept(&self) -> std::sync::MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
/// As the engine checks it, which does so again.
fn knows(headers: &HeaderMap, key: &str) -> bool {
    let said = headers
        .get(header::AUTHORIZATION)
        .filter(|v| !v.is_empty())
        .or_else(|| headers.get("x-api-key"));
    let said = said.and_then(|v| v.to_str().ok()).unwrap_or_default();
    !key.is_empty() && said.strip_prefix("Bearer ").unwrap_or(said) == key
}
/// `parts` as in the head of this file. `None` if they do not fit to the bytes.
fn build(base: &[u8], parts: &str, mut came: Bytes) -> Option<Bytes> {
    let mut whole = BytesMut::new();
    for part in parts.split(' ') {
        if let Some(new) = part.strip_prefix('~') {
            let new: usize = new.parse().ok()?;
            if new > came.len() {
                return None;
            }
            whole.extend_from_slice(&came.split_to(new));
        } else {
            let (at, len) = part.split_once('+')?;
            let (at, len): (usize, usize) = (at.parse().ok()?, len.parse().ok()?);
            whole.extend_from_slice(base.get(at..at.checked_add(len)?)?);
        }
        if whole.len() > MAX_BODY {
            return None;
        }
    }
    came.is_empty().then(|| whole.freeze())
}

/// The newest bodies, the oldest goes first.
#[derive(Default)]
struct Kept {
    bodies: VecDeque<(String, Bytes)>,
    bytes: usize,
}
impl Kept {
    fn get(&self, hash: &str) -> Option<Bytes> {
        let found = self.bodies.iter().find(|(h, _)| h == hash);
        found.map(|(_, body)| body.clone())
    }
    fn put(&mut self, hash: String, body: Bytes) {
        if self.get(&hash).is_some() {
            return;
        }
        self.bytes += body.len();
        self.bodies.push_back((hash, body));
        while self.bodies.len() > MAX_BODIES || self.bytes > MAX_KEPT {
            let Some((_, old)) = self.bodies.pop_front() else {
                return;
            };
            self.bytes -= old.len();
        }
    }
}

/// After a pause only ten packets may leave before the first confirmation comes back, whatever their size. So on a long way the pieces of
/// an answer that is written word by word share packets, and the end does not wait for that confirmation.
fn gap(away: Option<&HeaderValue>, answer: &HeaderMap) -> Option<Duration> {
    let away: u32 = away?.to_str().ok()?.parse().ok()?;
    let kind = answer.get(header::CONTENT_TYPE)?.as_bytes();
    let words = COLLECT && away > FAR && kind.starts_with(b"text/event-stream");
    words.then(|| (Duration::from_millis(away.into()) / 9).min(LONGEST_GAP))
}
/// The first piece goes out at once, and so does the end. In between there is one group for each `gap`.
fn collect<E: Send + 'static>(
    pieces: impl Stream<Item = Result<Bytes, E>> + Send + Unpin + 'static,
    gap: Duration,
) -> impl Stream<Item = Result<Bytes, E>> + Send + 'static {
    struct Now<S, E> {
        pieces: S,
        group: BytesMut,
        next: Instant,
        end: Option<Option<E>>,
    }
    let now = Now {
        pieces,
        group: BytesMut::new(),
        next: Instant::now(),
        end: None,
    };
    stream::unfold(now, move |mut now| async move {
        while now.end.is_none() {
            let piece = if now.group.is_empty() {
                now.pieces.next().await
            } else {
                match tokio::time::timeout_at(now.next, now.pieces.next()).await {
                    Ok(piece) => piece,
                    Err(_) => break,
                }
            };
            match piece {
                Some(Ok(piece)) => now.group.extend_from_slice(&piece),
                Some(Err(e)) => now.end = Some(Some(e)),
                None => now.end = Some(None),
            }
            if !now.group.is_empty() && Instant::now() >= now.next {
                break;
            }
        }
        if !now.group.is_empty() {
            now.next = Instant::now() + gap;
            return Some((Ok(now.group.split().freeze()), now));
        }
        // An answer that broke off must look like that to the client too.
        let error = now.end.as_mut()?.take()?;
        Some((Err(error), now))
    })
}

#[cfg(test)]
mod tests;
