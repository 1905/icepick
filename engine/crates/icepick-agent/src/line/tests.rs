use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use tokio::{sync::mpsc, time::timeout};

const KEY: &str = "sk-ip-test";
const SOON: Duration = Duration::from_secs(5);

/// What the engine got: method, path with question, headers, body.
type Got = (String, String, HeaderMap, Bytes);
struct World {
    base: String,
    near: reqwest::Client,
    engine: Arc<TheEngine>,
    got: mpsc::UnboundedReceiver<Got>,
}
struct TheEngine {
    got: mpsc::UnboundedSender<Got>,
    /// Answers that are being written now.
    writing: AtomicUsize,
}
struct Writing(Arc<TheEngine>);
impl Drop for Writing {
    fn drop(&mut self) {
        self.0.writing.fetch_sub(1, SeqCst);
    }
}
async fn engine(State(engine): State<Arc<TheEngine>>, request: Request) -> Response {
    let (head, body) = request.into_parts();
    let body = to_bytes(body, usize::MAX).await.unwrap();
    let path = head.uri.to_string();
    let _ = engine.got.send((head.method.to_string(), path.clone(), head.headers, body));
    match path.as_str() {
        "/v1/endless" => {
            engine.writing.fetch_add(1, SeqCst);
            let pieces = stream::unfold((0, Writing(engine)), |(n, writing)| async move {
                tokio::time::sleep(Duration::from_millis(if n == 0 { 0 } else { 20 })).await;
                let piece = Bytes::from(format!("data: {n}\n\n"));
                Some((Ok::<_, std::io::Error>(piece), (n + 1, writing)))
            });
            let kind = [(header::CONTENT_TYPE, "text/event-stream")];
            (kind, Body::from_stream(pieces)).into_response()
        }
        "/v1/thinks" => {
            engine.writing.fetch_add(1, SeqCst);
            let _writing = Writing(engine);
            std::future::pending().await
        }
        "/v1/breaks" => {
            let pieces = stream::unfold(0, |n| async move {
                tokio::time::sleep(Duration::from_millis(30)).await;
                let piece = if n < 2 {
                    Ok("data: 1\n\n")
                } else {
                    Err(std::io::Error::other("gone"))
                };
                (n < 3).then_some((piece, n + 1))
            });
            Body::from_stream(pieces).into_response()
        }
        "/v1/wrong" => (StatusCode::BAD_REQUEST, [("x-of-engine", "yes")], "{\"error\":1}").into_response(),
        _ => "ok".into_response(),
    }
}
async fn listen(app: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    tokio::spawn(serve(listener, app));
    address
}
async fn world() -> World {
    let (send, got) = mpsc::unbounded_channel();
    let engine_state = Arc::new(TheEngine {
        got: send,
        writing: AtomicUsize::new(0),
    });
    let app = Router::new().fallback(any(engine)).with_state(engine_state.clone());
    let address = listen(app).await;
    let base = format!("http://{}", listen(router(&address, KEY.into(), || Engine::Away)).await);
    let near = reqwest::Client::builder().no_proxy().http2_prior_knowledge().build().unwrap();
    World {
        base,
        near,
        engine: engine_state,
        got,
    }
}
fn sha(body: &[u8]) -> String {
    hex::encode(Sha256::digest(body))
}
impl World {
    fn post(&self, path: &str, body: impl Into<reqwest::Body>) -> reqwest::RequestBuilder {
        let url = format!("{}/line{path}", self.base);
        self.near.post(url).bearer_auth(KEY).body(body)
    }
    async fn got(&mut self) -> Got {
        timeout(SOON, self.got.recv()).await.unwrap().unwrap()
    }
    async fn writing(&self, want: usize) {
        let begun = Instant::now();
        while self.engine.writing.load(SeqCst) != want {
            assert!(begun.elapsed() < SOON, "never {want}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
}
fn said(answer: &reqwest::Response) -> Option<&str> {
    answer.headers().get(LINE).map(|v| v.to_str().unwrap())
}

#[tokio::test]
async fn every_path_and_every_answer_of_the_engine_passes() {
    let mut world = world().await;
    let here = world.near.get(format!("{}/line", world.base)).send().await;
    assert_eq!(here.unwrap().status(), 200);
    for path in ["/", "/v1/models", "/slots?a=%20b&c=d", "/health"] {
        let answer = world.near.get(format!("{}/line{path}", world.base)).send().await.unwrap();
        assert_eq!((answer.status().as_u16(), said(&answer)), (200, None));
        let (method, asked, headers, body) = world.got().await;
        assert_eq!((method.as_str(), asked.as_str()), ("GET", path));
        assert!(body.is_empty() && !headers.contains_key("transfer-encoding"));
    }
    let wrong = world.post("/v1/wrong", "{}").send().await.unwrap();
    assert_eq!(wrong.status(), 400);
    assert_eq!(wrong.headers()["x-of-engine"], "yes");
    assert_eq!(wrong.text().await.unwrap(), "{\"error\":1}");
    let (_, _, headers, body) = world.got().await;
    assert_eq!(headers["content-length"], "2");
    assert_eq!(body, "{}");
    let empty = world.near.post(format!("{}/line/v1/x", world.base));
    empty.header("content-length", 0).send().await.unwrap();
    assert_eq!(world.got().await.2["content-length"], "0");
}
#[tokio::test]
async fn a_body_is_built_from_an_earlier_one() {
    let mut world = world().await;
    let first = Bytes::from("start old middle end".repeat(100));
    let answer = world
        .post("/v1/chat", first.clone())
        .header("icepick-body", sha(&first))
        .send()
        .await
        .unwrap();
    assert_eq!(said(&answer), None);
    assert_eq!(world.got().await.3, first);
    let whole = [&first[..700], b"new \xff bytes", &first[900..2000]].concat();
    let answer = world
        .post("/v1/chat", &b"new \xff bytes"[..])
        .header("icepick-body", sha(&whole))
        .header("icepick-from", format!("{} 0+700 ~11 900+1100", sha(&first)))
        .header("icepick-round-trip", 285)
        .send()
        .await
        .unwrap();
    assert_eq!((answer.status().as_u16(), said(&answer)), (200, None));
    let (_, path, headers, body) = world.got().await;
    assert_eq!((path.as_str(), &body[..]), ("/v1/chat", &whole[..]));
    assert_eq!(headers["content-length"], whole.len().to_string());
    assert_eq!(headers["authorization"], format!("Bearer {KEY}"));
    assert!(!headers.keys().any(|k| k.as_str().starts_with("icepick")));
    // The built one is kept too.
    let same = world
        .post("/v1/chat", "")
        .header("icepick-body", sha(&whole))
        .header("icepick-from", format!("{} 0+{}", sha(&whole), whole.len()));
    assert_eq!(said(&same.send().await.unwrap()), None);
    assert_eq!(world.got().await.3, whole);
}
#[tokio::test]
async fn it_asks_for_the_whole_body_when_it_cannot_build_it() {
    let mut world = world().await;
    let old = "0123456789";
    let first = world.post("/v1/chat", old).header("icepick-body", sha(old.as_bytes()));
    first.send().await.unwrap();
    world.got().await;
    let (old, new) = (sha(old.as_bytes()), sha(b"0123new"));
    let good = format!("{old} 0+4 ~3");
    let huge = usize::MAX;
    for (key, hash, from) in [
        (KEY, &new, format!("{new} 0+4 ~3")),
        (KEY, &old, good.clone()),
        (KEY, &new, format!("{old} 0+4 ~2")),
        (KEY, &new, format!("{old} 0+4 ~4")),
        (KEY, &new, format!("{old} 8+4 ~3")),
        (KEY, &new, format!("{old} {huge}+{huge} ~3")),
        (KEY, &new, format!("{old} nonsense")),
        (KEY, &new, String::new()),
        // Without the key nobody learns what was here.
        ("wrong", &new, good.clone()),
        ("", &new, good.clone()),
    ] {
        let ask = world.near.post(format!("{}/line/v1/chat", world.base));
        let ask = ask.bearer_auth(key).body("new");
        let ask = ask.header("icepick-body", hash).header("icepick-from", &from);
        let answer = ask.send().await.unwrap();
        assert_eq!(said(&answer), Some("whole"), "{key} {from}");
    }
    assert!(world.got.try_recv().is_err(), "the engine heard of it");
    let ask = world.near.post(format!("{}/line/v1/chat", world.base));
    let ask = ask.header("x-api-key", KEY).body("new");
    let ask = ask.header("icepick-body", new).header("icepick-from", good);
    assert_eq!(said(&ask.send().await.unwrap()), None);
    assert_eq!(world.got().await.3, "0123new");
}
#[tokio::test]
async fn an_abort_reaches_the_engine_and_nobody_else() {
    let mut world = world().await;
    let mut other = world.post("/v1/endless", "").send().await.unwrap();
    // While it writes, and while it still thinks.
    let mut answer = world.post("/v1/endless", "").send().await.unwrap();
    assert_eq!(answer.chunk().await.unwrap().unwrap(), "data: 0\n\n");
    world.writing(2).await;
    drop(answer);
    world.writing(1).await;
    let thinks = tokio::spawn(world.post("/v1/thinks", "").send());
    world.writing(2).await;
    thinks.abort();
    world.writing(1).await;
    for _ in 0..3 {
        assert!(timeout(SOON, other.chunk()).await.unwrap().unwrap().is_some());
    }
    // An answer that breaks off does not look complete.
    let breaks = world.post("/v1/breaks", "").send().await.unwrap();
    assert!(breaks.bytes().await.is_err());
    while world.got.try_recv().is_ok() {}
}
#[tokio::test]
async fn an_engine_that_is_not_there_is_said_to_the_near_end() {
    let nobody = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = nobody.local_addr().unwrap().to_string();
    drop(nobody);
    let base = listen(router(&address, KEY.into(), || Engine::Away)).await;
    // Also over HTTP/1.1, which the status uses.
    let answer = reqwest::get(format!("http://{base}/line/health")).await.unwrap();
    assert_eq!(said(&answer), Some("closed"));
}
#[tokio::test]
async fn while_the_engine_starts_again_clients_are_told_to_come_back() {
    let now = Arc::new(Mutex::new(Engine::Ready));
    let (got, mut asked) = mpsc::unbounded_channel();
    let app = Router::new().fallback(any(engine)).with_state(Arc::new(TheEngine {
        got,
        writing: AtomicUsize::new(0),
    }));
    let state = now.clone();
    let app = router(&listen(app).await, KEY.into(), move || *state.lock().unwrap());
    let base = listen(app).await;
    let web = reqwest::Client::new();
    let ask = |body: &'static str| {
        web.post(format!("http://{base}/line/v1/chat"))
            .bearer_auth(KEY)
            .header("icepick-body", sha(body.as_bytes()))
    };
    let later = async |answer: reqwest::Response| {
        assert_eq!((answer.status().as_u16(), said(&answer)), (503, None));
        assert_eq!(answer.headers()["retry-after"], "5");
        let body = answer.bytes().await.unwrap();
        let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["code"], 503);
        assert_eq!(error["error"]["type"], "unavailable_error");
    };
    *now.lock().unwrap() = Engine::StartsAgain;
    later(ask("0123456789").body("0123456789").send().await.unwrap()).await;
    assert!(asked.try_recv().is_err(), "the engine is not asked");
    // The body of then was kept, so only what is new has to come.
    *now.lock().unwrap() = Engine::Ready;
    let from = format!("{} 0+4 ~3", sha(b"0123456789"));
    let short = ask("0123new").header("icepick-from", from).body("new");
    assert_eq!(said(&short.send().await.unwrap()), None);
    assert_eq!(asked.recv().await.unwrap().3, "0123new");
    // Nobody has noticed yet that it is gone.
    let nobody = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = nobody.local_addr().unwrap().to_string();
    drop(nobody);
    let base = listen(router(&address, KEY.into(), || Engine::Ready)).await;
    later(reqwest::get(format!("http://{base}/line/health")).await.unwrap()).await;
}
#[tokio::test]
async fn a_body_that_is_too_large_to_keep_passes() {
    let mut world = world().await;
    let large = Bytes::from(vec![7; MAX_BODY + 5]);
    let hash = sha(&large);
    let answer = world.post("/v1/chat", large.clone()).send().await.unwrap();
    assert_eq!(said(&answer), None);
    assert_eq!(sha(&world.got().await.3), hash);
    let kept = world.post("/v1/chat", large).header("icepick-body", hash);
    assert_eq!(said(&kept.send().await.unwrap()), Some("whole"));
}
#[test]
fn only_the_newest_bodies_are_kept() {
    let mut kept = Kept::default();
    let name = |n: usize| n.to_string();
    for n in 0..MAX_BODIES + 3 {
        kept.put(name(n), Bytes::from("x"));
        kept.put(name(n), Bytes::from("x"));
    }
    assert_eq!((kept.bodies.len(), kept.bytes), (MAX_BODIES, MAX_BODIES));
    assert!(kept.get("2").is_none() && kept.get("3").is_some());
    let large = Bytes::from(vec![0; MAX_BODY]);
    for n in 100..104 {
        kept.put(name(n), large.clone());
    }
    assert!(kept.bytes <= MAX_KEPT && kept.bodies.len() == 3);
    assert!(kept.get("100").is_none() && kept.get("103").is_some());
}
#[test]
fn pieces_are_collected_only_on_a_long_way() {
    let gap = |away: &str, kind: &'static str| {
        let mut answer = HeaderMap::new();
        answer.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
        gap(Some(&HeaderValue::from_str(away).unwrap()), &answer).map(|g| g.as_millis())
    };
    let words = "text/event-stream; charset=utf-8";
    assert_eq!((gap("60", words), gap("nonsense", words)), (None, None));
    assert_eq!((gap("90", words), gap("285", words)), (Some(10), Some(30)));
    assert_eq!(gap("285", "application/json"), None);
    assert_eq!(super::gap(None, &HeaderMap::new()), None);
}
#[tokio::test(start_paused = true)]
async fn the_first_piece_and_the_end_never_wait() {
    // One piece every 4 ms, 20 pieces, then a pause of 100 ms, one more, and the end 2 ms later.
    let pieces = stream::unfold(0u8, |n| async move {
        let pause = match n {
            0 => 0,
            20 => 100,
            21 => 2,
            22 => 0,
            _ => 4,
        };
        tokio::time::sleep(Duration::from_millis(pause)).await;
        (n < 22).then(|| (Ok::<_, ()>(Bytes::from(vec![n])), n + 1))
    });
    let begun = Instant::now();
    let mut out = Box::pin(collect(Box::pin(pieces), Duration::from_millis(30)));
    let (mut all, mut at) = (vec![], vec![]);
    while let Some(group) = out.next().await {
        all.extend_from_slice(&group.unwrap());
        at.push(begun.elapsed().as_millis());
    }
    assert_eq!(all, (0..22).collect::<Vec<u8>>());
    assert_eq!(at, [0, 30, 60, 90, 176, 178]);
    let broken = stream::iter([Ok(Bytes::from("a")), Ok(Bytes::from("b")), Err("gone")]);
    let out: Vec<_> = collect(broken, LONGEST_GAP).collect().await;
    assert_eq!(out, [Ok("a".into()), Ok("b".into()), Err("gone")]);
}
