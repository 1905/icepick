//! Without `ssh`: a stand-in for our program on the machine listens on the sockets of the road.
use super::*;
use crate::{line, road::Road};
use hyper::server::conn::http2 as far;
use icepick_model::{Ai, Effort, Secret};
use std::{
    collections::HashMap,
    convert::Infallible,
    path::PathBuf,
    sync::{Mutex as Lock, atomic::AtomicBool},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixListener,
    sync::{Notify, mpsc},
    task::JoinHandle,
};

const KEY: &str = "sk-ip-test";
const SOON: Duration = Duration::from_secs(5);
/// As the engine says it, without and with the file for pictures.
const MODELS: [&str; 2] = [
    r#"{"models":[{"name":"icepick-01","capabilities":["completion"]}]}"#,
    r#"{"models":[{"name":"icepick-01","capabilities":["completion","multimodal"]}]}"#,
];

#[derive(Debug)]
struct Got {
    method: Method,
    path: String,
    headers: HeaderMap,
    /// What came over the line, and what the engine would get.
    sent: usize,
    body: Bytes,
}
#[derive(Default)]
struct Far {
    kept: Lock<HashMap<String, Bytes>>,
    connections: AtomicU32,
    /// The model reads pictures.
    sees: AtomicBool,
    /// Answers that are being written now.
    writing: AtomicU32,
    /// The client has seen the last piece.
    seen: Notify,
}
struct World {
    agent: Arc<Agent>,
    far: Arc<Far>,
    port: u16,
    got: mpsc::UnboundedReceiver<Got>,
    machine: JoinHandle<()>,
    serve: JoinHandle<()>,
    web: reqwest::Client,
}
struct Writing(Arc<Far>);
impl Drop for Writing {
    fn drop(&mut self) {
        self.0.writing.fetch_sub(1, Relaxed);
    }
}
fn answer(status: u16, body: &'static str) -> Response<Data> {
    let mut answer = Response::new(full(body.into()));
    *answer.status_mut() = status.try_into().unwrap();
    answer
}
fn line_says(what: &'static str) -> Response<Data> {
    let mut answer = answer(502, "");
    answer.headers_mut().insert(LINE, HeaderValue::from_static(what));
    answer
}
async fn machine(far: Arc<Far>, got: mpsc::UnboundedSender<Got>, request: Request<Incoming>) -> Response<Data> {
    let (head, body) = request.into_parts();
    let path = head
        .uri
        .path_and_query()
        .unwrap()
        .as_str()
        .strip_prefix("/line")
        .unwrap()
        .to_owned();
    if path.is_empty() {
        return answer(200, "1");
    }
    let Ok(body) = body.collect().await else {
        return answer(500, "");
    };
    let (sent, mut body) = (body.to_bytes(), Bytes::new());
    if let Some(from) = head.headers.get(FROM) {
        let (base, parts) = from.to_str().unwrap().split_once(' ').unwrap();
        let Some(base) = far.kept.lock().unwrap().get(base).cloned() else {
            return line_says("whole");
        };
        body.clone_from(&cut::tests::build(&base, parts, &sent).into());
    } else {
        body.clone_from(&sent);
    }
    if let Some(hash) = head.headers.get(BODY) {
        assert_eq!(hash, &sha256(&body));
        far.kept.lock().unwrap().insert(sha256(&body), body.clone());
    }
    let _ = got.send(Got {
        method: head.method,
        path: path.clone(),
        headers: head.headers,
        sent: sent.len(),
        body,
    });
    far.writing.fetch_add(1, Relaxed);
    let writing = Writing(far.clone());
    match path.split('?').next().unwrap() {
        "/closed" => line_says("closed"),
        "/starts-again" => {
            let mut later = answer(503, "{\"error\":{\"code\":503}}");
            later.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
            later
        }
        "/thinks" => std::future::pending().await,
        // Each piece comes only after the client has seen the one before.
        "/talks" => {
            let pieces = stream::unfold((0, writing), |(n, writing)| async move {
                if n > 0 {
                    writing.0.seen.notified().await;
                }
                (n < 5).then(|| (Ok(Frame::data(Bytes::from(format!("piece {n}")))), (n + 1, writing)))
            });
            Response::new(StreamBody::new(pieces).boxed_unsync())
        }
        "/wrong" => {
            let mut wrong = answer(400, "{\"error\":\"no\"}");
            wrong.headers_mut().insert("x-of-engine", HeaderValue::from_static("yes"));
            wrong
        }
        "/v1/models" => answer(200, MODELS[usize::from(far.sees.load(Relaxed))]),
        _ => answer(200, "ok"),
    }
}
/// Our program on the machine, until it is stopped. Afterwards nobody listens.
fn start(socket: PathBuf, far: Arc<Far>, got: mpsc::UnboundedSender<Got>) -> JoinHandle<()> {
    let _ = std::fs::remove_file(&socket);
    let door = UnixListener::bind(socket).unwrap();
    tokio::spawn(async move {
        let mut open = JoinSet::new();
        while let Ok((stream, _)) = door.accept().await {
            far.connections.fetch_add(1, Relaxed);
            let (far, got) = (far.clone(), got.clone());
            open.spawn(async move {
                let answer = service_fn(|r| {
                    let answer = machine(far.clone(), got.clone(), r);
                    async { Ok::<_, Infallible>(answer.await) }
                });
                let _ = far::Builder::new(TokioExecutor::new())
                    .serve_connection(TokioIo::new(stream), answer)
                    .await;
            });
        }
    })
}
async fn world(both: bool) -> World {
    world_for(both, Ai::Qwen, Ai::Qwen.facts().usual_effort).await
}
async fn world_for(both: bool, ai: Ai, effort: Effort) -> World {
    let line = Arc::new(line::Line {
        far: line::Far::default(),
        boot_id: String::new(),
        address: (String::new(), 0),
        port: 0,
        vpn_port: None,
        keys: PathBuf::new(),
    });
    let agent = Arc::new(Agent::new(Road::new(&line).unwrap(), Secret::new(KEY), ai, effort));
    let (send, got) = mpsc::unbounded_channel();
    let far = Arc::new(Far::default());
    let machine = start(agent.road.sockets()[0].into(), far.clone(), send);
    let door = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = door.local_addr().unwrap().port();
    let serve = tokio::spawn(serve(agent.clone(), door, both));
    World {
        agent,
        far,
        port,
        got,
        machine,
        serve,
        web: reqwest::Client::builder().no_proxy().build().unwrap(),
    }
}
impl World {
    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }
    fn post(&self, path: &str, body: impl Into<reqwest::Body>) -> reqwest::RequestBuilder {
        self.web.post(self.url(path)).bearer_auth(KEY).body(body)
    }
    /// Asks as a coding agent, and returns how many bytes went over the line for it. The engine must get every byte.
    async fn ask(&mut self, body: &str) -> usize {
        let answer = self.post("/v1/chat/completions", body.to_owned()).send().await.unwrap();
        assert_eq!((answer.status().as_u16(), answer.text().await.unwrap().as_str()), (200, "ok"));
        let got = self.got().await;
        assert_eq!(got.body, body);
        got.sent
    }
    async fn got(&mut self) -> Got {
        timeout(SOON, self.got.recv()).await.unwrap().unwrap()
    }
    async fn writing(&self, want: u32) {
        let begun = Instant::now();
        while self.far.writing.load(Relaxed) != want {
            assert!(begun.elapsed() < SOON, "never {want}");
            sleep(Duration::from_millis(5)).await;
        }
    }
}
/// The request of a coding agent with `n` messages.
fn talk(n: usize) -> String {
    let messages: String = (0..n)
        .map(|n| {
            format!(
                r#",{{"role":"tool","content":"{}"}}"#,
                format!(r"result {n} of a tool\n").repeat(100)
            )
        })
        .collect();
    format!(r#"{{"messages":[{{"role":"system","content":"You are an agent."}}{messages}],"stream":true}}"#)
}

#[tokio::test]
async fn only_what_is_new_goes_over_the_line() {
    let mut world = world(true).await;
    let first = talk(20);
    assert_eq!(world.ask(&first).await, first.len());
    for n in 21..24 {
        let sent = world.ask(&talk(n)).await;
        assert!(sent < 2_500, "{sent}");
    }
    // The same again, a jump back, and an old message that has changed while a new one came.
    assert_eq!(world.ask(&talk(23)).await, 0);
    assert!(world.ask(&talk(5)).await < 100);
    let changed = talk(24).replacen(&r"result 3 of a tool\n".repeat(100), "[cleared]", 1);
    let sent = world.ask(&changed).await;
    assert!(changed.len() < talk(24).len() && sent < 2_600, "{sent}");
    assert_eq!(world.far.connections.load(Relaxed), 1);
}
/// The engine would refuse all of it, and every later request with it.
#[tokio::test]
async fn a_picture_never_reaches_a_model_that_reads_only_text() {
    let mut world = world(true).await;
    let picture = |data: usize| {
        let data = "iVBO".repeat(data);
        let part = format!(r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{data}"}}}}"#);
        format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"look"}},{part}]}}]}}"#)
    };
    for body in [picture(3), picture(50_000)] {
        let answer = world.post("/v1/chat/completions", body).send().await.unwrap();
        assert_eq!(answer.status(), 200);
        let mut got = world.got().await;
        if got.path == "/v1/models" {
            got = world.got().await;
        }
        let got = String::from_utf8(got.body.into()).unwrap();
        assert!(got.contains("reads only text") && !got.contains("iVBO"), "{got}");
    }
    // Without the key it goes as it is, and the engine refuses the key.
    let ask = world.web.post(world.url("/v1/chat/completions")).body(picture(3));
    ask.send().await.unwrap();
    assert_eq!(world.got().await.body, picture(3));
}
/// The engine is asked once if the model reads pictures. A small one passes as it is, a large one gets smaller before it travels.
#[tokio::test]
async fn a_model_that_reads_pictures_gets_them() {
    let mut world = world(true).await;
    world.far.sees.store(true, Relaxed);
    let request = |picture: image::DynamicImage| {
        let mut file = std::io::Cursor::new(vec![]);
        picture.write_to(&mut file, image::ImageFormat::Png).unwrap();
        let data = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, file.into_inner());
        let part = format!(r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{data}"}}}}"#);
        format!(r#"{{"messages":[{{"role":"user","content":[{part}]}}]}}"#)
    };
    let small = request(image::DynamicImage::new_rgb8(40, 30));
    world.post("/v1/chat/completions", small.clone()).send().await.unwrap();
    assert_eq!(world.got().await.path, "/v1/models");
    assert_eq!(world.got().await.body, small);
    let dot = |x: u32, y: u32| image::Rgb(((x * 7919) ^ (y * 104_729)).to_le_bytes()[..3].try_into().unwrap());
    let large = request(image::RgbImage::from_fn(3000, 1500, dot).into());
    for sent in [None, Some(0)] {
        world.post("/v1/chat/completions", large.clone()).send().await.unwrap();
        let got = world.got().await;
        assert!(
            got.body.len() < large.len() && got.path == "/v1/chat/completions",
            "{}",
            got.body.len()
        );
        assert!(
            sent.is_none_or(|sent| sent == got.sent),
            "the second time it is there already"
        );
    }
}
#[tokio::test]
async fn a_machine_that_forgot_everything_gets_all_of_it() {
    let mut world = world(true).await;
    world.ask(&talk(20)).await;
    world.far.kept.lock().unwrap().clear();
    let all = talk(21);
    assert_eq!(world.ask(&all).await, all.len());
    assert!(world.ask(&talk(22)).await < 2_500);
    // And we forget them when the session ends.
    world.agent.forget_requests();
    assert_eq!(world.ask(&talk(22)).await, talk(22).len());
}
#[tokio::test]
async fn a_broken_connection_is_made_again() {
    let mut world = world(true).await;
    world.ask(&talk(20)).await;
    world.machine.abort();
    let _ = (&mut world.machine).await;
    let (send, got) = mpsc::unbounded_channel();
    world.got = got;
    world.machine = start(world.agent.road.sockets()[0].into(), world.far.clone(), send);
    // Our program started again: it hears of the text for the first time, over a new connection.
    world.far.kept.lock().unwrap().clear();
    let all = talk(21);
    // A question at the very moment of the break is lost, as with `ssh` alone. The client asks again.
    if let Ok(answer) = world.post("/v1/chat/completions", all.clone()).send().await {
        assert_eq!(answer.status(), 200);
        assert_eq!(world.got().await.sent, all.len());
    }
    let sent = world.ask(&all).await;
    assert!(sent == 0 || sent == all.len(), "{sent}");
    assert_eq!(world.far.connections.load(Relaxed), 2);
}
#[tokio::test]
async fn paths_headers_and_errors_pass_unchanged() {
    let mut world = world(true).await;
    let wrong = world
        .web
        .get(world.url("/wrong?a=%20b"))
        .header("x-mine", "1")
        .header("icepick-body", "2");
    let wrong = wrong.send().await.unwrap();
    assert_eq!(wrong.status(), 400);
    assert_eq!(wrong.headers()["x-of-engine"], "yes");
    assert_eq!(wrong.headers()["content-length"], "14");
    assert_eq!(wrong.text().await.unwrap(), "{\"error\":\"no\"}");
    let got = world.got().await;
    assert_eq!((got.method, got.path.as_str()), (Method::GET, "/wrong?a=%20b"));
    assert_eq!(got.headers["x-mine"], "1");
    assert_eq!(got.headers["host"], format!("127.0.0.1:{}", world.port));
    assert!(!got.headers.contains_key(BODY));
    let gone = world.web.delete(world.url("/")).send().await.unwrap();
    assert_eq!((gone.status().as_u16(), world.got().await.method), (200, Method::DELETE));
    // The engine is away: no answer at all, as from `ssh`.
    let closed = world.post("/closed", "x").send().await.unwrap_err();
    assert!(closed.is_request(), "{closed:?}");
}
#[tokio::test]
async fn an_engine_that_starts_again_does_not_cost_the_line_anything() {
    let mut world = world(true).await;
    world.ask(&talk(20)).await;
    let later = world.post("/starts-again", talk(21)).send().await.unwrap();
    // The client reads when to come back, and the connection stays open.
    assert_eq!(
        (later.status().as_u16(), &later.headers()["retry-after"]),
        (503, &"5".parse().unwrap())
    );
    assert_eq!(later.text().await.unwrap(), "{\"error\":{\"code\":503}}");
    assert!(world.got().await.sent < 2_500);
    assert_eq!(world.ask(&talk(21)).await, 0, "the machine has it already");
    assert!(world.ask(&talk(22)).await < 2_500);
    assert_eq!(world.far.connections.load(Relaxed), 1);
}
#[tokio::test]
async fn without_the_key_nothing_is_kept_or_compared() {
    let mut world = world(true).await;
    world.ask(&talk(20)).await;
    for key in ["wrong", ""] {
        let all = talk(20);
        let ask = world
            .web
            .post(world.url("/v1/chat/completions"))
            .bearer_auth(key)
            .body(all.clone());
        ask.send().await.unwrap();
        let got = world.got().await;
        assert_eq!((got.sent, &got.body[..]), (all.len(), all.as_bytes()));
        assert!(!got.headers.contains_key(BODY) && !got.headers.contains_key(FROM));
    }
    let other = world
        .web
        .post(world.url("/v1/messages"))
        .header("x-api-key", KEY)
        .body(talk(21));
    other.send().await.unwrap();
    assert!(world.got().await.sent < 2_500);
}
#[tokio::test]
async fn pieces_come_one_by_one_and_an_abort_ends_only_its_own_answer() {
    let world = world(true).await;
    let mut talks = world.post("/talks", talk(9)).send().await.unwrap();
    assert_eq!(talks.chunk().await.unwrap().unwrap(), "piece 0");
    // Another one begins, and its client goes away: first while the engine thinks, then while it writes.
    let thinks = tokio::spawn(world.post("/thinks", talk(3)).send());
    world.writing(2).await;
    thinks.abort();
    world.writing(1).await;
    let mut writes = world.post("/talks", talk(3)).send().await.unwrap();
    writes.chunk().await.unwrap();
    world.writing(2).await;
    drop(writes);
    world.writing(1).await;
    for n in 1..5 {
        world.far.seen.notify_one();
        let piece = timeout(SOON, talks.chunk()).await.unwrap().unwrap().unwrap();
        assert_eq!(piece, format!("piece {n}"));
    }
    world.far.seen.notify_one();
    assert!(talks.chunk().await.unwrap().is_none());
    assert_eq!(world.far.connections.load(Relaxed), 1);
}
#[tokio::test]
async fn a_large_body_passes_without_being_kept() {
    let mut world = world(true).await;
    let large = Bytes::from(vec![b'x'; MAX_BODY + 9]);
    // With its length, and in pieces without it.
    let pieces: Vec<_> = large.chunks(1 << 20).map(|c| Ok::<_, io::Error>(c.to_vec())).collect();
    for body in [large.clone().into(), reqwest::Body::wrap_stream(stream::iter(pieces))] {
        world.post("/v1/chat", body).send().await.unwrap();
        let got = world.got().await;
        assert!(got.body == large && !got.headers.contains_key(BODY));
    }
}
#[tokio::test]
async fn an_older_machine_gets_the_bytes_as_they_are() {
    for (both, listens) in [(false, true), (true, false)] {
        let world = world(both).await;
        if !listens {
            world.machine.abort();
            std::fs::remove_file(world.agent.road.sockets()[0]).unwrap();
        }
        let engine = UnixListener::bind(world.agent.road.sockets()[1]).unwrap();
        let mut client = TcpStream::connect(("127.0.0.1", world.port)).await.unwrap();
        client.write_all(b"anything at all").await.unwrap();
        let (mut at_engine, _) = timeout(SOON, engine.accept()).await.unwrap().unwrap();
        let mut got = [0; 15];
        at_engine.read_exact(&mut got).await.unwrap();
        assert_eq!(&got, b"anything at all");
        at_engine.write_all(b"back").await.unwrap();
        drop(at_engine);
        let mut back = vec![];
        client.read_to_end(&mut back).await.unwrap();
        assert_eq!(back, b"back");
        assert!(world.far.connections.load(Relaxed) <= 1);
    }
}
#[tokio::test]
async fn everything_ends_with_the_line() {
    let world = world(true).await;
    let mut talks = world.post("/talks", talk(9)).send().await.unwrap();
    talks.chunk().await.unwrap();
    world.serve.abort();
    assert!(
        timeout(SOON, talks.chunk()).await.unwrap().is_err(),
        "an answer that broke off"
    );
    world.writing(0).await;
    assert!(TcpStream::connect(("127.0.0.1", world.port)).await.is_err());
}
#[test]
fn only_the_newest_bodies_are_kept() {
    let mut kept = Kept::default();
    for n in 0..MAX_BODIES + 3 {
        kept.put(n.to_string(), Bytes::from("x"));
        kept.put(n.to_string(), Bytes::from("x"));
    }
    assert_eq!(
        (kept.bodies.len(), kept.bytes, kept.bodies[0].0.as_str()),
        (MAX_BODIES, MAX_BODIES, "3")
    );
    for n in 100..104 {
        kept.put(n.to_string(), Bytes::from(vec![0; MAX_BODY]));
    }
    assert!(kept.bytes <= MAX_KEPT && kept.bodies.len() == 2);
}
#[tokio::test]
async fn live_reasoning_effort_switches_on_the_fly_and_normalizes_invalid_requests() {
    let mut world = world_for(true, Ai::Qwen, Effort::High).await;
    let body = r#"{"model":"icepick-01","messages":[{"role":"user","content":"hi"}]}"#;
    // Usual effort passes byte-for-byte unchanged.
    world.ask(body).await;

    // Switch live to Off without reconnecting.
    world.agent.set_effort(Effort::Off);
    world.post("/v1/chat/completions", body).send().await.unwrap();
    let got = world.got().await;
    let parsed: serde_json::Value = serde_json::from_slice(&got.body).unwrap();
    assert_eq!(parsed["reasoning_effort"], "none");
    assert_eq!(got.headers[header::CONTENT_LENGTH], got.body.len().to_string());

    // Client's own variant wins over live default.
    let explicit = r#"{"model":"icepick-01","reasoning_effort":"xhigh","messages":[]}"#;
    world.post("/v1/chat/completions", explicit).send().await.unwrap();
    assert_eq!(world.got().await.body, explicit);

    // Invalid "medium" on Qwen is normalized to "high" so llama-server never returns 400.
    let invalid = r#"{"model":"icepick-01","reasoning_effort":"medium","messages":[]}"#;
    world.post("/v1/chat/completions", invalid).send().await.unwrap();
    let normalized: serde_json::Value = serde_json::from_slice(&world.got().await.body).unwrap();
    assert_eq!(normalized["reasoning_effort"], "high");

    // Works on /v1/responses and composes with pictures handling.
    world.agent.set_effort(Effort::Low);
    let pic_req =
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBO"}}]}]}"#;
    world.post("/v1/chat/completions", pic_req).send().await.unwrap();
    let mut got = world.got().await;
    if got.path == "/v1/models" {
        got = world.got().await;
    }
    let text = String::from_utf8(got.body.into()).unwrap();
    assert!(
        text.contains("reads only text") && text.contains(r#""reasoning_effort":"low""#),
        "{text}"
    );
    assert_eq!(world.far.connections.load(Relaxed), 1, "zero reconnects");

    // Muse normalizes "off"/"none" -> "low" and injects non-default effort on /v1/responses.
    let mut muse = world_for(true, Ai::Muse, Effort::Medium).await;
    let resp = r#"{"model":"icepick-01","input":"hi"}"#;
    muse.post("/v1/responses", resp).send().await.unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&muse.got().await.body).unwrap();
    assert_eq!(parsed["reasoning"]["effort"], "medium");
    let muse_off = r#"{"model":"icepick-01","reasoning_effort":"none","messages":[]}"#;
    muse.post("/v1/chat/completions", muse_off).send().await.unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&muse.got().await.body).unwrap();
    assert_eq!(parsed["reasoning_effort"], "low");
}
