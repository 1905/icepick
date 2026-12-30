//! The router with real HTTP, files and signatures, against loopback servers.
use super::*;
use crate::{
    LogRing, bench_sources, r2,
    testutil::{chunk_table, data, within},
};
use axum::{
    Router as Web,
    body::Body,
    extract::{Request, State},
    http::Response,
};
use base64::{Engine, engine::general_purpose as b64};
use ring::hmac;
use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
};

const CHUNK: usize = 32 << 10;
const PARENT_SECRET: &str = "parentsecretparentsecret";
const PARENT_ID: &str = "parentaccessid";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    Unavailable,
    Missing,
    Corrupt,
    Redirect,
    /// Credentials stop working after this many requests to this route.
    ExpireAfter(usize),
    /// Send half of the body of the first request, then close.
    HalfOnce,
    Silent,
}
#[derive(Clone, Copy)]
struct Net {
    fault: Fault,
    /// Milliseconds per KiB of body.
    pace: u64,
}
const FAST: Net = Net {
    fault: Fault::None,
    pace: 1,
};
fn broken(fault: Fault) -> Net {
    Net { fault, pace: 1 }
}

struct Host {
    files: Vec<(String, Arc<Vec<u8>>)>,
    nets: HashMap<String, Net>,
    hits: Mutex<HashMap<String, usize>>,
    open: AtomicUsize,
    peak: AtomicUsize,
    trapped: AtomicUsize,
    rejected: Mutex<Vec<String>>,
}
struct Open(Arc<Host>);
impl Drop for Open {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, SeqCst);
    }
}
fn status(code: u16, body: &str) -> Response<Body> {
    Response::builder().status(code).body(Body::from(body.to_owned())).unwrap()
}
/// What R2 checks: the token signature, its scope and expiry, then the request signature.
fn check_signature(req: &Request, bucket: &str) -> std::result::Result<(), String> {
    let header = |k: &str| req.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or("");
    let session = String::from_utf8(
        b64::STANDARD
            .decode(header("x-amz-security-token"))
            .map_err(|_| "session token")?,
    )
    .unwrap();
    let jwt = session.strip_prefix("jwt/").ok_or("token prefix")?;
    let (signed, signature) = jwt.rsplit_once('.').ok_or("token")?;
    let key = hmac::Key::new(hmac::HMAC_SHA256, PARENT_SECRET.as_bytes());
    let signature = b64::URL_SAFE_NO_PAD.decode(signature).unwrap();
    hmac::verify(&key, signed.as_bytes(), &signature).map_err(|_| "token signature")?;
    let claims = b64::URL_SAFE_NO_PAD.decode(signed.split_once('.').unwrap().1).unwrap();
    let c: serde_json::Value = serde_json::from_slice(&claims).unwrap();
    if c["bucket"] != bucket || c["exp"].as_i64().unwrap() < chrono::Utc::now().timestamp() {
        return Err("scope or expiry".into());
    }
    let auth = header("authorization");
    let names = auth
        .split_once("SignedHeaders=")
        .and_then(|(_, r)| r.split_once(','))
        .ok_or("authorization")?
        .0;
    for k in req.headers().keys().filter(|k| k.as_str().starts_with("x-amz-")) {
        if !names.split(';').any(|n| n == k.as_str()) {
            return Err(format!("{k} is not signed"));
        }
    }
    let headers: Vec<_> = names.split(';').map(|n| (n, header(n))).collect();
    let want = r2::Signing {
        access_key: PARENT_ID,
        secret_key: &hex::encode(Sha256::digest(jwt)),
        region: "auto",
        service: "s3",
        path: req.uri().path(),
        headers: &headers,
        payload_hash: header("x-amz-content-sha256"),
        date: header("x-amz-date"),
    }
    .authorization();
    (auth == want).then_some(()).ok_or("request signature".into())
}
async fn serve(State(host): State<Arc<Host>>, req: Request) -> Response<Body> {
    let path = req.uri().path().trim_start_matches('/').to_owned();
    if path == "trap" {
        host.trapped.fetch_add(1, SeqCst);
        return status(200, "");
    }
    // Hugging Face: /hf/{sha}. R2: /{bucket}/models/{sha}/{nnn}.
    let parts: Vec<_> = path.split('/').collect();
    let route = parts[0].strip_prefix("bucket-").unwrap_or("huggingface").to_owned();
    let hit = {
        let mut hits = host.hits.lock().unwrap();
        let n = hits.entry(route.clone()).or_default();
        *n += 1;
        *n
    };
    let net = host.nets.get(&route).copied().unwrap_or(FAST);
    if route != "huggingface" {
        if let Err(e) = check_signature(&req, parts[0]) {
            host.rejected.lock().unwrap().push(e);
            return status(403, "<Error><Code>SignatureDoesNotMatch</Code></Error>");
        }
    } else if req
        .headers()
        .keys()
        .any(|k| k == "authorization" || k.as_str().starts_with("x-amz"))
    {
        host.rejected.lock().unwrap().push("credentials sent to Hugging Face".into());
    }
    match net.fault {
        Fault::Unavailable => return status(503, "busy"),
        Fault::Missing => return status(404, "<Code>NoSuchKey</Code>"),
        Fault::Silent => return std::future::pending().await,
        Fault::Redirect => {
            let mut r = status(307, "");
            r.headers_mut().insert("location", "/trap".parse().unwrap());
            return r;
        }
        Fault::ExpireAfter(n) if hit > n => {
            let session = req.headers()["x-amz-security-token"].to_str().unwrap();
            return status(
                403,
                &format!("<Error><Code>ExpiredRequest</Code><Token>{session}</Token></Error>"),
            );
        }
        _ => {}
    }
    let sha = if route == "huggingface" { parts[1] } else { parts[2] };
    let bytes = &host.files.iter().find(|f| f.0 == sha).unwrap().1;
    let object = match parts.get(3) {
        Some(n) => {
            let at = n.parse::<usize>().unwrap() * CHUNK;
            &bytes[at..(at + CHUNK).min(bytes.len())]
        }
        None => bytes,
    };
    let range = req.headers()["range"].to_str().unwrap();
    let (a, b) = range.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
    let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
    let mut part = object[a..=b].to_vec();
    if net.fault == Fault::Corrupt {
        part[0] ^= 1;
    }
    let full = part.len();
    if net.fault == Fault::HalfOnce && hit == 1 {
        part.truncate(full / 2);
    }
    let now = host.open.fetch_add(1, SeqCst) + 1;
    host.peak.fetch_max(now, SeqCst);
    let state = (part, 0, Open(host.clone()), full);
    let body = stream::unfold(state, move |(part, at, open, full)| async move {
        if at >= part.len() {
            let cut = part.len() < full;
            return cut.then(|| (Err(std::io::Error::other("cut")), (vec![], 0, open, 0)));
        }
        tokio::time::sleep(Duration::from_millis(net.pace)).await;
        let end = (at + 1024).min(part.len());
        let piece = bytes::Bytes::copy_from_slice(&part[at..end]);
        Some((Ok(piece), (part, end, open, full)))
    });
    Response::builder()
        .status(206)
        .header("content-length", full)
        .header("content-range", format!("bytes {a}-{b}/{}", object.len()))
        .body(Body::from_stream(body))
        .unwrap()
}

thread_local! { static LOGS: std::cell::RefCell<Option<Arc<LogRing>>> = const { std::cell::RefCell::new(None) }; }
struct ThreadLog;
impl std::io::Write for ThreadLog {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        LOGS.with_borrow(|l| l.iter().for_each(|l| l.write(b)));
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
/// Logs of this test's thread. A scoped subscriber would lose events: parallel tests
/// without one switch the shared call sites off.
fn capture_logs() -> Arc<LogRing> {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let format = tracing_subscriber::fmt().json().with_writer(|| ThreadLog);
        tracing::subscriber::set_global_default(format.finish()).unwrap();
    });
    let logs = Arc::new(LogRing::new(1000));
    LOGS.set(Some(logs.clone()));
    logs
}

struct Lab {
    host: Arc<Host>,
    addr: String,
    dir: tempfile::TempDir,
    /// Seconds until the tokens expire.
    ttl: i64,
    start: Option<&'static str>,
    conns: usize,
}
impl Lab {
    async fn new(nets: &[(&str, Net)]) -> Self {
        let files: Vec<_> = [20 * CHUNK - 13, 8 * CHUNK + 100]
            .into_iter()
            .map(|n| {
                let bytes = data(n);
                (hex::encode(Sha256::digest(&*bytes)), bytes)
            })
            .collect();
        let host = Arc::new(Host {
            files,
            nets: nets.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect(),
            hits: Mutex::default(),
            open: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            trapped: AtomicUsize::new(0),
            rejected: Mutex::default(),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let web = Web::new().fallback(serve).with_state(host.clone());
        tokio::spawn(async move { axum::serve(listener, web).await.unwrap() });
        Self {
            host,
            addr,
            dir: tempfile::tempdir().unwrap(),
            ttl: 600,
            start: Some("weur"),
            conns: 8,
        }
    }
    fn env(&self) -> String {
        let key = hmac::Key::new(hmac::HMAC_SHA256, PARENT_SECRET.as_bytes());
        let exp = chrono::Utc::now().timestamp() + self.ttl;
        let token = |label: &str| {
            let claims = serde_json::json!({"bucket": format!("bucket-{label}"), "actions": ["GetObject"],
                "sub": "account", "iss": PARENT_ID, "aud": self.addr, "iat": exp - 60, "exp": exp});
            let body = format!(
                "{}.{}",
                b64::URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#),
                b64::URL_SAFE_NO_PAD.encode(claims.to_string())
            );
            let sig = b64::URL_SAFE_NO_PAD.encode(hmac::sign(&key, body.as_bytes()));
            format!("{label}:{body}.{sig}")
        };
        ["weur", "enam", "apac"].map(token).join(",")
    }
    fn plan(&self) -> Plan {
        let regions: Vec<_> = r2::parse(&self.env()).unwrap().into_iter().map(Arc::new).collect();
        let mut routes: Vec<_> = regions
            .iter()
            .map(|r| RouteSpec {
                name: r.label.clone(),
                private: true,
                keep: false,
            })
            .collect();
        routes.push(RouteSpec {
            name: HUGGING_FACE.into(),
            private: false,
            keep: true,
        });
        let files = self
            .host
            .files
            .iter()
            .enumerate()
            .map(|(i, (sha, bytes))| {
                let size = bytes.len() as i64;
                let mut sources: Vec<Arc<dyn Source>> = Vec::new();
                for r in &regions {
                    sources.push(Arc::new(R2Source::new(r.clone(), R2Source::client(), sha, size)));
                }
                sources.push(Arc::new(HttpSource::http1(format!("http://{}/hf/{sha}", self.addr))));
                RoutedFile {
                    dst: self.dir.path().join(format!("sub/m-{i}.gguf")),
                    size,
                    chunk_sha: chunk_table(bytes, CHUNK as i64),
                    sources,
                }
            })
            .collect();
        Plan {
            routes,
            files,
            start: self.start.map(str::to_owned),
            reason: "test".into(),
        }
    }
    /// The production policy, a hundred times faster.
    fn policy() -> Policy {
        let ms = Duration::from_millis;
        Policy {
            settle: ms(20),
            trial: ms(40),
            cooldown: ms(100),
            min_remaining: ms(150),
            rate_window: ms(40),
            slow_after: ms(60),
            setup: ms(10),
            first_byte_limit: ms(150),
            retry: ms(5),
            tick: ms(10),
            trial_pause: ms(600),
            // Loopback speeds are far below one real connection.
            min_stream: 0.0,
            ..Default::default()
        }
    }
    async fn run(&self, cancel: CancellationToken) -> (Result<()>, Vec<DownloadProgress>) {
        let events = Mutex::new(Vec::new());
        let download = RoutedDownload {
            plan: self.plan(),
            conns: self.conns,
            min_mbps: 0.0,
            slow_check_after: Duration::from_secs(60),
            policy: Self::policy(),
        };
        let tuning = crate::download::Tuning {
            chunk: CHUNK as i64,
            stall: Duration::from_secs(2),
            ..Default::default()
        };
        let on_progress = |p| events.lock().unwrap().push(p);
        let run = download.run(cancel, &on_progress);
        let result = within(Duration::from_secs(20), crate::download::with_tuning(tuning, run)).await;
        let leftovers = std::fs::read_dir(self.dir.path().join("sub"))
            .into_iter()
            .flatten()
            .filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|e| e == "part"))
            .count();
        assert_eq!(leftovers, 0, "partial files stay behind");
        assert_eq!(*self.host.rejected.lock().unwrap(), Vec::<String>::new());
        assert!(self.host.peak.load(SeqCst) <= self.conns);
        (result, events.into_inner().unwrap())
    }
    /// Runs, checks every byte on disk and returns the final report.
    async fn finish(&self) -> DownloadRoutes {
        let (result, events) = self.run(CancellationToken::new()).await;
        result.unwrap();
        let mut total = 0;
        for (i, (_, bytes)) in self.host.files.iter().enumerate() {
            let path = self.dir.path().join(format!("sub/m-{i}.gguf"));
            assert_eq!(std::fs::read(path).unwrap(), **bytes);
            total += bytes.len() as i64;
        }
        let last = events.last().unwrap();
        assert_eq!((last.bytes, last.total), (total, total));
        assert!(events[..events.len() - 1].iter().all(|e| e.bytes < total));
        let report = last.routes.clone().unwrap();
        assert_eq!(report.verified_bytes, total);
        let received: i64 = report.routes.iter().map(|r| r.received_bytes).sum();
        assert_eq!((report.unfinished_bytes, received), (0, total + report.discarded_bytes));
        let sum = |f: fn(&icepick_proto::RouteStats) -> i64| report.routes.iter().map(f).sum::<i64>();
        assert_eq!(sum(|r| r.verified_bytes), total);
        assert_eq!(sum(|r| r.verified_chunks), 29);
        let share: f64 = report.routes.iter().map(|r| r.share).sum();
        assert!((share - 1.0).abs() < 1e-9);
        report
    }
    fn hits(&self, route: &str) -> usize {
        self.host.hits.lock().unwrap().get(route).copied().unwrap_or_default()
    }
}
fn stats<'a>(r: &'a DownloadRoutes, name: &str) -> &'a icepick_proto::RouteStats {
    r.routes.iter().find(|r| r.name == name).unwrap()
}

#[tokio::test]
async fn signed_requests_deliver_the_model_and_the_near_region_leads() {
    let lab = Lab::new(&[("enam", Net { pace: 6, ..FAST }), ("apac", Net { pace: 6, ..FAST })]).await;
    let r = lab.finish().await;
    assert_eq!((r.start.as_str(), r.start_reason.as_str()), ("weur", "test"));
    assert!(lab.hits("weur") >= 6 && lab.hits("huggingface") > 0);
    // Moved chunks continue where they stopped: nothing is downloaded twice.
    assert_eq!(r.routes.iter().map(|x| x.received_bytes).sum::<i64>(), r.verified_bytes);
}

#[tokio::test]
async fn expiry_during_the_download_drops_each_region_and_hides_the_token() {
    let logs = capture_logs();
    let mut lab = Lab::new(&[
        ("weur", broken(Fault::ExpireAfter(5))),
        ("enam", broken(Fault::ExpireAfter(1))),
        ("apac", broken(Fault::ExpireAfter(0))),
    ])
    .await;
    lab.conns = 4;
    let (result, events) = lab.run(CancellationToken::new()).await;
    result.unwrap();
    let r = events.last().unwrap().routes.clone().unwrap();
    for name in ["weur", "enam", "apac"] {
        assert_eq!(stats(&r, name).dropped, "credentials expired or rejected");
    }
    assert!(stats(&r, "huggingface").share > 0.3 && r.current == "huggingface");
    assert!(lab.hits("weur") <= 5 + lab.conns && lab.hits("enam") <= 1 + lab.conns);
    let logs = logs.tail(1000).join("\n");
    assert!(logs.contains("HTTP 403 ExpiredRequest"), "{logs}");
    assert!(logs.contains("\"download route result\""));
    // Neither logs nor the status data contain a token, key or signature.
    let shown = format!("{logs}{}", serde_json::to_string(&events).unwrap());
    for secret in ["eyJ", "and0L", "Signature=", PARENT_ID, PARENT_SECRET, "Credential="] {
        assert!(!shown.contains(secret), "{secret} leaked");
    }
}

#[tokio::test]
async fn one_refused_bucket_leaves_the_other_regions() {
    let lab = Lab::new(&[("enam", broken(Fault::ExpireAfter(0)))]).await;
    let r = lab.finish().await;
    assert!(!stats(&r, "enam").dropped.is_empty());
    for name in ["weur", "apac", "huggingface"] {
        assert!(stats(&r, name).dropped.is_empty(), "{name}");
    }
    assert!(stats(&r, "weur").verified_bytes > 0);
}

#[tokio::test]
async fn expired_tokens_are_never_sent() {
    let mut lab = Lab::new(&[]).await;
    lab.ttl = 20;
    let r = lab.finish().await;
    assert_eq!(lab.hits("weur") + lab.hits("enam") + lab.hits("apac"), 0);
    assert_eq!(stats(&r, "huggingface").share, 1.0);
}

#[tokio::test]
async fn bad_regions_never_get_credit() {
    for fault in [
        Fault::Corrupt,
        Fault::Unavailable,
        Fault::Missing,
        Fault::Redirect,
        Fault::Silent,
    ] {
        let lab = Lab::new(&[("enam", broken(fault)), ("apac", broken(fault))]).await;
        let r = lab.finish().await;
        for name in ["enam", "apac"] {
            let s = stats(&r, name);
            assert_eq!((s.verified_bytes, s.verified_chunks), (0, 0), "{fault:?}");
            assert!(s.failures > 0, "{fault:?}");
        }
        assert_eq!(lab.host.trapped.load(SeqCst), 0, "redirect followed");
    }
}

#[tokio::test]
async fn hugging_face_finishes_alone_when_every_region_is_dead() {
    for fault in [
        Fault::Corrupt,
        Fault::Unavailable,
        Fault::Missing,
        Fault::ExpireAfter(0),
        Fault::Silent,
    ] {
        let nets = ["weur", "enam", "apac"].map(|r| (r, broken(fault)));
        let r = Lab::new(&nets).await.finish().await;
        assert_eq!(stats(&r, "huggingface").share, 1.0, "{fault:?}");
    }
}

#[tokio::test]
async fn regions_finish_when_hugging_face_is_dead() {
    for fault in [Fault::Unavailable, Fault::Missing, Fault::Corrupt, Fault::Silent] {
        let r = Lab::new(&[("huggingface", broken(fault))]).await.finish().await;
        assert_eq!(stats(&r, "huggingface").verified_bytes, 0, "{fault:?}");
        assert!(stats(&r, "huggingface").dropped.is_empty());
    }
}

#[tokio::test]
async fn slow_primary_loses_its_chunks_to_a_faster_route() {
    let mut lab = Lab::new(&[("apac", Net { pace: 40, ..FAST })]).await;
    lab.start = Some("apac");
    let logs = capture_logs();
    let r = lab.finish().await;
    // Every move names its rule and the measured factor.
    let moves: Vec<_> = logs.tail(1000).into_iter().filter(|l| l.contains("chunk moved")).collect();
    assert_eq!(moves.len() as i64, r.moves);
    for line in &moves {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(v["fields"]["rule"].is_string(), "{line}");
        assert!(v["fields"]["factor"].as_f64().unwrap() > 0.0, "{line}");
    }
    assert_ne!(r.current, "apac", "{r:?}");
    assert!(!r.switches.is_empty() && r.switches[0].from == "apac");
    assert_eq!(r.routes.iter().map(|x| x.received_bytes).sum::<i64>(), r.verified_bytes);
}

#[tokio::test]
async fn a_cut_connection_continues_at_the_next_byte() {
    let mut lab = Lab::new(&[("weur", broken(Fault::HalfOnce))]).await;
    lab.conns = 1;
    let r = lab.finish().await;
    assert_eq!(stats(&r, "weur").failures, 1);
    assert_eq!(r.routes.iter().map(|x| x.received_bytes).sum::<i64>(), r.verified_bytes);
}

#[tokio::test]
async fn connection_limit_holds_for_one_to_three_connections() {
    for conns in 1..=3 {
        let mut lab = Lab::new(&[("enam", broken(Fault::Unavailable))]).await;
        lab.conns = conns;
        lab.finish().await;
        assert_eq!(lab.host.peak.load(SeqCst), conns);
    }
}

#[tokio::test]
async fn cancel_and_total_failure_leave_no_files() {
    let slow = ["weur", "enam", "apac", "huggingface"].map(|r| (r, Net { pace: 50, ..FAST }));
    let lab = Lab::new(&slow).await;
    let cancel = CancellationToken::new();
    let timer = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(120)).await;
        timer.cancel();
    });
    let (result, _) = lab.run(cancel).await;
    assert!(matches!(result, Err(Error::Cancelled)));
    let dead = ["weur", "enam", "apac", "huggingface"].map(|r| (r, broken(Fault::Unavailable)));
    let (result, _) = Lab::new(&dead).await.run(CancellationToken::new()).await;
    let error = result.unwrap_err().to_string();
    assert!(error.contains("every route failed 8 times"), "{error}");
}

#[tokio::test]
async fn slow_host_is_rejected_after_hugging_face_alone() {
    let slow = ["weur", "enam", "apac", "huggingface"].map(|r| (r, Net { pace: 50, ..FAST }));
    let lab = Lab::new(&slow).await;
    let download = RoutedDownload {
        plan: lab.plan(),
        conns: 4,
        min_mbps: 1000.0,
        slow_check_after: Duration::from_millis(100),
        policy: Lab::policy(),
    };
    let tuning = crate::download::Tuning {
        chunk: CHUNK as i64,
        ..Default::default()
    };
    let run = download.run(CancellationToken::new(), &|_| {});
    let error = within(Duration::from_secs(5), crate::download::with_tuning(tuning, run))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("host: download too slow"), "{error}");
    // Hugging Face alone was measured as well.
    assert!(error.contains("from huggingface"), "{error}");
}

#[test]
fn start_route_needs_a_known_location_and_a_configured_region() {
    let regions = |labels: &[&str]| {
        let pairs: Vec<(&str, &str)> = labels.iter().map(|l| (*l, "my-bucket")).collect();
        let env = r2::mint_test_env(
            "account",
            "access",
            "secret",
            &pairs,
            chrono::Utc::now(),
            Duration::from_secs(60),
        );
        r2::parse(&env).unwrap()
    };
    let all = regions(&["weur", "enam", "wnam", "apac"]);
    let start = |r: &[Region], l: &str| start_route(r, l);
    assert_eq!(start(&all, "US-CA-2"), (Some("wnam".into()), "nearest to US-CA-2".into()));
    assert_eq!(start(&all, ""), (None, "host location unknown".into()));
    assert_eq!(start(&all, "Mars").0, None);
    assert_eq!(start(&regions(&["weur"]), "JP").0, None);
}

#[test]
fn a_store_for_everybody_comes_first_and_hugging_face_stays_beside_it() {
    let model = icepick_proto::catalog::get("qwen4-q4").unwrap();
    let base = Some("https://cdn.example");
    let plan = Plan::new(model, Path::new("/models"), vec![], base, "US-CA-2");
    let names: Vec<_> = plan.routes.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, [BASE, HUGGING_FACE]);
    assert_eq!(plan.start.as_deref(), Some(BASE));
    assert!(plan.files.iter().all(|f| f.sources.len() == 2));
}

#[tokio::test]
async fn bench_sources_reports_every_route_and_writes_nothing() {
    let lab = Lab::new(&[
        ("weur", Net { pace: 3, ..FAST }),
        ("apac", broken(Fault::Corrupt)),
        ("enam", broken(Fault::ExpireAfter(0))),
    ])
    .await;
    let options = bench_sources::Options {
        conns: 4,
        chunks: 6,
        limit: Duration::from_millis(1500),
        combined_chunks: usize::MAX,
        combined_limit: Duration::from_secs(10),
        policy: Lab::policy(),
    };
    let tuning = crate::download::Tuning {
        chunk: CHUNK as i64,
        ..Default::default()
    };
    let cancel = CancellationToken::new();
    let run = bench_sources::run(&cancel, lab.plan(), "DE", &options);
    let v = within(Duration::from_secs(20), crate::download::with_tuning(tuning, run))
        .await
        .unwrap();
    let alone = v["alone"].as_array().unwrap();
    assert_eq!(alone.len(), 4);
    let route = |name: &str| alone.iter().find(|r| r["route"] == name).unwrap();
    for name in ["weur", "huggingface"] {
        assert_eq!(route(name)["verified_chunks"], 6, "{v}");
        assert!(route(name)["conn_mbps"].as_f64().unwrap() > 0.0);
        assert!(route(name)["error"].is_null());
    }
    assert_eq!(route("apac")["verified_bytes"], 0);
    assert_eq!(route("enam")["dropped"], "credentials expired or rejected");
    assert_eq!(v["combined"]["complete"], true, "{v}");
    assert_eq!(v["pick"]["by_location"], "weur");
    assert_eq!(v["pick"]["by_connection_speed"], "huggingface");
    assert!(v["policy"]["switch_margin"].is_number());
    assert!(!v.to_string().contains("eyJ") && !v.to_string().contains(PARENT_ID));
    assert_eq!(std::fs::read_dir(lab.dir.path()).unwrap().count(), 0);
}

/// Paced loopback comparison. A SIMULATION of routing decisions, not of a real network.
/// `cargo test -p icepick-agent --lib paced_comparison -- --ignored --nocapture`
#[tokio::test]
#[ignore = "prints a paced loopback comparison"]
async fn paced_comparison() {
    println!("SIMULATION, loopback, 29 chunks of 32 KiB, 8 connections");
    for (name, start, near, hf) in [
        ("near region 3x faster than HF", Some("weur"), 2, 6),
        ("near region 3x slower than HF", Some("weur"), 6, 2),
        ("no location, near 3x faster", None, 2, 6),
    ] {
        for regions in [false, true] {
            let mut times = Vec::new();
            for _ in 0..5 {
                let mut lab = Lab::new(&[
                    ("weur", Net { pace: near, ..FAST }),
                    ("enam", Net { pace: 8, ..FAST }),
                    ("apac", Net { pace: 12, ..FAST }),
                    ("huggingface", Net { pace: hf, ..FAST }),
                ])
                .await;
                lab.start = start;
                // Expired tokens leave Hugging Face alone, as without R2 settings.
                lab.ttl = if regions { 600 } else { 0 };
                let at = Instant::now();
                lab.finish().await;
                times.push(at.elapsed().as_millis());
            }
            times.sort_unstable();
            println!("{name:<34} regions={regions:<5} median_ms={}", times[2]);
        }
    }
}
