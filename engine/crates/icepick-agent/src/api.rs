use crate::{LogSource, Runner};
use axum::{
    Router,
    extract::{RawQuery, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use bytes::Bytes;
use std::sync::Arc;
#[derive(Clone)]
struct Api {
    runner: Arc<Runner>,
    key: String,
    logs: LogSource,
    version: Bytes,
}
pub fn router(runner: Arc<Runner>, api_key: String, logs: LogSource, version: Bytes) -> Router {
    Router::new()
        .route("/api/version", get(version_route))
        .route("/api/status", get(status))
        .route("/api/logs", get(logs_route))
        .with_state(Api {
            runner,
            key: api_key,
            logs,
            version,
        })
}
async fn version_route(State(api): State<Api>) -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "application/json")], api.version)
}
async fn status(State(api): State<Api>) -> Response {
    match serde_json::to_vec(&api.runner.fresh_status().await) {
        Ok(mut body) => {
            body.push(b'\n');
            ([(header::CONTENT_TYPE, "application/json")], body).into_response()
        }
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}
async fn logs_route(State(api): State<Api>, headers: HeaderMap, RawQuery(query): RawQuery) -> Response {
    if headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) != Some(&format!("Bearer {}", api.key)) {
        return (StatusCode::UNAUTHORIZED, "unauthorized\n").into_response();
    }
    let n = query
        .as_deref()
        .and_then(|q| {
            url::form_urlencoded::parse(q.as_bytes())
                .find(|(k, _)| k == "n")
                .and_then(|(_, v)| v.parse::<i64>().ok())
        })
        .filter(|n| *n > 0)
        .unwrap_or(200)
        .min(1000) as usize;
    (
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        api.logs.tail(n).join("\n") + "\n",
    )
        .into_response()
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LogRing, testutil::*};
    #[tokio::test]
    async fn api_routes() {
        let runner = Runner::new(fake_deps(Arc::new(FakeKiller::default())), cfg());
        let owner = runner.clone();
        let logs = Arc::new(LogRing::new(2000));
        for i in 0..1500 {
            logs.write(format!("line {i}\n").as_bytes());
        }
        let version = Bytes::from_static(b"{ \"version\": \"dev\" }\n");
        let app = router(runner, "secret".into(), logs, version.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let client = crate::http::client();
        let response = client.get(format!("{base}/api/version")).send().await.unwrap();
        assert_eq!(response.headers()["Content-Type"], "application/json");
        assert_eq!(response.bytes().await.unwrap(), version);
        let status_body = client
            .get(format!("{base}/api/status"))
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert!(status_body.ends_with(b"\n"));
        let status: serde_json::Value = serde_json::from_slice(&status_body).unwrap();
        assert!(status["gpu"].is_null());
        assert!(status["llama"].is_null());
        assert_eq!(status["stage"], "boot");
        assert_eq!(status["vpn"], false);
        owner.vpn_listens();
        let listens = client.get(format!("{base}/api/status")).send().await;
        let listens: serde_json::Value = listens.unwrap().json().await.unwrap();
        assert_eq!(listens["vpn"], true);
        let keys: std::collections::BTreeSet<_> = status.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "boot_id",
                "stage",
                "stage_detail",
                "download",
                "uptime_s",
                "idle_s",
                "kill_in_s",
                "kill_reason",
                "expires_at",
                "gpu",
                "host",
                "llama",
                "metrics_failures",
                "model",
                "ctx",
                "timings",
                "vpn"
            ]
            .into_iter()
            .collect()
        );
        for key in ["", "wrong"] {
            let response = client.get(format!("{base}/api/logs")).bearer_auth(key).send().await.unwrap();
            assert_eq!(response.status(), 401);
            assert_eq!(response.text().await.unwrap(), "unauthorized\n");
        }
        for (n, count) in [("5", 5), ("5000", 1000), ("bad", 200), ("-1", 200), ("0", 200), ("", 200)] {
            let text = client
                .get(format!("{base}/api/logs?n={n}"))
                .bearer_auth("secret")
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            assert_eq!(text.lines().count(), count);
            assert!(text.ends_with("line 1499\n"));
        }
        task.abort();
        let _ = task.await;
    }
    /// The whole way with the real collector: only the card and the counters are stand-ins.
    #[tokio::test]
    async fn status_reports_the_machine() {
        use wiremock::{Mock, MockServer, ResponseTemplate, matchers::path};
        let server = MockServer::start().await;
        let counters = include_str!("../testdata/llama_metrics.txt");
        Mock::given(path("/metrics"))
            .respond_with(ResponseTemplate::new(200).set_body_string(counters))
            .mount(&server)
            .await;
        let temp = tempfile::tempdir().unwrap();
        let logs = Arc::new(LogRing::new(100));
        let mut deps = fake_deps(Arc::new(FakeKiller::default()));
        deps.metrics = Arc::new(crate::metrics::Collector {
            llama_url: server.uri(),
            api_key: "k".into(),
            http: crate::http::client(),
            nvidia_smi: fake_smi(temp.path()),
            host: Arc::new(crate::host::HostReader::pod("/models")),
            logs: logs.clone(),
            detected_gpu: None,
        });
        let mut config = cfg();
        config.tick = std::time::Duration::from_secs(30);
        let runner = Runner::new(deps, config);
        let cancel = tokio_util::sync::CancellationToken::new();
        let run = tokio::spawn(runner.clone().run(cancel.clone()));
        wait_stage(&runner, icepick_proto::Stage::Ready).await;
        let app = router(runner, "secret".into(), logs.clone(), Bytes::new());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/status", listener.local_addr().unwrap());
        let api = tokio::spawn(async move { axum::serve(listener, app).await });
        let client = crate::http::client();
        let ask = async || -> serde_json::Value {
            let answer = client.get(&url).send().await.unwrap();
            serde_json::from_slice(&answer.bytes().await.unwrap()).unwrap()
        };
        logs.write(
            b"[llama] 0.10.877.165 I slot print_timing: id  0 | task 338 | n_gen =   1193, tg = 396.47 t/s, tg_3s = 401.80 t/s\n",
        );
        // The first answer after the start does not wait for the values. They come right after it.
        ask().await;
        let status = within(std::time::Duration::from_secs(5), async {
            loop {
                let status = ask().await;
                if !status["gpu"].is_null() && !status["llama"].is_null() {
                    return status;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await;
        assert_eq!(status["gpu"]["power_w"], 5.0);
        assert_eq!(status["gpu"]["driver"], "10");
        assert!(status["host"]["threads"].as_i64().unwrap() > 0);
        assert!(status["host"]["disk_total_mb"].as_i64().unwrap() > 0);
        assert_eq!(status["llama"]["live_gen_tps"], 401.8);
        assert!(status["llama"].get("live_prompt_tps").is_none());
        // More answers in the next seconds start nothing: no program, and no question to the server.
        let work = async || {
            let calls = std::fs::read_to_string(temp.path().join("nvidia-smi.calls")).unwrap();
            let questions = server.received_requests().await.unwrap();
            (calls.lines().count(), questions.len())
        };
        let before = work().await;
        for _ in 0..20 {
            ask().await;
        }
        assert_eq!(work().await, before);
        api.abort();
        cancel.cancel();
        let _ = wait_done(run).await;
    }
}
