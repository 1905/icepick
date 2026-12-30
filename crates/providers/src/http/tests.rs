use super::*;
use crate::testing::{KEY, LINKS, first, http, json, on, sent};
use serde_json::json;
use std::time::Instant;
use wiremock::{MockServer, ResponseTemplate};

async fn vast() -> (MockServer, Http) {
    let server = MockServer::start().await;
    let http = http(&server, Provider::Vast);
    (server, http)
}
async fn ask(http: &Http) -> Result<Value, Failure> {
    http.ask(http.call(Method::GET, "/x")).await
}

#[tokio::test]
async fn a_read_is_sent_again_after_a_short_trouble() {
    for trouble in [429, 500, 502, 503] {
        let (server, http) = vast().await;
        first(&server, 2, "GET", "/x", ResponseTemplate::new(trouble)).await;
        on(&server, "GET", "/x", json(200, json!({"ok": 1}))).await;
        assert_eq!(ask(&http).await.unwrap()["ok"], 1, "{trouble}");
        assert_eq!(sent(&server, "GET").await.len(), 3);
    }
}
#[tokio::test]
async fn a_read_gives_up_after_three_times_and_at_once_after_a_clear_no() {
    for (status, times, want) in [
        (503, 3, Error::Silent("Vast answered with status 503".into())),
        (401, 1, Error::Refused),
        (403, 1, Error::Refused),
        (402, 1, Error::NoMoney),
        (404, 1, Error::Other("Vast answered with status 404".into())),
    ] {
        let (server, http) = vast().await;
        on(&server, "GET", "/x", ResponseTemplate::new(status)).await;
        assert_eq!(Error::from(ask(&http).await.unwrap_err()), want);
        assert_eq!(sent(&server, "GET").await.len(), times, "{status}");
    }
}
#[tokio::test]
async fn the_provider_says_how_long_to_wait() {
    let (server, http) = vast().await;
    first(
        &server,
        1,
        "GET",
        "/x",
        ResponseTemplate::new(429).insert_header("Retry-After", "1"),
    )
    .await;
    on(&server, "GET", "/x", json(200, json!({}))).await;
    let start = Instant::now();
    ask(&http).await.unwrap();
    assert!(start.elapsed() >= Duration::from_secs(1));
}
#[tokio::test]
async fn once_means_once() {
    let (server, http) = vast().await;
    on(&server, "PUT", "/x", ResponseTemplate::new(503)).await;
    let failure = http.once::<Value>(http.call(Method::PUT, "/x"), &[]).await.unwrap_err();
    assert!(failure.unclear());
    assert_eq!(sent(&server, "PUT").await.len(), 1);
}
#[tokio::test]
async fn only_a_clear_no_proves_that_nothing_happened() {
    for (answer, unclear) in [
        (ResponseTemplate::new(400), false),
        (ResponseTemplate::new(409), false),
        (ResponseTemplate::new(429), false),
        (json(200, json!({"success": false})), false),
        (ResponseTemplate::new(408), true),
        (ResponseTemplate::new(302), true),
        (ResponseTemplate::new(500), true),
        (ResponseTemplate::new(200).set_body_string("{cut"), true),
        (ResponseTemplate::new(200).set_delay(Duration::from_secs(5)), true),
    ] {
        let (server, http) = vast().await;
        on(&server, "PUT", "/x", answer).await;
        let call = http.call(Method::PUT, "/x").timeout(Duration::from_millis(300));
        let failure = http.once::<Vec<u8>>(call, &[]).await.unwrap_err();
        assert_eq!(failure.unclear(), unclear, "{failure:?}");
    }
}
#[tokio::test]
async fn without_a_connection_nothing_was_sent() {
    // Nobody listens on port 9.
    let http = Http::new(client(), Provider::Lium, "http://127.0.0.1:9", Secret::new(KEY));
    let failure = http.once::<Value>(http.call(Method::POST, "/x"), &[]).await.unwrap_err();
    assert!(!failure.unclear());
    assert_eq!(Error::from(failure), Error::Silent("Lium cannot be reached".into()));
}
#[tokio::test]
async fn a_key_that_no_request_can_carry_is_a_wrong_key() {
    let server = MockServer::start().await;
    for provider in Provider::ALL {
        let http = Http::new(client(), provider, &server.uri(), Secret::new("two\nlines"));
        assert_eq!(Error::from(ask(&http).await.unwrap_err()), Error::Refused);
    }
    assert!(sent(&server, "GET").await.is_empty());
}
#[tokio::test]
async fn every_provider_gets_its_key_its_way_and_nobody_else_gets_it() {
    let elsewhere = MockServer::start().await;
    for (provider, header, value) in [
        (Provider::RunPod, "Authorization", format!("Bearer {KEY}")),
        (Provider::Vast, "Authorization", format!("Bearer {KEY}")),
        (Provider::Lium, "X-API-Key", KEY.into()),
    ] {
        let server = MockServer::start().await;
        let away = ResponseTemplate::new(302).insert_header("Location", elsewhere.uri());
        on(&server, "GET", "/x", away).await;
        ask(&http(&server, provider)).await.unwrap_err();
        let requests = sent(&server, "GET").await;
        assert_eq!(requests[0].headers[header], value.as_str());
        // RunPod and Lium answer 403 without one.
        assert!(!requests[0].headers["User-Agent"].is_empty());
    }
    assert!(sent(&elsewhere, "GET").await.is_empty());
}
#[tokio::test]
async fn the_words_of_the_provider_reach_the_user_in_every_shape() {
    for (body, code, text) in [
        (
            json!({"title": "Bad Request", "status": 400, "detail": "no such image"}),
            "",
            "no such image",
        ),
        (
            json!({"detail": "Request validation failed.", "errors": ["disk: too small"]}),
            "",
            "disk: too small",
        ),
        (
            json!({"success": false, "error": "invalid_args", "msg": "bad offer"}),
            "invalid_args",
            "bad offer",
        ),
        (
            json!({"error": {"code": "node_paused", "message": "paused"}, "message": "other"}),
            "node_paused",
            "paused",
        ),
        (
            json!({"detail": [{"loc": ["body"], "msg": "field required"}]}),
            "",
            "field required",
        ),
        (json!({"error": "no such machine"}), "no such machine", "no such machine"),
        (json!("only text"), "", ""),
    ] {
        let (server, http) = vast().await;
        on(&server, "GET", "/x", json(400, body)).await;
        let failure = ask(&http).await.unwrap_err();
        let want = if text.is_empty() {
            "Vast answered with status 400".into()
        } else {
            format!("Vast says: {text}")
        };
        assert_eq!((failure.code.as_str(), failure.text), (code, want));
    }
    for (body, want) in [
        ("API requests too frequent", "Vast says: API requests too frequent"),
        ("<html>Bad gateway</html>", "Vast answered with status 400"),
    ] {
        let (server, http) = vast().await;
        on(&server, "GET", "/x", ResponseTemplate::new(400).set_body_string(body)).await;
        assert_eq!(ask(&http).await.unwrap_err().text, want);
    }
}
#[tokio::test]
async fn an_echoed_request_never_shows_a_secret_also_not_a_piece_of_it() {
    let env = [
        ("LINKS".to_owned(), LINKS.to_owned()),
        ("ICEPICK_CTX".to_owned(), "65536".to_owned()),
    ];
    for echo in [
        format!("bad value {LINKS} for ctx 65536"),
        format!("ctx 65536, value too long: '{}...'", &LINKS[..30]),
        format!("ctx 65536, bad character near {} in environment", &LINKS[20..45]),
        format!("key {KEY} may not set ctx 65536"),
    ] {
        let (server, http) = vast().await;
        on(&server, "PUT", "/x", json(400, json!({"msg": echo}))).await;
        let text = http.once::<Value>(http.call(Method::PUT, "/x"), &env).await.unwrap_err().text;
        assert!(text.contains("[removed]") && text.contains("65536"), "{text}");
        for secret in [LINKS, KEY] {
            let mut pieces = (0..=secret.len() - SHORTEST_SECRET).map(|at| &secret[at..at + SHORTEST_SECRET]);
            assert!(!pieces.any(|piece| text.contains(piece)), "{text}");
        }
    }
}
#[tokio::test]
async fn a_long_error_is_cut_after_the_secrets_are_gone() {
    let (server, http) = vast().await;
    let echo = format!("{} {LINKS}", "x ".repeat(140));
    on(&server, "PUT", "/x", json(400, json!({"msg": echo}))).await;
    let env = [("LINKS".to_owned(), LINKS.to_owned())];
    let text = http.once::<Value>(http.call(Method::PUT, "/x"), &env).await.unwrap_err().text;
    assert!(text.len() < 330 && text.contains("[removed]"), "{text}");
}
