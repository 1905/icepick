use super::*;
use crate::testing::{
    BOOT_ID, KEY, LINKS, OF_20_GB, OTHERS, OURS, UNMEASURED, body, first, http, is_ours, json, moment, name, named, on, order,
    plan, sent,
};
use serde_json::json;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::query_param};

const CARD: &str = "NVIDIA GeForce RTX 5090";

fn fixture(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}
fn cards() -> Value {
    fixture(include_str!("../../fixtures/runpod_cards.json"))
}
fn full_pod() -> Value {
    let mut pod = fixture(include_str!("../../fixtures/runpod_pod.json"));
    pod["name"] = json!(name());
    pod
}
/// The list leaves out the ports.
fn listed(id: &str, name: &str) -> Value {
    let mut pod = full_pod();
    pod["id"] = json!(id);
    pod["name"] = json!(name);
    pod["runtime"] = Value::Null;
    pod
}
fn page(pods: &[Value]) -> ResponseTemplate {
    json(
        200,
        json!({"pods": pods, "pagination": {"nextCursor": null, "hasNextPage": false}}),
    )
}
async fn runpod() -> (MockServer, RunPod) {
    let server = MockServer::start().await;
    let api = RunPod(http(&server, Provider::RunPod));
    (server, api)
}
fn picked() -> Order {
    order(OfferId::runpod(Cloud::Secure, CARD), 1.40)
}

#[tokio::test]
async fn lists_each_free_card_once_per_cloud_with_the_price_of_the_disk() {
    let (server, api) = runpod().await;
    on(&server, "GET", "/catalog/gpus", json(200, cards())).await;
    let offers = api.offers().await.unwrap();
    let short: Vec<_> = offers
        .iter()
        .map(|o| (o.id.reference.as_str(), o.gpu.name.as_str(), o.price.to_string()))
        .collect();
    assert_eq!(
        short,
        [
            ("secure/NVIDIA GeForce RTX 5090", "RTX 5090", "$1.40".to_owned()),
            ("secure/NVIDIA H100 PCIe", "H100", "$2.40".to_owned()),
            ("community/NVIDIA GeForce RTX 5090", "RTX 5090", "$0.70".to_owned()),
        ]
    );
    assert!(
        offers
            .iter()
            .all(|o| !o.interruptible && o.place == Place::default() && o.traffic_per_gb == Usd::ZERO)
    );
    let clouds: Vec<_> = offers.iter().map(|o| o.id.runpod_card().unwrap().0).collect();
    assert_eq!(clouds, [Cloud::Secure, Cloud::Secure, Cloud::Community]);
    // The catalog queries with minRamPerGpu=16 so cheaper 24-31 GB hosts stay visible, and keeps CUDA >= 12.8.
    let request = body_of_rent().await;
    for asked in sent(&server, "GET").await {
        let query: BTreeMap<_, _> = asked.url.query_pairs().into_owned().collect();
        assert_eq!(
            (query["include"].as_str(), query["product"].as_str()),
            ("AVAILABILITY", "POD")
        );
        assert_eq!(query["minCudaVersion"], request["gpu"]["minCudaVersion"]);
        assert_eq!(query["minRamPerGpu"], "16");
    }
}

async fn body_of_rent() -> Value {
    let (server, api) = runpod().await;
    on(&server, "POST", "/pods", json(201, full_pod())).await;
    api.rent(&picked(), &plan()).await.unwrap();
    body(&sent(&server, "POST").await[0])
}

#[tokio::test]
async fn rents_exactly_this_card_in_this_cloud() {
    let (server, api) = runpod().await;
    let mut created = listed("7h9k2m4n6p", &name());
    created["status"] = json!("PROVISIONING");
    on(&server, "POST", "/pods", json(201, created)).await;
    let mut order = order(OfferId::runpod(Cloud::Community, CARD), 0.70);
    order.ends = moment("2030-01-01T10:20:30.9Z");
    let pod = api.rent(&order, &plan()).await.unwrap();
    assert_eq!(
        (pod.id.as_str(), pod.boot_id.as_str(), pod.running, pod.ssh),
        ("7h9k2m4n6p", BOOT_ID, false, None)
    );
    assert_eq!(pod.price.to_string(), "$1.40");

    let request = &sent(&server, "POST").await[0];
    assert_eq!(request.headers["Idempotency-Key"], name());
    let plan = plan();
    // RunPod refuses fields that it does not know. Qwen starts by requesting 48 GB host RAM.
    assert_eq!(
        body(request),
        json!({
            "name": name(),
            "cloud": "COMMUNITY",
            "gpu": {"id": CARD, "count": 1, "minCudaVersion": "12.8", "minRamPerGpu": 48},
            "image": plan.image,
            "entrypoint": ["bash", "-c"],
            "cmd": plan.command,
            "env": {"ICEPICK_IMAGE_LINKS": LINKS, "ICEPICK_CONNECTION_PUBLIC_KEY": "ssh-ed25519 AAAATEST", "ICEPICK_CTX": "65536"},
            "ports": ["2222/tcp"],
            "disk": 80,
            "stopAt": "2030-01-01T10:20:30Z",
        })
    );
}

#[tokio::test]
async fn chooses_min_ram_by_model_and_falls_back_for_qwen() {
    // Muse requests 16 GB RAM directly with no fallback.
    let (server, api) = runpod().await;
    on(&server, "POST", "/pods", json(201, full_pod())).await;
    let mut muse_order = picked();
    muse_order.ai = Ai::Muse;
    api.rent(&muse_order, &plan()).await.unwrap();
    let reqs = sent(&server, "POST").await;
    assert_eq!(reqs.len(), 1);
    assert_eq!(body(&reqs[0])["gpu"]["minRamPerGpu"], 16);

    // Qwen tries 48 GB first and falls back to 24 GB with a distinct Idempotency-Key when 48 GB has no capacity.
    let (server, api) = runpod().await;
    first(
        &server,
        1,
        "POST",
        "/pods",
        json(
            400,
            json!({"title": "Error", "status": 400, "detail": "insufficient hosts with requested resources"}),
        ),
    )
    .await;
    on(&server, "POST", "/pods", json(201, full_pod())).await;
    let pod = api.rent(&picked(), &plan()).await.unwrap();
    assert_eq!(pod.id, "7h9k2m4n6p");
    let reqs = sent(&server, "POST").await;
    assert_eq!(reqs.len(), 2);
    assert_eq!(body(&reqs[0])["gpu"]["minRamPerGpu"], 48);
    assert_eq!(body(&reqs[1])["gpu"]["minRamPerGpu"], 24);
    assert_eq!(reqs[0].headers["Idempotency-Key"], name());
    assert_eq!(reqs[1].headers["Idempotency-Key"], format!("{}-ram24", name()));
}

#[tokio::test]
async fn knows_our_ten_cards_among_all_others() {
    let (server, api) = runpod().await;
    let card = |(id, gb): (&str, u32)| {
        let price = json!({"secure": 0.5});
        json!({"id": id, "manufacturer": "NVIDIA", "memory": gb, "price": price, "availability": "HIGH"})
    };
    // RunPod gives the memory in whole GB, as it is sold.
    let sold = |raw: &str, mib: f64| names::gpu(raw, mib).vram_gb;
    let mut all: Vec<Value> = OF_20_GB.iter().map(|&(long, ..)| card((long, 20))).collect();
    all.extend(OTHERS.iter().map(|&(raw, mib)| card((raw, sold(raw, mib)))));
    all.extend(UNMEASURED.iter().map(|&(long, .., gb)| card((long, gb))));
    all.extend(OURS.iter().map(|&(long, .., gb)| card((long, gb))));
    all.push(card(("NVIDIA RTX PRO 4500 Blackwell Server Edition", 32)));
    let count = all.len();
    on(&server, "GET", "/catalog/gpus", json(200, json!({"gpus": all}))).await;
    let offers = api.offers().await.unwrap();
    assert_eq!(offers.len(), count);
    let (small, offers) = offers.split_at(OF_20_GB.len());
    assert!(small.iter().all(|o| o.gpu.vram_gb == 20 && !is_ours(&o.gpu)));
    // RunPod names every card. The list of our cards decides which of them can be rented.
    let got: Vec<_> = offers.iter().filter(|o| o.gpu.runs()).collect();
    let got: Vec<_> = got
        .iter()
        .map(|o| (o.gpu.name.as_str(), o.gpu.vram_gb, o.host_ram_gb))
        .collect();
    let mut want = OURS.map(|(.., name, gb)| (name, gb, None)).to_vec();
    want.push(("RTX PRO 4500", 32, None));
    assert_eq!(got, want);
}

#[tokio::test]
async fn a_clear_no_rents_nothing_and_is_not_asked_twice() {
    let detail = |status: u16, text: &str| json(status, json!({"title": "Error", "status": status, "detail": text}));
    for (answer, want, tries) in [
        (
            detail(
                400,
                "There are no longer any instances available with the requested specifications.",
            ),
            Error::Gone,
            2,
        ),
        (
            ResponseTemplate::new(500).set_body_string("create pod: There are no instances currently available"),
            Error::Gone,
            2,
        ),
        (detail(402, "insufficient balance"), Error::NoMoney, 1),
        (detail(401, "missing bearer token"), Error::Refused, 1),
        (
            detail(422, "Request validation failed."),
            Error::Other("RunPod says: Request validation failed.".into()),
            1,
        ),
        (
            detail(409, "GPU limit reached"),
            Error::Other("RunPod says: GPU limit reached".into()),
            1,
        ),
        (
            detail(429, "rate limit exceeded"),
            Error::Silent("RunPod says: rate limit exceeded".into()),
            1,
        ),
    ] {
        let (server, api) = runpod().await;
        on(&server, "POST", "/pods", answer).await;
        assert_eq!(api.rent(&picked(), &plan()).await, Err(want));
        assert_eq!(server.received_requests().await.unwrap().len(), tries);
    }
    let (server, api) = runpod().await;
    on(&server, "POST", "/pods", detail(403, "access denied")).await;
    let refused = api.rent(&picked(), &plan()).await;
    assert!(
        matches!(&refused, Err(Error::Other(text)) if text.contains("may create pods")),
        "{refused:?}"
    );
}

#[tokio::test]
async fn a_lost_answer_finds_the_pod_that_shows_up_later() {
    for lost in [ResponseTemplate::new(502), ResponseTemplate::new(201).set_body_string("{cut")] {
        let (server, api) = runpod().await;
        on(&server, "POST", "/pods", lost).await;
        first(
            &server,
            2,
            "GET",
            "/pods",
            page(&[listed("other", &named("ffffffffffffffff"))]),
        )
        .await;
        on(
            &server,
            "GET",
            "/pods",
            page(&[listed("other", &named("ffffffffffffffff")), listed("7h9k2m4n6p", &name())]),
        )
        .await;
        on(&server, "GET", "/pods/7h9k2m4n6p", json(200, full_pod())).await;
        on(
            &server,
            "GET",
            "/pods/other",
            json(200, listed("other", &named("ffffffffffffffff"))),
        )
        .await;
        assert_eq!(api.rent(&picked(), &plan()).await.unwrap().id, "7h9k2m4n6p");
        assert_eq!(sent(&server, "POST").await.len(), 1);
    }
}

#[tokio::test]
async fn a_lost_answer_without_a_pod_is_not_called_a_failure() {
    for list in [
        page(&[]),
        ResponseTemplate::new(401),
        ResponseTemplate::new(200).set_body_string("{}"),
    ] {
        let (server, api) = runpod().await;
        // The word alone, with 502, does not prove that nothing is rented.
        let echo = json!({"detail": format!("no capacity upstream for {LINKS} with {KEY}")});
        on(&server, "POST", "/pods", json(502, echo)).await;
        on(&server, "GET", "/pods", list).await;
        let result = api.rent(&picked(), &plan()).await;
        assert_eq!(
            result,
            Err(Error::MaybeRented(
                "RunPod says: no capacity upstream for [removed] with [removed]".into()
            ))
        );
        assert_eq!(sent(&server, "POST").await.len(), 1);
        assert!(sent(&server, "GET").await.len() >= 5);
    }
}

#[tokio::test]
async fn an_order_that_cannot_be_found_again_is_not_sent() {
    let (server, api) = runpod().await;
    let mut unmarked = picked();
    unmarked.boot_id = "mine".into();
    assert!(matches!(api.rent(&unmarked, &plan()).await, Err(Error::Other(_))));
    let mut foreign = picked();
    foreign.offer.id.reference = "runpod-4116".into();
    assert_eq!(api.rent(&foreign, &plan()).await, Err(Error::Gone));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn lists_only_our_pods_from_all_pages_with_their_address() {
    let (server, api) = runpod().await;
    let second = page(&[listed("7h9k2m4n6p", &name())]);
    Mock::given(query_param("cursor", "page 2"))
        .respond_with(second)
        .mount(&server)
        .await;
    let gone = {
        let mut pod = listed("gone", &named("00000000000000aa"));
        pod["status"] = json!("TERMINATED");
        pod
    };
    let pods = [
        listed("a", "pytorch"),
        listed("b", "other"),
        listed("fresh", &named("00000000000000bb")),
        gone.clone(),
    ];
    let answer = json!({"pods": pods, "pagination": {"nextCursor": "page 2", "hasNextPage": true}});
    on(&server, "GET", "/pods", json(200, answer)).await;
    on(&server, "GET", "/pods/7h9k2m4n6p", json(200, full_pod())).await;
    on(&server, "GET", "/pods/gone", json(200, gone)).await;
    // The details of `fresh` are missing (404), but the list has it.
    let pods = api.pods().await.unwrap();
    assert_eq!(
        pods.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
        ["fresh", "7h9k2m4n6p"]
    );
    let pod = &pods[1];
    assert_eq!(pod.ssh, Some(("203.0.113.40".into(), 30122)));
    assert_eq!(
        (pod.running, pod.gpu_name.as_str(), pod.price.to_string()),
        (true, "RTX 5090", "$1.40".into())
    );
    assert_eq!(pod.created, moment("2026-12-21T07:51:14.075Z"));
    // Nobody looks into the pods of others.
    assert!(
        sent(&server, "GET")
            .await
            .iter()
            .all(|r| !["/pods/a", "/pods/b"].contains(&r.url.path()))
    );
}

#[tokio::test]
async fn a_list_that_is_not_complete_is_an_error() {
    let (server, api) = runpod().await;
    let endless = json!({"pods": [], "pagination": {"nextCursor": null, "hasNextPage": true}});
    on(&server, "GET", "/pods", json(200, endless)).await;
    assert!(matches!(api.pods().await, Err(Error::Silent(_))));
    for strange in [json!({}), json!([]), json!({"pods": null}), json!({"pods": [{"id": "x"}]})] {
        let (server, api) = runpod().await;
        on(&server, "GET", "/pods", json(200, strange.clone())).await;
        assert!(matches!(api.pods().await, Err(Error::Silent(_))), "{strange}");
    }
}

#[tokio::test]
async fn deletes_only_the_pod_with_our_mark() {
    let (server, api) = runpod().await;
    on(&server, "GET", "/pods/7h9k2m4n6p", json(200, full_pod())).await;
    on(&server, "DELETE", "/pods/7h9k2m4n6p", ResponseTemplate::new(204)).await;
    api.delete("7h9k2m4n6p", BOOT_ID).await.unwrap();
    assert_eq!(sent(&server, "DELETE").await.len(), 1);

    // Already gone.
    api.delete("missing", BOOT_ID).await.unwrap();
    // Of another session, or it has another name now.
    assert_eq!(api.delete("7h9k2m4n6p", "ffffffffffffffff").await, Err(Error::NotOurs));
    // No pod, or no mark.
    for (pod, boot) in [("7h9k2m4n6p", ""), ("", BOOT_ID), ("../account", BOOT_ID)] {
        assert!(matches!(api.delete(pod, boot).await, Err(Error::Other(_))), "{pod} {boot}");
    }
    assert_eq!(sent(&server, "DELETE").await.len(), 1);
}

#[tokio::test]
async fn a_delete_without_an_answer_is_not_a_success() {
    let (server, api) = runpod().await;
    on(&server, "GET", "/pods/7h9k2m4n6p", json(200, full_pod())).await;
    on(&server, "DELETE", "/pods/7h9k2m4n6p", ResponseTemplate::new(503)).await;
    assert!(matches!(api.delete("7h9k2m4n6p", BOOT_ID).await, Err(Error::Silent(_))));
}

#[tokio::test]
async fn reads_the_balance() {
    let (server, api) = runpod().await;
    on(
        &server,
        "GET",
        "/billing/balance",
        json(200, json!({"balanceAmount": 42.18, "billingMode": "PREPAID"})),
    )
    .await;
    assert_eq!(api.balance().await.unwrap(), Usd::cents(4218));
}

/// The engine compares the price with the one of the offer, so "not known" must not look like a cheap one.
#[tokio::test]
async fn a_pod_without_a_cost_has_no_price() {
    let (server, api) = runpod().await;
    for (id, cost) in [("nothing", Value::Null), ("zero", json!(0)), ("known", json!(1.39))] {
        let mut pod = full_pod();
        (pod["id"], pod["cost"]) = (json!(id), cost);
        on(&server, "GET", &format!("/pods/{id}"), json(200, pod)).await;
    }
    let all = ["nothing", "zero", "known"].map(|id| listed(id, &name()));
    on(&server, "GET", "/pods", page(&all)).await;
    let prices: Vec<_> = api.pods().await.unwrap().iter().map(|p| p.price.to_string()).collect();
    assert_eq!(prices, ["$0.00", "$0.00", "$1.40"]);
}
