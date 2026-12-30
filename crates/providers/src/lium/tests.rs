use super::*;
use crate::testing::{
    BOOT_ID, KEY, LINKS, OF_20_GB, OTHERS, OURS, UNMEASURED, body, first, http, is_ours, json, moment, name, named, on, order,
    plan, sent,
};
use icepick_model::Zone;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers};

const NODE: &str = "068bd9d5-7700-4efc-9cc4-ea37883ca361";
const TEMPLATE: &str = "8685d8c3-b4ca-450a-8b95-7ad1f56c9d52";
const POD: &str = "5e0f1a52-93f7-4a55-8f8e-0f8f7f6f5f4f";

/// Real nodes of 2026-12-23, one of each kind.
fn nodes() -> Vec<Value> {
    serde_json::from_str(include_str!("../../fixtures/lium_nodes.json")).unwrap()
}
fn node(change: impl FnOnce(&mut Value)) -> Node {
    let mut node = nodes().remove(0);
    change(&mut node);
    Node::deserialize(node).unwrap()
}
async fn lium() -> (MockServer, Lium) {
    let server = MockServer::start().await;
    let api = Lium::new(http(&server, Provider::Lium));
    (server, api)
}
fn picked(reference: &str) -> Order {
    let id = OfferId {
        provider: Provider::Lium,
        reference: reference.into(),
    };
    order(id, 0.68)
}
fn rent_path() -> String {
    format!("/executors/{NODE}/rent")
}
fn raw_pod(id: &str, name: &str) -> Value {
    json!({"id": id, "executor_id": NODE, "pod_name": name, "status": "RUNNING", "gpu_name": "NVIDIA GeForce RTX 5090",
        "ssh_connect_cmd": "ssh root@203.0.113.10 -p 31022", "ports_mapping": {"22": 31022, "2222": 31222}, "price": 0.55,
        "created_at": "2026-12-20T08:00:00.123456", "executor": {"id": NODE, "executor_ip_address": "203.0.113.11"}})
}
/// Lium's shape of an error.
fn no(status: u16, code: &str, text: &str) -> ResponseTemplate {
    let error = json!({"code": code, "message": text, "hint": "", "request_id": "0fd1"});
    json(
        status,
        json!({"success": false, "error": error, "message": text, "status_code": status}),
    )
}
async fn with_template(server: &MockServer) {
    on(
        server,
        "POST",
        "/templates",
        json(200, json!({"id": TEMPLATE, "name": name()})),
    )
    .await;
    on(server, "DELETE", &format!("/templates/{TEMPLATE}"), json(200, json!({}))).await;
}
async fn deleted(server: &MockServer) -> Vec<String> {
    sent(server, "DELETE").await.iter().map(|r| r.url.path().to_owned()).collect()
}

#[tokio::test]
async fn lists_every_node_that_can_run_us_at_its_prices() {
    let (server, api) = lium().await;
    let mut all = nodes();
    all.push(json!({"id": "strange", "machine_name": null}));
    on(&server, "GET", "/executors", json(200, json!(all))).await;
    let offers = api.offers().await.unwrap();
    let short: Vec<_> = offers
        .iter()
        .map(|o| {
            (
                &o.id.reference[..4],
                o.gpu.name.as_str(),
                o.place.label.as_str(),
                o.price.to_string(),
                o.interruptible,
            )
        })
        .collect();
    assert_eq!(
        short,
        [
            ("068b", "RTX 5090", "Texas, US", "$0.68".to_owned(), false),
            // The same node twice: its own price, and a cheaper one that the provider can end.
            ("5839", "RTX 5090", "South Korea", "$0.55".to_owned(), false),
            ("5839", "RTX 5090", "South Korea", "$0.50".to_owned(), true),
            ("7d9b", "RTX PRO 5000", "Texas, US", "$0.72".to_owned(), true),
            ("eaeb", "RTX 5090", "Ukraine", "$0.58".to_owned(), false),
        ]
    );
    assert_eq!(offers[2].id.reference, "58395851-c415-43e5-8717-c53a34f398cd/spot");
    assert_eq!((offers[0].net_mbps, offers[0].reliability), (Some(4315), Some(96.28)));
    assert_eq!((offers[1].place.zone, offers[0].gpu.vram_gb), (Some(Zone::Asia), 32));
    assert_eq!(sent(&server, "GET").await[0].url.query(), Some("min_download_mbps=200"));
}

#[tokio::test]
async fn each_card_of_a_node_gets_its_part_of_the_memory() {
    let (server, api) = lium().await;
    let make = |id: &str, name: &str, cap: f64, gpu_count: u32, ram: Option<(f64, Option<f64>)>| {
        let mut n = nodes().remove(0);
        n["id"] = json!(id);
        n["machine_name"] = json!(name);
        n["gpu_count"] = json!(gpu_count);
        n["available_gpu_count"] = json!(gpu_count);
        n["min_gpu_count_for_rental"] = json!(1);
        n["specs"]["gpu"]["count"] = json!(gpu_count);
        n["specs"]["gpu"]["details"] = json!([{"name": name, "capacity": cap}]);
        if let Some((total, reserve)) = ram {
            n["specs"]["ram"] = json!({"total": total, "pod_reserve": reserve});
        }
        n
    };
    let list = vec![
        // 1 GPU, 64 GiB total - 8 GiB reserve = 56 GiB.
        make(
            "n-4000",
            "NVIDIA RTX PRO 4000 Blackwell",
            24467.0,
            1,
            Some((64.0 * 1024.0 * 1024.0, Some(8.0 * 1024.0 * 1024.0))),
        ),
        // 2 GPUs, 136 GiB total - 8 GiB reserve = 64 GiB per GPU.
        make(
            "n-4500",
            "NVIDIA RTX PRO 4500 Blackwell",
            32623.0,
            2,
            Some((136.0 * 1024.0 * 1024.0, Some(8.0 * 1024.0 * 1024.0))),
        ),
        // 1 GPU, no pod_reserve reported -> 62.7 GiB rounds to 63 GB.
        make("n-5090", "NVIDIA GeForce RTX 5090", 32607.0, 1, Some((65_742_764.0, None))),
        // 8 GPUs, 128 GB host (~15.7 GiB/GPU after reserve) -> rounds to 16 GB so Muse can run.
        make(
            "n-8gpu",
            "NVIDIA GeForce RTX 4090",
            24564.0,
            8,
            Some((128.0 * 1024.0 * 1024.0, Some(2.4 * 1024.0 * 1024.0))),
        ),
        // Missing ram block -> None.
        make("n-noram", "NVIDIA GeForce RTX 5090", 32607.0, 1, None),
    ];
    on(&server, "GET", "/executors", json(200, json!(list))).await;
    let offers = api.offers().await.unwrap();
    let got: Vec<_> = offers
        .iter()
        .map(|o| (o.id.reference.as_str(), o.gpu.name.as_str(), o.gpu.vram_gb, o.host_ram_gb))
        .collect();
    assert_eq!(
        got,
        [
            ("n-4000", "RTX PRO 4000", 24, Some(56)),
            ("n-4500", "RTX PRO 4500", 32, Some(64)),
            ("n-5090", "RTX 5090", 32, Some(63)),
            ("n-8gpu", "RTX 4090", 24, Some(16)),
            ("n-noram", "RTX 5090", 32, None),
        ]
    );
    assert!(offers.iter().all(|o| o.gpu.runs()));
}

#[tokio::test]
async fn knows_our_ten_cards_among_all_others() {
    let (server, api) = lium().await;
    let make = |(name, mib): (&str, f64)| {
        let mut n = nodes().remove(0);
        n["machine_name"] = json!(name);
        n["specs"]["gpu"]["details"] = json!([{"name": name, "capacity": mib}]);
        n
    };
    let ours = OURS.map(|(long, _, mib, ..)| (long, mib));
    let unmeasured = UNMEASURED.map(|(long, _, mib, ..)| (long, mib));
    let small = OF_20_GB.map(|(long, _, mib)| (long, mib));
    let all: Vec<Value> = [&small[..], &OTHERS[..], &unmeasured[..], &ours[..]]
        .concat()
        .into_iter()
        .map(make)
        .collect();
    on(&server, "GET", "/executors", json(200, json!(all))).await;
    let offers = api.offers().await.unwrap();
    assert_eq!(offers.len(), all.len());
    let (small, offers) = offers.split_at(small.len());
    assert!(small.iter().all(|o| o.gpu.vram_gb == 20 && !is_ours(&o.gpu)));
    // Lium names every node. The list of our cards decides which of them can be rented.
    let got: Vec<_> = offers.iter().filter(|o| o.gpu.runs()).collect();
    let got: Vec<_> = got.iter().map(|o| (o.gpu.name.as_str(), o.gpu.vram_gb)).collect();
    assert_eq!(got, OURS.map(|(.., name, gb)| (name, gb)));
}

#[test]
fn leaves_out_machines_that_cannot_run_the_image() {
    let offers = |change: fn(&mut Value)| node(change).offers().len();
    assert_eq!(offers(|_| {}), 1);
    assert_eq!(offers(|n| n["effective_download_speed_mbps"] = json!(199.0)), 0);
    assert_eq!(offers(|n| n["effective_download_speed_mbps"] = json!(null)), 0);
    assert_eq!(offers(|n| n["specs"]["gpu"]["cuda_driver"] = json!(12_070)), 0);
    assert_eq!(offers(|n| n["specs"]["gpu"]["cuda_driver"] = json!(12_080)), 1);
    assert_eq!(offers(|n| n["specs"]["machine_arch"] = json!("aarch64")), 0);
    assert_eq!(offers(|n| n["specs"]["hard_disk"]["free"] = json!(79 * 1024 * 1024)), 0);
    assert_eq!(offers(|n| n["free_port_count"] = json!(1)), 0);
    assert_eq!(offers(|n| n["disk_health_ok"] = json!(false)), 0);
    assert_eq!(offers(|n| n["frequent_rent_failures"] = json!(true)), 0);
    assert_eq!(offers(|n| n["node_reliability_pct"] = json!(89.9)), 0);
    assert_eq!(offers(|n| n["price_per_gpu"] = json!(0)), 0);
    assert_eq!(offers(|n| n["available_gpu_count"] = json!(0)), 0);
    // Without its memory nobody knows which card it is. Anything else that Lium does not say is no reason.
    assert_eq!(offers(|n| n["specs"]["gpu"]["details"] = json!([])), 0);
    assert_eq!(offers(|n| n["specs"] = json!({"gpu": {"details": [{"capacity": 32607}]}})), 1);
}

#[test]
fn one_card_of_a_bigger_machine_only_if_it_may_be_shared() {
    let shared = |least: Value| {
        let offers = node(|n| {
            n["gpu_count"] = json!(4);
            n["available_gpu_count"] = json!(2);
            n["min_gpu_count_for_ssh_only_rental"] = least;
        });
        offers.offers().len()
    };
    assert_eq!((shared(json!(1)), shared(json!(4)), shared(json!(null))), (1, 0, 0));
}

#[test]
fn a_node_that_can_be_taken_back_is_marked() {
    let tier = |tier: Value| node(|n| n["tier"] = tier).offers()[0].interruptible;
    assert!(!tier(json!("secure")));
    assert!(tier(json!("flex")) && tier(json!("spot")) && tier(json!("something new")) && tier(json!(null)));
    // Somebody has its cheaper offer: only that one is left.
    let taken = node(|n| {
        n["spot_offer_only"] = json!(true);
        n["spot_price_per_gpu"] = json!(0.3);
    });
    let offers = taken.offers();
    assert_eq!(
        (offers.len(), offers[0].price, offers[0].interruptible),
        (1, Usd::cents(30), true)
    );
}

#[tokio::test]
async fn rents_exactly_this_node_with_a_hard_end_at_lium() {
    let (server, api) = lium().await;
    with_template(&server).await;
    on(
        &server,
        "POST",
        &rent_path(),
        json(200, json!({"success": true, "pod_id": POD})),
    )
    .await;
    let pod = api.rent(&picked(NODE), &plan()).await.unwrap();
    assert_eq!(
        (pod.id.as_str(), pod.boot_id.as_str(), pod.running, pod.price),
        (POD, BOOT_ID, false, Usd::cents(68))
    );

    let requests = sent(&server, "POST").await;
    let plan = plan();
    assert_eq!(
        body(&requests[0]),
        json!({
            "name": name(),
            "docker_image": "docker.io/library/debian",
            "docker_image_digest": "sha256:abc",
            "docker_image_tag": null,
            "category": "DOCKER",
            "volumes": ["/workspace"],
            "environment": plan.env.iter().cloned().collect::<BTreeMap<_, _>>(),
            "entrypoint": "",
            "startup_commands": r#"bash -c "printenv ICEPICK_IMAGE_BOOT | base64 -d > /start.sh && exec bash /start.sh""#,
            "internal_ports": [22, 2222],
            "is_private": true,
            "container_start_immediately": true,
            "one_time_template": true,
            "is_temporary": true,
        })
    );
    assert_eq!(requests[1].headers["Idempotency-Key"], name());
    assert_eq!(
        body(&requests[1]),
        json!({
            "pod_name": name(),
            "template_id": TEMPLATE,
            "gpu_count": 1,
            "user_public_key": "ssh-ed25519 AAAATEST",
            "enable_jupyter": false,
            "enable_backups": false,
            "termination_hours": 3,
            "expected_price_per_gpu_hour": 0.68,
            "rent_as_spot": false,
        })
    );
    // The template belongs to the pod now.
    assert!(deleted(&server).await.is_empty());
}

#[tokio::test]
async fn the_cheaper_offer_of_a_node_is_rented_as_such() {
    let (server, api) = lium().await;
    with_template(&server).await;
    on(&server, "POST", &rent_path(), json(200, json!({"pod_id": POD}))).await;
    api.rent(&picked(&format!("{NODE}/spot")), &plan()).await.unwrap();
    assert_eq!(body(&sent(&server, "POST").await[1])["rent_as_spot"], true);
}

#[tokio::test]
async fn a_clear_no_rents_nothing_and_leaves_no_template() {
    for (answer, want) in [
        (no(403, "insufficient_balance", "Balance too low"), Error::NoMoney),
        (no(402, "account_unfunded", "No balance"), Error::NoMoney),
        (
            no(400, "node_unavailable", "The validator is not connected."),
            Error::Unavailable("Lium says: The validator is not connected.".into()),
        ),
        (no(404, "node_not_found", "No such node"), Error::Gone),
        (
            no(409, "price_changed", "Price changed"),
            Error::Unavailable("Lium says: Price changed".into()),
        ),
        (no(409, "node_rent_in_progress", "Another rental is starting"), Error::Gone),
        (ResponseTemplate::new(409).set_body_string("already rented"), Error::Gone),
        (no(401, "unauthorized", "Unknown key"), Error::Refused),
        (no(403, "forbidden", "The key may not rent"), Error::Refused),
        (
            no(403, "email_not_verified", "Verify your e-mail"),
            Error::Other("Lium says: Verify your e-mail".into()),
        ),
        (
            no(422, "validation_error", "Bad field"),
            Error::Other("Lium says: Bad field".into()),
        ),
        (
            no(400, "image_not_found", "No such image"),
            Error::Other("Lium says: No such image".into()),
        ),
        (
            no(429, "rate_limited", "Too many requests"),
            Error::Silent("Lium says: Too many requests".into()),
        ),
    ] {
        let (server, api) = lium().await;
        with_template(&server).await;
        on(&server, "POST", &rent_path(), answer).await;
        assert_eq!(api.rent(&picked(NODE), &plan()).await, Err(want));
        assert_eq!(sent(&server, "POST").await.len(), 2);
        assert_eq!(deleted(&server).await, [format!("/templates/{TEMPLATE}")]);
    }
}

#[tokio::test]
async fn a_lost_answer_finds_the_pod_that_shows_up_later() {
    for lost in [
        ResponseTemplate::new(502),
        json(200, json!({"success": true})),
        no(409, "idempotency_outcome_unknown", "May have gone through"),
        no(409, "idempotency_in_progress", "Still running"),
        no(400, "own_rent_in_progress", "Still being processed"),
    ] {
        let (server, api) = lium().await;
        with_template(&server).await;
        on(&server, "POST", &rent_path(), lost).await;
        first(
            &server,
            2,
            "GET",
            "/pods",
            json(200, json!([raw_pod("other", &named("ffffffffffffffff"))])),
        )
        .await;
        on(
            &server,
            "GET",
            "/pods",
            json(
                200,
                json!([raw_pod("other", &named("ffffffffffffffff")), raw_pod(POD, &name())]),
            ),
        )
        .await;
        assert_eq!(api.rent(&picked(NODE), &plan()).await.unwrap().id, POD);
        assert_eq!(sent(&server, "POST").await.len(), 2);
        assert!(deleted(&server).await.is_empty());
    }
}

#[tokio::test]
async fn a_lost_answer_without_a_pod_is_not_called_a_failure() {
    let (server, api) = lium().await;
    with_template(&server).await;
    on(
        &server,
        "POST",
        &rent_path(),
        no(502, "upstream_unavailable", &format!("failed for {LINKS} with {KEY}")),
    )
    .await;
    on(&server, "GET", "/pods", json(200, json!([]))).await;
    let result = api.rent(&picked(NODE), &plan()).await;
    assert_eq!(
        result,
        Err(Error::MaybeRented("Lium says: failed for [removed] with [removed]".into()))
    );
    assert_eq!(sent(&server, "GET").await.len(), 5);
    assert_eq!(deleted(&server).await, [format!("/templates/{TEMPLATE}")]);
}

#[tokio::test]
async fn a_template_whose_answer_got_lost_is_found_and_deleted() {
    let (server, api) = lium().await;
    on(&server, "POST", "/templates", ResponseTemplate::new(504)).await;
    let templates = json!([{"id": "public", "name": "Pytorch"}, {"id": TEMPLATE, "name": name()}, {"id": "bare", "name": null}]);
    on(&server, "GET", "/templates", json(200, templates)).await;
    on(&server, "DELETE", &format!("/templates/{TEMPLATE}"), json(200, json!({}))).await;
    // Nothing was rented, so this is not `MaybeRented`.
    assert!(matches!(api.rent(&picked(NODE), &plan()).await, Err(Error::Silent(_))));
    assert_eq!(sent(&server, "POST").await.len(), 1);
    assert_eq!(deleted(&server).await, [format!("/templates/{TEMPLATE}")]);
}

#[tokio::test]
async fn nothing_is_sent_for_an_order_that_cannot_work() {
    let (server, api) = lium().await;
    let mut unmarked = picked(NODE);
    unmarked.boot_id = "mine".into();
    let mut keyless = plan();
    keyless.env.retain(|(name, _)| name != "ICEPICK_CONNECTION_PUBLIC_KEY");
    for (order, plan) in [(unmarked, plan()), (picked("../pods"), plan()), (picked(NODE), keyless)] {
        assert!(matches!(api.rent(&order, &plan).await, Err(Error::Other(_))));
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn lists_only_our_pods_with_their_address() {
    let (server, api) = lium().await;
    let mut fresh = json!({"id": "fresh", "pod_name": named("00000000000000bb"), "status": "PENDING"});
    fresh["ports_mapping"] = json!("{\"2222\": \"31333\"}");
    fresh["ssh_connect_cmd"] = json!("ssh root@203.0.113.12 -p 31022");
    let bare =
        json!({"id": "bare", "pod_name": named("00000000000000cc"), "status": null, "ports_mapping": null, "executor": null});
    let others = [json!({"id": "x", "pod_name": null}), raw_pod("y", "other-01234567")];
    let all: Vec<Value> = others.into_iter().chain([raw_pod(POD, &name()), fresh, bare]).collect();
    on(&server, "GET", "/pods", json(200, json!(all))).await;
    let pods = api.pods().await.unwrap();
    assert_eq!(pods.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), [POD, "fresh", "bare"]);
    assert_eq!((pods[0].running, &pods[0].ssh), (true, &Some(("203.0.113.11".into(), 31222))));
    assert_eq!(
        (pods[0].created, pods[0].price),
        (moment("2026-12-20T08:00:00.123456Z"), Usd::cents(55))
    );
    assert_eq!(pods[0].gpu_name, "RTX 5090");
    assert_eq!(
        (pods[1].running, &pods[1].ssh),
        (false, &Some(("203.0.113.12".into(), 31333)))
    );
    assert_eq!(pods[2].ssh, None);
}

#[tokio::test]
async fn an_account_without_money_has_no_pods_and_a_strange_list_is_an_error() {
    let (server, api) = lium().await;
    on(&server, "GET", "/pods", no(402, "BALANCE_REQUIRED", "Top up")).await;
    assert_eq!(api.pods().await, Ok(vec![]));
    for answer in [
        no(402, "account_unfunded", ""),
        json(200, json!({})),
        json(200, json!(null)),
        ResponseTemplate::new(302),
    ] {
        let (server, api) = lium().await;
        on(&server, "GET", "/pods", answer).await;
        assert!(api.pods().await.is_err());
    }
}

#[tokio::test]
async fn lium_itself_compares_the_mark_before_a_delete() {
    let (server, api) = lium().await;
    let ours = Mock::given(matchers::method("DELETE")).and(matchers::query_param("expected_name", name()));
    ours.and(matchers::path(format!("/pods/{POD}")))
        .respond_with(json(200, json!({})))
        .mount(&server)
        .await;
    on(
        &server,
        "DELETE",
        &format!("/pods/{POD}"),
        no(409, "conflict", "The pod is not named so"),
    )
    .await;
    on(&server, "DELETE", "/pods/gone", no(404, "pod_not_found", "No such pod")).await;
    on(&server, "DELETE", "/pods/busy", ResponseTemplate::new(503)).await;
    api.delete(POD, BOOT_ID).await.unwrap();
    api.delete("gone", BOOT_ID).await.unwrap();
    assert_eq!(api.delete(POD, "ffffffffffffffff").await, Err(Error::NotOurs));
    assert!(matches!(api.delete("busy", BOOT_ID).await, Err(Error::Silent(_))));
    let before = sent(&server, "DELETE").await.len();
    for (pod, boot) in [(POD, ""), ("", BOOT_ID), ("a/../b", BOOT_ID)] {
        assert!(matches!(api.delete(pod, boot).await, Err(Error::Other(_))));
    }
    assert_eq!(sent(&server, "DELETE").await.len(), before);
}

#[tokio::test]
async fn reads_the_balance() {
    let (server, api) = lium().await;
    on(&server, "GET", "/users/me", json(200, json!({"id": "u", "balance": 19.2249}))).await;
    assert_eq!(api.balance().await.unwrap().to_string(), "$19.22");
}

#[test]
fn whole_hours_never_end_before_the_session() {
    let now = moment("2026-12-23T00:00:00Z");
    let hours = |seconds: i64| hours(now + chrono::Duration::seconds(seconds), now);
    assert_eq!([hours(1), hours(3600), hours(3601), hours(12 * 3600)], [1, 1, 2, 12]);
    assert_eq!([hours(-5), hours(9_999_999)], [1, 720]);
}

#[test]
fn image_names_and_words_for_the_template() {
    for (image, want) in [
        (
            "ghcr.io/1905/icepick@sha256:abc",
            ("ghcr.io/1905/icepick", "sha256:abc", None),
        ),
        ("ghcr.io/1905/icepick:0.1.0", ("ghcr.io/1905/icepick", "", Some("0.1.0"))),
        ("localhost:5000/icepick", ("localhost:5000/icepick", "", None)),
        ("debian", ("debian", "", None)),
    ] {
        assert_eq!(split_image(image), want);
    }
    assert_eq!(quoted("/icepick/start"), "/icepick/start");
    assert_eq!(quoted("echo \"$HOME\" `id` \\"), r#""echo \"\$HOME\" \`id\` \\""#);
    assert_eq!(quoted(""), "\"\"");
}

/// Lium can list a deleted pod for days.
#[tokio::test]
async fn a_pod_that_is_being_deleted_is_marked() {
    let (server, api) = lium().await;
    let mut leaving = raw_pod(POD, &name());
    leaving["status"] = json!("DELETING");
    on(
        &server,
        "GET",
        "/pods",
        json(200, json!([leaving, raw_pod("other", &named("00000000000000bb"))])),
    )
    .await;
    let pods = api.pods().await.unwrap();
    assert_eq!(
        pods.iter().map(|p| (p.deleting, p.running)).collect::<Vec<_>>(),
        [(true, false), (false, true)]
    );
}

/// A program that ends during the rent request leaves its template behind, with the secrets of the plan in it.
#[tokio::test]
async fn templates_that_nobody_needs_any_more_are_removed() {
    let (server, api) = lium().await;
    with_template(&server).await;
    let slow = json(200, json!({"success": true, "pod_id": POD})).set_delay(std::time::Duration::from_secs(5));
    on(&server, "POST", &rent_path(), slow).await;
    let marked = |id: &str, boot: &str| json!({"id": id, "name": named(boot)});
    let all = json!([
        {"id": TEMPLATE, "name": name()},
        marked("old", "00000000000000aa"),
        marked("has-a-pod", "00000000000000bb"),
        marked("kept", "00000000000000cc"),
        {"id": "public", "name": "Pytorch"},
        {"id": "mine", "name": format!("{}-but-not-of-the-program", icepick_model::EDITION.id)},
        {"id": "bare", "name": null},
    ]);
    on(&server, "GET", "/templates", json(200, all)).await;
    on(
        &server,
        "GET",
        "/pods",
        json(200, json!([raw_pod("p", &named("00000000000000bb"))])),
    )
    .await;
    on(&server, "DELETE", "/templates/old", json(200, json!({}))).await;

    // While its request is on the way, a template is needed.
    let (order, plan) = (picked(NODE), plan());
    let rent = api.rent(&order, &plan);
    let tidy = async {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        api.tidy(&["00000000000000cc".into()]).await.unwrap();
    };
    tokio::select! {
        _ = rent => panic!("the answer takes five seconds"),
        () = tidy => {}
    }
    assert_eq!(deleted(&server).await, ["/templates/old"]);
    // The program has ended, and the next one looks.
    api.tidy(&["00000000000000cc".into()]).await.unwrap();
    assert!(deleted(&server).await.contains(&format!("/templates/{TEMPLATE}")));
    assert_eq!(deleted(&server).await.len(), 3);
}
