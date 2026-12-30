use super::*;
use crate::testing::{
    BOOT_ID, KEY, LINKS, OF_20_GB, OTHERS, OURS, UNMEASURED, body, first, http, json, moment, name, named, on, order, plan, sent,
};
use icepick_model::{Place, Zone};
use wiremock::{Mock, MockServer, Request, ResponseTemplate, matchers::query_param};

const SEARCH: &str = "/api/v0/bundles/";
const LIST: &str = "/api/v1/instances/";
/// In both recorded lists: $0.756 fixed, $0.742 as a bid.
const BOTH: i64 = 64533847;

fn fixture(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}
/// Answers like the real one of 2026-12-23.
fn search_answer(request: &Request) -> ResponseTemplate {
    let query = body(request);
    let mut answer = match (query["type"].as_str(), &query["gpu_name"]) {
        (Some("bid"), name) if name["neq"].is_null() => fixture(include_str!("../../fixtures/vast_5090_bids.json")),
        (Some("on-demand"), name) if name["neq"].is_null() => fixture(include_str!("../../fixtures/vast_5090.json")),
        (Some("on-demand"), _) => fixture(include_str!("../../fixtures/vast_others.json")),
        _ => json!({"offers": [], "truncated": false}),
    };
    let only = &query["ask_contract_id"]["eq"];
    if !only.is_null() {
        answer["offers"].as_array_mut().unwrap().retain(|o| &o["id"] == only);
    }
    json(200, answer)
}
async fn vast() -> (MockServer, Vast) {
    let server = MockServer::start().await;
    let search = Mock::given(wiremock::matchers::path(SEARCH)).respond_with(search_answer);
    search.mount(&server).await;
    let api = Vast(http(&server, Provider::Vast));
    (server, api)
}
fn picked(reference: &str) -> Order {
    let id = OfferId {
        provider: Provider::Vast,
        reference: reference.into(),
    };
    let mut order = order(id, if reference.ends_with(BID) { 0.7422 } else { 0.7556 });
    order.offer.traffic_per_gb = Usd(15_625);
    order
}
fn ask_path() -> String {
    format!("/api/v0/asks/{BOTH}/")
}
fn instance(id: i64, label: &str) -> Value {
    json!({"id": id, "label": label, "actual_status": "running", "dph_total": 0.7556, "gpu_name": "RTX 5090", "gpu_ram": 32607,
        "public_ipaddr": "203.0.113.8\n", "ports": {"2222/tcp": [{"HostIp": "0.0.0.0", "HostPort": "30222"}]},
        "start_date": 1798010000.5})
}
fn page(instances: &[Value]) -> ResponseTemplate {
    json(200, json!({"success": true, "instances": instances, "next_token": null}))
}

#[tokio::test]
async fn lists_the_card_that_we_run_on_at_both_prices() {
    let (server, api) = vast().await;
    let offers = api.offers().await.unwrap();
    let short: Vec<_> = offers
        .iter()
        .map(|o| {
            (
                o.id.reference.as_str(),
                o.gpu.name.as_str(),
                o.gpu.vram_gb,
                o.place.label.as_str(),
                o.price.to_string(),
            )
        })
        .collect();
    assert_eq!(
        short,
        [
            ("61952344", "RTX 5090", 32, "Pennsylvania, US", "$0.86".to_owned()),
            ("38663224", "RTX 5090", 32, "Ontario, Canada", "$0.62".to_owned()),
            ("62487140", "RTX 5090", 32, "China", "$0.56".to_owned()),
            ("64533847", "RTX 5090", 32, "California, US", "$0.76".to_owned()),
            ("64533847/bid", "RTX 5090", 32, "California, US", "$0.74".to_owned()),
            ("45028228/bid", "RTX 5090", 32, "Alberta, Canada", "$0.28".to_owned()),
        ]
    );
    assert!(offers.iter().all(|o| o.interruptible == o.id.reference.ends_with(BID)));
    assert_eq!(offers[2].place.zone, Some(Zone::Asia));
    // Received traffic is billed on top.
    assert_eq!(
        (
            offers[3].traffic_per_gb,
            offers[3].download_cost(icepick_model::Ai::Qwen).to_string()
        ),
        (Usd(15_625), "$0.61".to_owned())
    );
    assert_eq!((offers[0].net_mbps, offers[0].reliability), (Some(2267), Some(99.269_44)));

    let searches: Vec<Value> = sent(&server, "POST").await.iter().map(body).collect();
    assert_eq!(searches.len(), 2);
    for search in searches {
        // The price must include the disk that we rent.
        assert_eq!(search["allocated_storage"], plan().disk_gb);
        assert_eq!(search["disk_space"]["gte"], plan().disk_gb);
        assert_eq!(search["cuda_max_good"]["gte"], 12.8);
        assert_eq!(search["gpu_ram"]["gte"], 22_500);
        assert!(search.get("gpu_name").is_none(), "no hardcoded RTX 5090 filter");
        assert_eq!(search["inet_down"]["gte"], 200);
        assert_eq!(search["direct_port_count"]["gte"], 2);
        assert_eq!(search["num_gpus"]["eq"], 1);
    }
}

/// The search leaves out the 20 GB cards, the list of our cards everything else.
#[tokio::test]
async fn lists_our_ten_cards_and_no_other() {
    let server = MockServer::start().await;
    let ask = |id: usize, name: &str, gpu_ram: f64| {
        json!({"id": id, "gpu_name": name, "gpu_ram": gpu_ram, "cpu_ram": 65_536.0, "gpu_frac": 1.0, "dph_base": 0.4,
            "dph_total": 0.5, "inet_down": 2000.0, "geolocation": "Texas, US", "reliability2": 0.99})
    };
    let ours = OURS.map(|(_, vast, mib, ..)| (vast, mib));
    let unmeasured = UNMEASURED.map(|(_, vast, mib, ..)| (vast, mib));
    let small = OF_20_GB.map(|(_, vast, mib)| (vast, mib));
    let all = [&small[..], &OTHERS[..], &unmeasured[..], &ours[..], &[("RTX 4090", 23028.0)]].concat();
    let all: Vec<Value> = all.iter().enumerate().map(|(id, (name, mib))| ask(id, name, *mib)).collect();
    // Like the real one: only what has the memory that the search asks for.
    let answer = move |request: &Request| {
        let least = body(request)["gpu_ram"]["gte"].as_f64().unwrap();
        let found: Vec<&Value> = all.iter().filter(|o| o["gpu_ram"].as_f64().unwrap() >= least).collect();
        json(200, json!({"offers": found}))
    };
    let search = Mock::given(wiremock::matchers::path(SEARCH)).respond_with(answer);
    search.mount(&server).await;
    let offers = Vast(http(&server, Provider::Vast)).offers().await.unwrap();
    let got: Vec<_> = offers.iter().map(|o| (o.gpu.name.as_str(), o.gpu.vram_gb)).collect();
    let mut want = OURS.map(|(.., name, gb)| (name, gb)).to_vec();
    want.push(("RTX 4090", 24));
    // Once at the fixed price and once as a bid.
    assert_eq!(got, want.repeat(2));
}

#[test]
fn counts_only_the_memory_that_comes_with_the_card() {
    let memory = |mib: Value, part: Value| {
        let ask = json!({"id": 1, "gpu_name": "RTX 5090", "gpu_ram": 32607, "cpu_ram": mib, "gpu_frac": part,
            "dph_base": 0.4, "dph_total": 0.5});
        Ask::deserialize(ask).unwrap().offer(false).host_ram_gb
    };
    // Rounded to the nearest whole GB so an 8-GPU 128 GB host (~15.7 GiB/GPU) reports 16 GB.
    assert_eq!(memory(json!(49_152), json!(1.0)), Some(48));
    assert_eq!(memory(json!(49_100), json!(1.0)), Some(48));
    assert_eq!(memory(json!(48_500), json!(1.0)), Some(47));
    assert_eq!(memory(json!(128_614), json!(0.125)), Some(16));
    // One of four cards, as a real A40 offer of 27 December 2026.
    assert_eq!(memory(json!(512_984), json!(0.25)), Some(125));
    // Without the part it is a machine with one card.
    for part in [json!(null), json!(0), json!(7)] {
        assert_eq!(memory(json!(65_536), part), Some(64));
    }
    assert_eq!((memory(json!(null), json!(0.5)), memory(json!(-1), json!(0.5))), (None, None));
}

#[tokio::test]
async fn one_strange_offer_does_not_hide_the_others() {
    let server = MockServer::start().await;
    let good = &fixture(include_str!("../../fixtures/vast_5090.json"))["offers"][0];
    let bare = json!({"id": 5, "gpu_name": "RTX 5090", "gpu_ram": 32607, "dph_base": 0.4, "dph_total": 0.5,
        "inet_down": null, "geolocation": null, "reliability2": null});
    on(
        &server,
        "POST",
        SEARCH,
        json(200, json!({"offers": [{"id": 1, "gpu_name": null}, bare, good]})),
    )
    .await;
    let api = Vast(http(&server, Provider::Vast));
    let offers = api.offers().await.unwrap();
    // The same answer to both searches.
    assert_eq!(offers.len(), 4);
    assert_eq!(
        (
            &offers[0].place,
            offers[0].net_mbps,
            offers[0].reliability,
            offers[0].traffic_per_gb
        ),
        (&Place::default(), None, None, Usd::ZERO)
    );
}

#[tokio::test]
async fn rents_exactly_this_machine() {
    let (server, api) = vast().await;
    on(
        &server,
        "PUT",
        &ask_path(),
        json(200, json!({"success": true, "new_contract": 52607650})),
    )
    .await;
    let pod = api.rent(&picked("64533847"), &plan()).await.unwrap();
    assert_eq!(
        (pod.id.as_str(), pod.boot_id.as_str(), pod.running, pod.ssh),
        ("52607650", BOOT_ID, false, None)
    );
    assert_eq!(
        (pod.price.to_string(), pod.gpu_name.as_str()),
        ("$0.76".to_owned(), "RTX 5090")
    );
    let plan = plan();
    assert_eq!(
        body(&sent(&server, "PUT").await[0]),
        json!({
            "client_id": "me",
            "label": name(),
            "image": plan.image,
            "disk": 80,
            "env": {"ICEPICK_IMAGE_LINKS": LINKS, "ICEPICK_CONNECTION_PUBLIC_KEY": "ssh-ed25519 AAAATEST", "ICEPICK_CTX": "65536",
                "-p 2222:2222": "1"},
            "runtype": "args",
            "args": ["bash", "-c", plan.command[0]],
            "cancel_unavail": true,
        })
    );
}

#[tokio::test]
async fn a_bid_names_the_price_of_the_card_alone() {
    let (server, api) = vast().await;
    on(
        &server,
        "PUT",
        &ask_path(),
        json(200, json!({"success": true, "new_contract": 7})),
    )
    .await;
    let pod = api.rent(&picked("64533847/bid"), &plan()).await.unwrap();
    assert_eq!(pod.price.to_string(), "$0.74");
    let price = body(&sent(&server, "PUT").await[0])["price"].as_f64().unwrap();
    assert!((price - 0.72).abs() < 1e-9, "{price}");
}

#[tokio::test]
async fn an_offer_that_left_or_became_dearer_is_gone_before_anything_is_sent() {
    let (server, api) = vast().await;
    let mut cheaper = picked("64533847");
    cheaper.offer.price = Usd::cents(74);
    let mut less_for_traffic = picked("64533847");
    less_for_traffic.offer.traffic_per_gb = Usd(15_000);
    let foreign = picked("vast-4100");
    for order in [picked("999"), cheaper, less_for_traffic, foreign, picked("45028228")] {
        assert_eq!(
            api.rent(&order, &plan()).await,
            Err(Error::Gone),
            "{}",
            order.offer.id.reference
        );
    }
    assert!(sent(&server, "PUT").await.is_empty());
}

#[tokio::test]
async fn a_clear_no_rents_nothing_and_is_not_asked_twice() {
    let no = |status: u16, code: &str, text: &str| json(status, json!({"success": false, "error": code, "msg": text}));
    let gone = "error 404/3603: no_such_ask Instance type by id 64533847 is not available.";
    for (answer, want) in [
        (no(400, "insufficient_credit", "Your account lacks credit"), Error::NoMoney),
        (no(404, "invalid_args", gone), Error::Gone),
        (no(410, "no_such_ask", "error 410/3907: no_such_ask"), Error::Gone),
        (no(400, "invalid_args", "offer no longer available"), Error::Gone),
        (no(200, "no_such_ask", "taken"), Error::Gone),
        (no(400, "invalid_price", "bid too low"), Error::Gone),
        (no(401, "auth_error", "Invalid user key"), Error::Refused),
        (no(403, "auth_error", "This action is not allowed"), Error::Refused),
        (
            no(403, "invalid_args", "Offer 1 is not your own"),
            Error::Other("Vast says: Offer 1 is not your own".into()),
        ),
        (
            no(400, "invalid_args", "bad image"),
            Error::Other("Vast says: bad image".into()),
        ),
        (
            ResponseTemplate::new(429).set_body_string("API requests too frequent"),
            Error::Silent("Vast says: API requests too frequent".into()),
        ),
    ] {
        let (server, api) = vast().await;
        on(&server, "PUT", &ask_path(), answer).await;
        assert_eq!(api.rent(&picked("64533847"), &plan()).await, Err(want));
        assert_eq!(sent(&server, "PUT").await.len(), 1);
        assert!(sent(&server, "GET").await.is_empty());
    }
}

#[tokio::test]
async fn a_lost_answer_finds_the_pod_that_shows_up_later() {
    for lost in [
        ResponseTemplate::new(502),
        ResponseTemplate::new(200).set_body_string("{cut"),
        json(200, json!({"success": true})),
    ] {
        let (server, api) = vast().await;
        on(&server, "PUT", &ask_path(), lost).await;
        first(&server, 2, "GET", LIST, page(&[instance(1, "someone-else")])).await;
        on(
            &server,
            "GET",
            LIST,
            page(&[instance(1, "someone-else"), instance(52607650, &name())]),
        )
        .await;
        assert_eq!(api.rent(&picked("64533847"), &plan()).await.unwrap().id, "52607650");
        assert_eq!(sent(&server, "PUT").await.len(), 1);
    }
}

#[tokio::test]
async fn a_lost_answer_without_a_pod_is_not_called_a_failure() {
    for list in [page(&[]), ResponseTemplate::new(401), json(200, json!({"instances": null}))] {
        let (server, api) = vast().await;
        let echo = format!("upstream failed for {LINKS} with {KEY}");
        on(&server, "PUT", &ask_path(), ResponseTemplate::new(500).set_body_string(echo)).await;
        on(&server, "GET", LIST, list).await;
        let result = api.rent(&picked("64533847"), &plan()).await;
        assert_eq!(
            result,
            Err(Error::MaybeRented(
                "Vast says: upstream failed for [removed] with [removed]".into()
            ))
        );
        assert_eq!(sent(&server, "PUT").await.len(), 1);
        assert_eq!(sent(&server, "GET").await.len(), 5);
    }
}

#[tokio::test]
async fn an_order_that_cannot_be_found_again_is_not_sent() {
    let (server, api) = vast().await;
    let mut unmarked = picked("64533847");
    unmarked.boot_id = "mine".into();
    assert!(matches!(api.rent(&unmarked, &plan()).await, Err(Error::Other(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn lists_only_our_pods_from_all_pages_with_their_address() {
    let (server, api) = vast().await;
    // While a machine starts, most fields are null.
    let fresh = json!({"id": 3, "label": named("00000000000000bb"), "actual_status": null, "dph_total": null, "gpu_name": null,
        "gpu_ram": null, "public_ipaddr": null, "ports": null, "start_date": null});
    let next = Mock::given(query_param("after_token", "page 2")).respond_with(page(&[fresh, instance(4, &name())]));
    next.mount(&server).await;
    let others = [json!({"id": 1, "label": null}), instance(2, "other")];
    on(
        &server,
        "GET",
        LIST,
        json(200, json!({"success": true, "instances": others, "next_token": "page 2"})),
    )
    .await;
    let pods = api.pods().await.unwrap();
    assert_eq!(pods.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), ["3", "4"]);
    assert_eq!((pods[0].running, &pods[0].ssh), (false, &None));
    assert_eq!((pods[1].running, &pods[1].ssh), (true, &Some(("203.0.113.8".into(), 30222))));
    assert_eq!(
        (pods[1].gpu_name.as_str(), pods[1].price.to_string()),
        ("RTX 5090", "$0.76".into())
    );
    assert_eq!(pods[1].created, moment("2026-12-23T07:13:20Z"));
}

#[tokio::test]
async fn a_list_that_is_not_complete_is_an_error() {
    for strange in [
        json!({"instances": [], "next_token": "again"}),
        json!({}),
        json!({"instances": null}),
        json!([]),
    ] {
        let (server, api) = vast().await;
        on(&server, "GET", LIST, json(200, strange.clone())).await;
        assert!(matches!(api.pods().await, Err(Error::Silent(_))), "{strange}");
    }
}

#[tokio::test]
async fn deletes_only_the_pod_with_our_mark() {
    let (server, api) = vast().await;
    on(
        &server,
        "GET",
        LIST,
        page(&[instance(4, &name()), instance(5, "someone-else")]),
    )
    .await;
    on(&server, "DELETE", "/api/v0/instances/4/", json(200, json!({"success": true}))).await;
    api.delete("4", BOOT_ID).await.unwrap();
    assert_eq!(sent(&server, "DELETE").await.len(), 1);
    for (pod, boot) in [("5", BOOT_ID), ("4", "ffffffffffffffff")] {
        assert_eq!(api.delete(pod, boot).await, Err(Error::NotOurs), "{pod} {boot}");
    }
    assert!(matches!(api.delete("4", "").await, Err(Error::Other(_))));
    assert_eq!(sent(&server, "DELETE").await.len(), 1);
    // Already gone, or not in the list yet. The id came from Vast, so the request is sent, and 404 is the answer to the first.
    api.delete("6", BOOT_ID).await.unwrap();
    assert_eq!(sent(&server, "DELETE").await.len(), 2);
}

/// The instance was made a second ago, and the list does not have it yet.
#[tokio::test]
async fn deletes_an_instance_that_is_too_new_for_the_list() {
    let (server, api) = vast().await;
    let id = "52607650";
    on(&server, "GET", LIST, page(&[])).await;
    let path = format!("/api/v0/instances/{id}/");
    on(&server, "DELETE", &path, json(200, json!({"success": true}))).await;
    api.delete(id, BOOT_ID).await.unwrap();
    assert_eq!(sent(&server, "DELETE").await[0].url.path(), path);
}

#[tokio::test]
async fn a_delete_that_vast_refuses_or_does_not_answer_is_not_a_success() {
    for (answer, silent) in [
        (json(200, json!({"success": false, "msg": "busy"})), false),
        (ResponseTemplate::new(503), true),
    ] {
        let (server, api) = vast().await;
        on(&server, "GET", LIST, page(&[instance(4, &name())])).await;
        on(&server, "DELETE", "/api/v0/instances/4/", answer).await;
        let result = api.delete("4", BOOT_ID).await;
        assert_eq!(matches!(result, Err(Error::Silent(_))), silent, "{result:?}");
        assert!(result.is_err());
    }
    // A wrong key can be answered with 404. That does not prove that the pod is gone.
    let (server, api) = vast().await;
    on(&server, "GET", LIST, ResponseTemplate::new(404)).await;
    assert!(api.delete("4", BOOT_ID).await.is_err());
}

#[tokio::test]
async fn reads_the_balance_without_the_debts() {
    for (user, cents) in [
        (json!({"credit": 19.22, "balance": 0}), 1922),
        (json!({"credit": 5.0, "balance": -1.5}), 350),
        (json!({"credit": 5.0, "balance": 3.0}), 500),
        (json!({"credit": 5.0, "balance": null}), 500),
    ] {
        let (server, api) = vast().await;
        on(&server, "GET", "/api/v0/users/current/", json(200, user)).await;
        assert_eq!(api.balance().await.unwrap(), Usd::cents(cents));
    }
}
