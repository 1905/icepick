use super::*;
use serde_json::{Value, json};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::path};

fn answer(status: u16) -> ResponseTemplate {
    ResponseTemplate::new(status)
}
/// The settings of our real image, shortened.
pub fn config() -> Value {
    json!({
        "config": {
            "User": "root", "WorkingDir": "/app", "Entrypoint": ["/icepick/start"],
            "Env": ["PATH=/usr/bin:/bin", "NVIDIA_VISIBLE_DEVICES=all", "NVIDIA_REQUIRE_CUDA=cuda>=12.8"],
        },
        "rootfs": {"diff_ids": [BASE_LAYER, "sha256:one", "sha256:two"]},
    })
}
fn manifest(config: &str) -> String {
    let blob = |text: &str, size: usize| {
        let digest = format!("sha256:{}", sha256(text.as_bytes()));
        json!({"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip", "digest": digest, "size": size})
    };
    let layers = [blob("ubuntu", 6), blob("engine", 340_554_742), blob("agent", 7)];
    json!({"schemaVersion": 2, "config": blob(config, config.len()), "layers": layers}).to_string()
}
/// What the program would have as the checksum of this engine.
pub fn engine(config: &str) -> String {
    format!("sha256:{}", sha256(manifest(config).as_bytes()))
}
async fn put(server: &MockServer, hash: &str, answer: ResponseTemplate) {
    Mock::given(path(format!("/{hash}"))).respond_with(answer).mount(server).await;
}
/// A server with one engine. Only the machine loads the layers, so asking for one here is an error.
pub async fn shelf(config: &str) -> MockServer {
    let server = MockServer::start().await;
    for text in [&manifest(config), config] {
        put(&server, &sha256(text.as_bytes()), answer(200).set_body_string(text)).await;
    }
    server
}
async fn boot(server: &str, engine: &str) -> Result<Boot> {
    Shelf(server.into()).boot(engine).await
}
/// The error of a start that must fail. The window says beside it that nothing is rented.
async fn refused(server: &str, engine: &str) -> Error {
    let error = boot(server, engine).await.err().expect("a refusal");
    assert!(!error.to_string().contains("rented"), "{error}");
    error
}

/// The other side learns nothing but the name of the program.
async fn says_only_its_name(server: &MockServer) {
    for request in server.received_requests().await.unwrap() {
        assert_eq!(request.headers["user-agent"], "icepick");
        let known = ["accept", "accept-encoding", "host", "user-agent"];
        assert!(request.headers.keys().all(|name| known.contains(&name.as_str())));
    }
}
/// Like Hugging Face: an answer that sends the program on, with a text of its own.
fn elsewhere(status: u16, to: &str) -> ResponseTemplate {
    answer(status).insert_header("Location", to).set_body_string("x".repeat(386))
}

#[tokio::test]
async fn links_hold_the_layers_after_ubuntu_and_the_settings() {
    let config = config().to_string();
    let server = shelf(&config).await;
    let layer = |text: &str, size: usize| {
        let hash = sha256(text.as_bytes());
        format!("layer {hash} {size} {}/{hash}\n", server.uri())
    };
    let settings = "env PATH=/usr/bin:/bin\nenv NVIDIA_VISIBLE_DEVICES=all\nenv NVIDIA_REQUIRE_CUDA=cuda>=12.8\ndir /app\nrun /icepick/start\n";
    let made = boot(&server.uri(), &format!(" {}\n", engine(&config))).await.unwrap();
    assert_eq!(made.text, layer("engine", 340_554_742) + &layer("agent", 7) + settings);
    // Lium refuses the value with `>`.
    assert_eq!(made.gpu_env, [("NVIDIA_VISIBLE_DEVICES".to_owned(), "all".to_owned())]);
    says_only_its_name(&server).await;
    // Another Ubuntu: the machine loads every layer.
    let other = config.replace(BASE_LAYER, "sha256:other");
    let made = boot(&shelf(&other).await.uri(), &engine(&other)).await.unwrap();
    assert_eq!(made.text.matches("layer ").count(), 3);
}
#[tokio::test]
async fn no_internet_and_trouble_at_the_server_are_told_apart() {
    let config = config().to_string();
    let offline = refused("http://127.0.0.1:1", &engine(&config)).await;
    assert!(
        matches!(&offline, Error::Silent(why) if why.contains("Check the internet")),
        "{offline}"
    );
    assert!(offline.to_string().contains("Hugging Face cannot be reached"), "{offline}");
    for status in [429, 503] {
        let busy = MockServer::start().await;
        put(&busy, &engine(&config)[7..], answer(status)).await;
        let error = refused(&busy.uri(), &engine(&config)).await;
        assert!(
            matches!(&error, Error::Silent(why) if why.contains(&status.to_string())),
            "{error}"
        );
    }
    let server = shelf(&config).await;
    let unknown = refused(&server.uri(), &format!("sha256:{}", "a".repeat(64))).await;
    assert!(unknown.to_string().contains("does not have this engine"), "{unknown}");
    let asked = server.received_requests().await.unwrap().len();
    for engine in ["", "ghcr.io/1905/icepick:1", "sha256:ab", "sha256:../../x"] {
        let error = refused(&server.uri(), engine).await.to_string();
        assert!(error.contains("must look like"), "{engine}: {error}");
    }
    assert_eq!(server.received_requests().await.unwrap().len(), asked);
}
#[tokio::test]
async fn an_engine_that_lies_elsewhere_is_found() {
    let config = config().to_string();
    let store = shelf(&config).await;
    let (list, settings) = (&engine(&config)[7..], &sha256(config.as_bytes()));
    for (first, second) in [(307, 302), (302, 307)] {
        let server = MockServer::start().await;
        // One on the same server and without its name, one to another server.
        put(&server, list, elsewhere(first, &format!("/cache/{list}?etag=%22a%22"))).await;
        put(
            &server,
            &format!("cache/{list}"),
            elsewhere(second, &format!("{}/{list}", store.uri())),
        )
        .await;
        put(&server, settings, elsewhere(second, &format!("{}/{settings}", store.uri()))).await;
        let made = boot(&server.uri(), &engine(&config)).await.unwrap();
        // The machine asks at the first address too: the others are only good for a short time.
        assert_eq!(made.text.matches(&format!(" {}/", server.uri())).count(), 2, "{}", made.text);
        assert!(!made.text.contains(&store.uri()), "{}", made.text);
        says_only_its_name(&server).await;
    }
    assert_eq!(store.received_requests().await.unwrap().len(), 4);
    says_only_its_name(&store).await;
}
#[tokio::test]
async fn a_way_that_is_too_long_ends() {
    let config = config().to_string();
    let list = &engine(&config)[7..];
    for (hops, arrives) in [(5, true), (6, false)] {
        let server = shelf(&config).await;
        let way = |hop: usize| format!("way/{hop}");
        for hop in 1..hops {
            put(&server, &way(hop), elsewhere(302, &format!("/way/{}", hop + 1))).await;
        }
        put(&server, &way(hops), elsewhere(307, &format!("/{list}"))).await;
        let made = Shelf(format!("{}/way/1?", server.uri())).boot(&engine(&config)).await;
        // The list arrives or not. The settings then take the same way and end at the list, which is not what they should be.
        let error = made.err().unwrap().to_string();
        let want = if arrives { "wrong checksum" } else { "in circles" };
        assert!(error.contains(want), "{hops}: {error}");
    }
    let server = MockServer::start().await;
    put(&server, list, elsewhere(307, &format!("/{list}"))).await;
    let error = refused(&server.uri(), &engine(&config)).await;
    assert!(matches!(&error, Error::Other(why) if why.contains("in circles")), "{error}");
    assert_eq!(server.received_requests().await.unwrap().len(), 1 + MAX_REDIRECTS);
}
#[tokio::test]
async fn an_encrypted_way_stays_encrypted() {
    let store = MockServer::start().await;
    put(&store, "part", answer(200)).await;
    let server = MockServer::start().await;
    put(&server, "open", elsewhere(302, &format!("{}/part", store.uri()))).await;
    let ask = async |shelf: Shelf| shelf.web().unwrap().get(format!("{}/open", server.uri())).send().await;
    // The address that counts is the one of the shelf, so this needs no certificate.
    let error = ask(Shelf(CORE.into())).await.unwrap_err();
    assert!(error.is_redirect(), "{error:?}");
    assert!(store.received_requests().await.unwrap().is_empty());
    assert_eq!(ask(Shelf(server.uri())).await.unwrap().status(), StatusCode::OK);
}
/// What the start script cannot reproduce must fail before a GPU is rented.
#[tokio::test]
async fn an_engine_that_the_machine_cannot_load_is_refused() {
    for (key, value, want) in [
        ("User", json!("app"), "as root"),
        ("Entrypoint", Value::Null, "no start command"),
        ("Entrypoint", json!(["/legacy/start"]), "older Icepick version"),
        ("Env", json!(["A=b\nrun /bin/sh"]), "passed on"),
        ("Env", json!(["A B=c"]), "passed on"),
        ("WorkingDir", json!("/a\nb"), "passed on"),
    ] {
        let mut odd = config();
        odd["config"][key] = value;
        let odd = odd.to_string();
        let error = refused(&shelf(&odd).await.uri(), &engine(&odd)).await.to_string();
        assert!(error.contains(want), "{key}: {error}");
    }
    // Other content than the checksum says: the list, and the settings.
    let config = config().to_string();
    for swapped in [&engine(&config)[7..], &sha256(config.as_bytes())] {
        let server = MockServer::start().await;
        put(&server, swapped, answer(200).set_body_string("{}")).await;
        put(&server, &engine(&config)[7..], answer(200).set_body_string(manifest(&config))).await;
        let error = refused(&server.uri(), &engine(&config)).await.to_string();
        assert!(error.contains("wrong checksum"), "{error}");
    }
    // The same behind a redirect.
    let (store, server) = (MockServer::start().await, MockServer::start().await);
    let list = &engine(&config)[7..];
    put(&store, list, answer(200).set_body_string(manifest(&config) + " ")).await;
    put(&server, list, elsewhere(307, &format!("{}/{list}", store.uri()))).await;
    let error = refused(&server.uri(), &engine(&config)).await.to_string();
    assert!(error.contains("wrong checksum"), "{error}");
    // A layer without gzip, and one whose name is no checksum.
    for (old, new) in [("tar+gzip", "tar"), ("\"digest\":\"sha256:", "\"digest\":\"sha256:../")] {
        let plain = manifest(&config).replace(old, new);
        // Only the layers are odd, or the start would end at the settings.
        let mut odd: Value = serde_json::from_str(&plain).unwrap();
        odd["config"] = serde_json::from_str::<Value>(&manifest(&config)).unwrap()["config"].clone();
        let odd = odd.to_string();
        let server = shelf(&config).await;
        put(&server, &sha256(odd.as_bytes()), answer(200).set_body_string(&odd)).await;
        let error = refused(&server.uri(), &format!("sha256:{}", sha256(odd.as_bytes())))
            .await
            .to_string();
        assert!(error.contains("gzip or has no checksum"), "{error}");
    }
}
#[test]
fn the_engine_of_this_version_is_pinned() {
    assert_eq!(
        DEFAULT,
        "sha256:418e004b35a83be00ff3be455c775d6a299086b70af32562e4bcfe38b7c2291d"
    );
    assert_eq!(
        DEFAULT_AMPERE_ADA,
        "sha256:f791db4ed3c90c81d1ff0a3264a7ddd6b4812d726ee1c99e1fedfc9b15890eff"
    );
    for prior in PRIOR_DEFAULTS {
        assert_eq!(resolve_with(GpuArch::BlackwellSm120, Some(prior), |_| None), DEFAULT);
        assert_eq!(resolve_with(GpuArch::AmpereSm86, Some(prior), |_| None), DEFAULT_AMPERE_ADA);
        assert_eq!(resolve_with(GpuArch::AdaSm89, Some(prior), |_| None), DEFAULT_AMPERE_ADA);
    }
    assert!(hash(DEFAULT).is_some());
    assert!(hash(DEFAULT_AMPERE_ADA).is_some());
    assert_ne!(DEFAULT_AMPERE_ADA, DEFAULT);
    assert_eq!(Shelf::default().0, "https://huggingface.co/the1905/icepick-core/resolve/main");

    // Compile-time arch defaults and whitespace env handling.
    assert_eq!(image_for_arch_with(GpuArch::BlackwellSm120, |_| None), DEFAULT);
    assert_eq!(image_for_arch_with(GpuArch::BlackwellSm120, |_| Some("   ".into())), DEFAULT);
    for arch in [GpuArch::AmpereSm86, GpuArch::AdaSm89] {
        assert_eq!(image_for_arch_with(arch, |_| None), DEFAULT_AMPERE_ADA);
        assert_eq!(image_for_arch_with(arch, |_| Some("   ".into())), DEFAULT_AMPERE_ADA);
    }

    let sm120_env = format!("sha256:{}", "a".repeat(64));
    let ampere_ada_env = format!("sha256:{}", "b".repeat(64));
    let custom_setting = format!("sha256:{}", "c".repeat(64));

    // Arch-scoped env vars affect only their matching architecture.
    let only_sm120 = |name: &str| (name == "ICEPICK_IMAGE_SM120").then(|| format!(" {sm120_env} "));
    let only_ampere_ada = |name: &str| (name == "ICEPICK_IMAGE_AMPERE_ADA").then(|| format!(" {ampere_ada_env} "));
    assert_eq!(image_for_arch_with(GpuArch::BlackwellSm120, only_sm120), sm120_env);
    assert_eq!(image_for_arch_with(GpuArch::AmpereSm86, only_sm120), DEFAULT_AMPERE_ADA);
    assert_eq!(image_for_arch_with(GpuArch::AdaSm89, only_sm120), DEFAULT_AMPERE_ADA);

    assert_eq!(image_for_arch_with(GpuArch::BlackwellSm120, only_ampere_ada), DEFAULT);
    assert_eq!(image_for_arch_with(GpuArch::AmpereSm86, only_ampere_ada), ampere_ada_env);
    assert_eq!(image_for_arch_with(GpuArch::AdaSm89, only_ampere_ada), ampere_ada_env);

    // Precedence: arch-scoped env override > settings.image > arch default.
    assert_eq!(
        resolve_with(GpuArch::BlackwellSm120, Some(&custom_setting), only_sm120),
        sm120_env
    );
    assert_eq!(
        resolve_with(GpuArch::AmpereSm86, Some(&custom_setting), only_ampere_ada),
        ampere_ada_env
    );
    assert_eq!(
        resolve_with(GpuArch::AdaSm89, Some(&custom_setting), only_ampere_ada),
        ampere_ada_env
    );

    // Explicit custom settings.image applies when no matching arch env is set.
    for arch in [GpuArch::BlackwellSm120, GpuArch::AmpereSm86, GpuArch::AdaSm89] {
        assert_eq!(
            resolve_with(arch, Some(&format!(" {custom_setting} ")), |_| None),
            custom_setting,
            "{arch:?}"
        );
        assert_eq!(resolve_with(arch, Some("   "), |_| None), default_for_arch(arch), "{arch:?}");
    }

    // Stale Blackwell DEFAULT in settings.image must NOT force a Blackwell image onto Ampere/Ada,
    // and DEFAULT_AMPERE_ADA in settings.image must NOT force an Ampere/Ada image onto Blackwell.
    for arch in [GpuArch::AmpereSm86, GpuArch::AdaSm89] {
        assert_eq!(resolve_with(arch, Some(DEFAULT), |_| None), DEFAULT_AMPERE_ADA, "{arch:?}");
    }
    assert_eq!(
        resolve_with(GpuArch::BlackwellSm120, Some(DEFAULT_AMPERE_ADA), |_| None),
        DEFAULT
    );
}
