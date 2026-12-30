use super::*;
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use icepick_model::{Ai, Provider, Step, Usd, settings::ProviderSettings};
use machine::{BOOT, Mode, OUR_KEY, World};
use std::{
    sync::atomic::{AtomicU16, Ordering},
    time::Duration,
};
use tempfile::TempDir;
use tokio::time::{sleep, timeout};

mod machine;

fn order(provider: Provider) -> Order {
    let mut offer = icepick_fakes::scenes::offer();
    offer.id.provider = provider;
    offer.place.label = "Türkiye; $(x)".into();
    let ends = icepick_fakes::now() + chrono::TimeDelta::hours(12);
    Order {
        offer,
        ai: Ai::Qwen,
        boot_id: BOOT.into(),
        settings: ProviderSettings::default(),
        ends,
    }
}
struct Plans {
    launcher: SshLauncher,
    home: TempDir,
    server: wiremock::MockServer,
}
async fn plans() -> Plans {
    let home = tempfile::tempdir().unwrap();
    let server = image::tests::shelf(&image::tests::config().to_string()).await;
    let mut launcher = SshLauncher::new(home.path().join("lines"));
    launcher.engine = image::Shelf(server.uri());
    Plans { launcher, home, server }
}
/// Below the ports that the system gives to others, and never the same one twice in this process.
fn free_port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let first = (std::process::id() % 600) as u16 * 20;
    let mut ports = std::iter::repeat_with(|| 18_000 + (first + NEXT.fetch_add(1, Ordering::Relaxed)) % 12_000);
    ports
        .find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok())
        .unwrap()
}
fn settings() -> Settings {
    let port = free_port();
    Settings {
        port,
        image: Some(image::tests::engine(&image::tests::config().to_string())),
        idle_minutes: 30,
        ..Settings::default()
    }
}
fn value<'a>(plan: &'a Plan, name: &str) -> Option<&'a str> {
    plan.env.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
}

#[tokio::test]
async fn a_plan_has_all_that_the_machine_needs() {
    let plans = plans().await;
    let plan = plans
        .launcher
        .plan(&order(Provider::Vast), &settings(), &Secret::new(OUR_KEY))
        .await
        .unwrap();
    assert_eq!(
        (plan.image.as_str(), &plan.ports[..], plan.disk_gb),
        (image::BASE, &[2222][..], 80)
    );
    assert_eq!(plan.entrypoint, ["bash", "-c"]);
    assert_eq!(
        plan.command,
        ["printenv ICEPICK_IMAGE_BOOT | base64 -d > /icepick-start.sh && exec bash /icepick-start.sh"]
    );
    let names: Vec<_> = plan.env.iter().map(|(n, _)| n.trim_start_matches("ICEPICK_")).collect();
    assert_eq!(
        names.join(" "),
        "PROVIDER BOOT_ID EXPIRES_AT BOOT_TIMEOUT IDLE_MIN API_KEY MODEL CTX DL_CONNS MIN_MBPS CONNECTION \
         CONNECTION_PUBLIC_KEY CONNECTION_HOST_KEY IMAGE_BOOT IMAGE_LINKS NVIDIA_VISIBLE_DEVICES"
    );
    for (name, want) in [
        ("ICEPICK_PROVIDER", "vast"),
        ("ICEPICK_BOOT_ID", BOOT),
        ("ICEPICK_EXPIRES_AT", "2026-12-24T02:32:10Z"),
        // The app is first, the machine follows.
        ("ICEPICK_IDLE_MIN", "32"),
        ("ICEPICK_API_KEY", OUR_KEY),
        ("ICEPICK_MODEL", "qwen4-q4"),
        ("ICEPICK_CTX", "65536"),
    ] {
        assert_eq!(value(&plan, name), Some(want), "{name}");
    }
    assert_eq!(value(&plan, "ICEPICK_MODEL_BASE_URL"), None);
    assert_eq!(value(&plan, "ICEPICK_VPN"), None, "VPN is strictly off by default");
    // Lium refuses shell characters.
    let plain = |v: &str| v.bytes().all(|b| b.is_ascii_alphanumeric() || b" ,.:/+=_-".contains(&b));
    assert!(plan.env.iter().all(|(_, v)| plain(v)));
}
#[tokio::test]
async fn vpn_env_and_port_checks_in_plan() {
    let base = plans().await;
    // When VPN is OFF, a busy vpn_port must NOT fail plan, and ICEPICK_VPN must be omitted.
    let taken_vpn = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let off = Settings {
        vpn: false,
        vpn_port: taken_vpn.local_addr().unwrap().port(),
        ..settings()
    };
    let plan = base
        .launcher
        .plan(&order(Provider::Lium), &off, &Secret::new(OUR_KEY))
        .await
        .unwrap();
    assert_eq!(value(&plan, "ICEPICK_VPN"), None);

    // When VPN is ON and vpn_port is busy, plan fails BEFORE hitting engine shelf.
    let busy = plans().await;
    let on_busy = Settings {
        vpn: true,
        ..off.clone()
    };
    let error = busy
        .launcher
        .plan(&order(Provider::Lium), &on_busy, &Secret::new(OUR_KEY))
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains(&on_busy.vpn_port.to_string()) && error.contains("used by another program"),
        "{error}"
    );
    assert!(busy.server.received_requests().await.unwrap().is_empty());
    drop(taken_vpn);

    // When VPN is ON and vpn_port == port, plan rejects the collision BEFORE hitting engine shelf.
    let collision = plans().await;
    let mut same = settings();
    same.vpn = true;
    same.vpn_port = same.port;
    let error = collision
        .launcher
        .plan(&order(Provider::Lium), &same, &Secret::new(OUR_KEY))
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("cannot be the same"), "{error}");
    assert!(collision.server.received_requests().await.unwrap().is_empty());

    // When VPN is ON with a free distinct port, plan succeeds and sets ICEPICK_VPN=1.
    let mut on = settings();
    on.vpn = true;
    on.vpn_port = free_port();
    let plan = base
        .launcher
        .plan(&order(Provider::Lium), &on, &Secret::new(OUR_KEY))
        .await
        .unwrap();
    assert_eq!(value(&plan, "ICEPICK_VPN"), Some("1"));
}
/// The machine gets the same words for both models. Everything that differs is in its image.
#[tokio::test]
async fn the_model_of_the_settings_reaches_the_machine() {
    let plans = plans().await;
    let mut all = vec![];
    for ai in Ai::ALL {
        let settings = settings().with_ai(ai);
        let plan = plans
            .launcher
            .plan(&order(Provider::Lium), &settings, &Secret::new(OUR_KEY))
            .await;
        let plan = plan.unwrap();
        assert_eq!(value(&plan, "ICEPICK_MODEL"), Some(ai.id()));
        assert_eq!(value(&plan, "ICEPICK_CTX"), Some(settings.context.to_string().as_str()));
        let names: Vec<_> = plan.env.iter().map(|(n, _)| n.clone()).collect();
        all.push((names, plan.image, plan.command, plan.disk_gb));
    }
    assert_eq!(all[0], all[1]);
}
#[tokio::test]
async fn plan_resolves_catalog_id_and_clamps_context_per_gpu() {
    let plans = plans().await;
    let order_for = |name: &str, vram_gb: u32, ai: Ai| {
        let mut ord = order(Provider::Lium);
        ord.ai = ai;
        ord.offer.gpu = icepick_model::Gpu {
            name: name.into(),
            vram_gb,
            vram_mib: None,
        };
        ord
    };

    // 24 GB RTX PRO 4000: Qwen uses qwen4-q3 clamped to 65,536; Muse uses muse-q4 clamped to 131,072.
    let qwen_131k = Settings {
        context: 131_072,
        ..settings()
    };
    let plan = plans
        .launcher
        .plan(&order_for("RTX PRO 4000", 24, Ai::Qwen), &qwen_131k, &Secret::new(OUR_KEY))
        .await
        .unwrap();
    assert_eq!(value(&plan, "ICEPICK_MODEL"), Some("qwen4-q3"));
    assert_eq!(value(&plan, "ICEPICK_CTX"), Some("65536"));

    let muse_262k = Settings {
        context: 262_144,
        ..settings().with_ai(Ai::Muse)
    };
    let plan = plans
        .launcher
        .plan(&order_for("RTX PRO 4000", 24, Ai::Muse), &muse_262k, &Secret::new(OUR_KEY))
        .await
        .unwrap();
    assert_eq!(value(&plan, "ICEPICK_MODEL"), Some("muse-q4"));
    assert_eq!(value(&plan, "ICEPICK_CTX"), Some("131072"));

    // 32 GB+ Blackwell cards keep full context and qwen4-q4 / muse-q4.
    for (name, vram) in [
        ("RTX PRO 4500", 32),
        ("RTX PRO 5000", 48),
        ("RTX PRO 5000 72 GB", 72),
        ("RTX 5090", 32),
    ] {
        let qplan = plans
            .launcher
            .plan(&order_for(name, vram, Ai::Qwen), &qwen_131k, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        assert_eq!(value(&qplan, "ICEPICK_MODEL"), Some("qwen4-q4"), "{name}");
        assert_eq!(value(&qplan, "ICEPICK_CTX"), Some("131072"), "{name}");

        let mplan = plans
            .launcher
            .plan(&order_for(name, vram, Ai::Muse), &muse_262k, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        assert_eq!(value(&mplan, "ICEPICK_MODEL"), Some("muse-q4"), "{name}");
        assert_eq!(value(&mplan, "ICEPICK_CTX"), Some("262144"), "{name}");
    }

    // Wave 2 (24 GB Ampere/Ada): qwen4-q3 clamped to 65,536; muse-int4 clamped to 131,072.
    for (name, vram) in [("RTX 3090", 24), ("RTX A5000", 24), ("RTX 3090 Ti", 24), ("RTX 4090", 24)] {
        let qplan = plans
            .launcher
            .plan(&order_for(name, vram, Ai::Qwen), &qwen_131k, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        assert_eq!(value(&qplan, "ICEPICK_MODEL"), Some("qwen4-q3"), "{name}");
        assert_eq!(value(&qplan, "ICEPICK_CTX"), Some("65536"), "{name}");

        let mplan = plans
            .launcher
            .plan(&order_for(name, vram, Ai::Muse), &muse_262k, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        assert_eq!(value(&mplan, "ICEPICK_MODEL"), Some("muse-int4"), "{name}");
        assert_eq!(value(&mplan, "ICEPICK_CTX"), Some("131072"), "{name}");
    }

    // Wave 2 (48 GB Ampere): qwen4-q4 up to 131,072; muse-int4 up to 262,144.
    for (name, vram) in [("RTX A6000", 48), ("A40", 48)] {
        let qplan = plans
            .launcher
            .plan(&order_for(name, vram, Ai::Qwen), &qwen_131k, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        assert_eq!(value(&qplan, "ICEPICK_MODEL"), Some("qwen4-q4"), "{name}");
        assert_eq!(value(&qplan, "ICEPICK_CTX"), Some("131072"), "{name}");

        let mplan = plans
            .launcher
            .plan(&order_for(name, vram, Ai::Muse), &muse_262k, &Secret::new(OUR_KEY))
            .await
            .unwrap();
        assert_eq!(value(&mplan, "ICEPICK_MODEL"), Some("muse-int4"), "{name}");
        assert_eq!(value(&mplan, "ICEPICK_CTX"), Some("262144"), "{name}");
    }

    // Explicit model override takes precedence while still clamping context.
    let pro4000 = icepick_model::Gpu {
        name: "RTX PRO 4000".into(),
        vram_gb: 24,
        vram_mib: None,
    };
    assert_eq!(
        boot::resolve_model_and_ctx(Ai::Qwen, &pro4000, 131_072, Some("custom-model")).unwrap(),
        ("custom-model".into(), 65_536)
    );

    // Unsupported GPUs (including dropped 20 GB cards) are rejected before contacting the image shelf.
    let reject = self::plans().await;
    for (name, vram) in [
        ("RTX 4090 48 GB", 48),
        ("RTX 4090D", 24),
        ("L40S", 48),
        ("RTX PRO 6000 MIG 1g.24gb", 24),
        ("RTX A4500", 20),
        ("RTX 4000 Ada", 20),
    ] {
        let err = reject
            .launcher
            .plan(&order_for(name, vram, Ai::Qwen), &qwen_131k, &Secret::new(OUR_KEY))
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("not supported"), "{name}: {err}");
    }
    assert!(reject.server.received_requests().await.unwrap().is_empty());
}
#[tokio::test]
async fn a_plan_never_has_our_private_key() {
    let plans = plans().await;
    let plan = plans
        .launcher
        .plan(&order(Provider::RunPod), &settings(), &Secret::new(OUR_KEY))
        .await
        .unwrap();
    let mut all = String::new();
    for (name, value) in &plan.env {
        let open = BASE64
            .decode(value)
            .map(|v| String::from_utf8_lossy(&v).into_owned())
            .unwrap_or_default();
        all += &format!("{name}={value}\n{open}\n");
    }
    assert!(all.contains(&format!("{}/", plans.server.uri())), "the parts of the engine");
    let private = std::fs::read_to_string(plans.home.path().join("lines").join(BOOT).join(keys::CLIENT)).unwrap();
    assert!(!all.contains(private.lines().nth(3).unwrap()));
    // Each plan has new keys.
    let next = plans
        .launcher
        .plan(&order(Provider::RunPod), &settings(), &Secret::new(OUR_KEY))
        .await
        .unwrap();
    assert_ne!(
        value(&next, "ICEPICK_CONNECTION_HOST_KEY"),
        value(&plan, "ICEPICK_CONNECTION_HOST_KEY")
    );
}
#[tokio::test]
async fn a_plan_fails_before_it_leaves_anything_behind() {
    let away = plans().await;
    away.server.reset().await;
    let plan = away
        .launcher
        .plan(&order(Provider::Lium), &settings(), &Secret::new(OUR_KEY))
        .await;
    let error = plan.err().unwrap().to_string();
    assert!(error.contains("does not have this engine"), "{error}");
    assert!(!away.home.path().join("lines").exists());

    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let settings = Settings {
        port: taken.local_addr().unwrap().port(),
        ..settings()
    };
    let busy = plans().await;
    let error = busy
        .launcher
        .plan(&order(Provider::Lium), &settings, &Secret::new(OUR_KEY))
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains(&settings.port.to_string()) && error.contains("used by another program"),
        "{error}"
    );
    assert!(busy.server.received_requests().await.unwrap().is_empty());
}

/// The text of the model through the port of this computer.
async fn ask(port: u16) -> Result<String, reqwest::Error> {
    let web = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    web.get(format!("http://127.0.0.1:{port}/v1/models"))
        .send()
        .await?
        .text()
        .await
}
async fn connect(world: &World) -> Result<Box<dyn Line>> {
    timeout(
        Duration::from_secs(30),
        world.launcher().connect(&world.pod(), &world.settings),
    )
    .await
    .expect("an answer in time")
}
async fn until(what: &str, mut done: impl AsyncFnMut() -> bool) {
    for _ in 0..200 {
        if done().await {
            return;
        }
        sleep(Duration::from_millis(100)).await;
    }
    panic!("not after 20 s: {what}");
}

#[tokio::test]
async fn the_line_carries_model_report_and_log_until_it_is_closed() {
    let Some(world) = World::new().await else { return };
    let line = connect(&world).await.unwrap();
    assert_eq!(ask(world.settings.port).await.unwrap(), "the model");
    let report = line.report().await.unwrap();
    assert_eq!(
        (report.boot_id.as_str(), report.step, report.sample.writing, report.vpn),
        (BOOT, Step::Ready, 412.5, false)
    );
    // VPN is off by default, so ssh must not bind vpn_port.
    assert!(std::net::TcpListener::bind(("127.0.0.1", world.settings.vpn_port)).is_ok());
    assert_eq!(line.log_tail(2).await.unwrap(), ["two with …", "three"]);
    assert!(line.alive().await);
    assert_eq!(world.ssh(), 1);
    line.close().await;
    line.close().await;
    assert_eq!(world.ssh(), 0);
    assert!(!line.alive().await && line.report().await.is_err());
    assert!(std::net::TcpListener::bind(("127.0.0.1", world.settings.port)).is_ok());
    assert!(!world.keys().exists());
}
#[tokio::test]
async fn vpn_tunnel_forwards_when_enabled_and_frees_on_close() {
    let Some(world) = World::with_vpn().await else { return };
    // A busy vpn_port fails cleanly before ssh connects.
    let taken = std::net::TcpListener::bind(("127.0.0.1", world.settings.vpn_port)).unwrap();
    let error = connect(&world).await.err().unwrap().to_string();
    assert!(
        error.starts_with(&format!(
            "Port {} of this computer is used by another program",
            world.settings.vpn_port
        )),
        "{error}"
    );
    drop(taken);

    let line = connect(&world).await.unwrap();
    let report = line.report().await.unwrap();
    assert!(report.vpn, "pod /api/status reports vpn active");
    assert_eq!(ask(world.settings.port).await.unwrap(), "the model");

    let web = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    let body = web
        .get(format!("http://127.0.0.1:{}/vpn-check", world.settings.vpn_port))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(body, "vpn exit ok");

    line.close().await;
    assert_eq!(world.ssh(), 0);
    assert!(std::net::TcpListener::bind(("127.0.0.1", world.settings.vpn_port)).is_ok());
}
#[tokio::test]
async fn it_waits_while_the_image_loads() {
    let Some(world) = World::new().await else { return };
    world.cable(Mode::Closed);
    let opening = connect(&world);
    tokio::pin!(opening);
    assert!(timeout(Duration::from_secs(2), &mut opening).await.is_err());
    // No `ssh` runs before there is a server to talk to.
    assert_eq!(world.ssh(), 0);
    world.cable(Mode::Through);
    assert!(opening.await.unwrap().alive().await);
}
#[tokio::test]
async fn it_gives_up_when_waiting_cannot_help() {
    let Some(world) = World::new().await else { return };
    world.cable(Mode::Says(
        "icepick-image-failed 0123456789abcdef not enough disk space: 12 MB free\r\n",
    ));
    let error = connect(&world).await.err().unwrap().to_string();
    assert_eq!(
        error,
        "The machine could not load our program: not enough disk space: 12 MB free"
    );
    // The same words about another start mean nothing.
    world.cable(Mode::Says("icepick-image-failed ffffffffffffffff disk full\r\n"));
    let opening = world.launcher();
    let (pod, settings) = (world.pod(), &world.settings);
    assert!(
        timeout(Duration::from_secs(2), opening.connect(&pod, settings))
            .await
            .is_err()
    );
    // No address, no keys.
    let nowhere = Pod {
        ssh: None,
        ..world.pod()
    };
    assert!(matches!(
        opening.connect(&nowhere, settings).await.err(),
        Some(Error::Silent(_))
    ));
    let unknown = Pod {
        boot_id: "ffffffffffffffff".into(),
        ..world.pod()
    };
    let error = opening.connect(&unknown, settings).await.err().unwrap().to_string();
    assert!(error.contains("not on this computer any more"), "{error}");
}
#[tokio::test]
async fn another_machine_at_the_address_is_refused() {
    let Some(world) = World::with(|dir| machine::new_key(dir, "host")).await else {
        return;
    };
    let error = connect(&world).await.err().unwrap().to_string();
    assert!(error.contains("Another machine answers"), "{error}");
    assert_eq!(world.ssh(), 0);
}
#[tokio::test]
async fn a_machine_that_does_not_know_us_is_refused() {
    let Some(world) = World::with(|dir| std::fs::write(dir.join("authorized_keys"), "").unwrap()).await else {
        return;
    };
    let error = connect(&world).await.err().unwrap().to_string();
    assert!(error.contains("does not accept our key"), "{error}");
}
#[tokio::test]
async fn a_port_in_use_is_said_in_plain_words() {
    let Some(world) = World::new().await else { return };
    let port = world.settings.port;
    let taken = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
    let error = connect(&world).await.err().unwrap().to_string();
    assert!(
        error.starts_with(&format!("Port {port} of this computer is used by another program")),
        "{error}"
    );
    drop(taken);
    assert!(connect(&world).await.unwrap().alive().await);
}
#[tokio::test]
async fn it_comes_back_after_a_break() {
    let Some(world) = World::new().await else { return };
    let line = connect(&world).await.unwrap();
    // Closed: the machine hangs up. Frozen: nothing arrives any more and nobody says so, as after the sleep of a laptop.
    for mode in [Mode::Closed, Mode::Frozen] {
        world.cable(mode);
        until("the break is noticed", async || !line.alive().await).await;
        assert!(matches!(line.report().await, Err(Error::Silent(_))));
        world.cable(Mode::Through);
        until("the line is back", async || line.report().await.is_ok()).await;
        assert_eq!(ask(world.settings.port).await.unwrap(), "the model");
        assert_eq!(world.ssh(), 1);
    }
    line.close().await;
    assert_eq!(world.ssh(), 0);
}
#[tokio::test]
async fn a_later_run_connects_again_with_the_same_keys() {
    let Some(world) = World::new().await else { return };
    let line = connect(&world).await.unwrap();
    drop(line);
    // At once, and with a new launcher as after a restart. The old `ssh` may need a moment to free the port.
    let line = connect(&world).await.unwrap();
    assert_eq!(ask(world.settings.port).await.unwrap(), "the model");
    drop(line);
    until("ssh is gone", async || world.ssh() == 0).await;
    assert!(world.keys().exists());
}
/// `kill -9` gives the program no chance to clean up.
#[tokio::test]
async fn a_killed_program_leaves_no_ssh() {
    let Some(world) = World::new().await else { return };
    let mut victim = tokio::process::Command::new(std::env::current_exe().unwrap());
    victim
        .args(["--exact", "tests::victim", "--ignored"])
        .env("ICEPICK_VICTIM", world.describe())
        .kill_on_drop(true);
    let mut victim = victim.stdout(std::process::Stdio::null()).spawn().unwrap();
    until("the other program has a line", async || {
        ask(world.settings.port).await.is_ok()
    })
    .await;
    assert_eq!(world.ssh(), 1);
    victim.kill().await.unwrap();
    until("ssh is gone", async || world.ssh() == 0).await;
    assert!(connect(&world).await.unwrap().alive().await);
}
#[tokio::test]
#[ignore = "only a_killed_program_leaves_no_ssh starts it, in a process of its own"]
async fn victim() {
    let world = std::env::var("ICEPICK_VICTIM").unwrap();
    let (launcher, pod, settings) = machine::from_description(&world);
    let _line = launcher.connect(&pod, &settings).await.unwrap();
    std::future::pending::<()>().await;
}
/// The near end for measurements, to any machine: ICEPICK_MEASURE is `<folder>|<user>|<host>|<port>|<port of the engine>|<of the agent>`.
/// It writes the public key and the key of the machine into the folder, connects when somebody has put the file `go` there, and stays.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "it needs a machine"]
async fn a_line_to_measure() {
    let what = std::env::var("ICEPICK_MEASURE").unwrap();
    let [folder, user, host, port, engine, agent] = what.split('|').collect::<Vec<_>>().try_into().unwrap();
    let folder = std::path::Path::new(folder);
    let made = Keys::make(&folder.join("lines"), BOOT, &Secret::new(OUR_KEY)).await.unwrap();
    std::fs::write(folder.join("host"), BASE64.decode(made.host.expose()).unwrap()).unwrap();
    std::fs::write(folder.join("public"), &made.public).unwrap();
    let mut launcher = SshLauncher::new(folder.join("lines"));
    launcher.far = line::Far {
        user: user.into(),
        model: engine.parse().unwrap(),
        agent: agent.parse().unwrap(),
        ..line::Far::default()
    };
    while !folder.join("go").exists() {
        sleep(Duration::from_millis(100)).await;
    }
    let pod = machine::at(host, port.parse().unwrap());
    let _line = launcher.connect(&pod, &Settings::default()).await.unwrap();
    println!("the line is up");
    std::future::pending::<()>().await;
}
