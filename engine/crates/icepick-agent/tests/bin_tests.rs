use std::process::Command;

#[test]
fn retired_image_command_and_models_are_rejected_before_network() {
    for args in [
        vec!["check-image", "--model", "q6"],
        vec!["bench", "--model", "q6"],
        vec!["bench", "--model", "q8"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_icepick-agent"))
            .env_clear()
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success());
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            error.contains("unrecognized subcommand") || error.contains("unknown model"),
            "{error}"
        );
    }
}

/// Execute the entrypoint in a private fixture tree. Never modify /icepick or /app.
#[test]
fn image_entrypoint_terminates_both_providers_when_required_content_is_missing() {
    use std::os::unix::fs::PermissionsExt;
    fn executable(path: &std::path::Path, text: &str) {
        std::fs::write(path, text).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    for (provider, rejected) in [("runpod", false), ("vast", false), ("runpod", true), ("vast", true)] {
        for missing in ["agent", "runtime", "base URL", "tunnel", "none"] {
            if rejected && missing != "agent" {
                continue;
            }
            let fixture = tempfile::tempdir().unwrap();
            let root = fixture.path();
            let icepick = root.join("icepick");
            let app = root.join("app");
            let commands = root.join("commands");
            std::fs::create_dir_all(icepick.join("bin")).unwrap();
            std::fs::create_dir(&app).unwrap();
            std::fs::create_dir(&commands).unwrap();
            if missing != "agent" {
                executable(
                    &icepick.join("icepick-agent"),
                    "#!/bin/sh\nprintf started > \"$FIXTURE_AGENT_START\"\nexit 0\n",
                );
            }
            if missing != "runtime" {
                executable(&app.join("llama-server"), "#!/bin/sh\nexit 0\n");
            }
            // An obsolete manifest cannot bypass the thin image's download settings.
            std::fs::write(icepick.join("model.json"), "{}").unwrap();
            if missing != "tunnel" {
                executable(&icepick.join("bin/cloudflared"), "#!/bin/sh\nexit 0\n");
            }
            // The fake client records the actual argument bytes. It never calls a network.
            executable(
                &commands.join("curl"),
                r#"#!/bin/bash
printf '%s\0' "$@" >> "$FIXTURE_REQUEST"
if [[ "$ICEPICK_PROVIDER" = runpod ]]; then
  if [[ "$FIXTURE_REJECT" = 1 ]]; then printf '{"errors":[{"message":"fixture rejection"}]}';
  else printf '{"data":{"podTerminate":null}}'; fi
else
  if [[ "$FIXTURE_REJECT" = 1 ]]; then printf 503; else printf 200; fi
fi
"#,
            );
            // A failed cleanup retry must not hang a fixture test for ten minutes.
            executable(&commands.join("sleep"), "#!/bin/sh\nexit 0\n");
            let script = include_str!("../../../docker/pod/start.sh")
                .replace("/icepick/", &format!("{}/", icepick.display()))
                .replace("/app/", &format!("{}/", app.display()));
            let entrypoint = root.join("start.sh");
            std::fs::write(&entrypoint, script).unwrap();
            let request = root.join("request");
            let agent_start = root.join("agent-started");
            let out = Command::new("/bin/bash")
                .arg(&entrypoint)
                .env_clear()
                .env("PATH", format!("{}:/usr/bin:/bin", commands.display()))
                .env("ICEPICK_PROVIDER", provider)
                .env("ICEPICK_CONNECTION", "cloudflare")
                .env(
                    "ICEPICK_MODEL_BASE_URL",
                    if missing == "base URL" { "" } else { "https://models.example" },
                )
                .env("RUNPOD_POD_ID", "pod\"with\\quotes")
                .env("RUNPOD_API_KEY", "fixture-runpod-key")
                .env("CONTAINER_ID", "1234")
                .env("CONTAINER_API_KEY", "fixture-vast-key")
                .env("FIXTURE_REJECT", if rejected { "1" } else { "0" })
                .env("FIXTURE_REQUEST", &request)
                .env("FIXTURE_AGENT_START", &agent_start)
                .output()
                .unwrap();
            if missing == "none" || missing == "base URL" {
                assert!(
                    out.status.success(),
                    "{provider}/{missing}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                assert_eq!(std::fs::read_to_string(&agent_start).unwrap(), "started");
                assert!(!request.exists(), "healthy entrypoint must not request provider cleanup");
                continue;
            }
            assert_eq!(out.status.code(), Some(1), "{provider}/{missing}");
            assert!(
                !agent_start.exists(),
                "missing required content must fail before agent launch"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            if rejected {
                assert!(stderr.contains("manual cleanup required"), "{provider}/{missing}: {stderr}");
                assert!(!stderr.contains("termination accepted"));
            } else {
                assert!(stderr.contains("termination accepted"), "{provider}/{missing}: {stderr}");
            }
            let args: Vec<_> = std::fs::read(&request)
                .unwrap()
                .split(|b| *b == 0)
                .filter(|b| !b.is_empty())
                .map(|b| String::from_utf8(b.to_vec()).unwrap())
                .collect();
            let endpoint = if provider == "runpod" {
                "https://api.runpod.io/graphql"
            } else {
                "https://console.vast.ai/api/v0/instances/1234/"
            };
            assert_eq!(
                args.iter().filter(|s| s.as_str() == endpoint).count(),
                if rejected { 30 } else { 1 }
            );
            if provider == "runpod" {
                assert!(args.iter().any(|s| s == "https://api.runpod.io/graphql"));
                assert!(args.iter().any(|s| s == "Authorization: Bearer fixture-runpod-key"));
                let payload = &args[args.iter().position(|s| s == "-d").unwrap() + 1];
                let json: serde_json::Value = serde_json::from_str(payload).unwrap();
                let id = serde_json::to_string("pod\"with\\quotes").unwrap();
                assert_eq!(json["query"], format!("mutation {{ podTerminate(input:{{podId:{id}}}) }}"));
            } else {
                assert!(args.iter().any(|s| s == "DELETE"));
                assert!(args.iter().any(|s| s == "https://console.vast.ai/api/v0/instances/1234/"));
                assert!(args.iter().any(|s| s == "Authorization: Bearer fixture-vast-key"));
            }
        }
    }
}

/// The key and the config that the entrypoint writes for the SSH server, in a private fixture tree.
#[test]
fn image_entrypoint_opens_the_vpn_port_only_when_it_is_asked_to() {
    use std::os::unix::fs::PermissionsExt;
    let files = |vpn: Option<&str>| {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        let program = |name: &str, text: &str| {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        for name in ["icepick/icepick-agent", "app/llama-server", "sbin/sshd"] {
            program(name, "#!/bin/sh\nexit 0\n");
        }
        // Without it the entrypoint takes no real port, and starts the SSH server the plain way.
        program("commands/perl", "#!/bin/sh\nexit 3\n");
        let at = |dir: &str| format!("{}/{dir}/", root.display());
        let script = include_str!("../../../docker/pod/start.sh")
            .replace("/usr/sbin/", &at("sbin"))
            .replace("/run/sshd", &at("run"))
            .replace("/icepick/", &at("icepick"))
            .replace("/app/", &at("app"));
        let mut entrypoint = Command::new("/bin/bash");
        entrypoint
            .args(["-c", &script])
            .env_clear()
            .env("PATH", at("commands") + ":/usr/bin:/bin")
            .env("ICEPICK_PROVIDER", "lium")
            .env("ICEPICK_CONNECTION_HOST_KEY", "aG9zdA==")
            .env("ICEPICK_CONNECTION_PUBLIC_KEY", "ssh-ed25519 AAAA user");
        if let Some(vpn) = vpn {
            entrypoint.env("ICEPICK_VPN", vpn);
        }
        let out = entrypoint.output().unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{said}");
        let read = |name: &str| {
            let text = std::fs::read_to_string(root.join("icepick/cloud-ssh").join(name)).unwrap();
            text.replace(&at("icepick"), "/icepick/")
        };
        (read("authorized_keys"), read("config"))
    };
    let key = |more: &str| {
        format!(
            "restrict,port-forwarding,permitopen=\"127.0.0.1:8080\",permitopen=\"127.0.0.1:8081\"{more} ssh-ed25519 AAAA user\n"
        )
    };
    let config = |more: &str| {
        format!(
            "Port 2222\nListenAddress 0.0.0.0\nHostKey /icepick/cloud-ssh/host\nPidFile /icepick/cloud-ssh/sshd.pid\n\
             AuthorizedKeysFile /icepick/cloud-ssh/authorized_keys\nPermitRootLogin prohibit-password\n\
             PubkeyAuthentication yes\nPasswordAuthentication no\nKbdInteractiveAuthentication no\nUsePAM yes\n\
             AllowUsers root\nAllowTcpForwarding local\nPermitOpen 127.0.0.1:8080 127.0.0.1:8081{more}\n\
             AllowAgentForwarding no\nX11Forwarding no\nPermitTTY no\nForceCommand /bin/false\n"
        )
    };
    for off in [None, Some(""), Some("0"), Some("true"), Some("11"), Some("1 ")] {
        assert_eq!(files(off), (key(""), config("")), "{off:?}");
    }
    let on = (key(",permitopen=\"127.0.0.1:8082\""), config(" 127.0.0.1:8082"));
    assert_eq!(files(Some("1")), on);
}
/// Lium takes at most 10,000 characters of base64.
#[test]
fn image_entrypoint_stays_short() {
    let bytes = include_bytes!("../../../docker/pod/start.sh").len();
    assert!(bytes.div_ceil(3) * 4 < 9_900, "{bytes} bytes");
}

#[test]
fn bin_fatal_without_creds_exits_1() {
    let out = Command::new(env!("CARGO_BIN_EXE_icepick-agent"))
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("icepick-agent fatal: config:"), "{err}");
    assert!(err.contains("cannot self-terminate"), "{err}");
}
#[test]
fn bin_version() {
    let out = Command::new(env!("CARGO_BIN_EXE_icepick-agent"))
        .env_clear()
        .arg("version")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("{}\n", icepick_agent::VERSION)
    );
}
/// Fake credentials and a closed port as the only proxy: no request leaves the machine.
#[test]
fn bench_sources_prints_one_json_object_and_no_token() {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    let claims = URL_SAFE_NO_PAD.encode(r#"{"bucket":"my-bucket","iss":"fakeaccess","aud":"127.0.0.1:1","exp":4102444800}"#);
    let out = Command::new(env!("CARGO_BIN_EXE_icepick-agent"))
        .env_clear()
        .env("ICEPICK_MODEL_R2", format!("weur:eyJh.{claims}.fakesignature"))
        .env("RUNPOD_DC_ID", "EU-RO-1")
        .env("HTTPS_PROXY", "http://127.0.0.1:1")
        .args(["bench-sources", "--conns", "2", "--chunks", "1"])
        .args(["--seconds", "1", "--combined-chunks", "1"])
        .args(["--combined-seconds", "1"])
        .output()
        .unwrap();
    let (stdout, stderr) = (String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap());
    assert!(out.status.success(), "{stderr}");
    let v: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["pick"]["by_location"], "weur");
    assert_eq!(v["location"], "EU-RO-1");
    assert_eq!(v["alone"].as_array().unwrap().len(), 2);
    // The reason for a failure is visible, the credentials are not.
    assert!(stderr.contains("chunk request failed"), "{stderr}");
    for secret in [claims.as_str(), "fakesignature", "fakeaccess"] {
        assert!(!stdout.contains(secret) && !stderr.contains(secret));
    }
}
