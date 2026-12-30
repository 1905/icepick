use crate::{testutil::*, *};
use serde_json::{Value, json};

#[test]
fn gotime_rfc3339_nano_and_offsets() {
    for (input, expected) in [
        ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00Z"),
        ("2026-09-29T10:00:00.5Z", "2026-09-29T10:00:00.5Z"),
        ("2026-09-29T10:00:00.123456789+03:00", "2026-09-29T10:00:00.123456789+03:00"),
        ("2026-09-29T10:00:00.100Z", "2026-09-29T10:00:00.1Z"),
        ("2026-09-29T10:00:00Z", "2026-09-29T10:00:00Z"),
    ] {
        let t: GoTime = serde_json::from_value(json!(input)).unwrap();
        assert_eq!(serde_json::to_value(&t).unwrap(), json!(expected));
    }
    assert!(serde_json::from_value::<GoTime>(json!("garbage")).is_err());
    assert!(
        serde_json::from_value::<GoTime>(json!("0001-01-01T00:00:00Z"))
            .unwrap()
            .is_zero()
    );
    let dt = chrono::DateTime::parse_from_rfc3339("2026-09-29T10:00:00Z").unwrap().to_utc();
    assert_eq!(
        serde_json::to_value(GoTime::from_utc(dt)).unwrap(),
        json!("2026-09-29T10:00:00Z")
    );
}

#[test]
fn agent_fixtures() {
    for name in ["status_ready.json", "status_booting.json", "status_offset_time.json"] {
        round_trip::<Status>(name);
    }
}

/// The values that 0.1.1 added, all optional.
const NEW_IN_0_1_1: [(&str, &[&str]); 3] = [
    (
        "gpu",
        &[
            "power_w",
            "power_limit_w",
            "temperature_c",
            "clock_mhz",
            "memory_clock_mhz",
            "driver",
        ],
    ),
    (
        "host",
        &[
            "cpu_pct",
            "cpu_model",
            "threads",
            "disk_used_mb",
            "disk_total_mb",
            "net_down_kb_s",
            "net_up_kb_s",
        ],
    ),
    ("llama", &["live_gen_tps", "live_prompt_tps"]),
];
#[test]
fn old_and_new_agents_and_clients_understand_each_other() {
    // A new client reads the answer of 0.1.0. What is not known is left out again, so an agent that
    // knows none of it still gives the old answer.
    // Only the proxy is always named, so that somebody who asks for it gets a clear no.
    let round_trip = |name| {
        let status: Status = serde_json::from_value(fixture(name)).unwrap();
        let mut answer = serde_json::to_value(&status).unwrap();
        let vpn = answer.as_object_mut().unwrap().remove("vpn");
        assert_eq!(vpn, Some(json!(false)), "{name}");
        assert_json_eq(&answer, &fixture(name));
        (status, answer)
    };
    let (old, _) = round_trip("status_0.1.0.json");
    assert_eq!(old.gpu.unwrap().power_w, None);
    assert_eq!(old.host.unwrap().threads, None);
    assert_eq!(old.llama.unwrap().live_gen_tps, None);
    // The new answer is the old one plus new names. 0.1.0 skips names that it does not know.
    let (new, mut answer) = round_trip("status_0.1.1.json");
    assert_eq!(new.gpu.as_ref().unwrap().temperature_c, Some(61));
    for (part, names) in NEW_IN_0_1_1 {
        for name in names {
            let part = answer[part].as_object_mut().unwrap();
            assert!(part.remove(*name).is_some(), "{name}");
        }
    }
    assert_json_eq(&answer, &fixture("status_0.1.0.json"));
}

#[test]
fn agent_missing_unknown_and_nullable_fields() {
    let s: Status = serde_json::from_value(json!({"stage":"warp", "future_field": 1})).unwrap();
    assert_eq!(s.stage, Stage::Unknown);
    assert_eq!(serde_json::from_value::<Status>(json!({})).unwrap(), Status::default());
    let boot = round_trip::<Status>("status_booting.json");
    let out = serde_json::to_value(boot).unwrap();
    assert!(out.get("boot_id").is_none());
    assert_eq!(out["gpu"], Value::Null);
    assert_eq!(out["timings"]["ready_at"], "0001-01-01T00:00:00Z");
    for stage in [
        Stage::Boot,
        Stage::Tunnel,
        Stage::Gpu,
        Stage::Verify,
        Stage::Download,
        Stage::Load,
        Stage::Ready,
        Stage::Failed,
        Stage::Terminating,
    ] {
        assert_eq!(serde_json::to_value(stage).unwrap(), stage.as_str());
    }
}

#[test]
fn release_fixtures_and_engine_pin() {
    round_trip::<Manifest>("manifest.json");
    round_trip::<Resolved>("resolved.json");
    // The image must be the build of the pinned submodule commit. Source archives have no .git.
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    if std::path::Path::new(root).join(".git").exists() {
        let out = std::process::Command::new("git")
            .args(["-C", root, "ls-files", "-s", "vendor/llama.cpp"])
            .output()
            .unwrap();
        let entry = String::from_utf8(out.stdout).unwrap();
        let commit = DEFAULT_LLAMA_IMAGE.strip_prefix("icepick-llama:").unwrap();
        assert!(commit.len() >= 7, "{commit}");
        assert!(entry.starts_with(&format!("160000 {commit}")), "{entry}");
    }
    assert_eq!(DEFAULT_MODEL, "qwen4-q4");
    assert_eq!(DEFAULT_MODEL, DEFAULT_CLOUD_MODEL);
    assert_eq!(
        DEFAULT_DEFAULTS,
        Defaults {
            ctx: 65536,
            idle_min: 30,
            max_hours: 12
        }
    );
}

#[test]
fn control_fixtures() {
    for name in ["up_event_progress.json", "up_event_ready.json", "up_event_error.json"] {
        round_trip::<UpEvent>(name);
    }
    let snap = round_trip::<Snap>("snap_running.json");
    assert!(snap.pod.unwrap().api_url.is_empty());
    round_trip::<Snap>("snap_down.json");
}

#[test]
fn instance_urls_are_never_serialized() {
    let instance = Instance {
        api_url: "private-api".into(),
        agent_url: "private-agent".into(),
        ..Default::default()
    };
    let out = serde_json::to_string(&instance).unwrap();
    assert!(!out.contains("private"));
    assert!(!out.contains("api_url"));
    assert!(!out.contains("agent_url"));
}

#[test]
fn legacy_ready_event() {
    let legacy: ReadyInfo = serde_json::from_value(fixture("boots_ready_legacy.json")).unwrap();
    assert!(legacy.provider.is_empty());
    assert!(legacy.timings.is_some());
}

#[test]
fn config_fixture_remains_readable() {
    round_trip::<ConfigShow>("config_show.json");
}

#[test]
fn catalog_contains_only_supported_cloud_models() {
    assert_eq!(catalog::ids()[0], DEFAULT_MODEL);
    for m in catalog::all() {
        assert!(m.gpu);
        assert!(!m.local);
        for f in m.files() {
            assert_eq!(f.sha256.len(), 64);
            assert_eq!(
                f.url("https://pub-x.r2.dev/"),
                format!("https://pub-x.r2.dev/models/{}", f.sha256)
            );
            if !f.chunk_sha.is_empty() {
                assert_eq!(
                    f.chunk_sha.len() as i64,
                    (f.size + catalog::CHUNK_SIZE - 1) / catalog::CHUNK_SIZE
                );
                assert!(
                    f.chunk_sha
                        .iter()
                        .all(|sha| sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
                );
            }
        }
    }
    assert_eq!(
        catalog::get("x").unwrap_err().to_string(),
        "unknown model \"x\", valid: qwen4-q4, muse-q4, qwen4-q3, muse-int4"
    );
    for retired in ["q6", "q8", "qwen38-q6"] {
        assert_eq!(
            catalog::get(retired).unwrap_err().to_string(),
            format!("unknown model {retired:?}, valid: qwen4-q4, muse-q4, qwen4-q3, muse-int4")
        );
    }
    assert_eq!(catalog::min_free_mib(24719106144), 26133);
}

#[test]
fn catalog_cloud_entry_qwen4() {
    let m = catalog::get("qwen4-q4").unwrap();
    assert_eq!(m.alias, "qwen4-35b-a3b-abliterated-q4");
    assert_eq!(m.repo, "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF");
    assert_eq!(m.file, "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf");
    assert_eq!(m.size, 24719106144);
    assert_eq!(m.sha256, "527d0266c8b935641a1b0980345493968fd27f6e965b02260b4616108912f702");
    assert_eq!(m.chunk_sha.len(), 93);
    assert_eq!(m.extra_files.len(), 2);
    assert_eq!(
        m.extra_files[0].file,
        "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00002-of-00002.gguf"
    );
    assert_eq!(m.extra_files[0].size, 11520258240);
    assert_eq!(
        m.extra_files[0].sha256,
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
    );
    assert_eq!(m.extra_files[0].chunk_sha.len(), 43);
    assert!(m.engram_offload);
    // The word table and the file for pictures stay in the memory of the host.
    let pictures = &m.extra_files[1];
    assert_eq!(pictures.file, "mmproj-Qwen4-35B-A3B-BF16.gguf");
    assert_eq!((pictures.size, pictures.chunk_sha.len()), (902822144, 4));
    assert_eq!(m.vram_bytes(), 24719106144);
    assert!(m.env["ICEPICK_ON"].contains("pictures-host"));
    assert_eq!(m.total_size(), 24719106144 + 11520258240 + 902822144);
    assert_eq!(m.files().len(), 3);
    assert_eq!(
        (m.name.as_str(), m.quant.as_str(), m.local),
        ("qwen4-35b-a3b heretic v3", "UD-Q4_K_XL", false)
    );
    assert!(catalog::all().iter().all(|m| m.gpu));
    assert_eq!(
        m.hf_url(&m.file),
        "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/resolve/a31d2884817f3a887bf3df014d9ac4106a287b18/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf"
    );
    assert_eq!(
        m.hf_url(&m.extra_files[0].file),
        "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/resolve/a31d2884817f3a887bf3df014d9ac4106a287b18/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00002-of-00002.gguf"
    );
    assert_eq!(catalog::ids(), ["qwen4-q4", "muse-q4", "qwen4-q3", "muse-int4"]);
    assert_eq!(catalog::get(DEFAULT_CLOUD_MODEL).unwrap().id, "qwen4-q4");
    assert_eq!((m.usual_ctx(), m.longest_answer()), (65_536, 8192));
    m.check_ctx(131_072).unwrap();
    assert!(m.check_ctx(131_073).is_err());
}

/// Clients and tools read this JSON. The fields of the second model must not appear in the first.
#[test]
fn the_entry_of_qwen4_has_only_its_own_fields() {
    let old = [
        "alias",
        "chunk_sha",
        "engram_offload",
        "env",
        "extra_files",
        "file",
        "gpu",
        "id",
        "local",
        "name",
        "pictures",
        "quant",
        "repo",
        "revision",
        "sha256",
        "size",
        "ubatch",
    ];
    let source: serde_json::Value = serde_json::from_str(include_str!("../catalog.json")).unwrap();
    let written = serde_json::to_value(catalog::get("qwen4-q4").unwrap()).unwrap();
    for entry in [&source[0], &written] {
        let mut names: Vec<_> = entry.as_object().unwrap().keys().collect();
        names.sort();
        assert_eq!(names, old);
    }
    // Nothing in the file is ignored, so a mistyped field cannot go unnoticed.
    let muse = serde_json::to_value(catalog::get("muse-q4").unwrap()).unwrap();
    for (key, value) in source[1].as_object().unwrap() {
        if key != "warmup" {
            assert_eq!(&muse[key], value, "{key}");
        }
    }
    let q3 = serde_json::to_value(catalog::get("qwen4-q3").unwrap()).unwrap();
    for (key, value) in source[2].as_object().unwrap() {
        assert_eq!(&q3[key], value, "{key}");
    }
    let muse_int4 = serde_json::to_value(catalog::get("muse-int4").unwrap()).unwrap();
    for (key, value) in source[3].as_object().unwrap() {
        if key != "warmup" {
            assert_eq!(&muse_int4[key], value, "{key}");
        }
    }
}

#[test]
fn catalog_cloud_entry_muse_int4() {
    let int4_ref: catalog::Model = serde_json::from_str(include_str!("../catalog-muse-int4.json")).unwrap();
    let m = catalog::get("muse-int4").unwrap();
    assert_eq!(m.file, int4_ref.file);
    assert_eq!(m.sha256, int4_ref.sha256);
    assert_eq!(m.size, 15_686_273_440);
    assert_eq!(m.chunk_sha, int4_ref.chunk_sha);
    assert_eq!(m.chunk_sha.len(), 59);
    assert_eq!(m.extra_files, int4_ref.extra_files);
    assert_eq!(m.extra_files[0].chunk_sha.len(), 8);
    assert_eq!(m.extra_files[1].chunk_sha.len(), 7);
    assert_eq!(m.repo, "nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF");
    assert_eq!(m.revision, "219744f11c812a6c6db5e3afa82ae05d25859f98");
    assert_eq!(m.quant, "INT4-Q4_K");
    assert!(!m.is_blackwell_only());
    assert_eq!(m.draft, int4_ref.draft);
    assert_eq!(m.pictures, int4_ref.pictures);
    assert_eq!(m.warmup, int4_ref.warmup);
    assert_eq!(m.warmup[0].file, "warmup-muse.gguf");
    assert_eq!(m.warmup[1].file, "warmup-muse-draft.gguf");
    assert!(m.template_guards_input);
    assert_eq!(m.effort, "low");
    assert_eq!(m.credit_url, "https://nokeep.ai");
    assert_eq!(m.usual_ubatch(), 1024);
    assert_eq!(
        (m.usual_ctx(), m.longest_ctx(), m.longest_answer()),
        (131_072, 262_144, 16_384)
    );
    assert_eq!(m.env.len(), 1);
    assert_eq!(m.env["ICEPICK_OFF"], "prompt-small");
    assert_eq!(m.longest_ctx_for_tier(catalog::VramTier::Gb32Plus), 262_144);
    assert_eq!(m.longest_ctx_for_tier(catalog::VramTier::Gb24), 131_072);
    assert_eq!(m.required_vram_mib_for_tier(catalog::VramTier::Gb32Plus, 1536), 22_839);
    assert_eq!(m.required_vram_mib_for_tier(catalog::VramTier::Gb24, 1536), 21_252);
}

#[test]
fn catalog_cloud_entry_qwen4_q3() {
    let q4 = catalog::get("qwen4-q4").unwrap();
    let m = catalog::get("qwen4-q3").unwrap();
    assert_eq!(m.alias, "qwen4-35b-a3b-abliterated-q3");
    assert_eq!(m.repo, "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF");
    assert_eq!(m.revision, "a31d2884817f3a887bf3df014d9ac4106a287b18");
    assert_eq!(m.file, "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q3_K_XL-00001-of-00002.gguf");
    assert_eq!(m.size, 19_360_743_520);
    assert_eq!(m.sha256, "cfbe987f4de9604b8b970f8c1675d7604ebbece45b6302b08d15c289ccb8fe4c");
    assert_eq!(m.chunk_sha.len(), 73);
    assert_eq!(m.extra_files.len(), 2);
    assert_eq!(
        m.extra_files[0].file,
        "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q3_K_XL-00002-of-00002.gguf"
    );
    assert_eq!(m.extra_files[0].size, 11_520_258_240);
    assert_eq!(
        m.extra_files[0].sha256,
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
    );
    assert_eq!(m.extra_files[0].chunk_sha, q4.extra_files[0].chunk_sha);
    assert_eq!(m.extra_files[0].chunk_sha.len(), 43);
    assert_eq!(m.extra_files[1], q4.extra_files[1]);
    assert_eq!(m.extra_files[1].file, "mmproj-Qwen4-35B-A3B-BF16.gguf");
    assert_eq!(m.extra_files[1].size, 902_822_144);
    assert_eq!(m.extra_files[1].chunk_sha.len(), 4);
    assert!(m.engram_offload);
    assert!(!m.local && m.gpu);
    assert_eq!(m.name, "qwen4-35b-a3b heretic v3 (UD-Q3_K_XL)");
    assert_eq!(m.quant, "UD-Q3_K_XL");
    assert_eq!(m.usual_ubatch(), 2048);
    assert_eq!((m.usual_ctx(), m.longest_ctx(), m.longest_answer()), (65_536, 65_536, 8192));
    assert_eq!(m.env["ICEPICK_ON"], "row-groups,experts-i8,pictures-host");
    assert_eq!(m.store(None), None);
    assert_eq!(
        m.hf_url(&m.file),
        "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/resolve/a31d2884817f3a887bf3df014d9ac4106a287b18/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q3_K_XL-00001-of-00002.gguf"
    );
    assert_eq!(m.vram_bytes(), 19_360_743_520);
    assert_eq!(m.vram_bytes_for_tier(catalog::VramTier::Gb24), 19_360_743_520);
    // 18,463 MiB weights + 2,560 headroom + 1,536 MTP + 150 vision scratch = 22,709 MiB (< 24,467 MiB).
    assert_eq!(m.required_vram_mib_for_tier(catalog::VramTier::Gb24, 1536), 22_709);
    assert_eq!(m.required_vram_mib_for_tier(catalog::VramTier::Gb24, 0), 21_173);
    m.check_ctx(65_536).unwrap();
    assert!(m.check_ctx(65_537).is_err());
}

#[test]
fn gpu_arch_vram_tier_and_vision_accounting() {
    use catalog::{ComputeCap, GpuArch, VramTier};

    assert_eq!(ComputeCap::parse("12.0"), Some(ComputeCap::BLACKWELL_SM120));
    assert_eq!(ComputeCap::parse("8.9"), Some(ComputeCap::ADA_SM89));
    assert_eq!(ComputeCap::parse("8.6"), Some(ComputeCap::AMPERE_SM86));
    assert_eq!(ComputeCap::parse("bad"), None);
    assert_eq!(ComputeCap::BLACKWELL_SM120.to_string(), "12.0");

    assert_eq!(
        GpuArch::from_compute_cap(ComputeCap::BLACKWELL_SM120).unwrap(),
        GpuArch::BlackwellSm120
    );
    assert_eq!(GpuArch::from_compute_cap(ComputeCap::ADA_SM89).unwrap(), GpuArch::AdaSm89);
    assert_eq!(
        GpuArch::from_compute_cap(ComputeCap::AMPERE_SM86).unwrap(),
        GpuArch::AmpereSm86
    );
    for bad in [(7, 5), (8, 0), (9, 0), (10, 0)] {
        assert!(
            GpuArch::from_compute_cap(ComputeCap {
                major: bad.0,
                minor: bad.1
            })
            .is_err()
        );
    }

    // VRAM tier is independent of architecture: Blackwell PRO 4000 (24,467 MiB) is Gb24, never refused.
    assert_eq!(VramTier::from_vram_mib(24_467).unwrap(), VramTier::Gb24);
    assert_eq!(VramTier::from_vram_mib(24_564).unwrap(), VramTier::Gb24);
    assert_eq!(VramTier::from_vram_mib(32_607).unwrap(), VramTier::Gb32Plus);
    assert_eq!(VramTier::from_vram_mib(32_619).unwrap(), VramTier::Gb32Plus);
    assert_eq!(VramTier::from_vram_mib(49_140).unwrap(), VramTier::Gb32Plus);
    assert_eq!(VramTier::from_vram_mib(73_728).unwrap(), VramTier::Gb32Plus);
    assert_eq!(VramTier::from_vram_mib(97_887).unwrap(), VramTier::Gb32Plus);
    // The smallest tier starts at 22 GiB. Everything below is refused, for example an RTX A4500 (20,475 MiB).
    assert_eq!(VramTier::from_vram_mib(22_528).unwrap(), VramTier::Gb24);
    for vram in [16_303, 20_475, 22_527] {
        assert_eq!(
            VramTier::from_vram_mib(vram).unwrap_err(),
            format!("unsupported GPU: only {vram} MiB VRAM total (need >= 22528 MiB)")
        );
    }

    let q4 = catalog::get("qwen4-q4").unwrap();
    let q3 = catalog::get("qwen4-q3").unwrap();
    let muse = catalog::get("muse-q4").unwrap();

    // Muse on Gb32Plus stays 100% unchanged.
    assert_eq!(muse.vram_bytes(), 19_234_607_680);
    assert_eq!(muse.vram_bytes_for_tier(VramTier::Gb32Plus), 19_234_607_680);
    assert_eq!(muse.required_vram_mib_for_tier(VramTier::Gb32Plus, 1536), 22_839);
    assert_eq!(muse.required_vram_mib_for_tier(VramTier::Gb32Plus, 0), 21_303);
    assert_eq!(muse.longest_ctx_for_tier(VramTier::Gb32Plus), 262_144);

    // Muse on Gb24 automatically uses pictures-host, excluding the 1.66 GB mmproj from GPU VRAM.
    assert_eq!(muse.vram_bytes_for_tier(VramTier::Gb24), 19_234_607_680 - 1_664_293_760);
    assert_eq!(muse.required_vram_mib_for_tier(VramTier::Gb24, 1536), 21_252);
    assert_eq!(muse.required_vram_mib_for_tier(VramTier::Gb24, 0), 19_716);
    assert_eq!(muse.longest_ctx_for_tier(VramTier::Gb24), 131_072);
    muse.check_ctx_for_tier(131_072, VramTier::Gb24).unwrap();
    assert!(muse.check_ctx_for_tier(131_073, VramTier::Gb24).is_err());

    // Qwen4-q4 stays 27,819 MiB (MTP) / 26,283 MiB (off); rejected on 24 GB RTX PRO 4000.
    assert_eq!(q4.required_vram_mib_for_tier(VramTier::Gb32Plus, 1536), 27_819);
    assert_eq!(q4.required_vram_mib_for_tier(VramTier::Gb24, 1536), 27_819);
    assert_eq!(q4.longest_ctx_for_tier(VramTier::Gb24), 65_536);

    // RTX PRO 4000 Blackwell (sm_120, 24,467 MiB): muse-q4 and qwen4-q3 pass; qwen4-q4 rejected.
    muse.check_gpu_compat(Some(GpuArch::BlackwellSm120), VramTier::Gb24, 24_467, 1536)
        .unwrap();
    q3.check_gpu_compat(Some(GpuArch::BlackwellSm120), VramTier::Gb24, 24_467, 1536)
        .unwrap();
    let err = q4
        .check_gpu_compat(Some(GpuArch::BlackwellSm120), VramTier::Gb24, 24_467, 1536)
        .unwrap_err();
    assert!(err.contains("27819 MiB") && err.contains("24467 MiB"), "{err}");

    // RTX 5090 / RTX PRO 4500 / RTX PRO 5000 (sm_120, >= 30 GiB): all three models pass.
    for vram in [32_607, 32_619, 49_140, 73_728] {
        for (m, extra) in [(q4, 1536), (q3, 1536), (muse, 1536)] {
            m.check_gpu_compat(Some(GpuArch::BlackwellSm120), VramTier::Gb32Plus, vram, extra)
                .unwrap();
        }
    }

    // Non-Blackwell (sm_89): NVFP4 muse-q4 is rejected on architecture; qwen4-q3 fits VRAM.
    let err = muse
        .check_gpu_compat(Some(GpuArch::AdaSm89), VramTier::Gb24, 24_564, 1536)
        .unwrap_err();
    assert!(err.contains("Blackwell") && err.contains("sm_89"), "{err}");
    q3.check_gpu_compat(Some(GpuArch::AdaSm89), VramTier::Gb24, 24_564, 1536)
        .unwrap();

    // Wave 2 Ampere/Ada compatibility matrix across 24 GB and 48 GB GPUs.
    let muse_int4 = catalog::get("muse-int4").unwrap();

    // Exact required_vram_mib_for_tier across Gb32Plus / Gb24 (with default spec).
    assert_eq!(
        (
            q4.required_vram_mib_for_tier(VramTier::Gb32Plus, 1536),
            q4.required_vram_mib_for_tier(VramTier::Gb24, 1536),
        ),
        (27_819, 27_819)
    );
    assert_eq!(
        (
            q3.required_vram_mib_for_tier(VramTier::Gb32Plus, 1536),
            q3.required_vram_mib_for_tier(VramTier::Gb24, 1536),
        ),
        (22_709, 22_709)
    );
    assert_eq!(
        (
            muse.required_vram_mib_for_tier(VramTier::Gb32Plus, 1536),
            muse.required_vram_mib_for_tier(VramTier::Gb24, 1536),
        ),
        (22_839, 21_252)
    );
    assert_eq!(
        (
            muse_int4.required_vram_mib_for_tier(VramTier::Gb32Plus, 1536),
            muse_int4.required_vram_mib_for_tier(VramTier::Gb24, 1536),
        ),
        (22_839, 21_252)
    );

    // 24 GB Ampere/Ada (RTX 3090, RTX A5000, RTX 4090): muse-int4 and qwen4-q3 pass;
    // qwen4-q4 rejected on VRAM; muse-q4 rejected on arch.
    for (arch, vram) in [
        (GpuArch::AmpereSm86, 24_576), // RTX 3090
        (GpuArch::AmpereSm86, 24_564), // RTX A5000
        (GpuArch::AdaSm89, 24_564),    // RTX 4090
    ] {
        let tier = VramTier::from_vram_mib(vram).unwrap();
        assert_eq!(tier, VramTier::Gb24);
        muse_int4.check_gpu_compat(Some(arch), tier, vram, 1536).unwrap();
        q3.check_gpu_compat(Some(arch), tier, vram, 1536).unwrap();
        let err_q4 = q4.check_gpu_compat(Some(arch), tier, vram, 1536).unwrap_err();
        assert!(err_q4.contains("27819 MiB") && err_q4.contains("muse-int4"), "{err_q4}");
        let err_m = muse.check_gpu_compat(Some(arch), tier, vram, 1536).unwrap_err();
        assert!(err_m.contains("Blackwell") && err_m.contains("muse-int4"), "{err_m}");
    }

    // 48 GB Ampere (RTX A6000, A40): qwen4-q4, qwen4-q3, muse-int4 pass; muse-q4 rejected.
    for vram in [49_140, 46_068] {
        let tier = VramTier::from_vram_mib(vram).unwrap();
        assert_eq!(tier, VramTier::Gb32Plus);
        for m in [q4, q3, muse_int4] {
            m.check_gpu_compat(Some(GpuArch::AmpereSm86), tier, vram, 1536).unwrap();
        }
        assert!(muse.check_gpu_compat(Some(GpuArch::AmpereSm86), tier, vram, 1536).is_err());
    }
}

#[test]
fn gpu_compute_cap_wire_is_optional() {
    let mut gpu = Gpu {
        name: "NVIDIA RTX PRO 4000 Blackwell".into(),
        vram_total_mb: 24_467,
        ..Default::default()
    };
    let without = serde_json::to_value(&gpu).unwrap();
    assert!(without.get("compute_cap").is_none());

    gpu.compute_cap = Some("12.0".into());
    let with = serde_json::to_value(&gpu).unwrap();
    assert_eq!(with["compute_cap"], "12.0");
    assert_eq!(serde_json::from_value::<Gpu>(with).unwrap(), gpu);
}

#[test]
fn catalog_cloud_entry_muse() {
    let m = catalog::get("muse-q4").unwrap();
    assert_eq!(m.alias, "muse-glimmer-1.5-30b-unbound-q4");
    assert_eq!(m.repo, "the1905/Muse-Glimmer-1.5-30B-Unbound-NVFP4-GGUF");
    assert_eq!(m.revision, "2d3cfc0ae4df23787f2441e420ae52ee617049cb");
    assert_eq!(
        m.hf_url(&m.file),
        "https://huggingface.co/the1905/Muse-Glimmer-1.5-30B-Unbound-NVFP4-GGUF/resolve/2d3cfc0ae4df23787f2441e420ae52ee617049cb/Muse-Glimmer-1.5-30B-Unbound-NVFP4T-Q4_K.gguf"
    );
    assert_eq!(m.store(None), None);
    assert_eq!(m.store(Some("https://m.example")), Some("https://m.example"));
    assert_eq!(
        (m.usual_ubatch(), catalog::get("qwen4-q4").unwrap().usual_ubatch()),
        (1024, 4096)
    );
    // The license of the model asks for this name and this link.
    assert_eq!(m.name, "Muse-Glimmer-1.5-30B-Unbound by nokeep");
    assert_eq!(m.credit_url, "https://nokeep.ai");
    let files = m.files();
    let facts: Vec<_> = files
        .iter()
        .map(|f| (f.file.as_str(), f.size, f.chunk_sha.len(), &f.sha256[..8]))
        .collect();
    assert_eq!(
        facts,
        [
            (
                "Muse-Glimmer-1.5-30B-Unbound-NVFP4T-Q4_K.gguf",
                15_686_333_728,
                59,
                "3b0165fe"
            ),
            ("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1_883_980_192, 8, "f60ab6de"),
            ("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 1_664_293_760, 7, "7b7ccaf0"),
        ]
    );
    let draft = m.draft.as_ref().unwrap();
    assert_eq!(draft.file, m.extra_files[0].file);
    assert_eq!(draft.args[0], "--spec-type");
    // All files are in the memory of the card, and nothing is in the one of the host.
    assert!(!m.engram_offload);
    assert_eq!(m.vram_bytes(), 19_234_607_680);
    assert_eq!(m.total_size(), 19_234_607_680);
    assert_eq!((m.usual_ctx(), m.longest_answer()), (131_072, 16_384));
    m.check_ctx(262_144).unwrap();
    assert_eq!(
        m.check_ctx(300_000).unwrap_err(),
        "muse-q4 works with at most 262144 tokens of context on an RTX 5090, got 300000"
    );
    assert_eq!(m.warmup[0].file, "warmup-muse-nvfp4.gguf");
}

/// Muse as in 0.4, with the faster reading of 0.5: the way back. Then this entry takes the place of `muse-q4` in `catalog.json`.
#[test]
fn the_int4_entry_of_muse_is_ready() {
    let m: catalog::Model = serde_json::from_str(include_str!("../catalog-muse-int4.json")).unwrap();
    let now = catalog::get("muse-q4").unwrap();
    assert_eq!(
        m.hf_url(&m.extra_files[0].file),
        "https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF/resolve/219744f11c812a6c6db5e3afa82ae05d25859f98/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    );
    assert_eq!(m.env["ICEPICK_ON"], "q4-int8,look-i8");
    assert_eq!((m.size, m.chunk_sha.len()), (15_686_273_440, 59));
    assert_eq!(m.warmup[0].file, "warmup-muse.gguf");
    // Everything else is as in the entry of today.
    let same = |m: &catalog::Model| {
        let mut v = serde_json::to_value(m).unwrap();
        for k in [
            "chunk_sha",
            "env",
            "file",
            "quant",
            "repo",
            "revision",
            "sha256",
            "size",
            "warmup",
        ] {
            v.as_object_mut().unwrap().remove(k);
        }
        v
    };
    assert_eq!(same(&m), same(now));
}

/// What a change of a file format in `catalog.json` can get wrong.
#[test]
fn every_entry_fits_together() {
    for m in catalog::all() {
        if let Some(draft) = &m.draft {
            assert!(m.extra_files.iter().any(|f| f.file == draft.file));
            assert!(draft.args[0].starts_with("--spec-") && draft.vram_mib > 0);
            assert!(!draft.args.iter().any(|a| a == "-md"), "the agent adds it");
            assert_eq!(m.warmup.len(), 2, "one small file for each");
        }
        assert!(!m.repo.is_empty(), "every model is on Hugging Face");
        assert!(
            m.revision.len() == 40 && m.revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "{}: revision must be a pinned 40-char commit SHA, got {:?}",
            m.id,
            m.revision
        );
        assert!(m.files().iter().all(|f| !f.chunk_sha.is_empty()));
        let pictures = m.pictures.as_ref().unwrap();
        assert!(m.extra_files.iter().any(|f| f.file == pictures.file));
        assert!(!pictures.args.iter().any(|a| a == "--mmproj"), "the agent adds it");
        m.check_ctx(m.usual_ctx()).unwrap();
        assert!(m.env.keys().all(|k| !k.is_empty()));
        assert!(m.credit_url.is_empty() || m.credit_url.starts_with("https://"));
    }
}

#[test]
fn app_request_and_readiness_wire() {
    assert_eq!(
        serde_json::to_value(UpRequest::default()).unwrap(),
        serde_json::json!({"provider":null,"model":null,"ctx":null,"source":null,"cloud":null})
    );
    let value = serde_json::json!({"exists":true,"cloud_ready":true,"ready":true,"local_supported":false,"providers":["runpod"],"default_provider":"runpod","default_model":"qwen4-q4","local_port":0,"error":null});
    let r: Readiness = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(r).unwrap(), value);
}

#[test]
fn legacy_readiness_wire_remains_readable() {
    let value = serde_json::json!({"exists":true,"cloud_ready":false,"ready":true,"local_supported":true,"providers":[],"default_provider":"local","default_model":"q6","local_port":9000,"error":null});
    let r: Readiness = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(r).unwrap(), value);
}
