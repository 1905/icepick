//! Cloud pod agent building blocks.
pub mod api;
pub mod bench_sources;
pub mod config;
pub mod download;
pub mod error;
pub mod fetch;
pub mod health;
pub mod host;
pub mod http;
pub mod line;
pub mod location;
pub mod logring;
pub mod metrics;
pub mod pod;
pub mod process;
pub mod r2;
pub mod routed;
pub mod routes;
pub mod runner;
pub mod selfkill;
pub mod source;
pub mod vpn;
pub mod warmup;
pub mod watchdog;

pub use error::{Error, Result};
pub use logring::{LogRing, LogSource};
pub use runner::{Deps, Download, GpuCheck, Killer, Llama, Metrics, Runner, RunnerConfig, Tunnel, Warmup};

pub const VERSION: &str = match option_env!("ICEPICK_VERSION") {
    Some(v) => v,
    None => "dev",
};
pub const LLAMA_ADDR: &str = "127.0.0.1:8080";
pub const AGENT_ADDR: &str = "127.0.0.1:8081";
pub const VPN_ADDR: &str = "127.0.0.1:8082";

#[cfg(test)]
mod testutil;

#[cfg(test)]
mod docker_tests {
    /// The thin image retains the bootstrap's executable paths.
    #[test]
    fn dockerfile_keeps_icepick_layout() {
        let docker = include_str!("../../../docker/pod/Dockerfile");
        for text in [
            "COPY --from=build /out/icepick-agent /icepick/icepick-agent",
            "COPY --from=build /out/release.json /icepick/release.json",
            "FROM ${LLAMA_IMAGE} AS thin",
            "--target x86_64-unknown-linux-musl",
            "ARG GPU_TARGET=5090",
            "NVIDIA_REQUIRE_CUDA=\"cuda>=12.8\"",
        ] {
            assert!(docker.contains(text), "missing {text}");
        }
    }
}
