use clap::{Parser, Subcommand};
use icepick_agent::{Error, Result, pod, selfkill, source};
use std::{process::ExitCode, sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;
#[derive(Parser)]
#[command(
    name = "icepick-agent",
    about = "Pod agent: tunnel, model download, llama-server, watchdog, /api"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}
#[derive(Subcommand)]
enum Command {
    Version {
        #[arg(hide = true)]
        extra: Vec<String>,
    },
    Bench {
        #[arg(long, default_value = "1,4,8")]
        conns: String,
        #[arg(long, default_value_t = 45)]
        seconds: u64,
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value = "qwen4-q4")]
        model: String,
        #[arg(hide = true)]
        extra: Vec<String>,
    },
    BenchSources(BenchSources),
}
/// Measure every download route from this host. Reads ICEPICK_MODEL_R2,
/// ICEPICK_MODEL_BASE_URL and the host location from the environment, like a start.
#[derive(clap::Args)]
struct BenchSources {
    #[arg(long, default_value = "qwen4-q4")]
    model: String,
    /// Connections, as in a real start.
    #[arg(long, default_value_t = 32)]
    conns: usize,
    /// 256 MiB chunks per route alone.
    #[arg(long, default_value_t = 32)]
    chunks: usize,
    /// Time limit per route alone. Too short a time leaves no verified chunk.
    #[arg(long, default_value_t = 30)]
    seconds: u64,
    /// Chunks per file with all routes together. Default: the whole model.
    #[arg(long, default_value_t = usize::MAX, hide_default_value = true)]
    combined_chunks: usize,
    #[arg(long, default_value_t = 180)]
    combined_seconds: u64,
    /// Overrides the location that the provider reported.
    #[arg(long)]
    location: Option<String>,
}
fn env(key: &str) -> Option<String> {
    std::env::var(key).ok()
}
#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Version { .. }) => {
            println!("{}", icepick_agent::VERSION);
            ExitCode::SUCCESS
        }
        Some(Command::Bench {
            conns,
            seconds,
            url,
            model,
            ..
        }) => match bench(conns, seconds, url, model).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::FAILURE
            }
        },
        Some(Command::BenchSources(args)) => match bench_sources(args).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("Error: {e}");
                ExitCode::FAILURE
            }
        },
        None => {
            let logs = Arc::new(icepick_agent::LogRing::new(5000));
            pod::init_logging(logs.clone());
            let value = |key| env(key).unwrap_or_default();
            let api = selfkill::self_api(
                &value("ICEPICK_PROVIDER"),
                &value("RUNPOD_POD_ID"),
                &value("RUNPOD_API_KEY"),
                &value("CONTAINER_ID"),
                &value("CONTAINER_API_KEY"),
            );
            // Only a real instance (it can delete itself) waits to report a startup error.
            let report = api.is_some().then(|| pod::FailReport {
                addr: icepick_agent::AGENT_ADDR.into(),
                boot_id: value("ICEPICK_BOOT_ID"),
                grace: Duration::from_secs(60),
            });
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
            tokio::select! {
                code=pod::main_flow(async move{pod::run(&env,logs).await},api,report,Duration::from_secs(600))=>code,
                _=term.recv()=>ExitCode::from(143),
                _=tokio::signal::ctrl_c()=>ExitCode::from(143),
            }
        }
    }
}
async fn bench_sources(a: BenchSources) -> Result<()> {
    use icepick_agent::{bench_sources, config, r2, routed::Plan, routes::Policy};
    // Stdout is the JSON result. Errors and route changes go to stderr.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_target(false)
        .init();
    let model = icepick_proto::catalog::get(&a.model).map_err(|e| Error::msg(e.to_string()))?;
    let regions = r2::parse(&env(r2::ENV).unwrap_or_default())?;
    let base = env("ICEPICK_MODEL_BASE_URL").unwrap_or_default();
    let location = a.location.unwrap_or_else(|| config::host_location(&env));
    let plan = Plan::new(
        model,
        std::path::Path::new(""),
        regions,
        config::chunk_store(&base),
        &location,
    );
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        stop.cancel();
    });
    let options = bench_sources::Options {
        conns: a.conns.clamp(1, 256),
        chunks: a.chunks.max(1),
        limit: Duration::from_secs(a.seconds),
        combined_chunks: a.combined_chunks.max(1),
        combined_limit: Duration::from_secs(a.combined_seconds),
        policy: Policy::default(),
    };
    let result = bench_sources::run(&cancel, plan, &location, &options).await?;
    println!("{result}");
    Ok(())
}
async fn bench(conns: String, seconds: u64, url: Option<String>, model: String) -> Result<()> {
    let model = icepick_proto::catalog::get(&model).map_err(|e| Error::msg(e.to_string()))?;
    let src = if let Some(url) = url {
        Arc::new(source::HttpSource::new(url)) as Arc<dyn source::Source>
    } else {
        source::model_source(
            &env("ICEPICK_MODEL_URL").unwrap_or_default(),
            &env("ICEPICK_MODEL_SSH_KEY").unwrap_or_default(),
            &env("ICEPICK_MODEL_SSH_HOSTKEY").unwrap_or_default(),
            &model.file,
            model.size,
        )?
    };
    for n in conns.split(',') {
        let n = n
            .trim()
            .parse::<usize>()
            .map_err(|_| Error::msg("invalid connection count"))?;
        let result = icepick_agent::download::bench(
            CancellationToken::new(),
            src.as_ref(),
            model.size,
            n,
            Duration::from_secs(seconds),
        )
        .await;
        match result {
            Ok((bytes, mbps)) => println!("{}", pod::bench_line(&src.to_string(), n, bytes, mbps, None)),
            Err(e) => println!("{}", pod::bench_line(&src.to_string(), n, 0, 0.0, Some(&e.to_string()))),
        }
    }
    Ok(())
}
