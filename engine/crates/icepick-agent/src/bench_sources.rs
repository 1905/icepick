//! `icepick-agent bench-sources`: measures every download route from this host, alone and
//! then together, with the same requests, hashes and router as a real start. It keeps
//! nothing on disk and returns one JSON object.
use crate::{
    Error, Result,
    routed::{Plan, RoutedFile, fetch},
    routes::Policy,
};
use serde_json::{Value, json};
use std::{sync::Mutex, time::Duration};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Copy)]
pub struct Options {
    pub conns: usize,
    /// Per route alone: chunks of the first file, and the time limit.
    pub chunks: usize,
    pub limit: Duration,
    /// All routes together: chunks of every file, and the time limit.
    pub combined_chunks: usize,
    pub combined_limit: Duration,
    pub policy: Policy,
}

struct Measured {
    report: icepick_proto::DownloadRoutes,
    received: u64,
    secs: f64,
    error: Option<String>,
    /// Bytes per second and connection, first byte to last, per route.
    flow: Vec<Option<f64>>,
}
async fn measure(cancel: &CancellationToken, plan: &Plan, o: &Options, chunks: usize, limit: Duration) -> Result<Measured> {
    let router = Mutex::new(plan.router(o.policy, chunks));
    let child = cancel.child_token();
    let _guard = child.clone().drop_guard();
    let start = Instant::now();
    let work = fetch(&child, &plan.files, &[], &router, o.policy, o.conns, chunks, &|_| {});
    let timer = async {
        tokio::time::sleep(limit).await;
        child.cancel();
        std::future::pending::<()>().await;
    };
    // The limit cancels the work, which then stops its streams and returns.
    let result = tokio::select! { r = work => r, () = timer => unreachable!() };
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let mut router = router.into_inner().unwrap();
    let now = Instant::now();
    Ok(Measured {
        report: router.report(now),
        received: router.received(),
        secs: (now - start).as_secs_f64(),
        // The time limit is not a failure of the route.
        error: result.err().filter(|e| !matches!(e, Error::Cancelled)).map(|e| e.to_string()),
        flow: router.flow(now),
    })
}
fn mbps(bytes: f64, secs: f64) -> f64 {
    (bytes / secs.max(1e-9) / 1e4).round() / 100.0
}

pub async fn run(cancel: &CancellationToken, plan: Plan, location: &str, o: &Options) -> Result<Value> {
    let mut alone = Vec::new();
    // Name, MB/s per connection and MB/s in total of every route that sent valid data.
    let mut speeds: Vec<(String, f64, f64)> = Vec::new();
    for (i, route) in plan.routes.iter().enumerate() {
        let Some(first) = plan.files.first() else {
            break;
        };
        let single = Plan {
            routes: vec![route.clone()],
            files: vec![RoutedFile {
                dst: first.dst.clone(),
                size: first.size,
                chunk_sha: first.chunk_sha.clone(),
                sources: vec![first.sources[i].clone()],
            }],
            start: Some(route.name.clone()),
            reason: "measured alone".into(),
        };
        let m = measure(cancel, &single, o, o.chunks, o.limit).await?;
        let stats = &m.report.routes[0];
        let conn = m.flow[0].map_or(0.0, |f| mbps(f, 1.0));
        let total = mbps(m.received as f64, m.secs);
        if stats.verified_chunks > 0 {
            speeds.push((route.name.clone(), conn, total));
        }
        alone.push(json!({
            "route": route.name,
            "seconds": m.secs,
            "first_byte_ms": stats.first_byte_ms,
            "conn_mbps": conn,
            "total_mbps": total,
            "verified_chunks": stats.verified_chunks,
            "verified_bytes": stats.verified_bytes,
            "received_bytes": m.received,
            "discarded_bytes": m.report.discarded_bytes,
            "unfinished_bytes": m.report.unfinished_bytes,
            "failures": stats.failures,
            "dropped": stats.dropped,
            "error": m.error,
        }));
    }
    let m = measure(cancel, &plan, o, o.combined_chunks, o.combined_limit).await?;
    let fastest = |by: fn(&(String, f64, f64)) -> f64| speeds.iter().max_by(|a, b| by(a).total_cmp(&by(b))).map(|s| s.0.clone());
    Ok(json!({
        "version": crate::VERSION,
        "location": location,
        "conns": o.conns,
        "policy": o.policy,
        "alone": alone,
        "combined": {
            "seconds": m.secs,
            "complete": m.report.verified_bytes as u64 == plan.bytes(o.combined_chunks),
            "total_mbps": mbps(m.received as f64, m.secs),
            "received_bytes": m.received,
            "error": m.error,
            "routes": m.report,
        },
        "pick": {
            "by_location": plan.start,
            "location_reason": plan.reason,
            // The router compares speed per connection, then checks the total.
            "by_connection_speed": fastest(|s| s.1),
            "by_total_speed": fastest(|s| s.2),
            "router_ended_with": m.report.current,
        },
    }))
}
