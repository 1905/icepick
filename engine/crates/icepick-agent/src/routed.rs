//! Downloads model files over several routes at once. `routes::Router` decides, this
//! module moves the bytes: one connection per chunk, hashed on the way to the disk.
//! A chunk that changes routes continues at the byte where it stopped, and only the
//! pinned digest of the whole chunk gives any route credit.
use crate::{
    Error, Result,
    download::{Ramp, Shard, ShardPool, cancelled, sleep, tuning},
    r2::{R2Source, Region},
    routes::{Failure, HostCheck, Lease, Policy, RouteSpec, Router},
    runner::Download,
    source::{ChunkSource, HttpSource, Source},
};
use async_trait::async_trait;
use futures_util::{StreamExt, future::join_all, stream};
use icepick_proto::{DownloadProgress, DownloadRoutes, catalog::Model};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicI64, Ordering},
    },
    time::Duration,
};
use tokio::{
    fs::{File, OpenOptions},
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
    time::Instant,
};
use tokio_util::sync::CancellationToken;

/// The public origin of the files. It is always a route and never dropped for good.
pub const HUGGING_FACE: &str = "huggingface";
/// A chunk store that the user set with `ICEPICK_MODEL_BASE_URL`.
pub const BASE: &str = "base";

pub struct RoutedFile {
    pub dst: PathBuf,
    pub size: i64,
    pub chunk_sha: Vec<String>,
    /// One per route, in the order of `Plan::routes`.
    pub sources: Vec<Arc<dyn Source>>,
}
/// The routes of one download and the one to start with.
pub struct Plan {
    pub routes: Vec<RouteSpec>,
    pub files: Vec<RoutedFile>,
    pub start: Option<String>,
    pub reason: String,
}
/// The first route by location, and why.
pub fn start_route(regions: &[Region], location: &str) -> (Option<String>, String) {
    let location = location.trim();
    if location.is_empty() {
        return (None, "host location unknown".into());
    }
    let Some(label) = crate::location::nearest(location) else {
        return (None, format!("no region known for {location}"));
    };
    if regions.iter().any(|r| r.label == label) {
        (Some(label.into()), format!("nearest to {location}"))
    } else {
        let reason = format!("{label} is nearest to {location} but not configured");
        (None, reason)
    }
}
impl Plan {
    /// `base` is a user-set chunk store, if any.
    pub fn new(model: &Model, dir: &Path, regions: Vec<Region>, base: Option<&str>, location: &str) -> Self {
        let (start, reason) = match base {
            // One store for everybody, near the hosts through its cache. Hugging Face takes over if it is faster.
            Some(_) if regions.is_empty() => (Some(BASE.into()), "the chunk store".into()),
            None if regions.is_empty() => (Some(HUGGING_FACE.into()), "the only source".into()),
            _ => start_route(&regions, location),
        };
        let regions: Vec<_> = regions.into_iter().map(|r| (Arc::new(r), R2Source::client())).collect();
        let public = !model.repo.is_empty();
        let last = if public { HUGGING_FACE } else { BASE };
        let spec = |name: &str, private| RouteSpec {
            name: name.into(),
            private,
            keep: name == last,
        };
        let mut routes: Vec<_> = regions.iter().map(|(r, _)| spec(&r.label, true)).collect();
        routes.extend(base.map(|_| spec(BASE, false)));
        if public {
            routes.push(spec(HUGGING_FACE, false));
        }
        let files = model
            .files()
            .into_iter()
            .map(|f| {
                let mut sources: Vec<Arc<dyn Source>> = Vec::new();
                for (region, http) in &regions {
                    sources.push(Arc::new(R2Source::new(region.clone(), http.clone(), &f.sha256, f.size)));
                }
                if let Some(base) = base {
                    sources.push(Arc::new(ChunkSource::new(f.url(base), f.size)));
                }
                if public {
                    sources.push(Arc::new(HttpSource::http1(model.hf_url(&f.file))));
                }
                RoutedFile {
                    dst: dir.join(&f.file),
                    size: f.size,
                    chunk_sha: f.chunk_sha,
                    sources,
                }
            })
            .collect();
        Self {
            routes,
            files,
            start,
            reason,
        }
    }
}

struct Shared<'a> {
    cancel: &'a CancellationToken,
    router: &'a Mutex<Router>,
    /// Bytes in place, less those of restarted chunks.
    written: &'a AtomicI64,
    /// False for a benchmark, which only hashes.
    write: bool,
}
enum End {
    Complete,
    Moved,
    Failed(Failure),
}

/// Reads from one route until the chunk is complete, the router moves it, or it fails.
#[allow(clippy::too_many_arguments)]
async fn read_part(
    ctx: &Shared<'_>,
    key: (usize, i64),
    lease: &Lease,
    source: &dyn Source,
    mut out: Option<&mut File>,
    buf: &mut [u8],
    hash: &mut Sha256,
    pos: &mut i64,
    end: i64,
) -> Result<End> {
    let failed = |e: &Error| {
        tracing::warn!(service="icepick-agent", route=%source, file=key.0, offset=key.1, error=%e, "chunk request failed");
        match e {
            Error::Denied(_) => End::Failed(Failure::Denied),
            Error::Permanent(_) => End::Failed(Failure::Missing),
            _ => End::Failed(Failure::Transient),
        }
    };
    let opened = tokio::select! { biased;
        () = ctx.cancel.cancelled() => return Err(Error::Cancelled),
        () = lease.stop.cancelled() => return Ok(End::Moved),
        r = source.open(*pos, end - *pos) => r,
    };
    let mut body = match opened {
        Ok((body, _)) => body,
        Err(e) => return Ok(failed(&e)),
    };
    let mut first = true;
    while *pos < end {
        let limit = buf.len().min((end - *pos) as usize);
        let read = tokio::select! { biased;
            () = ctx.cancel.cancelled() => return Err(Error::Cancelled),
            () = lease.stop.cancelled() => return Ok(End::Moved),
            r = tokio::time::timeout(tuning().stall, body.read(&mut buf[..limit])) => r,
        };
        let n = match read {
            Ok(Ok(0)) => return Ok(failed(&Error::msg("short body"))),
            Ok(Ok(n)) => n,
            Ok(Err(e)) => return Ok(failed(&e.into())),
            Err(_) => return Ok(failed(&Error::msg("download stream stalled"))),
        };
        if std::mem::take(&mut first) {
            ctx.router.lock().unwrap().first_byte(key, Instant::now());
        }
        // Never interrupted: a stopped stream leaves only whole writes behind.
        if let Some(out) = out.as_deref_mut() {
            out.write_all(&buf[..n]).await?;
        }
        hash.update(&buf[..n]);
        *pos += n as i64;
        lease.received(n as u64);
        ctx.written.fetch_add(n as i64, Ordering::Relaxed);
    }
    Ok(End::Complete)
}

async fn fetch_chunk(
    ctx: &Shared<'_>,
    shard: Shard<'_>,
    path: &Path,
    file: &RoutedFile,
    start: i64,
    end: i64,
    sha: &str,
) -> Result<()> {
    let key = (shard.index, start);
    let mut pos = start;
    let mut hash = Sha256::new();
    loop {
        let slots = cancelled(ctx.cancel, async { Ok(shard.acquire().await) }).await?;
        let mut out = None;
        if ctx.write {
            let mut f = OpenOptions::new().write(true).open(path).await?;
            f.seek(std::io::SeekFrom::Start(pos as u64)).await?;
            out = Some(f);
        }
        let mut buf = vec![0; 1 << 20];
        // The connection slot stays with the chunk while it moves between routes.
        let wait = loop {
            let lease = ctx.router.lock().unwrap().begin(key, (end - pos) as u64, Instant::now())?;
            let source = file.sources[lease.route].as_ref();
            let ended = read_part(ctx, key, &lease, source, out.as_mut(), &mut buf, &mut hash, &mut pos, end).await;
            if let Some(f) = &mut out {
                f.flush().await?;
            }
            let ended = ended?;
            let now = Instant::now();
            let next = match ended {
                End::Complete if hex::encode(hash.finalize_reset()) == sha => {
                    ctx.router.lock().unwrap().verified(key, now);
                    return Ok(());
                }
                End::Complete => ctx.router.lock().unwrap().mismatch(key, now)?,
                End::Moved => ctx.router.lock().unwrap().moved(key, now)?,
                End::Failed(f) => ctx.router.lock().unwrap().failed(key, f, now)?,
            };
            if next.restart {
                ctx.written.fetch_sub(pos - start, Ordering::Relaxed);
                pos = start;
                hash = Sha256::new();
                if let Some(f) = &mut out {
                    f.seek(std::io::SeekFrom::Start(start as u64)).await?;
                }
            }
            if !next.wait.is_zero() {
                break next.wait;
            }
        };
        drop((out, buf, slots));
        sleep(ctx.cancel, wait).await?;
    }
}

/// Fetches up to `chunks` chunks of every file. `paths` is empty for a benchmark, which
/// writes nothing. Pending writes are finished before this returns, also on an error.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn fetch(
    cancel: &CancellationToken,
    files: &[RoutedFile],
    paths: &[PathBuf],
    router: &Mutex<Router>,
    policy: Policy,
    conns: usize,
    chunks: usize,
    on_tick: &(dyn Fn(i64) + Sync),
) -> Result<()> {
    let chunk = tuning().chunk;
    for f in files {
        if f.size <= 0 || chunk <= 0 || f.chunk_sha.len() as i64 != (f.size + chunk - 1) / chunk {
            return Err(Error::msg("routed download: invalid size or chunk table"));
        }
    }
    let pool = ShardPool::new(conns, files.len());
    if paths.is_empty() {
        // A benchmark compares routes at full concurrency from the start.
        pool.grow(conns);
    }
    let transfer = cancel.child_token();
    let written = AtomicI64::new(0);
    let ctx = Shared {
        cancel: &transfer,
        router,
        written: &written,
        write: !paths.is_empty(),
    };
    let (ctx, pool, none) = (&ctx, &pool, PathBuf::new());
    let work = join_all(files.iter().enumerate().map(|(index, f)| {
        let path = paths.get(index).unwrap_or(&none);
        let shard = Shard {
            pool,
            index,
            transport: None,
        };
        async move {
            let result = stream::iter(0..f.chunk_sha.len().min(chunks))
                .take_while(|_| std::future::ready(!ctx.cancel.is_cancelled()))
                .map(|i| {
                    let start = i as i64 * chunk;
                    let end = (start + chunk).min(f.size);
                    fetch_chunk(ctx, shard, path, f, start, end, &f.chunk_sha[i])
                })
                .buffer_unordered(conns.max(1))
                .fold(Ok(()), |first: Result<()>, result| {
                    if result.is_err() {
                        ctx.cancel.cancel();
                    }
                    std::future::ready(first.and(result))
                })
                .await;
            if result.is_ok() {
                pool.finish(index);
            }
            result
        }
    }));
    tokio::pin!(work);
    let mut ticker = tokio::time::interval(policy.tick);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    ticker.tick().await;
    // Above the initial streams, more connections are added only while they help.
    let mut ramp = Ramp::new(conns.max(1));
    let mut window = (Instant::now(), 0);
    let results = loop {
        tokio::select! {
            results = &mut work => break results,
            _ = ticker.tick() => {
                let now = Instant::now();
                let received = {
                    let mut router = router.lock().unwrap();
                    router.tick(now);
                    router.received()
                };
                if now - window.0 >= tuning().window {
                    let secs = (now - window.0).as_secs_f64();
                    let old = ramp.permits();
                    let new = ramp.on_window((received - window.1) as f64 / secs / 1e6);
                    pool.grow(new - old);
                    window = (now, received);
                }
                on_tick(written.load(Ordering::Relaxed));
            }
        }
    };
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let mut errors: Vec<_> = results.into_iter().filter_map(Result::err).collect();
    // One failure cancels the other files. Report the cause.
    errors.sort_by_key(|e| matches!(e, Error::Cancelled));
    errors.into_iter().next().map_or(Ok(()), Err)
}

pub struct RoutedDownload {
    pub plan: Plan,
    pub conns: usize,
    pub min_mbps: f64,
    pub slow_check_after: Duration,
    pub policy: Policy,
}
impl RoutedDownload {
    async fn stage(
        &self,
        cancel: &CancellationToken,
        router: &Mutex<Router>,
        parts: &[PathBuf],
        on_progress: &(dyn Fn(DownloadProgress) + Sync),
    ) -> Result<()> {
        for (part, f) in parts.iter().zip(&self.plan.files) {
            if let Some(parent) = part.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            File::create(part).await?.set_len(f.size as u64).await?;
        }
        let total: i64 = self.plan.files.iter().map(|f| f.size).sum();
        let start = Instant::now();
        let child = cancel.child_token();
        let _guard = child.clone().drop_guard();
        let check = HostCheck::new(self.slow_check_after, self.min_mbps, start);
        let check = Mutex::new(check);
        let too_slow = Mutex::new(None);
        let on_tick = |written: i64| {
            let now = Instant::now();
            let (routes, rejected) = {
                let mut router = router.lock().unwrap();
                let rejected = check.lock().unwrap().observe(&mut router, now);
                (router.report(now), rejected)
            };
            on_progress(DownloadProgress {
                // The final event with bytes == total comes after the files are in place.
                bytes: written.clamp(0, total - 1),
                total,
                mbps: written as f64 / start.elapsed().as_secs_f64().max(1e-9) / 1e6,
                verifying: false,
                source: routes.current.clone(),
                routes: Some(routes),
            });
            if let Some(e) = rejected {
                *too_slow.lock().unwrap() = Some(e);
                child.cancel();
            }
        };
        let result = fetch(
            &child,
            &self.plan.files,
            parts,
            router,
            self.policy,
            self.conns,
            usize::MAX,
            &on_tick,
        )
        .await;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if let Some(e) = too_slow.into_inner().unwrap() {
            return Err(Error::msg(e));
        }
        result?;
        let routes = router.lock().unwrap().report(Instant::now());
        for (part, f) in parts.iter().zip(&self.plan.files) {
            tokio::fs::rename(part, &f.dst).await?;
        }
        on_progress(DownloadProgress {
            bytes: total,
            total,
            mbps: total as f64 / start.elapsed().as_secs_f64().max(1e-9) / 1e6,
            verifying: false,
            source: routes.current.clone(),
            routes: Some(routes),
        });
        Ok(())
    }
}
#[async_trait]
impl Download for RoutedDownload {
    async fn run(&self, cancel: CancellationToken, on_progress: &(dyn Fn(DownloadProgress) + Sync)) -> Result<()> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let router = Mutex::new(self.plan.router(self.policy, usize::MAX));
        let parts: Vec<_> = self
            .plan
            .files
            .iter()
            .map(|f| PathBuf::from(format!("{}.part", f.dst.display())))
            .collect();
        let result = self.stage(&cancel, &router, &parts, on_progress).await;
        log_routes(&router.lock().unwrap().report(Instant::now()));
        if result.is_err() {
            for part in &parts {
                let _ = tokio::fs::remove_file(part).await;
            }
        }
        result
    }
}
impl Plan {
    /// Size of the first `chunks` chunks of every file.
    pub(crate) fn bytes(&self, chunks: usize) -> u64 {
        let part = |f: &RoutedFile| {
            let n = f.chunk_sha.len().min(chunks) as i64;
            (n * tuning().chunk).min(f.size) as u64
        };
        self.files.iter().map(part).sum()
    }
    /// A router for up to `chunks` chunks of every file.
    pub(crate) fn router(&self, policy: Policy, chunks: usize) -> Router {
        let count = self.files.iter().map(|f| f.chunk_sha.len().min(chunks));
        Router::new(
            policy,
            self.routes.clone(),
            self.start.as_deref(),
            self.reason.clone(),
            (count.sum(), self.bytes(chunks)),
            Instant::now(),
        )
    }
}
fn log_routes(r: &DownloadRoutes) {
    for route in &r.routes {
        tracing::info!(
            service = "icepick-agent",
            route = route.name,
            verified_bytes = route.verified_bytes,
            chunks = route.verified_chunks,
            failures = route.failures,
            slow_moves = route.slow_moves,
            mbps = route.mbps,
            conn_mbps = route.conn_mbps,
            first_byte_ms = route.first_byte_ms,
            share = route.share,
            dropped = route.dropped,
            "download route result"
        );
    }
    tracing::info!(
        service = "icepick-agent",
        start = r.start,
        start_reason = r.start_reason,
        end = r.current,
        switches = r.switches.len(),
        trials = r.trials,
        moves = r.moves,
        verified_bytes = r.verified_bytes,
        discarded_bytes = r.discarded_bytes,
        unfinished_bytes = r.unfinished_bytes,
        mbps = r.mbps,
        "download routes total"
    );
}

#[cfg(test)]
mod tests;
