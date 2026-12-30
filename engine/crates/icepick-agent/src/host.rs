//! What the machine does now, read from files of the kernel. It starts no process.
//!
//! In a container `/proc` shows the whole host, also what other customers do on it. The limits and
//! the use of our own container are in its cgroup. Where both exist, the cgroup counts.
use crate::{Error, Result, process::parse_cgroup_memory_limit};
use icepick_proto::{
    Host,
    catalog::{ComputeCap, GpuArch, VramTier},
};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, Instant},
};

/// Query name, total VRAM (MiB), and CUDA compute capability from `nvidia-smi`.
pub const GPU_PROBE_ARGS: [&str; 2] = ["--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"];
const GPU_PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Hardware identity, architecture, and VRAM tier of GPU 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuHardware {
    pub name: String,
    pub vram_total_mib: i64,
    /// Present when `nvidia-smi` reports the 3rd `compute_cap` column; `None` for 2-column output.
    pub compute_cap: Option<ComputeCap>,
    /// Classified GPU architecture when `compute_cap` is known.
    pub arch: Option<GpuArch>,
    pub tier: VramTier,
}

/// Parse one line of `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits`
/// (or legacy 2-column `name,memory.total` output in mocks/tests) and classify architecture and VRAM tier.
pub fn parse_gpu_probe(csv: &str) -> Result<GpuHardware> {
    let line = csv.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or_default();
    let fields: Vec<&str> = line.split(',').map(str::trim).collect();
    if !matches!(fields.len(), 2 | 3)
        || fields[0].is_empty()
        || fields[0].starts_with('[')
        || fields[1].is_empty()
        || fields[1].starts_with('[')
    {
        return Err(Error::msg(format!(
            "nvidia-smi gpu probe: want 2 or 3 fields (name, memory.total[, compute_cap]), got {line:?}"
        )));
    }
    let name = fields[0].to_owned();
    let vram_total_mib = fields[1]
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.round() as i64)
        .ok_or_else(|| Error::msg(format!("nvidia-smi gpu probe: bad memory.total {:?} in {line:?}", fields[1])))?;
    let (compute_cap, arch) = if fields.len() == 3 && !fields[2].starts_with('[') {
        let cc = ComputeCap::parse(fields[2])
            .ok_or_else(|| Error::msg(format!("nvidia-smi gpu probe: bad compute_cap {:?} in {line:?}", fields[2])))?;
        let arch = GpuArch::from_compute_cap(cc).map_err(|msg| Error::msg(format!("{msg} ({name})")))?;
        (Some(cc), Some(arch))
    } else {
        (None, None)
    };
    let tier = VramTier::from_vram_mib(vram_total_mib).map_err(|msg| Error::msg(format!("{msg} ({name})")))?;
    Ok(GpuHardware {
        name,
        vram_total_mib,
        compute_cap,
        arch,
        tier,
    })
}

/// Probe GPU 0 via `nvidia-smi` and classify its architecture and VRAM tier.
pub async fn probe_gpu(nvidia_smi: &Path) -> Result<GpuHardware> {
    let binary = if nvidia_smi.as_os_str().is_empty() {
        Path::new("nvidia-smi")
    } else {
        nvidia_smi
    };
    let output = tokio::time::timeout(
        GPU_PROBE_TIMEOUT,
        tokio::process::Command::new(binary)
            .args(GPU_PROBE_ARGS)
            .env_clear()
            .envs(crate::process::clean_env())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| Error::msg("nvidia-smi gpu probe: timeout"))??;
    if !output.status.success() {
        return Err(Error::msg(format!("nvidia-smi gpu probe: {}", output.status)));
    }
    parse_gpu_probe(&String::from_utf8_lossy(&output.stdout))
}

/// Best-effort GPU probe for startup: returns `Ok(None)` if `nvidia-smi` is absent or the driver
/// is not yet initialized, `Ok(Some(hw))` for a supported GPU, and `Err(...)` immediately if
/// `nvidia-smi` reports an unsupported GPU architecture or insufficient VRAM.
pub async fn probe_gpu_if_present(nvidia_smi: &Path) -> Result<Option<GpuHardware>> {
    let binary = if nvidia_smi.as_os_str().is_empty() {
        Path::new("nvidia-smi")
    } else {
        nvidia_smi
    };
    let output = match tokio::time::timeout(
        GPU_PROBE_TIMEOUT,
        tokio::process::Command::new(binary)
            .args(GPU_PROBE_ARGS)
            .env_clear()
            .envs(crate::process::clean_env())
            .kill_on_drop(true)
            .output(),
    )
    .await
    {
        Ok(Ok(out)) => out,
        Ok(Err(_)) | Err(_) => return Ok(None),
    };
    if !output.status.success() {
        return Ok(None);
    }
    parse_gpu_probe(&String::from_utf8_lossy(&output.stdout)).map(Some)
}

/// Rates over a shorter time than this say little, so the last ones stay.
const MIN_INTERVAL: Duration = Duration::from_secs(1);
const MIB: u64 = 1024 * 1024;

pub struct HostReader {
    proc_dir: PathBuf,
    cgroup_dir: PathBuf,
    model_dir: PathBuf,
    start: Instant,
    cpu_model: OnceLock<Option<String>>,
    last: Mutex<Option<(Counters, Rates)>>,
}
struct Counters {
    at: Instant,
    cpu: Option<Cpu>,
    net: Option<Net>,
}
/// Used and possible processor time since some fixed moment. Only differences have a meaning.
#[derive(Clone, Copy)]
struct Cpu {
    used: f64,
    possible: f64,
}
#[derive(Clone, Copy)]
struct Net {
    down: u64,
    up: u64,
}
#[derive(Clone, Copy, Default)]
struct Rates {
    cpu_pct: Option<f64>,
    down_kb_s: Option<f64>,
    up_kb_s: Option<f64>,
}

impl HostReader {
    pub fn new(proc_dir: PathBuf, cgroup_dir: PathBuf, model_dir: PathBuf) -> Self {
        Self {
            proc_dir,
            cgroup_dir,
            model_dir,
            start: Instant::now(),
            cpu_model: OnceLock::new(),
            last: Mutex::new(None),
        }
    }
    /// The readers of a rented machine.
    pub fn pod(model_dir: &str) -> Self {
        Self::new("/proc".into(), "/sys/fs/cgroup".into(), model_dir.into())
    }
    /// Load and memory are required, like before 0.1.1. The rest is left out if it is not known.
    pub fn read(&self) -> Result<Host> {
        self.read_at(Instant::now())
    }
    fn read_at(&self, now: Instant) -> Result<Host> {
        let mut host = parse_host(
            &fs::read_to_string(self.proc_dir.join("loadavg"))?,
            &fs::read_to_string(self.proc_dir.join("meminfo"))?,
        )?;
        if let Some((used, limit)) = self.cgroup_memory()
            && mb(limit) < host.mem_total_mb
        {
            (host.mem_used_mb, host.mem_total_mb) = (mb(used), mb(limit));
        }
        // Counts the processors we are allowed on and the quota of the cgroup, not the whole host.
        let threads = std::thread::available_parallelism().ok().map(|n| n.get());
        host.threads = threads.map(|n| n as i64);
        host.cpu_model = self
            .cpu_model
            .get_or_init(|| cpu_model(&self.proc_dir.join("cpuinfo")))
            .clone();
        if let Some((used, total)) = disk(&self.model_dir) {
            host.disk_used_mb = Some(mb(used));
            host.disk_total_mb = Some(mb(total));
        }
        let rates = self.rates(threads, now);
        host.cpu_pct = rates.cpu_pct;
        host.net_down_kb_s = rates.down_kb_s;
        host.net_up_kb_s = rates.up_kb_s;
        Ok(host)
    }
    /// Memory use without the file cache, and the limit. None without a limit.
    fn cgroup_memory(&self) -> Option<(u64, u64)> {
        let read = |name: &str| fs::read_to_string(self.cgroup_dir.join(name)).ok();
        let (limit, used, stat, prefix) = if let Some(limit) = read("memory.max") {
            (limit, read("memory.current")?, read("memory.stat")?, "")
        } else {
            let v1 = |name: &str| read(&format!("memory/memory.{name}"));
            let (used, stat) = (v1("usage_in_bytes")?, v1("stat")?);
            (v1("limit_in_bytes")?, used, stat, "total_")
        };
        let limit = parse_cgroup_memory_limit(&limit)?;
        // The kernel gives cached files back when somebody needs the memory. `MemAvailable` of the
        // host counts them as free too. The downloaded model alone would be 36 GB of "use".
        let cache: u64 = ["active_file", "inactive_file"]
            .iter()
            .filter_map(|key| number(&stat, &format!("{prefix}{key}")))
            .sum();
        let used: u64 = used.trim().parse().ok()?;
        Some((used.saturating_sub(cache), limit))
    }
    fn rates(&self, threads: Option<usize>, at: Instant) -> Rates {
        let mut last = self.last.lock().unwrap();
        if let Some((counters, rates)) = &*last
            && at.saturating_duration_since(counters.at) < MIN_INTERVAL
        {
            return *rates;
        }
        let now = Counters {
            at,
            cpu: self.cpu(threads, at),
            net: self.net(),
        };
        let rates = last.as_ref().map_or_else(Rates::default, |(before, _)| {
            let seconds = (now.at - before.at).as_secs_f64();
            let kb_s = |now: u64, before: u64| now.saturating_sub(before) as f64 / 1000.0 / seconds;
            let net = now.net.zip(before.net);
            Rates {
                cpu_pct: now.cpu.zip(before.cpu).and_then(|(now, before)| {
                    let possible = now.possible - before.possible;
                    let pct = (now.used - before.used) / possible * 100.0;
                    (possible > 0.0).then_some(pct.clamp(0.0, 100.0))
                }),
                down_kb_s: net.map(|(now, before)| kb_s(now.down, before.down)),
                up_kb_s: net.map(|(now, before)| kb_s(now.up, before.up)),
            }
        });
        *last = Some((now, rates));
        rates
    }
    /// Our container against the threads it may use. Without a cgroup the whole host against all
    /// its threads: then work of others counts too.
    fn cpu(&self, threads: Option<usize>, at: Instant) -> Option<Cpu> {
        let read = |name: &str| fs::read_to_string(self.cgroup_dir.join(name)).ok();
        let v2 = || Some(number(&read("cpu.stat")?, "usage_usec")? as f64 / 1e6);
        let v1 = || {
            let ns = read("cpuacct/cpuacct.usage")?;
            Some(ns.trim().parse::<f64>().ok()? / 1e9)
        };
        if let (Some(used), Some(threads)) = (v2().or_else(v1), threads) {
            let possible = at.duration_since(self.start).as_secs_f64() * threads as f64;
            return Some(Cpu { used, possible });
        }
        let stat = fs::read_to_string(self.proc_dir.join("stat")).ok()?;
        // user nice system idle iowait irq softirq steal, then guest times that user includes
        let ticks: Vec<f64> = stat
            .lines()
            .next()?
            .strip_prefix("cpu ")?
            .split_whitespace()
            .take(8)
            .map(|n| n.parse().ok())
            .collect::<Option<_>>()?;
        let possible = ticks.iter().sum::<f64>();
        let idle = ticks.get(3)? + ticks.get(4)?;
        Some(Cpu {
            used: possible - idle,
            possible,
        })
    }
    /// The interface that leads to the internet. A container has only that one. A host also has
    /// bridges, and the same bytes would count again there. Without a default route: all but `lo`.
    fn net(&self) -> Option<Net> {
        let route = fs::read_to_string(self.proc_dir.join("net/route")).unwrap_or_default();
        let default = route.lines().skip(1).find_map(|line| {
            let mut fields = line.split_whitespace();
            let name = fields.next()?;
            (fields.next()? == "00000000").then_some(name)
        });
        let dev = fs::read_to_string(self.proc_dir.join("net/dev")).ok()?;
        let mut sum = None;
        for line in dev.lines() {
            let Some((name, counters)) = line.split_once(':') else {
                continue; // the two title lines
            };
            let name = name.trim();
            if default.map_or(name == "lo", |default| name != default) {
                continue;
            }
            let bytes: Vec<u64> = counters.split_whitespace().map_while(|n| n.parse().ok()).collect();
            let (down, up) = (bytes.first()?, bytes.get(8)?);
            let net = sum.get_or_insert(Net { down: 0, up: 0 });
            net.down += down;
            net.up += up;
        }
        sum
    }
}

fn mb(bytes: u64) -> i64 {
    (bytes / MIB) as i64
}
/// The number after `key` in lines like `usage_usec 123`.
fn number(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let (name, value) = line.split_once(' ')?;
        (name == key).then(|| value.trim().parse().ok())?
    })
}
/// Read once, and only the first lines: older kernels interrupt every processor of the host to
/// answer this, also the ones that the engine works on.
fn cpu_model(path: &Path) -> Option<String> {
    BufReader::with_capacity(1024, fs::File::open(path).ok()?)
        .lines()
        .map_while(std::result::Result::ok)
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == "model name").then(|| value.trim().to_owned())
        })
}
/// Used and total bytes. The folder appears with the download, on the file system of its parent.
fn disk(dir: &Path) -> Option<(u64, u64)> {
    let stat = dir.ancestors().find_map(|dir| nix::sys::statvfs::statvfs(dir).ok())?;
    let used = stat.blocks().saturating_sub(stat.blocks_free());
    Some((used * stat.fragment_size(), stat.blocks() * stat.fragment_size()))
}

fn parse_host(loadavg: &str, meminfo: &str) -> Result<Host> {
    let fields = loadavg.split_whitespace().collect::<Vec<_>>();
    if fields.len() < 3 {
        return Err(Error::msg(format!("loadavg: bad {loadavg:?}")));
    }
    let mut loads = [0.0; 3];
    for (load, field) in loads.iter_mut().zip(&fields[..3]) {
        *load = field.parse().map_err(|_| Error::msg(format!("loadavg: bad {loadavg:?}")))?;
    }
    let mut memory = BTreeMap::new();
    for line in meminfo.lines() {
        let mut fields = line.split_whitespace();
        if let (Some(key), Some(value)) = (fields.next(), fields.next())
            && let Ok(value) = value.parse::<i64>()
        {
            memory.insert(key.trim_end_matches(':'), value);
        }
    }
    let (Some(total), Some(available)) = (memory.get("MemTotal"), memory.get("MemAvailable")) else {
        return Err(Error::msg("meminfo: missing MemTotal/MemAvailable"));
    };
    Ok(Host {
        load1: loads[0],
        load5: loads[1],
        load15: loads[2],
        mem_total_mb: total / 1024,
        mem_used_mb: (total - available) / 1024,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMORY: &str = "MemTotal: 461373440 kB\nMemFree: 271000000 kB\nMemAvailable: 391000000 kB\n";
    const GIB: u64 = 1024 * MIB;

    /// A folder that looks like the files of the kernel.
    struct Machine(tempfile::TempDir);
    impl Machine {
        fn new() -> Self {
            let machine = Self(tempfile::tempdir().unwrap());
            machine.write("proc/loadavg", "0.5 0.4 0.3 1/2 3");
            machine.write("proc/meminfo", MEMORY);
            machine
        }
        fn write(&self, name: &str, text: impl AsRef<[u8]>) {
            let path = self.0.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
        fn net(&self, eth0: (u64, u64)) {
            let line = |name: &str, (down, up): (u64, u64)| format!("{name:>7}: {down} 10 0 0 0 0 0 0 {up} 9 0 0 0 0 0 0\n");
            let dev = "Inter-|   Receive    |  Transmit\n face |bytes packets|bytes packets\n".to_owned()
                + &line("lo", (eth0.0 * 7, eth0.1 * 7))
                + &line("docker0", eth0)
                + &line("eth0", eth0);
            self.write("proc/net/dev", dev);
        }
        fn reader(&self) -> HostReader {
            let dir = self.0.path();
            HostReader::new(dir.join("proc"), dir.join("cgroup"), dir.join("models/later"))
        }
    }
    fn near(got: Option<f64>, want: f64) {
        let got = got.expect("a value");
        assert!((got - want).abs() < 1e-6, "{got} is not {want}");
    }
    const LATER: Duration = Duration::from_secs(10);

    #[test]
    fn load_and_memory_of_the_host() {
        assert_eq!(
            super::parse_host("1.20 0.90 0.70 2/1234 5678\n", MEMORY).unwrap(),
            Host {
                load1: 1.2,
                load5: 0.9,
                load15: 0.7,
                mem_total_mb: 461373440 / 1024,
                mem_used_mb: (461373440 - 391000000) / 1024,
                ..Default::default()
            }
        );
        assert!(super::parse_host("x", MEMORY).is_err());
        assert!(super::parse_host("1 1 1", "MemTotal: 5 kB\n").is_err());
    }
    #[test]
    fn memory_of_the_container() {
        let host = ((461373440 - 391000000) / 1024, 461373440 / 1024, "without a limit");
        let ours = (10 * 1024, 64 * 1024, "with a limit");
        let stat = |prefix: &str| {
            format!(
                "anon 1\nfile {}\n{prefix}inactive_file {}\n{prefix}active_file {}\n",
                36 * GIB,
                30 * GIB,
                6 * GIB
            )
        };
        let cases: [(&[(&str, String)], _); 5] = [
            (&[], host),
            (
                &[
                    ("memory.max", "max\n".into()),
                    ("memory.current", format!("{}\n", 46 * GIB)),
                    ("memory.stat", stat("")),
                ],
                host,
            ),
            (
                &[
                    ("memory.max", format!("{}\n", 64 * GIB)),
                    ("memory.current", format!("{}\n", 46 * GIB)),
                    ("memory.stat", stat("")),
                ],
                ours,
            ),
            // A limit above the memory of the host limits nothing.
            (
                &[
                    ("memory.max", format!("{}\n", 900 * GIB)),
                    ("memory.current", format!("{}\n", 46 * GIB)),
                    ("memory.stat", stat("")),
                ],
                host,
            ),
            // Version 1 of the cgroups. `inactive_file` alone is there without child groups.
            (
                &[
                    ("memory/memory.limit_in_bytes", format!("{}\n", 64 * GIB)),
                    ("memory/memory.usage_in_bytes", format!("{}\n", 46 * GIB)),
                    (
                        "memory/memory.stat",
                        "inactive_file 5\nactive_file 5\n".to_owned() + &stat("total_"),
                    ),
                ],
                ours,
            ),
        ];
        for (files, (used, total, name)) in cases {
            let machine = Machine::new();
            for (file, text) in files {
                machine.write(&format!("cgroup/{file}"), text);
            }
            let host = machine.reader().read().unwrap();
            assert_eq!((host.mem_used_mb, host.mem_total_mb), (used, total), "{name}");
        }
    }
    #[test]
    fn processor_of_the_container() {
        let threads = std::thread::available_parallelism().unwrap().get() as u64;
        // A quarter of what we may use, over 10 s, in both versions of the cgroups.
        let used = 10 * threads * 250_000;
        for (file, prefix, scale) in [
            ("cgroup/cpu.stat", "usage_usec ", 1),
            ("cgroup/cpuacct/cpuacct.usage", "", 1000),
        ] {
            let machine = Machine::new();
            // The rest of the host is busy. That is not ours.
            machine.write("proc/stat", "cpu  100 0 0 0 0 0 0 0 0 0\n");
            machine.write(file, format!("{prefix}{}\n", 5_000_000 * scale));
            let reader = machine.reader();
            let now = reader.start;
            let first = reader.read_at(now).unwrap();
            assert_eq!(first.cpu_pct, None, "one reading has no rate");
            assert_eq!(first.threads, Some(threads as i64));
            machine.write(file, format!("{prefix}{}\n", (5_000_000 + used) * scale));
            near(reader.read_at(now + LATER).unwrap().cpu_pct, 25.0);
        }
    }
    #[test]
    fn processor_of_the_host_without_a_cgroup() {
        let machine = Machine::new();
        // Guest time is a part of user time and must not count twice.
        machine.write("proc/stat", "cpu  1000 0 500 8000 500 0 0 0 900 0\ncpu0 1\n");
        let reader = machine.reader();
        let now = reader.start;
        reader.read().unwrap();
        machine.write("proc/stat", "cpu  1200 0 600 8500 700 0 0 0 1100 0\ncpu0 1\n");
        near(reader.read_at(now + LATER).unwrap().cpu_pct, 30.0);
    }
    #[test]
    fn network_of_the_way_out() {
        let route = "Iface\tDestination\tGateway \tFlags\neth0\t0011AC\t0\t1\neth0\t00000000\t010011AC\t3\n";
        for (route, factor) in [(route, 1.0), ("", 2.0)] {
            let machine = Machine::new();
            machine.write("proc/net/route", route);
            machine.net((5_000, 1_000));
            let reader = machine.reader();
            let now = reader.start;
            assert_eq!(reader.read_at(now).unwrap().net_down_kb_s, None);
            machine.net((5_000 + 280_000_000, 1_000 + 40_000));
            let host = reader.read_at(now + LATER).unwrap();
            near(host.net_down_kb_s, 28_000.0 * factor);
            near(host.net_up_kb_s, 4.0 * factor);
            // A second reading right after it keeps the rates.
            machine.net((900_000_000, 900_000_000));
            let again = reader.read_at(now + LATER + MIN_INTERVAL / 2).unwrap();
            assert_eq!(again.net_down_kb_s, host.net_down_kb_s);
            assert_eq!(again.net_up_kb_s, host.net_up_kb_s);
            // The counters start again, for example with a new interface.
            machine.net((0, 0));
            let host = reader.read_at(now + 2 * LATER).unwrap();
            assert_eq!(host.net_down_kb_s, Some(0.0));
        }
    }
    #[test]
    fn processor_name_and_disk() {
        let machine = Machine::new();
        let cpu = |name: &str| format!("processor\t: 0\nmodel name\t: {name}\nflags\t\t: fpu\n\n");
        machine.write("proc/cpuinfo", cpu("AMD EPYC 7302P 16-Core Processor") + &cpu("x"));
        let reader = machine.reader();
        let host = reader.read().unwrap();
        assert_eq!(host.cpu_model.as_deref(), Some("AMD EPYC 7302P 16-Core Processor"));
        // The model folder does not exist yet.
        let (used, total) = (host.disk_used_mb.unwrap(), host.disk_total_mb.unwrap());
        assert!(0 <= used && used <= total && total > 0, "{used} of {total}");
        // The name is read once.
        machine.write("proc/cpuinfo", cpu("other"));
        assert_eq!(reader.read().unwrap().cpu_model, host.cpu_model);
    }
    #[test]
    fn unknown_values_are_left_out() {
        let machine = Machine::new();
        machine.write("proc/stat", "cpu  1 2 x\n");
        machine.write("proc/net/dev", "nonsense\n");
        machine.write("cgroup/memory.max", "5\n");
        let reader = machine.reader();
        let now = reader.start;
        reader.read_at(now).unwrap();
        let json = serde_json::to_value(reader.read_at(now + LATER).unwrap()).unwrap();
        let keys: Vec<_> = json.as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            [
                "disk_total_mb",
                "disk_used_mb",
                "load1",
                "load15",
                "load5",
                "mem_total_mb",
                "mem_used_mb",
                "threads"
            ]
        );
    }
    /// The real files of the machine that runs the tests.
    #[test]
    fn this_machine() {
        let reader = HostReader::pod("/models");
        reader.read().unwrap();
        std::thread::sleep(MIN_INTERVAL);
        let host = reader.read().unwrap();
        assert!(host.mem_total_mb > 0 && host.mem_used_mb <= host.mem_total_mb);
        assert!((0.0..=100.0).contains(&host.cpu_pct.unwrap()));
        assert!(host.threads.unwrap() > 0 && host.disk_total_mb.unwrap() > 0);
    }
    #[test]
    fn gpu_probe_classifies_blackwell_pro_and_ampere_ada_and_2col_mocks() {
        // Blackwell PRO 4000 (24 GB sm_120): must be accepted as BlackwellSm120 + Gb24!
        let pro4000 = parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0\n").unwrap();
        assert_eq!(
            pro4000,
            GpuHardware {
                name: "NVIDIA RTX PRO 4000 Blackwell".into(),
                vram_total_mib: 24_467,
                compute_cap: Some(ComputeCap::BLACKWELL_SM120),
                arch: Some(GpuArch::BlackwellSm120),
                tier: VramTier::Gb24,
            }
        );

        // RTX 5090, RTX PRO 4500 (32 GB), RTX PRO 5000 (48/72 GB), RTX PRO 6000 (96 GB).
        for (line, vram) in [
            ("NVIDIA GeForce RTX 5090, 32607, 12.0\n", 32_607),
            ("NVIDIA RTX PRO 4500 Blackwell, 32619, 12.0\n", 32_619),
            ("NVIDIA RTX PRO 5000 Blackwell, 49140, 12.0\n", 49_140),
            ("NVIDIA RTX PRO 5000 72GB Blackwell, 73728, 12.0\n", 73_728),
            ("NVIDIA RTX PRO 6000 Blackwell, 97887, 12.0\n", 97_887),
        ] {
            let hw = parse_gpu_probe(line).unwrap();
            assert_eq!(hw.vram_total_mib, vram);
            assert_eq!(hw.compute_cap, Some(ComputeCap::BLACKWELL_SM120));
            assert_eq!(hw.arch, Some(GpuArch::BlackwellSm120));
            assert_eq!(hw.tier, VramTier::Gb32Plus);
        }

        // Ampere sm_86 and Ada sm_89 cards (24 GB, 48 GB).
        for (line, want_vram, want_arch, want_tier) in [
            (
                "NVIDIA GeForce RTX 3090, 24576, 8.6\n",
                24_576,
                GpuArch::AmpereSm86,
                VramTier::Gb24,
            ),
            ("NVIDIA RTX A5000, 24564, 8.6\n", 24_564, GpuArch::AmpereSm86, VramTier::Gb24),
            (
                "NVIDIA GeForce RTX 4090, 24564.0, 8.9\n",
                24_564,
                GpuArch::AdaSm89,
                VramTier::Gb24,
            ),
            (
                "NVIDIA RTX A6000, 49140, 8.6\n",
                49_140,
                GpuArch::AmpereSm86,
                VramTier::Gb32Plus,
            ),
            ("NVIDIA A40, 46068, 8.6\n", 46_068, GpuArch::AmpereSm86, VramTier::Gb32Plus),
        ] {
            let hw = parse_gpu_probe(line).unwrap();
            assert_eq!(hw.vram_total_mib, want_vram, "{line}");
            assert_eq!(hw.arch, Some(want_arch), "{line}");
            assert_eq!(hw.tier, want_tier, "{line}");
        }

        // Graceful 2-column output in mocks/tests and [N/A] compute_cap.
        let two_col_5090 = parse_gpu_probe("NVIDIA GeForce RTX 5090, 32607\n").unwrap();
        assert_eq!(
            two_col_5090,
            GpuHardware {
                name: "NVIDIA GeForce RTX 5090".into(),
                vram_total_mib: 32_607,
                compute_cap: None,
                arch: None,
                tier: VramTier::Gb32Plus,
            }
        );
        let two_col_24gb = parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467\n").unwrap();
        assert_eq!(two_col_24gb.tier, VramTier::Gb24);
        assert_eq!(two_col_24gb.arch, None);
        let na_cc = parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467, [N/A]\n").unwrap();
        assert_eq!(na_cc.tier, VramTier::Gb24);
        assert_eq!(na_cc.compute_cap, None);

        // Multi-line output uses GPU 0.
        let multi =
            parse_gpu_probe("NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0\nNVIDIA GeForce RTX 5090, 32607, 12.0\n").unwrap();
        assert_eq!(multi.tier, VramTier::Gb24);

        // Unsupported VRAM (< 22 GiB) or architecture must fail with a clear message.
        for bad in [
            "NVIDIA RTX A4500, 20475, 8.6\n",
            "NVIDIA RTX 4000 Ada Generation, 20475, 8.9\n",
            "NVIDIA GeForce RTX 5080, 16303, 12.0\n",
            "NVIDIA GeForce RTX 4080, 16376, 8.9\n",
            "NVIDIA GeForce RTX 3080, 10240, 8.6\n",
            "NVIDIA GeForce RTX 2080 Ti, 11264, 7.5\n",
            "Tesla T4, 15360, 7.5\n",
            "NVIDIA A100-SXM4-80GB, 81920, 8.0\n",
            "NVIDIA GeForce RTX 4090, [N/A], 8.9\n",
            "NVIDIA GeForce RTX 5090, 32607, \n",
            "NVIDIA GeForce RTX 5090, 32607, bogus\n",
            "malformed",
            "",
        ] {
            assert!(parse_gpu_probe(bad).is_err(), "{bad:?}");
        }
    }
    #[tokio::test]
    async fn probe_gpu_runs_fake_nvidia_smi_and_handles_missing_binary() {
        let dir = tempfile::tempdir().unwrap();
        for (file, line, want_arch, want_tier) in [
            (
                "smi-pro4000",
                "NVIDIA RTX PRO 4000 Blackwell, 24467, 12.0",
                Some(GpuArch::BlackwellSm120),
                VramTier::Gb24,
            ),
            (
                "smi-pro4500",
                "NVIDIA RTX PRO 4500 Blackwell, 32619, 12.0",
                Some(GpuArch::BlackwellSm120),
                VramTier::Gb32Plus,
            ),
            (
                "smi-pro5000",
                "NVIDIA RTX PRO 5000 Blackwell, 49140, 12.0",
                Some(GpuArch::BlackwellSm120),
                VramTier::Gb32Plus,
            ),
            (
                "smi-5090",
                "NVIDIA GeForce RTX 5090, 32607, 12.0",
                Some(GpuArch::BlackwellSm120),
                VramTier::Gb32Plus,
            ),
            ("smi-2col", "NVIDIA GeForce RTX 5090, 32607", None, VramTier::Gb32Plus),
        ] {
            let smi = dir.path().join(file);
            crate::testutil::write_program(&smi, &format!("#!/bin/sh\necho '{line}'\n"));
            let hw = probe_gpu(&smi).await.unwrap();
            assert_eq!((hw.arch, hw.tier), (want_arch, want_tier));
            assert_eq!(probe_gpu_if_present(&smi).await.unwrap(), Some(hw));
        }

        // Unsupported card returned by nvidia-smi is an immediate error, not None.
        let bad_smi = dir.path().join("smi-5080");
        crate::testutil::write_program(&bad_smi, "#!/bin/sh\necho 'NVIDIA GeForce RTX 5080, 16303, 12.0'\n");
        let err = probe_gpu_if_present(&bad_smi).await.unwrap_err();
        assert!(err.to_string().contains("unsupported GPU"), "{err}");

        // Missing binary returns Ok(None) so startup falls back to llama-server --list-devices.
        assert_eq!(
            probe_gpu_if_present(&dir.path().join("no-such-nvidia-smi")).await.unwrap(),
            None
        );
    }
}
