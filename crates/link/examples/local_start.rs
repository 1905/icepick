//! A whole start on this computer in Docker, without a GPU and without a provider: the real engine from Hugging Face, the
//! real SSH line, our real program. It ends at the check of the GPU, because there is none. Costs nothing.
//!
//! `cargo run -p icepick-link --example local_start`. Needs Docker and OpenSSH.
use icepick_link::SshLauncher;
use icepick_model::{
    Error, Provider, Result, Secret, Settings, Usd,
    ports::{Launcher, Order, Plan, Pod},
    settings::ProviderSettings,
};
use std::{process::Command, time::Duration};
use tokio::time::{Instant, sleep, timeout};

const BOOT: &str = "00000000000e4a3e";

fn docker(args: &[&str], env: &[(String, String)]) -> Result<String> {
    let run = Command::new("docker").args(args).envs(env.iter().cloned()).output();
    let run = run.map_err(|e| Error::Other(format!("docker: {e}")))?;
    let text = |v: Vec<u8>| String::from_utf8_lossy(&v).trim().to_owned();
    if run.status.success() {
        Ok(text(run.stdout))
    } else {
        Err(Error::Other(text(run.stderr)))
    }
}
/// Deletes itself, whatever happens.
struct Container(String);
impl Drop for Container {
    fn drop(&mut self) {
        let gone = docker(&["rm", "-f", "-v", &self.0], &[]).is_ok();
        println!("container {}", if gone { "deleted" } else { "NOT deleted" });
    }
}
fn start(plan: &Plan) -> Result<Container> {
    let mut args = vec!["run", "-d", "-p", "127.0.0.1::2222", "--entrypoint", &plan.entrypoint[0]];
    // Only the names: docker takes the values from its own environment.
    plan.env.iter().for_each(|(name, _)| args.extend(["-e", name]));
    args.push(&plan.image);
    args.extend(plan.entrypoint[1..].iter().chain(&plan.command).map(String::as_str));
    docker(&args, &plan.env).map(Container)
}

#[tokio::main]
async fn main() -> Result<()> {
    let began = Instant::now();
    let say = |text: &str| println!("{:6.1} s  {text}", began.elapsed().as_secs_f32());
    let home = tempfile::tempdir().map_err(|e| Error::Other(e.to_string()))?;
    let launcher = SshLauncher::new(home.path());
    let mut offer = icepick_fakes::scenes::offer();
    // The machine has no way to delete itself on Lium, so nothing here calls a provider.
    offer.id.provider = Provider::Lium;
    let now = chrono::Utc::now();
    let order = Order {
        offer,
        ai: icepick_model::Ai::Qwen,
        boot_id: BOOT.into(),
        settings: ProviderSettings::default(),
        ends: now + chrono::TimeDelta::hours(1),
    };
    let settings = Settings {
        port: 8955,
        ..Settings::default()
    };

    let plan = launcher.plan(&order, &settings, &Secret::new("sk-ip-example")).await?;
    say(&format!(
        "plan: {} values, {} bytes",
        plan.env.len(),
        plan.env.iter().map(|(_, v)| v.len()).sum::<usize>()
    ));
    let container = start(&plan)?;
    say("container started");
    let port = docker(&["port", &container.0, "2222/tcp"], &[])?;
    let port = port
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
        .ok_or_else(|| Error::Other(format!("no port in {port}")))?;
    let ssh = Some(("127.0.0.1".into(), port));
    let pod = Pod {
        id: container.0.clone(),
        boot_id: BOOT.into(),
        running: true,
        ssh,
        price: Usd::ZERO,
        created: now,
        gpu_name: String::new(),
        deleting: false,
    };
    let line = timeout(Duration::from_secs(150), launcher.connect(&pod, &settings)).await;
    say(&docker(&["logs", &container.0], &[])?);
    let line = line.map_err(|_| Error::Silent("no line after 150 s".into()))??;
    say("connected");
    for _ in 0..3 {
        let report = line.report().await?;
        say(&format!(
            "{:?} {:?} memory {:?} MB",
            report.step, report.failure, report.machine.memory_mb
        ));
        sleep(Duration::from_secs(2)).await;
    }
    line.log_tail(5).await?.iter().for_each(|text| say(text));
    line.close().await;
    say("closed");
    Ok(())
}
