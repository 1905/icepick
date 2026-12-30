//! The one program that owns the session: the app, or `icepick serve`. Both put the same real parts together here, so whoever
//! comes next finds the files, the keys and a GPU that is on.
use async_trait::async_trait;
use icepick_control::Server;
use icepick_engine::{Engine, Parts};
use icepick_model::{
    Ai, Backend, Command, EDITION, Edition, Error, Phase, Result, Secret,
    ports::{Clock, Store, Tools},
};
use icepick_store::Dirs;
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

pub struct Owned {
    pub engine: Arc<Engine>,
    pub store: Arc<dyn Store>,
    /// What came from the program before Icepick. For the user, once.
    pub news: Option<String>,
    /// Other programs reach the session through it. Dropping it closes the door.
    pub server: Server,
}

/// Fails if another program owns the session. Works on the Tokio runtime of the caller.
pub async fn own(dirs: Dirs, clock: Arc<dyn Clock>) -> Result<Owned> {
    let (starts, socket) = (dirs.state.join("starts"), icepick_control::socket(&dirs.state));
    // On a Mac the keychain may ask the user first, so this can take a while.
    let opened = tokio::task::spawn_blocking(move || icepick_store::open(dirs)).await;
    let opened = opened.unwrap_or_else(|_| Err(Error::Other("Icepick could not open its files.".into())))?;
    let news = None;
    let store = opened.store.clone();
    let engine = Engine::start(Parts {
        providers: Arc::new(icepick_providers::Cloud::new()),
        launcher: Arc::new(icepick_link::SshLauncher::new(starts)),
        vault: opened.vault,
        store: opened.store,
        tools: Arc::new(Here {
            tools: opened.tools,
            icepick: icepick(
                EDITION,
                std::env::var_os("PATH").as_deref(),
                std::env::current_exe().ok().as_deref(),
            ),
        }),
        clock,
    })
    .await?;
    let server = icepick_control::serve(engine.clone(), &socket)?;
    Ok(Owned {
        engine,
        store,
        news,
        server,
    })
}

/// The user logs off or shuts Windows down: nobody can be asked any more, and nobody will be here to watch the GPU. So it is
/// stopped, as far as the time allows that Windows gives to a program. Blocks until the provider has confirmed it. `false`: it did
/// not confirm it in time.
pub fn stop_before_log_off(backend: &dyn Backend) -> bool {
    const TIME: Duration = Duration::from_millis(4500);
    let on = || {
        let phase = &backend.snapshot().phase;
        phase.paying() || matches!(phase, Phase::Starting(_))
    };
    if !on() {
        return true;
    }
    backend.send(Command::Stop);
    let begun = Instant::now();
    while on() && begun.elapsed() < TIME {
        std::thread::sleep(Duration::from_millis(50));
    }
    !on()
}

/// The tools of this computer, and how they find our terminal program.
struct Here {
    tools: Arc<dyn Tools>,
    icepick: String,
}
#[async_trait]
impl Tools for Here {
    async fn opencode(
        &self,
        address: &str,
        key: &Secret,
        model: (Ai, u32),
        as_default: bool,
        name: &str,
        create_dir: bool,
    ) -> Result<Option<PathBuf>> {
        self.tools.opencode(address, key, model, as_default, name, create_dir).await
    }
    async fn opencode_back(&self) -> Result<()> {
        self.tools.opencode_back().await
    }
    fn icepick(&self) -> String {
        self.icepick.clone()
    }
}
/// The name if a shell finds it. Otherwise, for example in the Mac app, the whole path of the one beside the running program.
/// The file has the same name in every package, but a shell that finds `icepick` starts the usual one.
fn icepick(edition: &Edition, path: Option<&OsStr>, running: Option<&Path>) -> String {
    let file = |name: &str| format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let known = std::env::split_paths(path.unwrap_or_default()).any(|dir| dir.join(file(edition.id)).is_file());
    let beside = running.and_then(Path::parent).map(|dir| dir.join(file("icepick")));
    match beside.filter(|p| !known && p.is_file()) {
        Some(file) => quoted(&file.to_string_lossy(), cfg!(windows)),
        None => edition.id.into(),
    }
}
/// For the shell of this system.
fn quoted(path: &str, windows: bool) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || r":\._-".contains(c);
    match windows {
        // PowerShell takes a program in quotes for a text, so they are there only if the path needs them.
        true if path.chars().all(plain) => path.into(),
        true => format!("\"{path}\""),
        // In single quotes a shell reads everything as it is.
        false => format!("'{}'", path.replace('\'', r"'\''")),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn windows_has_its_own_quotes() {
        assert_eq!(
            quoted(r"C:\Tools\icepick-0.3.0\icepick.exe", true),
            r"C:\Tools\icepick-0.3.0\icepick.exe"
        );
        assert_eq!(quoted(r"C:\My Tools\icepick.exe", true), r#""C:\My Tools\icepick.exe""#);
    }
    #[cfg(unix)]
    #[test]
    fn an_agent_finds_the_terminal_program_with_and_without_the_path() {
        use icepick_model::edition::{DEV, ICEPICK};
        let dir = tempfile::tempdir().unwrap();
        let (app, bin) = (dir.path().join("It's/MacOS"), dir.path().join("bin"));
        for dir in [&app, &bin] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let running = app.join("icepick-app");
        let command_of = |edition| icepick(edition, Some(bin.as_os_str()), Some(&running));
        let command = || command_of(&ICEPICK);
        assert_eq!(command(), "icepick", "nothing better is known");
        std::fs::write(app.join("icepick"), "#!/bin/sh\necho it works").unwrap();
        std::fs::set_permissions(app.join("icepick"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        // A shell understands the odd name.
        let said = std::process::Command::new("sh").args(["-c", &command()]).output().unwrap();
        assert_eq!(said.stdout, b"it works\n", "{}", command());
        std::fs::write(bin.join("icepick"), "").unwrap();
        assert_eq!(command(), "icepick");
        assert_eq!(icepick(&ICEPICK, None, None), "icepick");
        // The one on the path is not that of the other edition.
        let whole = quoted(&app.join("icepick").to_string_lossy(), false);
        assert_eq!(command_of(&DEV), whole);
        std::fs::write(bin.join("icepick-dev"), "").unwrap();
        assert_eq!((command_of(&DEV), command()), ("icepick-dev".into(), "icepick".into()));
    }

    #[test]
    fn a_log_off_stops_a_gpu_and_waits_for_the_provider() {
        let backend = icepick_fakes::FakeBackend::new(icepick_fakes::scenes::get("ready").unwrap());
        let watched = backend.clone();
        let provider = std::thread::spawn(move || {
            while watched.sent().is_empty() {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(300));
            watched.set(icepick_fakes::scenes::get("off").unwrap());
        });
        let begun = Instant::now();
        assert!(stop_before_log_off(&*backend));
        assert!((250..3000).contains(&begun.elapsed().as_millis()));
        provider.join().unwrap();
        // Nothing is on: nothing to do and nothing to wait for.
        assert!(stop_before_log_off(&*backend) && backend.sent().is_empty());
    }
}
