use crate::End;
use rustix::fs::{Access, CWD, RenameFlags, access, renameat_with};
use rustix::termios::{LocalModes, OptionalActions, Termios, tcgetattr, tcgetwinsize, tcsetattr};
use std::{
    fs::{self, DirBuilder, File, OpenOptions, Permissions},
    io::{self, BufRead, BufReader, ErrorKind, Read, Write, stderr, stdin},
    os::unix::{
        fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
        process::CommandExt,
    },
    path::Path,
    time::Duration,
};
use tokio::{
    net::{UnixListener, UnixStream},
    process::Command,
    signal::unix::{Signal, SignalKind, signal},
};

/// Only the user can read it.
pub const PRIVATE: u32 = 0o600;

/// Makes the folder if needed, and closes it for other users.
pub fn private_folder(path: &Path) -> io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(path)?;
    fs::set_permissions(path, Permissions::from_mode(0o700))
}
/// Fails if there is something at this place.
pub fn new_private_folder(path: &Path) -> io::Result<()> {
    DirBuilder::new().mode(0o700).create(path)
}
/// A file that is made with these options is private.
pub fn private(options: &mut OpenOptions) -> &mut OpenOptions {
    options.mode(PRIVATE)
}
/// This user may change what is in the folder, as far as its rights say so. Writes nothing.
pub fn may_write(folder: &Path) -> bool {
    access(folder, Access::WRITE_OK).is_ok()
}
pub fn mode_of(path: &Path) -> io::Result<u32> {
    Ok(fs::metadata(path)?.permissions().mode() & 0o777)
}
pub fn set_mode(file: &File, mode: u32) -> io::Result<()> {
    file.set_permissions(Permissions::from_mode(mode))
}
/// Takes the place of what is there.
pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}
/// `new` takes the place of a file or a folder that is there, and what was there gets the name `old`, which must be free.
/// There is something at `place` at every moment, if the disk can do that.
pub fn take_place(new: &Path, place: &Path, old: &Path) -> io::Result<()> {
    if fs::symlink_metadata(place)?.is_dir() {
        if renameat_with(CWD, new, CWD, place, RenameFlags::EXCHANGE).is_ok() {
            return fs::rename(new, old).inspect_err(|_| {
                let _ = renameat_with(CWD, new, CWD, place, RenameFlags::EXCHANGE);
            });
        }
    } else if fs::hard_link(place, old).is_ok() {
        return fs::rename(new, place);
    }
    fs::rename(place, old)?;
    fs::rename(new, place).inspect_err(|_| {
        let _ = fs::rename(old, place);
    })
}
/// This process becomes the program at `path`, with the same words behind it. Comes back only if that does not work.
pub fn start_again(path: &Path) -> io::Error {
    std::process::Command::new(path).args(std::env::args_os().skip(1)).exec()
}
/// A new name of `path`, or that it is gone, is on the disk now.
pub fn settled(path: &Path) -> io::Result<()> {
    match File::open(path.parent().unwrap_or(Path::new(".")))?.sync_all() {
        // Some network drives cannot do this for a folder.
        Err(e) if matches!(e.kind(), ErrorKind::InvalidInput | ErrorKind::Unsupported) => Ok(()),
        done => done,
    }
}

/// Where a program waits for the others of the same user: a socket.
pub struct Door(UnixListener);
/// Somebody who came in.
pub type Guest = UnixStream;
/// Our end of the way to a door.
pub type Visit = UnixStream;
impl Door {
    /// The folder must be private. What lies at `path` from an earlier run is replaced.
    pub fn open(path: &Path) -> io::Result<Self> {
        match fs::remove_file(path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let door = UnixListener::bind(path)?;
        // Until here the private folder keeps others out.
        fs::set_permissions(path, Permissions::from_mode(PRIVATE))?;
        Ok(Self(door))
    }
    /// The next one who comes. `None`: another user of this computer. Can be dropped at any time without a loss.
    pub async fn guest(&self) -> io::Result<Option<Guest>> {
        let (guest, _) = self.0.accept().await?;
        let same = guest
            .peer_cred()
            .is_ok_and(|peer| peer.uid() == rustix::process::geteuid().as_raw());
        Ok(same.then_some(guest))
    }
}
/// To the door at `path`, with the number of the process behind it. `NotFound` or `ConnectionRefused`: nobody is there.
/// Never to a door that another user has put there.
pub async fn visit(path: &Path) -> io::Result<(Visit, Option<u32>)> {
    of_this_user(path)?;
    let visit = UnixStream::connect(path).await?;
    let host = visit.peer_cred().ok().and_then(|host| host.pid()?.try_into().ok());
    Ok((visit, host))
}
fn of_this_user(path: &Path) -> io::Result<()> {
    if fs::symlink_metadata(path)?.uid() == rustix::process::geteuid().as_raw() {
        Ok(())
    } else {
        Err(io::Error::other("its socket belongs to another user"))
    }
}
/// One line there and one line back, without a runtime. It blocks.
pub fn ask_now(path: &Path, line: &str, patience: Duration, longest: usize) -> io::Result<String> {
    of_this_user(path)?;
    let mut stream = std::os::unix::net::UnixStream::connect(path)?;
    stream.set_read_timeout(Some(patience))?;
    stream.set_write_timeout(Some(patience))?;
    stream.write_all(line.as_bytes())?;
    let mut answer = String::new();
    BufReader::new(stream.take(longest as u64)).read_line(&mut answer)?;
    Ok(answer)
}

/// For a program that runs by itself and not for the user to see. Nothing to do here.
pub fn hide(command: &mut Command) -> &mut Command {
    command
}
/// For a program that goes on when this one ends. It does its part itself: [`new_session`].
pub fn detach(command: &mut Command) -> &mut Command {
    command
}
/// Closing the terminal does not end this program any more. Fails if a shell started it directly, and then the shell is in charge.
pub fn new_session() {
    let _ = rustix::process::setsid();
}
/// A program that we start gets our input and output only if we give it. That is always so here.
pub fn keep_stdio_to_ourselves() {}
/// Whoever reads our output sees its end now. What is written later goes nowhere.
pub fn let_go_of_stdout() {
    if let Ok(nowhere) = File::options().write(true).open("/dev/null") {
        let _ = rustix::stdio::dup2_stdout(nowhere);
    }
}
/// Comes back when this program has to end.
pub async fn told_to_end() -> End {
    let mut all = match [SignalKind::interrupt(), SignalKind::terminate(), SignalKind::hangup()].map(signal) {
        [Ok(a), Ok(b), Ok(c)] => [a, b, c],
        // Without them the system ends the program itself.
        _ => return std::future::pending().await,
    };
    let [a, b, c] = &mut all;
    tokio::select! {
        _ = a.recv() => {}
        _ = b.recv() => {}
        _ = c.recv() => {}
    }
    End::Asked
}

/// Each Ctrl+C. As long as there is none of these, Ctrl+C just ends the program.
pub struct Interrupts(Signal);
impl Interrupts {
    pub fn new() -> io::Result<Self> {
        signal(SignalKind::interrupt()).map(Self)
    }
    pub async fn next(&mut self) {
        self.0.recv().await;
    }
}
/// The keyboard does not show what is typed, until this is dropped.
pub struct Hidden(Termios);
impl Hidden {
    pub fn start() -> io::Result<Self> {
        let before = tcgetattr(stdin())?;
        let mut hidden = before.clone();
        hidden.local_modes.remove(LocalModes::ECHO);
        tcsetattr(stdin(), OptionalActions::Flush, &hidden)?;
        Ok(Self(before))
    }
}
impl Drop for Hidden {
    fn drop(&mut self) {
        let _ = tcsetattr(stdin(), OptionalActions::Now, &self.0);
    }
}
/// Letters in one line of the terminal.
pub fn width() -> Option<usize> {
    tcgetwinsize(stderr()).ok().map(|size| size.ws_col.into())
}
/// The terminal can clear a line. Every one here can.
pub fn live_line() {}
