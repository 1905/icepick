//! A named pipe can be seen by every user of the computer, and any of them can make one. So ours has a name that nobody can guess,
//! written down in the private folder, an access list with only this user, and whoever visits it looks first who made it.
use crate::End;
use filedescriptor::{FileDescriptor, StdioDescriptor};
use interprocess::os::windows::{
    named_pipe::{
        PipeListenerOptions, pipe_mode,
        tokio::{DuplexPipeStream, PipeListener},
    },
    security_descriptor::SecurityDescriptor as PipeRights,
};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, ErrorKind, stderr, stdin, stdout},
    os::windows::io::AsRawHandle,
    path::Path,
    sync::Mutex,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::windows::named_pipe::{ClientOptions, NamedPipeClient},
    process::Command,
    signal::windows,
    time::{sleep, timeout},
};
use widestring::U16CString;
use winapi_util::{HandleRef, console};
use windows_permissions::{
    LocalBox, SecurityDescriptor, Sid,
    constants::{SeObjectType, SecurityInformation},
    utilities::current_process_sid,
    wrappers::{GetSecurityInfo, SetNamedSecurityInfo},
};

/// Files have no mode here. They get the access list of their folder, and ours are private.
pub const PRIVATE: u32 = 0o600;

/// Makes the folder if needed, and closes it for other users.
pub fn private_folder(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)?;
    close(path)
}
/// Fails if there is something at this place.
pub fn new_private_folder(path: &Path) -> io::Result<()> {
    fs::create_dir(path)?;
    close(path)
}
/// Only this user, the system and administrators, also for everything in it, and nothing from the folder above. The `ssh` of
/// Windows takes a key only from such a place.
fn close(folder: &Path) -> io::Result<()> {
    let list = format!("D:P(A;OICI;FA;;;{})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)", me()?);
    let rights: LocalBox<SecurityDescriptor> = list.parse()?;
    SetNamedSecurityInfo(
        folder,
        SeObjectType::SE_FILE_OBJECT,
        SecurityInformation::Dacl | SecurityInformation::ProtectedDacl,
        None,
        None,
        rights.dacl(),
        None,
    )
}
fn me() -> io::Result<LocalBox<Sid>> {
    current_process_sid()
}
/// Files in a private folder are private.
pub fn private(options: &mut OpenOptions) -> &mut OpenOptions {
    options
}
/// Only a try can say it here.
pub fn may_write(_: &Path) -> bool {
    true
}
pub fn mode_of(path: &Path) -> io::Result<u32> {
    fs::metadata(path).map(|_| PRIVATE)
}
pub fn set_mode(_: &File, _: u32) -> io::Result<()> {
    Ok(())
}
/// Takes the place of what is there. A virus scanner or a backup can hold a new file for a moment, and then Windows refuses.
pub fn rename(from: &Path, to: &Path) -> io::Result<()> {
    for _ in 0..20 {
        match fs::rename(from, to) {
            Err(e) if e.kind() == ErrorKind::PermissionDenied && !to.is_dir() => std::thread::sleep(Duration::from_millis(25)),
            done => return done,
        }
    }
    fs::rename(from, to)
}
/// `new` takes the place of a file that is there, and what was there gets the name `old`, which must be free. A program that runs can get
/// another name here, but nothing can lie on it. So for an instant there is nothing at `place`.
pub fn take_place(new: &Path, place: &Path, old: &Path) -> io::Result<()> {
    rename(place, old)?;
    rename(new, place).inspect_err(|_| {
        let _ = rename(old, place);
    })
}
/// The program at `path` does the work of this process, with the same words behind it. Comes back only if that does not work.
pub fn start_again(path: &Path) -> io::Error {
    match std::process::Command::new(path).args(std::env::args_os().skip(1)).status() {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(e) => e,
    }
}
/// A new name of `path` is on the disk now. A folder cannot be written out here, but the name is also a part of its file.
pub fn settled(path: &Path) -> io::Result<()> {
    match OpenOptions::new().write(true).open(path) {
        Ok(file) => file.sync_all(),
        // Deleted. After a power failure it can be back, and that is the safe side for everything that we keep.
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Where a program waits for the others of the same user: a named pipe. Its name stands in the file at `path`.
pub struct Door(PipeListener<pipe_mode::Bytes, pipe_mode::Bytes>);
/// Somebody who came in.
pub type Guest = DuplexPipeStream<pipe_mode::Bytes>;
/// Our end of the way to a door.
pub type Visit = NamedPipeClient;
const PIPES: &str = r"\\.\pipe\icepick-";
/// All ends of the pipe that wait for somebody are taken for a moment.
const PIPE_BUSY: i32 = 231;
impl Door {
    /// The folder must be private. What lies at `path` from an earlier run is replaced.
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut random = [0_u8; 16];
        getrandom::fill(&mut random).map_err(io::Error::other)?;
        let name = format!("{PIPES}{}-{:032x}", std::process::id(), u128::from_ne_bytes(random));
        let me = me()?;
        let rights = U16CString::from_str(format!("O:{me}D:P(A;;GA;;;{me})")).map_err(io::Error::other)?;
        let door = PipeListenerOptions::new()
            .path(name.as_str())
            .security_descriptor(Some(PipeRights::deserialize(&rights)?))
            .create_tokio_duplex()?;
        // Nobody reads half of a name.
        let new = path.with_extension("new");
        fs::write(&new, name)?;
        rename(&new, path)?;
        Ok(Self(door))
    }
    /// The next one who comes. The access list keeps other users out. Can be dropped at any time without a loss.
    pub async fn guest(&self) -> io::Result<Option<Guest>> {
        self.0.accept().await.map(Some)
    }
}
/// To the door at `path`, with the number of the process behind it. `NotFound` or `ConnectionRefused`: nobody is there.
/// Never to a door that another user has put there.
pub async fn visit(path: &Path) -> io::Result<(Visit, Option<u32>)> {
    let name = fs::read_to_string(path)?;
    let host = name.strip_prefix(PIPES).and_then(|rest| rest.split('-').next()?.parse().ok());
    if host.is_none() {
        return Err(io::Error::new(ErrorKind::NotFound, "no name of a pipe"));
    }
    for _ in 0..50 {
        // The other side learns who we are, but cannot act in our name.
        match ClientOptions::new().open(&name) {
            Err(e) if e.raw_os_error() == Some(PIPE_BUSY) => sleep(Duration::from_millis(20)).await,
            Err(e) => return Err(e),
            Ok(visit) => {
                of_this_user(&visit)?;
                return Ok((visit, host));
            }
        }
    }
    Err(ErrorKind::TimedOut.into())
}
fn of_this_user(pipe: &NamedPipeClient) -> io::Result<()> {
    let made = GetSecurityInfo(pipe, SeObjectType::SE_KERNEL_OBJECT, SecurityInformation::Owner)?;
    if made.owner() == Some(&*me()?) {
        Ok(())
    } else {
        Err(io::Error::other("its pipe belongs to another user"))
    }
}
/// One line there and one line back. It blocks.
pub fn ask_now(path: &Path, line: &str, patience: Duration, longest: usize) -> io::Result<String> {
    let ask = async {
        let (mut visit, _) = visit(path).await?;
        visit.write_all(line.as_bytes()).await?;
        let mut answer = String::new();
        BufReader::new(visit.take(longest as u64)).read_line(&mut answer).await?;
        Ok(answer)
    };
    // A pipe has no time limits of its own. The caller may be inside of a runtime, so this one has its own thread.
    std::thread::scope(|scope| {
        let work = scope.spawn(|| {
            let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
            runtime.block_on(async {
                timeout(patience, ask)
                    .await
                    .unwrap_or_else(|_| Err(ErrorKind::TimedOut.into()))
            })
        });
        work.join().unwrap_or_else(|_| Err(io::Error::other("the question broke")))
    })
}

const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// For a program that runs by itself and not for the user to see. By itself Windows opens a black window for it.
pub fn hide(command: &mut Command) -> &mut Command {
    command.creation_flags(CREATE_NO_WINDOW)
}
/// For a program that goes on when this one ends. It gets a terminal of its own that nobody sees, so closing ours does not reach it.
pub fn detach(command: &mut Command) -> &mut Command {
    command.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
}
/// Nothing to do here: [`detach`] did it already.
pub fn new_session() {}
/// A program that we start gets our input and output only if we give it. By itself Windows hands on what we got from our own
/// caller, and then that one waits for the end of a program in the background.
/// For the start of `main`: as long as somebody waits for the next byte of a pipe, Windows answers no question about it, and this
/// would wait too.
pub fn keep_stdio_to_ourselves() {
    /// A copy is not handed on. The old one is closed.
    fn copy(of: &impl AsRawHandle, name: StdioDescriptor) {
        if let Ok(copy) = FileDescriptor::dup(of) {
            let _ = FileDescriptor::redirect_stdio(&copy, name);
        }
    }
    copy(&stdin(), StdioDescriptor::Stdin);
    copy(&stdout(), StdioDescriptor::Stdout);
    copy(&stderr(), StdioDescriptor::Stderr);
}
/// Whoever reads our output sees its end now. What is written later goes nowhere.
pub fn let_go_of_stdout() {
    if let Ok(nowhere) = File::options().write(true).open("NUL") {
        let _ = FileDescriptor::redirect_stdio(&nowhere, StdioDescriptor::Stdout);
    }
}
/// Comes back when this program has to end.
pub async fn told_to_end() -> End {
    let all = (
        windows::ctrl_c(),
        windows::ctrl_break(),
        windows::ctrl_close(),
        windows::ctrl_logoff(),
        windows::ctrl_shutdown(),
    );
    // Without them the system ends the program itself.
    let (Ok(mut c), Ok(mut brk), Ok(mut close), Ok(mut log_off), Ok(mut shutdown)) = all else {
        return std::future::pending().await;
    };
    tokio::select! {
        _ = c.recv() => End::Asked,
        _ = brk.recv() => End::Asked,
        _ = close.recv() => End::Asked,
        _ = log_off.recv() => End::LogOff,
        _ = shutdown.recv() => End::LogOff,
    }
}

/// Each Ctrl+C. As long as there is none of these, Ctrl+C just ends the program.
pub struct Interrupts(windows::CtrlC);
impl Interrupts {
    pub fn new() -> io::Result<Self> {
        windows::ctrl_c().map(Self)
    }
    pub async fn next(&mut self) {
        self.0.recv().await;
    }
}
/// The keyboard does not show what is typed, until this is dropped.
pub struct Hidden(u32);
impl Hidden {
    pub fn start() -> io::Result<Self> {
        const ENABLE_ECHO_INPUT: u32 = 0x0004;
        let before = console::mode(HandleRef::stdin())?;
        console::set_mode(HandleRef::stdin(), before & !ENABLE_ECHO_INPUT)?;
        Ok(Self(before))
    }
}
impl Drop for Hidden {
    fn drop(&mut self) {
        let _ = console::set_mode(HandleRef::stdin(), self.0);
    }
}
/// Letters in one line of the terminal.
pub fn width() -> Option<usize> {
    let window = console::screen_buffer_info(HandleRef::stderr()).ok()?.window_rect();
    usize::try_from(window.right - window.left + 1).ok()
}
/// The terminal can clear a line. Old windows of Windows 10 do so only after they were asked.
pub fn live_line() {
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    static ASKED: Mutex<bool> = Mutex::new(false);
    if let Ok(mut asked) = ASKED.lock()
        && !std::mem::replace(&mut *asked, true)
        && let Ok(mode) = console::mode(HandleRef::stderr())
    {
        let _ = console::set_mode(HandleRef::stderr(), mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }
}
