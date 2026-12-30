//! A proxy for the user's own traffic: with `ICEPICK_VPN=1`, programs on the user's computer reach the internet through this machine.
//!
//! It listens on the loopback only. The way in is the SSH connection of the user, so it asks for no password. One port speaks SOCKS5
//! (RFC 1928, only CONNECT) and HTTP (CONNECT, and plain `http://` requests). Names are resolved here, not on the user's computer.
//! - Only public addresses can be reached: nothing on this machine, in its network or of its cloud. See [`is_public_ip`].
//! - Nothing about the traffic may get into a log, at any level. Errors are dropped, because they could name a host.
//! - It is not work for the watchdog: the machine ends after the usual time without work for the model, also with open connections. An
//!   open browser tab must not keep a rented machine alive.
//! - The release build aborts on a panic, and that would end the whole agent. So nothing here indexes or slices what came from outside.
use std::{
    io,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    pin::Pin,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll, ready},
    time::Duration,
};
use tokio::{
    io::{
        AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, ReadBuf, copy,
        copy_bidirectional, sink, split,
    },
    net::{TcpListener, TcpSocket, TcpStream, lookup_host},
    task::JoinSet,
    time::{Instant, sleep, timeout, timeout_at},
};

/// The next one waits until one of them ends.
const MAX_TUNNELS: usize = 256;
/// For everything that the client says before we know where it wants to go.
const HANDSHAKE: Duration = Duration::from_secs(15);
/// For the name and all of its addresses together.
const CONNECT: Duration = Duration::from_secs(15);
const MAX_HEAD: u64 = 16 << 10;
/// Of a line between the chunks of a body.
const MAX_LINE: u64 = 4 << 10;
/// One end has finished and nothing comes from the other for so long: nobody waits for it any more.
const QUIET: Duration = Duration::from_secs(60);
const LINGER: Duration = Duration::from_secs(1);

const BAD: &str = "400 Bad Request";
const METHODS: [&str; 7] = ["GET", "POST", "HEAD", "PUT", "DELETE", "PATCH", "OPTIONS"];
/// They belong to one connection, or we write them ourselves.
const OURS: [&str; 10] = [
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-connection",
    "proxy-authorization",
    "proxy-authenticate",
    "te",
    "upgrade",
];

/// The bytes that came with the first ones stay in the buffer and are the first to be passed on.
type Client = BufReader<TcpStream>;

/// Runs until it is dropped, and all connections end with it. `listens` is called as soon as clients can come.
pub async fn run(on: bool, address: &str, listens: impl FnOnce()) {
    if !on {
        tracing::info!(service = "icepick-agent", "vpn proxy disabled");
        return;
    }
    match TcpListener::bind(address).await {
        Ok(listener) => {
            listens();
            tracing::info!(service = "icepick-agent", "vpn proxy listening on {address}");
            serve(listener, Rules::default(), MAX_TUNNELS).await;
        }
        // The model works without it, so the machine stays. The status says that there is no proxy.
        Err(e) => {
            tracing::warn!(service="icepick-agent", error=%e, "vpn proxy cannot listen on {address}");
        }
    }
}

async fn serve(listener: TcpListener, rules: Rules, most: usize) {
    let mut tunnels = JoinSet::new();
    loop {
        while tunnels.try_join_next().is_some() {}
        if tunnels.len() >= most {
            tunnels.join_next().await;
        }
        let Ok((client, _)) = listener.accept().await else {
            sleep(Duration::from_millis(200)).await;
            continue;
        };
        tunnels.spawn(async move {
            let _ = client.set_nodelay(true);
            let _ = talk(BufReader::new(client), rules).await;
        });
    }
}

async fn talk(mut client: Client, rules: Rules) -> io::Result<()> {
    let until = Instant::now() + HANDSHAKE;
    let first = timeout_at(until, client.fill_buf()).await??.first();
    match first.copied() {
        Some(5) => socks(client, rules, until).await,
        Some(c) if c.is_ascii_alphabetic() => http(client, rules, until).await,
        _ => Ok(()),
    }
}

// Where a client may go.

/// If the internet can reach this address too. Everything else is this machine, its network, its cloud, or nobody.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => ip.to_ipv4_mapped().map_or_else(|| is_public_v6(ip), is_public_v4),
    }
}
/// The host of an Azure machine answers here. The address looks public, but it is not.
const AZURE_HOST: Ipv4Addr = Ipv4Addr::new(168, 63, 129, 16);
fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    let special = matches!(
        (a, b, c),
        (0 | 10 | 127 | 224..=255, _, _)
            | (100, 64..=127, _)
            | (169, 254, _)
            | (172, 16..=31, _)
            | (192, 0, 0 | 2)
            | (192, 168, _)
            | (198, 18 | 19, _)
            | (198, 51, 100)
            | (203, 0, 113)
    );
    !special && ip != AZURE_HOST
}
/// Public addresses come from 2000::/3 only. That leaves out ::1, 64:ff9b::/96, 64:ff9b:1::/48, 100::/64, fc00::/7, fe80::/10, ff00::/8.
fn is_public_v6(ip: Ipv6Addr) -> bool {
    let [a, b, ..] = ip.segments();
    let special = matches!(
        (a, b),
        // Protocols, with Teredo, and 6to4: these two carry an IPv4 address that nobody would check.
        (0x2001, 0..=0x1ff) | (0x2002, _)
            // Documentation.
            | (0x2001, 0xdb8) | (0x3fff, 0..=0xfff)
    );
    a & 0xe000 == 0x2000 && !special
}

#[derive(Clone, Copy, Default)]
struct Rules {
    /// The servers of the tests are on this computer. A release has no such switch.
    #[cfg(test)]
    loopback: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum No {
    Blocked,
    Refused,
    Unreachable,
}
impl Rules {
    fn allows(self, to: &SocketAddr) -> bool {
        #[cfg(test)]
        if self.loopback && to.ip().is_loopback() {
            return true;
        }
        to.port() != 0 && is_public_ip(to.ip())
    }
    /// One bad address is enough to refuse a name: otherwise it could show us a good one and lead to the other.
    fn check(self, found: &[SocketAddr]) -> Result<(), No> {
        if found.is_empty() {
            return Err(No::Unreachable);
        }
        let all = found.iter().all(|to| self.allows(to));
        all.then_some(()).ok_or(No::Blocked)
    }
    /// Connects to the addresses that were checked. The name is not asked for again.
    async fn connect(self, host: &str, port: u16) -> Result<TcpStream, No> {
        let until = Instant::now() + CONNECT;
        let Ok(Ok(found)) = timeout_at(until, lookup_host((host, port))).await else {
            return Err(No::Unreachable);
        };
        let plain = |to: SocketAddr| SocketAddr::new(to.ip().to_canonical(), to.port());
        let found: Vec<_> = found.map(plain).collect();
        self.check(&found)?;
        let mut why = None;
        for (left, to) in (1..=found.len() as u32).rev().zip(found) {
            // A silent address leaves time for the others.
            let time = until.saturating_duration_since(Instant::now()) / left;
            let no = match timeout(time, open(to)).await {
                Ok(Ok(server)) => return Ok(server),
                Ok(Err(e)) if e.kind() == io::ErrorKind::ConnectionRefused => No::Refused,
                _ => No::Unreachable,
            };
            why.get_or_insert(no);
        }
        Err(why.unwrap_or(No::Unreachable))
    }
}
async fn open(to: SocketAddr) -> io::Result<TcpStream> {
    let socket = match to {
        SocketAddr::V4(_) => TcpSocket::new_v4(),
        SocketAddr::V6(_) => TcpSocket::new_v6(),
    }?;
    socket.set_nodelay(true)?;
    // A server that vanished without a word ends some time too.
    socket.set_keepalive(true)?;
    socket.connect(to).await
}

// SOCKS5.

async fn socks(mut client: Client, rules: Rules, until: Instant) -> io::Result<()> {
    let (host, port) = match timeout_at(until, socks_target(&mut client)).await?? {
        Ok(target) => target,
        Err(answer) => return refuse(client, &answer).await,
    };
    match rules.connect(&host, port).await {
        Ok(server) => {
            client.write_all(&socks_answer(0)).await?;
            relay(client, server).await;
            Ok(())
        }
        Err(no) => {
            let code = match no {
                No::Blocked => 2,
                No::Unreachable => 4,
                No::Refused => 5,
            };
            refuse(client, &socks_answer(code)).await
        }
    }
}
/// Where to, or the last answer.
async fn socks_target(client: &mut Client) -> io::Result<Result<(String, u16), Vec<u8>>> {
    let no = |code| Ok(Err(socks_answer(code).to_vec()));
    client.read_u8().await?;
    let mut methods = vec![0; client.read_u8().await?.into()];
    client.read_exact(&mut methods).await?;
    if !methods.contains(&0) {
        return Ok(Err(vec![5, 0xff]));
    }
    client.write_all(&[5, 0]).await?;
    let mut request = [0; 4];
    client.read_exact(&mut request).await?;
    let [version, command, _, kind] = request;
    if version != 5 {
        return no(1);
    }
    if command != 1 {
        return no(7);
    }
    let host = match kind {
        1 => Ipv4Addr::from_bits(client.read_u32().await?).to_string(),
        3 => {
            let mut name = vec![0; client.read_u8().await?.into()];
            client.read_exact(&mut name).await?;
            match String::from_utf8(name) {
                Ok(name) => name,
                Err(_) => return no(4),
            }
        }
        4 => Ipv6Addr::from_bits(client.read_u128().await?).to_string(),
        _ => return no(8),
    };
    Ok(Ok((host, client.read_u16().await?)))
}
/// Without our own address: nobody needs it for CONNECT.
fn socks_answer(code: u8) -> [u8; 10] {
    [5, code, 0, 1, 0, 0, 0, 0, 0, 0]
}

// HTTP.

async fn http(mut client: Client, rules: Rules, until: Instant) -> io::Result<()> {
    let head = timeout_at(until, read_head(&mut client)).await??;
    let ask = match head.and_then(|head| parse(&head)) {
        Ok(ask) => ask,
        Err(status) => return refuse(client, &http_answer(status)).await,
    };
    let mut server = match rules.connect(&ask.host, ask.port).await {
        Ok(server) => server,
        Err(No::Blocked) => return refuse(client, &http_answer("403 Forbidden")).await,
        Err(_) => return refuse(client, &http_answer("502 Bad Gateway")).await,
    };
    match ask.request {
        None => {
            let yes = b"HTTP/1.1 200 Connection Established\r\n\r\n";
            client.write_all(yes).await?;
            relay(client, server).await;
            Ok(())
        }
        Some((head, body)) => {
            server.write_all(head.as_bytes()).await?;
            exchange(client, server, body).await
        }
    }
}
fn http_answer(status: &str) -> Vec<u8> {
    format!("HTTP/1.1 {status}\r\nConnection: close\r\n\r\n").into_bytes()
}
async fn read_head(client: &mut Client) -> io::Result<Result<String, &'static str>> {
    let mut client = client.take(MAX_HEAD);
    let mut head = Vec::new();
    loop {
        let more = client.read_until(b'\n', &mut head).await?;
        if head.ends_with(b"\r\n\r\n") {
            return Ok(String::from_utf8(head).map_err(|_| BAD));
        }
        if client.limit() == 0 {
            return Ok(Err("431 Request Header Fields Too Large"));
        }
        // The client has gone, or a line has no CR.
        if more == 0 || !head.ends_with(b"\r\n") {
            return Ok(Err(BAD));
        }
    }
}

#[derive(Debug, PartialEq)]
struct Ask {
    host: String,
    port: u16,
    /// What the server gets. `None` for CONNECT.
    request: Option<(String, Body)>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Body {
    None,
    Bytes(u64),
    Chunks,
}

/// The head of a request, with the empty line. The error is the HTTP status.
fn parse(head: &str) -> Result<Ask, &'static str> {
    let head = head.strip_suffix("\r\n\r\n").ok_or(BAD)?;
    let mut lines = head.split("\r\n");
    let strange = |c: char| c.is_ascii_control() && c != '\t';
    if lines.clone().any(|line| line.contains(strange)) {
        return Err(BAD);
    }
    let first: Vec<_> = lines.next().unwrap_or_default().split(' ').collect();
    let [method, target, version @ ("HTTP/1.1" | "HTTP/1.0")] = first[..] else {
        return Err(BAD);
    };
    if method == "CONNECT" {
        let (host, port) = authority(target).ok_or(BAD)?;
        let port = port.ok_or(BAD)?;
        return Ok(Ask {
            host,
            port,
            request: None,
        });
    }
    if !METHODS.contains(&method) {
        return Err("501 Not Implemented");
    }
    let (scheme, rest) = target.split_once("://").ok_or(BAD)?;
    if !scheme.eq_ignore_ascii_case("http") || rest.contains('#') {
        return Err(BAD);
    }
    let (at, path) = rest.split_at(rest.find(['/', '?']).unwrap_or(rest.len()));
    let (host, port) = authority(at).ok_or(BAD)?;
    let slash = match path {
        "" if method == "OPTIONS" => "*",
        path if path.starts_with('/') => "",
        _ => "/",
    };

    let mut fields = Vec::new();
    for line in lines {
        let (name, value) = line.split_once(':').ok_or(BAD)?;
        if name.is_empty() || !name.bytes().all(is_token) {
            return Err(BAD);
        }
        fields.push((name, value.trim_matches([' ', '\t'])));
    }
    let all = |name: &'static str| {
        let same = move |(n, _): &&(&str, &str)| n.eq_ignore_ascii_case(name);
        fields.iter().filter(same).map(|(_, value)| *value)
    };
    // Two answers to the question where the body ends are the way to hide a second request in it.
    let (lengths, codings): (Vec<_>, Vec<_>) = (all("content-length").collect(), all("transfer-encoding").collect());
    let body = match (&lengths[..], &codings[..]) {
        ([], []) => Body::None,
        ([n], []) if n.bytes().all(|b| b.is_ascii_digit()) => Body::Bytes(n.parse().map_err(|_| BAD)?),
        ([], [how]) if how.eq_ignore_ascii_case("chunked") && version == "HTTP/1.1" => Body::Chunks,
        _ => return Err(BAD),
    };
    let named: Vec<_> = all("connection")
        .flat_map(|v| v.split(','))
        .map(|name| name.trim_matches([' ', '\t']))
        .collect();

    let mut request = format!("{method} {slash}{path} {version}\r\nHost: {at}\r\n");
    for (name, value) in &fields {
        let is = |other: &&str| other.eq_ignore_ascii_case(name);
        if !OURS.iter().any(is) && !named.iter().any(is) {
            request += &format!("{name}: {value}\r\n");
        }
    }
    match body {
        Body::None => {}
        Body::Bytes(n) => request += &format!("Content-Length: {n}\r\n"),
        Body::Chunks => request += "Transfer-Encoding: chunked\r\n",
    }
    request += "Connection: close\r\n\r\n";
    Ok(Ask {
        host,
        port: port.unwrap_or(80),
        request: Some((request, body)),
    })
}
/// `host`, `host:port` or `[IPv6]:port`. A user name is refused, as in RFC 9110.
fn authority(text: &str) -> Option<(String, Option<u16>)> {
    let (host, rest) = if let Some(text) = text.strip_prefix('[') {
        let (host, rest) = text.split_once(']')?;
        host.parse::<Ipv6Addr>().ok()?;
        (host, rest)
    } else {
        let (host, rest) = text.split_at(text.find(':').unwrap_or(text.len()));
        let is_name = |b: u8| b.is_ascii_alphanumeric() || b"-._".contains(&b);
        if host.is_empty() || !host.bytes().all(is_name) {
            return None;
        }
        (host, rest)
    };
    if rest.is_empty() {
        return Some((host.into(), None));
    }
    let port = rest.strip_prefix(':')?;
    // `parse` alone would take a plus sign.
    let port = port.bytes().all(|b| b.is_ascii_digit()).then_some(port)?;
    Some((host.into(), Some(port.parse().ok()?)))
}
fn is_token(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

// Passing on.

/// Says no.
async fn refuse(mut client: Client, answer: &[u8]) -> io::Result<()> {
    client.write_all(answer).await?;
    hang_up(client).await
}
/// Closing while bytes wait to be read could take back an answer that is still on its way. So they are read for a moment.
async fn hang_up(mut client: impl AsyncRead + AsyncWrite + Unpin) -> io::Result<()> {
    client.shutdown().await?;
    let _ = timeout(LINGER, copy(&mut client, &mut sink())).await;
    Ok(())
}
async fn relay(client: Client, server: TcpStream) {
    let seen = Seen::default();
    let (mut client, mut server) = (Side(client, &seen), Side(server, &seen));
    tokio::select! {
        _ = copy_bidirectional(&mut client, &mut server) => {}
        () = seen.quiet() => {}
    }
}
/// The rest of one request, and its answer. The server closes after that.
async fn exchange(client: Client, server: TcpStream, body: Body) -> io::Result<()> {
    let seen = Seen::default();
    let (from_client, mut to_client) = split(Side(client, &seen));
    let (mut from_server, mut to_server) = split(Side(server, &seen));
    let mut from_client = BufReader::new(from_client);
    let send = async {
        match body {
            Body::None => {}
            Body::Bytes(n) => pass(&mut from_client, n, &mut to_server).await?,
            Body::Chunks => pass_chunks(&mut from_client, &mut to_server).await?,
        }
        // What follows is not part of this request, and may be meant for another host.
        copy(&mut from_client, &mut sink()).await
    };
    let send = async {
        // Also when this breaks off, an answer can come: "too large", for example.
        let _ = send.await;
        seen.end();
        std::future::pending::<()>().await;
    };
    tokio::select! {
        _ = copy(&mut from_server, &mut to_client) => {}
        () = send => {}
        () = seen.quiet() => {}
    }
    hang_up(from_client.into_inner().unsplit(to_client)).await
}
async fn pass(from: &mut (impl AsyncBufRead + Unpin), bytes: u64, to: &mut (impl AsyncWrite + Unpin)) -> io::Result<()> {
    if copy(&mut from.take(bytes), to).await? < bytes {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(())
}
/// The chunks, without what was written next to them. So the server sees the same end of the body as we do.
async fn pass_chunks(from: &mut (impl AsyncBufRead + Unpin), to: &mut (impl AsyncWrite + Unpin)) -> io::Result<()> {
    let bad = || io::Error::from(io::ErrorKind::InvalidData);
    loop {
        let line = read_line(from).await?;
        let size = line.split(';').next().unwrap_or_default();
        let size = size.trim_matches([' ', '\t']);
        if !size.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(bad());
        }
        let size = u64::from_str_radix(size, 16).map_err(|_| bad())?;
        if size == 0 {
            break;
        }
        to.write_all(format!("{size:x}\r\n").as_bytes()).await?;
        pass(from, size, to).await?;
        if !read_line(from).await?.is_empty() {
            return Err(bad());
        }
        to.write_all(b"\r\n").await?;
    }
    while !read_line(from).await?.is_empty() {}
    to.write_all(b"0\r\n\r\n").await
}
async fn read_line(from: &mut (impl AsyncBufRead + Unpin)) -> io::Result<String> {
    let mut line = Vec::new();
    from.take(MAX_LINE).read_until(b'\n', &mut line).await?;
    let line = line.strip_suffix(b"\r\n").map(<[u8]>::to_vec);
    let line = line.and_then(|line| String::from_utf8(line).ok());
    line.ok_or_else(|| io::ErrorKind::InvalidData.into())
}

/// What a connection did lately.
#[derive(Default)]
struct Seen {
    moved: AtomicBool,
    ended: AtomicBool,
}
impl Seen {
    fn end(&self) {
        self.ended.store(true, Ordering::Relaxed);
        self.moved.store(true, Ordering::Relaxed);
    }
    /// Waits until one end has finished and then nothing moves for [`QUIET`]. While both are open, silence is fine.
    async fn quiet(&self) {
        loop {
            sleep(QUIET).await;
            let moved = self.moved.swap(false, Ordering::Relaxed);
            if !moved && self.ended.load(Ordering::Relaxed) {
                return;
            }
        }
    }
}
struct Side<'a, S>(S, &'a Seen);
impl<S: AsyncRead + Unpin> AsyncRead for Side<'_, S> {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        ready!(Pin::new(&mut self.0).poll_read(cx, buf))?;
        if buf.filled().len() == before {
            self.1.end();
        } else {
            self.1.moved.store(true, Ordering::Relaxed);
        }
        Poll::Ready(Ok(()))
    }
}
impl<S: AsyncWrite + Unpin> AsyncWrite for Side<'_, S> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests;
