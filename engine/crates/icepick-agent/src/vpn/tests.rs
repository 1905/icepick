use super::*;
use crate::{LogRing, testutil::within};
use std::sync::Arc;

const OPEN: Rules = Rules { loopback: true };
const SOON: Duration = Duration::from_secs(5);
/// What the machine must never lead to.
const PRIVATE: [&str; 6] = [
    "127.0.0.1",
    "169.254.169.254",
    "10.0.0.1",
    "192.168.1.1",
    "::ffff:127.0.0.1",
    "::1",
];

fn ip(text: &str) -> IpAddr {
    text.parse().unwrap()
}
async fn proxy(rules: Rules, most: usize) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(serve(listener, rules, most));
    address
}
/// Sends everything back until the client has finished.
async fn echo(address: &str) -> io::Result<SocketAddr> {
    let listener = TcpListener::bind(address).await?;
    let address = listener.local_addr()?;
    tokio::spawn(async move {
        while let Ok((mut s, _)) = listener.accept().await {
            tokio::spawn(async move {
                let (mut from, mut to) = s.split();
                let _ = copy(&mut from, &mut to).await;
            });
        }
    });
    Ok(address)
}
/// Nobody listens there, and nobody else gets it while the socket is kept.
fn closed_port() -> (TcpSocket, u16) {
    let socket = TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let port = socket.local_addr().unwrap().port();
    (socket, port)
}
async fn say(proxy: SocketAddr, text: impl AsRef<[u8]>) -> TcpStream {
    let mut s = TcpStream::connect(proxy).await.unwrap();
    s.write_all(text.as_ref()).await.unwrap();
    s
}
async fn hear(s: &mut TcpStream, bytes: usize) -> Vec<u8> {
    let mut got = vec![0; bytes];
    let read = within(SOON, s.read_exact(&mut got)).await;
    read.unwrap();
    got
}
/// Everything until the other side closes.
async fn rest(s: &mut TcpStream) -> String {
    let mut got = Vec::new();
    within(SOON, s.read_to_end(&mut got)).await.unwrap();
    String::from_utf8(got).unwrap()
}
/// The greeting and the question of a client that waits for no answer in between.
fn socks_ask(command: u8, host: &str, port: u16) -> Vec<u8> {
    let mut ask = vec![5, 1, 0, 5, command, 0];
    match host.parse() {
        Ok(IpAddr::V4(ip)) => {
            ask.push(1);
            ask.extend(ip.octets());
        }
        Ok(IpAddr::V6(ip)) => {
            ask.push(4);
            ask.extend(ip.octets());
        }
        Err(_) => {
            ask.extend([3, host.len() as u8]);
            ask.extend(host.bytes());
        }
    }
    ask.extend(port.to_be_bytes());
    ask
}
fn url_host(host: &str) -> String {
    match host.contains(':') {
        true => format!("[{host}]"),
        false => host.into(),
    }
}
/// The bytes both ways, and the end of one side while the other still speaks.
async fn echoes(s: &mut TcpStream) {
    s.write_all(b"hello").await.unwrap();
    assert_eq!(hear(s, 5).await, b"hello");
    s.write_all(b"last").await.unwrap();
    s.shutdown().await.unwrap();
    assert_eq!(rest(s).await, "last");
}

#[test]
fn only_public_addresses() {
    // First and last of each range.
    for text in [
        "0.0.0.0 0.255.255.255 10.0.0.0 10.255.255.255 100.64.0.0 100.127.255.255 127.0.0.0 127.0.0.1 127.255.255.255",
        "169.254.0.0 169.254.169.254 169.254.255.255 172.16.0.0 172.31.255.255 192.0.0.0 192.0.0.192 192.0.0.255",
        "192.0.2.0 192.0.2.255 192.168.0.0 192.168.1.1 192.168.255.255 198.18.0.0 198.19.255.255 198.51.100.0 198.51.100.255",
        "203.0.113.0 203.0.113.255 224.0.0.0 239.255.255.255 240.0.0.0 255.255.255.255 100.100.100.200 168.63.129.16",
    ]
    .iter()
    .flat_map(|line| line.split(' '))
    {
        assert!(!is_public_ip(ip(text)), "{text}");
        assert!(!is_public_ip(ip(&format!("::ffff:{text}"))), "{text}");
    }
    for text in [
        ":: ::1 ::7f00:1 64:ff9b:: 64:ff9b::7f00:1 64:ff9b::ffff:ffff 64:ff9b:1:: 64:ff9b:1:ffff:ffff:ffff:ffff:ffff",
        "100:: 100::ffff:ffff:ffff:ffff 2001:: 2001:0:7f00:1:: 2001:1ff:ffff:: 2001:db8:: 2001:db8:ffff:ffff:ffff:ffff:ffff:ffff",
        "2002:7f00:1:: 2002:a00:1:: 3fff:: 3fff:fff:: 5f00:: fc00:: fd00:ec2::254 fdff:ffff:: fe80:: fe80::1 febf:ffff::",
        "fec0::1 ff00:: ff02::1 ffff:: ::ffff:0:7f00:1",
    ]
    .iter()
    .flat_map(|line| line.split(' '))
    {
        assert!(!is_public_ip(ip(text)), "{text}");
    }
    // Known servers, and the neighbours of the ranges.
    for text in [
        "1.1.1.1 8.8.8.8 93.184.216.34 1.0.0.0 9.255.255.255 11.0.0.0 100.63.255.255 100.128.0.0 126.255.255.255 128.0.0.0",
        "169.253.255.255 169.255.0.0 172.15.255.255 172.32.0.0 192.0.1.0 192.0.3.0 192.167.255.255 192.169.0.0 198.17.255.255",
        "198.20.0.0 198.51.99.255 198.51.101.0 203.0.112.255 203.0.114.0 223.255.255.255 168.63.129.15",
    ]
    .iter()
    .flat_map(|line| line.split(' '))
    {
        assert!(is_public_ip(ip(text)), "{text}");
        assert!(is_public_ip(ip(&format!("::ffff:{text}"))), "{text}");
    }
    for text in "2606:4700:4700::1111 2001:4860:4860::8888 2001:200:: 2a00:1450:4001::1 3ffe:ffff::".split(' ') {
        assert!(is_public_ip(ip(text)), "{text}");
    }
}
#[test]
fn one_private_address_refuses_the_name() {
    let check = |ips: &[&str], port| {
        let found: Vec<_> = ips.iter().map(|i| SocketAddr::new(ip(i), port)).collect();
        Rules::default().check(&found)
    };
    assert_eq!(check(&["1.1.1.1", "2606:4700:4700::1111"], 443), Ok(()));
    assert_eq!(check(&["1.1.1.1", "10.0.0.1"], 443), Err(No::Blocked));
    assert_eq!(check(&["::1", "1.1.1.1"], 443), Err(No::Blocked));
    assert_eq!(check(&["1.1.1.1"], 0), Err(No::Blocked));
    assert_eq!(check(&[], 443), Err(No::Unreachable));
}

#[tokio::test]
async fn socks_to_an_address_and_a_name() {
    let proxy = proxy(OPEN, 9).await;
    let v4 = echo("127.0.0.1:0").await.unwrap();
    let mut servers = vec![("127.0.0.1", v4), ("localhost", v4)];
    match echo("[::1]:0").await {
        Ok(v6) => servers.push(("::1", v6)),
        Err(_) => eprintln!("skipped: no IPv6 on this computer"),
    }
    for (host, server) in servers {
        // One step after the other, with a second method that we do not know.
        let mut s = say(proxy, [5, 2, 2, 0]).await;
        assert_eq!(hear(&mut s, 2).await, [5, 0]);
        let ask = socks_ask(1, host, server.port());
        s.write_all(&ask[3..]).await.unwrap();
        assert_eq!(hear(&mut s, 10).await, socks_answer(0), "{host}");
        echoes(&mut s).await;
        // And everything at once.
        let mut s = say(proxy, [&ask[..], b"early"].concat()).await;
        assert_eq!(hear(&mut s, 12).await[2..], socks_answer(0), "{host}");
        assert_eq!(hear(&mut s, 5).await, b"early");
        echoes(&mut s).await;
    }
}
#[tokio::test]
async fn socks_says_why_not() {
    let (strict, open) = (proxy(Rules::default(), 9).await, proxy(OPEN, 9).await);
    let server = echo("127.0.0.1:0").await.unwrap().port();
    let (_closed, closed) = closed_port();
    let mut cases = vec![
        (strict, socks_ask(1, "localhost", server), 2),
        (strict, socks_ask(1, "2130706433", server), 2),
        (strict, socks_ask(1, "1.1.1.1", 0), 2),
        (open, socks_ask(1, "10.0.0.1", 80), 2),
        (open, socks_ask(1, "127.0.0.1", closed), 5),
        (open, socks_ask(1, "no\0name", 80), 4),
        (open, socks_ask(2, "127.0.0.1", server), 7),
        (open, socks_ask(3, "127.0.0.1", server), 7),
        (open, vec![5, 1, 0, 5, 1, 0, 9], 8),
        (open, vec![5, 1, 0, 4, 1, 0, 1], 1),
    ];
    cases.extend(PRIVATE.map(|host| (strict, socks_ask(1, host, server), 2)));
    for (proxy, ask, code) in cases {
        let mut s = say(proxy, &ask).await;
        assert_eq!(hear(&mut s, 2).await, [5, 0]);
        assert_eq!(hear(&mut s, 10).await, socks_answer(code), "{ask:?}");
        assert_eq!(rest(&mut s).await, "");
    }
    for methods in [&[5, 1, 2][..], &[5, 0], &[5, 2, 1, 2]] {
        let mut s = say(open, methods).await;
        assert_eq!(hear(&mut s, 2).await, [5, 0xff]);
        assert_eq!(rest(&mut s).await, "");
    }
}

#[tokio::test]
async fn http_connect() {
    let proxy = proxy(OPEN, 9).await;
    let server = echo("127.0.0.1:0").await.unwrap();
    let yes = "HTTP/1.1 200 Connection Established\r\n\r\n";
    for host in ["127.0.0.1", "localhost"] {
        let ask = format!("CONNECT {host}:{} HTTP/1.1\r\n", server.port());
        let ask = ask + "Host: other\r\nProxy-Authorization: Basic c2VjcmV0\r\n\r\nearly";
        let mut s = say(proxy, ask).await;
        assert_eq!(hear(&mut s, yes.len()).await, yes.as_bytes());
        // Only what came after the head.
        assert_eq!(hear(&mut s, 5).await, b"early");
        echoes(&mut s).await;
    }
}
#[tokio::test]
async fn http_blocks_private_addresses() {
    let proxy = proxy(Rules::default(), 9).await;
    let server = echo("127.0.0.1:0").await.unwrap().port();
    for host in PRIVATE.into_iter().chain(["localhost", "0x7f.1"]) {
        let at = format!("{}:{server}", url_host(host));
        for ask in [
            format!("CONNECT {at} HTTP/1.1\r\nHost: {at}\r\n\r\n"),
            format!("GET http://{at}/latest/meta-data HTTP/1.1\r\nHost: example.com\r\n\r\n"),
            format!("POST http://{at}/ HTTP/1.1\r\nContent-Length: 4\r\n\r\nbody"),
        ] {
            let mut s = say(proxy, &ask).await;
            let want = "HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n";
            assert_eq!(rest(&mut s).await, want, "{ask}");
        }
    }
}
/// Answers one request that ends with `end`. Returns all that came, also what came late.
async fn server(end: &'static str) -> (SocketAddr, tokio::task::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let (mut s, _) = listener.accept().await.unwrap();
        let mut got = Vec::new();
        while !got.ends_with(end.as_bytes()) {
            assert_ne!(s.read_buf(&mut got).await.unwrap(), 0, "{got:?}");
        }
        let _ = timeout(Duration::from_millis(50), s.read_to_end(&mut got)).await;
        s.write_all(ANSWER.as_bytes()).await.unwrap();
        String::from_utf8(got).unwrap()
    });
    (address, task)
}
const ANSWER: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
#[tokio::test]
async fn http_passes_one_request_on() {
    let proxy = proxy(OPEN, 9).await;
    let next = "GET http://other.example/secret HTTP/1.1\r\nHost: other.example\r\n\r\n";
    let chunked = "Transfer-Encoding: Chunked\r\n\r\n";
    for (ask, sent, end, want) in [
        (
            "GET http://AT/path?q=1 HTTP/1.1\r\nHost: wrong.example\r\nAccept: */*\r\nProxy-Connection: keep-alive\r\n\
             Proxy-Authorization: Basic c2VjcmV0\r\nConnection: X-Own, keep-alive\r\nx-own: 1\r\nTE: trailers\r\n\r\n",
            "",
            "\r\n\r\n",
            "GET /path?q=1 HTTP/1.1\r\nHost: AT\r\nAccept: */*\r\nConnection: close\r\n\r\n",
        ),
        (
            "HEAD HTTP://AT HTTP/1.0\r\n\r\n",
            "",
            "\r\n\r\n",
            "HEAD / HTTP/1.0\r\nHost: AT\r\nConnection: close\r\n\r\n",
        ),
        (
            "OPTIONS http://AT HTTP/1.1\r\n\r\n",
            "",
            "\r\n\r\n",
            "OPTIONS * HTTP/1.1\r\nHost: AT\r\nConnection: close\r\n\r\n",
        ),
        (
            // The length stays, also if `Connection` names it.
            "POST http://AT?a=http://b HTTP/1.1\r\nConnection: content-length\r\nContent-Length: 4\r\n\r\n",
            "body",
            "body",
            "POST /?a=http://b HTTP/1.1\r\nHost: AT\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbody",
        ),
        (
            &format!("PUT http://AT/up HTTP/1.1\r\n{chunked}"),
            "4;name=value\r\nbody\r\n00a\r\n0123456789\r\n0\r\nTrailer: 1\r\n\r\n",
            "0\r\n\r\n",
            "PUT /up HTTP/1.1\r\nHost: AT\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n\
             4\r\nbody\r\na\r\n0123456789\r\n0\r\n\r\n",
        ),
    ] {
        let (address, task) = server(end).await;
        let at = |text: &str| text.replace("AT", &address.to_string());
        // The next request goes to another host. It must not reach this one.
        let mut s = say(proxy, at(ask) + sent + next).await;
        assert_eq!(rest(&mut s).await, ANSWER, "{ask}");
        assert_eq!(within(SOON, task).await.unwrap(), at(want));
    }
}
#[tokio::test]
async fn http_answer_comes_before_the_end_of_the_body() {
    let proxy = proxy(OPEN, 9).await;
    for ask in ["Content-Length: 99999", "Transfer-Encoding: chunked"] {
        let (address, task) = server("\r\n\r\n").await;
        let ask = format!("POST http://{address}/ HTTP/1.1\r\n{ask}\r\n\r\n");
        let mut s = say(proxy, ask).await;
        assert_eq!(rest(&mut s).await, ANSWER);
        within(SOON, task).await.unwrap();
    }
}
#[test]
fn http_requests_that_could_mean_two_things_are_refused() {
    let ask = |first: &str, fields: &str| parse(&format!("{first}\r\n{fields}\r\n"));
    let get = "GET http://a.example/ HTTP/1.1";
    let ok = ask("CONNECT a.example:443 HTTP/1.1", "").unwrap();
    let port = |ask: Ask| (ask.host, ask.port, ask.request.is_some());
    assert_eq!(port(ok), ("a.example".into(), 443, false));
    let ok = ask("GET http://[2606:4700::1]:81/ HTTP/1.1", "").unwrap();
    assert_eq!(port(ok), ("2606:4700::1".into(), 81, true));
    assert_eq!(port(ask(get, "").unwrap()), ("a.example".into(), 80, true));
    for first in [
        "",
        "GET",
        "GET / HTTP/1.1",
        "GET /?u=http://a.example/ HTTP/1.1",
        "GET http://a.example/",
        "GET http://a.example/ HTTP/2.0",
        "GET  http://a.example/ HTTP/1.1",
        "GET http://a.example/a b HTTP/1.1",
        "GET http://a.example/#x HTTP/1.1",
        "GET http:/// HTTP/1.1",
        "GET http://user:key@a.example/ HTTP/1.1",
        "GET http://1.1.1.1#@a.example/ HTTP/1.1",
        "GET http://a.example\\b/ HTTP/1.1",
        "GET http://a.example:+80/ HTTP/1.1",
        "GET http://a.example:65536/ HTTP/1.1",
        "GET http://a.example:80:80/ HTTP/1.1",
        "GET http://[::1/ HTTP/1.1",
        "GET http://[a.example]/ HTTP/1.1",
        "GET http://[::1]x/ HTTP/1.1",
        "GET https://a.example/ HTTP/1.1",
        "GET http://a.example/\u{e9}\n HTTP/1.1",
        "CONNECT a.example HTTP/1.1",
        "CONNECT a.example: HTTP/1.1",
        "CONNECT http://a.example:443 HTTP/1.1",
        "CONNECT ::1:443 HTTP/1.1",
    ] {
        assert_eq!(ask(first, ""), Err(BAD), "{first}");
    }
    for fields in [
        "Content-Length: 1\r\nContent-Length: 1\r\n",
        "Content-Length: 1, 1\r\n",
        "Content-Length: +1\r\n",
        "Content-Length: \r\n",
        "Content-Length: 99999999999999999999999\r\n",
        "Content-Length: 1\r\nTransfer-Encoding: chunked\r\n",
        "Transfer-Encoding: gzip, chunked\r\n",
        "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n",
        "Content-Length : 1\r\n",
        "A: b\r\n continued\r\n",
        ": b\r\n",
        "no colon\r\n",
        "A: b\nC: d\r\n",
        "A: b\rC: d\r\n",
        "A: \0\r\n",
    ] {
        assert_eq!(ask(get, fields), Err(BAD), "{fields:?}");
    }
    let old = "POST http://a.example/ HTTP/1.0";
    assert_eq!(ask(old, "Transfer-Encoding: chunked\r\n"), Err(BAD));
    let no = Err("501 Not Implemented");
    assert_eq!(ask("TRACE http://a.example/ HTTP/1.1", ""), no);
}
#[tokio::test]
async fn unfinished_and_oversized_requests() {
    let proxy = proxy(OPEN, 9).await;
    let first = "GET http://a.example/ HTTP/1.1\r\n";
    let long = format!("{first}A: {}", "b".repeat(MAX_HEAD as usize));
    let many = first.to_owned() + &"A: b\r\n".repeat(MAX_HEAD as usize / 6);
    for (ask, status) in [
        (&long[..], "431 Request Header Fields Too Large"),
        (&many, "431 Request Header Fields Too Large"),
        (first, BAD),
        ("GET http://a.exam", BAD),
        ("GET http://a.example/ HTTP/1.1\n\n", BAD),
        ("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n", BAD),
    ] {
        let mut s = say(proxy, ask).await;
        s.shutdown().await.unwrap();
        assert_eq!(rest(&mut s).await.as_bytes(), http_answer(status));
    }
    // Neither SOCKS5 nor HTTP: SOCKS4, TLS and nothing at all.
    for ask in [&[4, 1][..], &[0x16, 3, 1], &[]] {
        let mut s = say(proxy, ask).await;
        s.shutdown().await.unwrap();
        assert_eq!(rest(&mut s).await, "");
    }
}
#[tokio::test]
async fn broken_chunks_are_not_passed_on() {
    let long = "1".repeat(MAX_LINE as usize + 1);
    for (body, want) in [
        ("+4\r\nbody\r\n0\r\n\r\n", ""),
        ("\r\n", ""),
        ("4\nbody\r\n0\r\n\r\n", ""),
        ("10000000000000000\r\n", ""),
        (&long, ""),
        ("4\r\nbodyGET / HTTP/1.1\r\n\r\n", "4\r\nbody"),
        ("4\r\nbo", "4\r\nbo"),
        ("0\r\nTrailer: 1\r\n", ""),
    ] {
        let mut sent = Vec::new();
        let done = pass_chunks(&mut body.as_bytes(), &mut sent).await;
        assert!(done.is_err(), "{body}");
        assert_eq!(String::from_utf8(sent).unwrap(), want);
    }
}

#[tokio::test]
async fn the_next_client_waits_when_all_places_are_taken() {
    let proxy = proxy(OPEN, 1).await;
    let server = echo("127.0.0.1:0").await.unwrap();
    let ask = socks_ask(1, "127.0.0.1", server.port());
    let mut one = say(proxy, &ask).await;
    hear(&mut one, 12).await;
    let mut two = say(proxy, &ask).await;
    let early = timeout(Duration::from_millis(100), two.read_u8()).await;
    assert!(early.is_err());
    drop(one);
    assert_eq!(hear(&mut two, 12).await[2..], socks_answer(0));
    echoes(&mut two).await;
}
/// The clock of the test jumps whenever nothing else happens.
#[tokio::test(start_paused = true)]
async fn a_client_that_says_too_little_is_dropped() {
    let proxy = proxy(OPEN, 9).await;
    for start in [&b""[..], &[5], &[5, 1, 0, 5], b"GET http://a.example/"] {
        let began = Instant::now();
        let mut s = say(proxy, start).await;
        let _ = s.read_to_end(&mut Vec::new()).await;
        let took = began.elapsed();
        assert!(took >= HANDSHAKE && took < HANDSHAKE * 2, "{took:?}");
    }
}
#[tokio::test(start_paused = true)]
async fn silence_ends_a_connection_only_after_one_side_has_finished() {
    let proxy = proxy(OPEN, 9).await;
    // Reads everything and never answers or closes.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((s, _)) = listener.accept().await {
            open.push(s);
        }
    });
    let get = format!("GET http://127.0.0.1:{port}/ HTTP/1.1\r\n\r\n");
    for (ask, answer) in [(socks_ask(1, "127.0.0.1", port), 12), (get.into(), 0)] {
        let mut s = say(proxy, ask).await;
        let mut got = vec![0; answer];
        s.read_exact(&mut got).await.unwrap();
        let hours = Duration::from_secs(3 * 3600);
        assert!(timeout(hours, s.read_u8()).await.is_err());
        let began = Instant::now();
        s.shutdown().await.unwrap();
        let _ = s.read_to_end(&mut Vec::new()).await;
        let took = began.elapsed();
        assert!(took >= QUIET && took <= QUIET * 3, "{took:?}");
    }
}

#[tokio::test]
async fn off_means_that_nothing_listens() {
    // With a port that is free, so only the switch can be the reason.
    let off = run(false, "127.0.0.1:0", || panic!("listens"));
    within(SOON, off).await;
    // The status must not promise a proxy that could not start.
    let taken = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = taken.local_addr().unwrap().to_string();
    within(SOON, run(true, &address, || panic!("listens"))).await;
    let (told, listens) = tokio::sync::oneshot::channel();
    let on = run(true, "127.0.0.1:0", || told.send(()).unwrap());
    tokio::select! {
        () = on => panic!("ended"),
        told = within(SOON, listens) => told.unwrap(),
    }
}
#[test]
fn it_uses_a_port_of_its_own_on_the_loopback() {
    let vpn: SocketAddr = crate::VPN_ADDR.parse().unwrap();
    assert_eq!(vpn.to_string(), "127.0.0.1:8082");
    assert!(![crate::LLAMA_ADDR, crate::AGENT_ADDR].contains(&crate::VPN_ADDR));
    // The warm-up runs at the same time.
    let model = icepick_proto::catalog::get("qwen4-q4").unwrap();
    let spec = crate::process::Spec::default();
    let (small, _) = crate::warmup::small_server_args(model, spec, "/models".as_ref());
    assert_ne!(small.port, vpn.port());
}
/// Every way through the proxy, with a log that takes everything from everybody.
#[tokio::test]
async fn the_log_knows_nothing_about_the_traffic() {
    #[derive(Clone)]
    struct Ring(Arc<LogRing>);
    impl io::Write for Ring {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.write(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let ring = Ring(Arc::new(LogRing::new(100_000)));
    let writer = ring.clone();
    let all = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_writer(move || writer.clone())
        .finish();
    let _all = tracing::subscriber::set_default(all);
    tracing::trace!("the log works");

    let (address, _task) = server("\r\n\r\n").await;
    let (_closed, closed) = closed_port();
    let ports = [address.port(), closed].map(|p| p.to_string());
    let (open, strict) = (proxy(OPEN, 9).await, proxy(Rules::default(), 9).await);
    let plain = |host: &str| {
        let at = format!("http://{host}:{}", ports[0]);
        format!("GET {at}/secret-path HTTP/1.1\r\nCookie: secret-cookie\r\n\r\n").into_bytes()
    };
    for (proxy, ask) in [
        (open, plain("localhost")),
        (strict, plain("localhost")),
        (open, socks_ask(1, "secret-name\0", 80)),
        (open, socks_ask(1, "localhost", closed)),
        (strict, socks_ask(1, "192.168.77.88", 80)),
        (open, b"GET secret-broken\r\n\r\n".to_vec()),
    ] {
        let mut s = say(proxy, ask).await;
        let mut got = Vec::new();
        within(SOON, s.read_to_end(&mut got)).await.unwrap();
        assert!(!got.is_empty());
    }
    let log = ring.0.tail(usize::MAX).join("\n");
    assert!(log.contains("the log works"));
    let secrets = ["secret", "localhost", "127.0.0.1", "192.168.77.88"];
    for word in secrets.into_iter().chain(ports.iter().map(String::as_str)) {
        assert!(!log.contains(word), "{word}: {log}");
    }
}
