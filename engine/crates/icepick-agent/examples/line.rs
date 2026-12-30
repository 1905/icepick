//! The far end of the line alone, to measure it: `line <port> <address of an engine> <boot id>`, with the key in ICEPICK_API_KEY. Only on 127.0.0.1.
use icepick_agent::line;

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut next = || args.next().expect("line <port> <engine> <boot id>");
    let (port, engine, boot) = (next(), next(), next());
    let key = std::env::var("ICEPICK_API_KEY").expect("ICEPICK_API_KEY");
    let status = format!("{{\"boot_id\":\"{boot}\",\"stage\":\"ready\"}}");
    let app =
        line::router(&engine, key, || line::Engine::Away).route("/api/status", axum::routing::get(move || async move { status }));
    let listener = tokio::net::TcpListener::bind(format!("127.0.0.1:{port}")).await?;
    line::serve(listener, app).await
}
