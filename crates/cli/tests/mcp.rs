//! An agent that speaks the protocol by hand, with the tools of `icepick mcp`.
#![allow(clippy::unwrap_used)]
mod stage;

use icepick_cli::Tools;
use icepick_fakes::cloud::Delete;
use icepick_model::{EDITION, Provider};
use rmcp::ServiceExt;
use serde_json::{Value, json};
use stage::{Desk, Stage};
use std::time::Duration;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf, WriteHalf, duplex, split},
    net::TcpListener,
    time::Instant,
};

struct Agent {
    says: WriteHalf<DuplexStream>,
    hears: Lines<BufReader<ReadHalf<DuplexStream>>>,
    /// What the present protocol wants in every request. The older ones begin with a handshake instead.
    meta: Option<Value>,
    id: u32,
}
impl Agent {
    fn new(stage: &Stage, meta: Option<Value>) -> Self {
        let (here, there) = duplex(1 << 20);
        let tools = Tools::new(stage.world(&Desk::script(), true));
        tokio::spawn(async move { tools.serve(split(there)).await.unwrap().waiting().await.unwrap() });
        let (reader, says) = split(here);
        Self {
            says,
            hears: BufReader::new(reader).lines(),
            meta,
            id: 0,
        }
    }
    fn modern(stage: &Stage) -> Self {
        let meta = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientInfo": { "name": "test", "version": "1" },
            "io.modelcontextprotocol/clientCapabilities": {},
        });
        Self::new(stage, Some(meta))
    }
    async fn say(&mut self, message: Value) {
        self.says.write_all(format!("{message}\n").as_bytes()).await.unwrap();
    }
    async fn request(&mut self, method: &str, mut params: Value) -> Value {
        self.id += 1;
        if let Some(meta) = &self.meta {
            params["_meta"] = meta.clone();
        }
        self.say(json!({ "jsonrpc": "2.0", "id": self.id, "method": method, "params": params }))
            .await;
        let answer: Value = serde_json::from_str(&self.hears.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(answer["id"], self.id, "{answer}");
        answer
    }
    async fn call(&mut self, tool: &str, arguments: Value) -> Value {
        let begun = Instant::now();
        let answer = self
            .request("tools/call", json!({ "name": tool, "arguments": arguments }))
            .await;
        assert!(
            begun.elapsed() < Duration::from_secs(55),
            "many clients give up after a minute"
        );
        answer["result"].clone()
    }
    /// The facts of an answer that went well.
    async fn good(&mut self, tool: &str, arguments: Value) -> Value {
        let result = self.call(tool, arguments).await;
        assert_eq!(result["isError"], false, "{result}");
        let text: Value = serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text, result["structuredContent"], "the same for clients that only know text");
        text
    }
    async fn refused(&mut self, tool: &str, arguments: Value) -> String {
        let result = self.call(tool, arguments).await;
        assert_eq!(result["isError"], true, "{result}");
        result["structuredContent"]["error"].as_str().unwrap().into()
    }
}

#[tokio::test(start_paused = true)]
async fn speaks_the_present_protocol_and_the_ones_before() {
    let stage = Stage::new();
    let mut modern = Agent::modern(&stage);
    let found = modern.request("server/discover", json!({})).await["result"].clone();
    assert!(
        found["supportedVersions"].as_array().unwrap().contains(&json!("2026-07-28")),
        "{found}"
    );
    assert!(found["instructions"].as_str().unwrap().contains("costs money"));

    let mut older = Agent::new(&stage, None);
    let hello = json!({ "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": { "name": "test", "version": "1" } });
    let hello = older.request("initialize", hello).await["result"].clone();
    assert_eq!(
        (&hello["protocolVersion"], &hello["serverInfo"]["name"]),
        (&json!("2025-06-18"), &json!(EDITION.id))
    );
    older
        .say(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
        .await;

    for agent in [&mut modern, &mut older] {
        let list = agent.request("tools/list", json!({})).await["result"]["tools"].clone();
        let list = list.as_array().unwrap();
        let names: Vec<_> = list.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["ask_model", "gpu_down", "gpu_offers", "gpu_status", "gpu_up"]);
        let up = &list[4];
        assert!(up["description"].as_str().unwrap().starts_with("COSTS MONEY"));
        assert_eq!(up["inputSchema"]["required"], json!(["confirm_price"]));
        assert_eq!(agent.good("gpu_status", json!({})).await["state"], "off");
    }
}

// The clock of the test stands still and jumps ahead when nothing happens. On Windows that is so while a pipe or a connection works.
#[cfg_attr(windows, ignore = "the clock of the test runs away from the pipe")]
#[tokio::test(start_paused = true)]
async fn an_agent_rents_asks_and_stops() {
    let stage = Stage::new();
    let model = TcpListener::bind("127.0.0.1:0").await.unwrap();
    stage
        .store
        .edit(|files| files.settings.port = model.local_addr().unwrap().port());
    let mut agent = Agent::modern(&stage);
    let offers = agent.good("gpu_offers", json!({})).await;
    let best = &offers["offers"][0];
    assert_eq!((&best["best"], &best["price_per_hour"]), (&json!(true), &json!(0.45)));
    let early = agent.refused("ask_model", json!({ "prompt": "Hello" })).await;
    assert!(early.contains("The GPU is not ready. OFF"), "{early}");

    let cheap = agent.refused("gpu_up", json!({ "confirm_price": 0.44 })).await;
    assert!(
        cheap.contains("The price is $0.45/hr, more than the user agreed to."),
        "{cheap}"
    );
    assert_eq!(stage.rented(), 0);
    let mut state = agent.good("gpu_up", json!({ "confirm_price": 0.45 })).await;
    assert_eq!(
        (&state["state"], &state["may_cost_money"]),
        (&json!("starting"), &json!(true))
    );
    let mut waits = 0;
    while state["state"] == "starting" {
        state = agent.good("gpu_status", json!({ "wait": true })).await;
        waits += 1;
    }
    assert_eq!((&state["state"], &state["gpu"]["offer"]), (&json!("on"), &best["id"]));
    assert!(waits < 6, "{waits} calls for one start");
    let again = agent.good("gpu_up", json!({ "confirm_price": 0.45 })).await;
    assert_eq!((&again["state"], stage.rented()), (&json!("on"), 1));

    let request = tokio::spawn(answer_one(model));
    let answer = agent
        .call(
            "ask_model",
            json!({ "prompt": "Hello", "system": "Be short", "max_tokens": 5 }),
        )
        .await;
    let text = answer["content"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("Hello yourself") && text.contains("cut off here"), "{text}");
    let request = request.await.unwrap();
    assert!(
        request.starts_with("POST /v1/chat/completions ") && request.contains("Bearer sk-fake-icepick-0000"),
        "{request}"
    );
    let body: Value = serde_json::from_str(request.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(
        (&body["messages"][0]["content"], &body["messages"][1]["content"]),
        (&json!("Be short"), &json!("Hello"))
    );
    assert_eq!((&body["model"], &body["max_tokens"]), (&json!("icepick-01"), &json!(5)));
    assert_eq!(body["chat_template_kwargs"], json!({ "enable_thinking": false }));
    // Nobody listens on the port any more.
    let silent = agent.refused("ask_model", json!({ "prompt": "Hello" })).await;
    assert!(
        silent.contains("The model did not answer") && !silent.contains("sk-"),
        "{silent}"
    );

    let down = agent.good("gpu_down", json!({})).await;
    assert_eq!((&down["state"], &down["may_cost_money"]), (&json!("off"), &json!(false)));
    assert!(
        down["message"].as_str().unwrap().starts_with("The GPU is off. $0.0"),
        "{down}"
    );
    assert_eq!(stage.paid(), 0);
}
#[tokio::test(start_paused = true)]
async fn an_agent_can_choose_the_model() {
    let stage = Stage::new();
    let model = TcpListener::bind("127.0.0.1:0").await.unwrap();
    stage
        .store
        .edit(|files| files.settings.port = model.local_addr().unwrap().port());
    let mut agent = Agent::modern(&stage);
    let wrong = agent
        .refused("gpu_up", json!({ "confirm_price": 0.45, "model": "muse" }))
        .await;
    assert!(wrong.contains("There is no such model: use qwen4-q4 or muse-q4"), "{wrong}");
    let mut state = agent
        .good("gpu_up", json!({ "confirm_price": 0.45, "model": "muse-q4" }))
        .await;
    while state["state"] == "starting" {
        state = agent.good("gpu_status", json!({ "wait": true })).await;
    }
    assert_eq!((&state["state"], &state["api"]["runs"]), (&json!("on"), &json!("muse-q4")));
    let other = agent
        .refused("gpu_up", json!({ "confirm_price": 0.45, "model": "qwen4-q4" }))
        .await;
    assert!(other.contains("GPU is running muse-q4, not qwen4-q4"), "{other}");
    // It cannot stop thinking, so the request says how much and leaves room for it.
    let request = tokio::spawn(answer_one(model));
    agent.call("ask_model", json!({ "prompt": "Hello" })).await;
    let request = request.await.unwrap();
    let body: Value = serde_json::from_str(request.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(
        (&body["model"], &body["reasoning_effort"], &body["max_tokens"]),
        (&json!("icepick-01"), &json!("low"), &json!(8192))
    );
    assert_eq!(body.get("chat_template_kwargs"), None);
    agent.good("gpu_down", json!({})).await;
}
/// The model server for one request. Gives back what it was asked.
async fn answer_one(model: TcpListener) -> String {
    let (mut stream, _) = model.accept().await.unwrap();
    let mut request = String::new();
    let whole = |request: &str| {
        let (head, body) = request.split_once("\r\n\r\n")?;
        let length = head
            .lines()
            .find_map(|l| l.to_lowercase().strip_prefix("content-length: ")?.parse().ok())?;
        Some(body.len() >= length)
    };
    while whole(&request) != Some(true) {
        let mut part = [0; 4096];
        let n = stream.read(&mut part).await.unwrap();
        request += std::str::from_utf8(&part[..n]).unwrap();
    }
    let body = json!({ "choices": [{ "message": { "content": "Hello yourself" }, "finish_reason": "length" }] }).to_string();
    let head = "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length";
    stream
        .write_all(format!("{head}: {}\r\n\r\n{body}", body.len()).as_bytes())
        .await
        .unwrap();
    request
}

#[tokio::test(start_paused = true)]
async fn a_download_fee_needs_its_own_yes() {
    let stage = Stage::new();
    let mut agent = Agent::modern(&stage);
    let fee = json!({ "offer": "vast/vast-4108", "confirm_price": 0.58 });
    let refused = agent.refused("gpu_up", fee.clone()).await;
    assert!(refused.contains("a download fee of $0.20 for each start"), "{refused}");
    let unknown = agent
        .refused("gpu_up", json!({ "offer": "vast/1", "confirm_price": 9 }))
        .await;
    assert!(unknown.contains("GPU was taken"), "{unknown}");
    assert_eq!(stage.rented(), 0);
    let mut agreed = fee;
    agreed["confirm_download_fee"] = json!(0.2);
    assert_eq!(agent.good("gpu_up", agreed).await["gpu"]["offer"], "vast/vast-4108");
    // A wish without a price is not a wish.
    let answer = agent
        .request("tools/call", json!({ "name": "gpu_up", "arguments": {} }))
        .await;
    let error = answer["error"]["message"]
        .as_str()
        .or(answer["result"]["content"][0]["text"].as_str());
    assert!(error.unwrap().contains("confirm_price"), "{answer}");
}

#[tokio::test(start_paused = true)]
async fn a_stop_that_is_not_confirmed_is_said_so() {
    let stage = Stage::new();
    stage.run("up --yes").await;
    stage.cloud.at(Provider::Vast, |s| s.delete = Delete::Ignored);
    let mut agent = Agent::modern(&stage);
    let mut state = agent.good("gpu_down", json!({})).await;
    assert_eq!(
        (&state["state"], &state["may_cost_money"]),
        (&json!("stopping"), &json!(true))
    );
    while state["state"] == "stopping" {
        state = agent.good("gpu_status", json!({ "wait": true })).await;
    }
    assert_eq!((&state["state"], &state["may_cost_money"]), (&json!("failed"), &json!(true)));
    assert!(
        state["message"]
            .as_str()
            .unwrap()
            .contains("may still be running and cost $0.45/hr"),
        "{state}"
    );
}
