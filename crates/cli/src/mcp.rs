//! `icepick mcp`: the session as tools for AI agents, over the Model Context Protocol.
//!
//! Many clients give up on a tool after a minute, and a start takes longer. So no tool waits longer than [`HOLD`]: it answers with
//! the state of then, and `gpu_status` can wait for the rest. Every call makes its own way to the session, so it does not matter
//! which program owns it, or if that changes.
use crate::{
    Code, Fail, Said, Terminal, World,
    args::{model, offer},
    report,
    session::{Miss, Session},
    up::{another, deal, offer_of, same_model},
};
use async_trait::async_trait;
use icepick_model::{API_MODEL, Ai, EDITION, Offer, Phase, Secret, Snapshot, market, this_build};
use icepick_view::format::{hourly, money};
use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    schemars::{self, JsonSchema},
    tool, tool_handler, tool_router,
    transport::stdio,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{io, sync::Arc, time::Duration};
use tokio::time::timeout;

const HOLD: Duration = Duration::from_secs(45);
/// A very long answer at the speed of the GPU.
const LONGEST_ANSWER: Duration = Duration::from_secs(600);

pub(crate) async fn serve(world: World) -> Result<(), Fail> {
    let failed = |e: String| Fail::new(Code::Failed, format!("The connection to the agent failed: {e}"));
    let running = Tools::new(world).serve(stdio()).await.map_err(|e| failed(e.to_string()))?;
    running.waiting().await.map_err(|e| failed(e.to_string()))?;
    Ok(())
}

#[derive(Clone)]
pub struct Tools {
    world: World,
}
#[derive(Deserialize, JsonSchema)]
struct StatusArgs {
    /// While the GPU starts or stops: wait up to 45 seconds for the end of that.
    #[serde(default)]
    wait: bool,
}
#[derive(Deserialize, JsonSchema)]
struct UpArgs {
    /// The price per hour in dollars that you told the user and that the user agreed to. If the offer costs more, nothing is rented.
    /// If the provider then bills more than its offer said, the GPU goes back at once.
    confirm_price: f64,
    /// Exactly this offer from gpu_offers, or nothing. Without it: the best pick.
    offer: Option<String>,
    /// The model for this start: qwen4-q4 (fast) or muse-q4 (Muse-Glimmer-1.5-30B-Unbound by nokeep, https://nokeep.ai: slower, for
    /// very long texts). Without it: the one of the settings. gpu_offers names start times and download fees for that one.
    model: Option<String>,
    /// Only for an offer with a download_fee: the fee in dollars that the user agreed to. It is paid once per start.
    confirm_download_fee: Option<f64>,
}
#[derive(Deserialize, JsonSchema)]
struct AskArgs {
    /// What the model should do. It knows nothing about your conversation.
    prompt: String,
    /// The rules for the model, before the prompt.
    system: Option<String>,
    /// The longest answer, in tokens, with the thinking in it. Usually 4096, for muse-q4 8192.
    max_tokens: Option<u32>,
    /// Let the model think before it answers: slower, better for hard questions. muse-q4 always thinks a little, with this a lot.
    #[serde(default)]
    think: bool,
}

#[tool_router]
impl Tools {
    pub fn new(world: World) -> Self {
        let terminal = Arc::new(NobodyThere(world.terminal.clone()));
        Self {
            world: World { terminal, ..world },
        }
    }

    #[tool(
        name = "gpu_status",
        description = "Is the GPU on, which model runs, where is the GPU, what does it cost, when does it stop, and where is its API. Costs nothing. Call it first: \
                       if the GPU is on, use it and do not start another one.",
        annotations(title = "State of the GPU", read_only_hint = true)
    )]
    async fn gpu_status(&self, Parameters(args): Parameters<StatusArgs>) -> CallToolResult {
        self.answer(async |session| {
            let known = session.checked().await?;
            let s = if args.wait { session.settled().await? } else { known };
            Ok(report::status(&s, session.now()))
        })
        .await
    }

    #[tool(
        name = "gpu_offers",
        description = "Supported GPUs that can be rented now, with prices per hour and the expected time to start. The best pick has \
                       best = true. Costs nothing.",
        annotations(title = "GPUs for rent", read_only_hint = true)
    )]
    async fn gpu_offers(&self) -> CallToolResult {
        self.answer(async |session| crate::show::offers_in(session, None).await).await
    }

    #[tool(
        name = "gpu_up",
        description = "COSTS MONEY by the hour, from the account of the user, until gpu_down. Rents one GPU and starts the model on it. \
                       First tell the user the price from gpu_offers and get a yes, then pass that price. The start takes 2 to 10 \
                       minutes: while the state is \"starting\", call gpu_status with wait = true until it is \"on\" or \"failed\". \
                       Does nothing if a GPU is on already.",
        annotations(
            title = "Rent and start the GPU",
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = true
        )
    )]
    async fn gpu_up(&self, Parameters(args): Parameters<UpArgs>) -> CallToolResult {
        self.answer(async |session| up(session, args).await).await
    }

    #[tool(
        name = "gpu_down",
        description = "Stops the GPU: the rented machine is deleted, and the costs end. Also cancels a start. Tell the user what the \
                       session cost. If the answer has may_cost_money = true, the provider has not confirmed the stop: call gpu_status \
                       with wait = true, and if it stays so, tell the user at once.",
        annotations(
            title = "Stop the GPU",
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = true
        )
    )]
    async fn gpu_down(&self) -> CallToolResult {
        self.answer(async |session| session.down().await).await
    }

    #[tool(
        name = "ask_model",
        description = "One request to the unrestricted model on the GPU. The GPU must be on; a request costs nothing extra. For many \
                       requests use the API from gpu_status directly.",
        annotations(title = "Ask the model", read_only_hint = true)
    )]
    async fn ask_model(&self, Parameters(args): Parameters<AskArgs>) -> CallToolResult {
        let answer = async {
            let session = Session::open(&self.world).await?;
            ask(&session, args).await
        };
        match answer.await {
            Ok(text) => CallToolResult::success(vec![ContentBlock::text(text)]),
            Err(fail) => CallToolResult::structured_error(fail.json()),
        }
    }

    async fn answer(&self, work: impl AsyncFnOnce(&Session) -> Result<Said, Fail>) -> CallToolResult {
        let session = match Session::open(&self.world).await {
            Ok(session) => session,
            Err(fail) => return CallToolResult::structured_error(fail.json()),
        };
        match timeout(HOLD, work(&session)).await {
            Ok(Ok(said)) => CallToolResult::structured(said.json),
            Ok(Err(fail)) => CallToolResult::structured_error(fail.json()),
            Err(_) => CallToolResult::structured(report::status(&session.snapshot(), session.now()).json),
        }
    }
}
#[tool_handler]
impl ServerHandler for Tools {
    fn get_info(&self) -> ServerConfig {
        let models = Ai::ALL.map(|ai| format!("{} is {}", ai.id(), ai.credit())).join(", ");
        let what = format!(
            "{} rents one private GPU for the user and runs a model without refusals on it ({models}). It costs money by \
             the hour while it is on. Start it only with the consent of the user, stop it when the work is done, and say what it cost.",
            EDITION.name
        );
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(EDITION.id, this_build!().version))
            .with_instructions(what)
    }
}

impl Session {
    /// The next state that lasts.
    async fn settled(&self) -> Result<Arc<Snapshot>, Fail> {
        let lasts = |s: &Snapshot| !matches!(s.phase, Phase::Checking { .. } | Phase::Starting(_) | Phase::Stopping(_));
        self.until(HOLD, lasts).await.or_else(|miss| match miss {
            Miss::Late => Ok(self.snapshot()),
            Miss::Ended => Err(self.lost()),
        })
    }
}
/// Rents exactly one offer. If it is gone, the agent has to tell the user the next price.
async fn up(session: &Session, args: UpArgs) -> Result<Said, Fail> {
    let wanted = args.offer.as_deref().map(offer).transpose();
    let wanted = wanted.map_err(|why| Fail::new(Code::WrongUse, format!("This is not the id of an offer: {why}.")))?;
    let ai = args.model.as_deref().map(model).transpose();
    let ai = ai.map_err(|why| Fail::new(Code::WrongUse, format!("There is no such model: {why}.")))?;
    let s = session.free().await?;
    if let Some(on) = offer_of(&s.phase) {
        if wanted.is_some_and(|id| id != on) {
            return Err(another(&s, session));
        }
        same_model(&s, ai)?;
    } else {
        let s = session.market().await;
        let runs = ai.unwrap_or(s.settings.ai);
        let best = || market::best_for(&s.market.offers, &s.accounts, runs, s.settings.gpu).map(|o| o.id.clone());
        let wanted = wanted.or_else(best);
        let (command, _) = deal(&s, wanted.as_ref(), ai, None, None, session.now())?;
        if let Some(offer) = s.market.offers.iter().find(|o| Some(&o.id) == wanted.as_ref()) {
            agreed(offer, runs, args.confirm_price, args.confirm_download_fee)?;
        }
        session.start(command).await?;
    }
    let s = session.settled().await?;
    if let Phase::Failed(f) = &s.phase {
        return Err(Fail::of(f, &s, session.now()));
    }
    Ok(report::status(&s, session.now()))
}
/// People read prices in cents, so that is how they are compared.
fn agreed(offer: &Offer, ai: Ai, price: f64, fee: Option<f64>) -> Result<(), Fail> {
    let cents = |dollars: f64| (dollars * 100.0).round();
    let no = |text: String| {
        Err(Fail::new(
            Code::Failed,
            format!("Nothing is rented. {text} Ask the user again."),
        ))
    };
    if cents(offer.price.dollars()) > cents(price) {
        return no(format!("The price is {}, more than the user agreed to.", hourly(offer.price)));
    }
    if offer.has_download_fee(ai) && cents(offer.download_cost(ai).dollars()) > cents(fee.unwrap_or(0.0)) {
        let fee = money(offer.download_cost(ai));
        return no(format!(
            "This offer has a download fee of {fee} for each start, and the user did not agree to that."
        ));
    }
    Ok(())
}

async fn ask(session: &Session, args: AskArgs) -> Result<String, Fail> {
    let s = session.checked().await?;
    if !matches!(&s.phase, Phase::Ready(ready) if !ready.restarting) {
        let state = report::status(&s, session.now()).text;
        return Err(Fail::at(&s, format!("The GPU is not ready. {state}")));
    }
    let key = session.key().await?;
    let failed = |why: String| Fail::at(&s, format!("The model did not answer: {why}. The GPU is still on."));
    let system = args.system.map(|text| json!({ "role": "system", "content": text }));
    let messages: Vec<Value> = system
        .into_iter()
        .chain([json!({ "role": "user", "content": args.prompt })])
        .collect();
    let ai = s.ai();
    let mut body = json!({
        "model": API_MODEL,
        "messages": messages,
        "max_tokens": args.max_tokens.unwrap_or(ai.facts().longest_answer / 2),
    });
    if ai.facts().always_thinks {
        body["reasoning_effort"] = json!(if args.think { "high" } else { "low" });
    } else {
        body["chat_template_kwargs"] = json!({ "enable_thinking": args.think });
    }
    let answer = request(&s.settings.address(), &key, &body).await;
    let answer = answer.map_err(|e| failed(e.without_url().to_string()))?;
    let choice = &answer["choices"][0];
    let text = choice["message"]["content"]
        .as_str()
        .ok_or_else(|| failed("the answer has no text".into()))?;
    let cut = choice["finish_reason"] == "length";
    Ok(if cut {
        format!("{text}\n\n[The answer is cut off here: it reached max_tokens.]")
    } else {
        text.into()
    })
}
async fn request(address: &str, key: &Secret, body: &Value) -> reqwest::Result<Value> {
    // The key must not go to a proxy, and the model is on this computer.
    let client = reqwest::Client::builder().no_proxy().timeout(LONGEST_ANSWER).build()?;
    let request = client
        .post(format!("{address}/chat/completions"))
        .bearer_auth(key.expose())
        .json(body);
    request.send().await?.error_for_status()?.json().await
}

/// An agent reads only what the tools answer. Stdout belongs to the protocol.
struct NobodyThere(Arc<dyn Terminal>);
#[async_trait]
impl Terminal for NobodyThere {
    fn live(&self) -> bool {
        false
    }
    fn result(&self, text: &str) {
        self.news(text);
    }
    fn news(&self, text: &str) {
        self.0.news(text);
    }
    fn step(&self, _: &str) {}
    async fn yes(&self, _: &str) -> bool {
        false
    }
    async fn secret(&self, _: &str) -> io::Result<Secret> {
        Err(io::ErrorKind::Unsupported.into())
    }
    /// Ctrl+C ends the whole program, as usual.
    async fn interrupted(&self) {
        std::future::pending().await
    }
}
