//! `icepick`: the session for people and AI agents without a window.
//!
//! Exactly one program owns the session: the app, or `icepick serve`. Every command talks to it through `icepick_control`,
//! and starts one in the background if there is none. Words and rules come from `icepick_view`.

mod args;
mod awake;
mod config;
mod connect;
mod down;
mod mcp;
mod opencode;
mod outcome;
mod owner;
mod report;
mod session;
mod show;
mod stats;
mod terminal;
mod up;
mod world;

pub use args::Args;
pub use mcp::Tools;
pub use outcome::{Code, Fail, Said};
pub use owner::unused;
pub use terminal::Terminal;
pub use world::{Owner, World};

use args::Command;

/// Runs one command and prints what came out.
pub async fn run(args: Args, world: &World) -> Code {
    let result = match args.command {
        Command::Status => show::status(world).await,
        Command::Stats { period } => stats::stats(world, period).await,
        Command::Providers => show::providers(world).await,
        Command::Offers { gpu } => show::offers(world, gpu).await,
        Command::Up {
            yes,
            offer,
            gpu,
            model,
            effort,
            vpn,
            no_vpn,
        } => {
            let vpn = vpn.then_some(true).or_else(|| no_vpn.then_some(false));
            up::up(world, yes, offer, model, effort, vpn, gpu).await
        }
        Command::Down { forget: true, yes } => down::forget(world, yes).await,
        Command::Down { .. } => down::down(world).await,
        Command::Effort { level, model } => config::effort(world, level, model).await,
        Command::Config(opts) => config::config(world, opts).await,
        Command::Opencode { action } => opencode::run(world, action).await,
        Command::Log { path, tail } => show::log(world, path, tail).await,
        Command::Key { show } => show::key(world, show).await,
        Command::Connect {
            provider,
            max_price,
            cloud,
            misplaced_key,
        } => connect::connect(world, provider, max_price, cloud, misplaced_key.is_some()).await,
        Command::Disconnect { provider, yes } => connect::disconnect(world, provider, yes).await,
        // These two talk while they run.
        Command::Serve { exit_when_off } => return world.end(owner::serve(world, exit_when_off).await),
        Command::Mcp => return world.end(mcp::serve(world.clone()).await),
    };
    world.end(result.map(|said| world.say(&said)))
}
