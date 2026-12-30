//! What a command needs from outside.
use crate::{Code, Fail, Said, Terminal, owner::Background, terminal::Console};
use async_trait::async_trait;
use chrono::{FixedOffset, Local, Offset};
use icepick_engine::SystemClock;
use icepick_model::{Result, Time, ports::Clock};
use icepick_store::Dirs;
use std::{path::PathBuf, sync::Arc};

#[derive(Clone)]
pub struct World {
    pub socket: PathBuf,
    pub dirs: Dirs,
    pub clock: Arc<dyn Clock>,
    pub zone: fn(Time) -> FixedOffset,
    pub terminal: Arc<dyn Terminal>,
    pub owner: Arc<dyn Owner>,
    /// Results and errors as JSON, on stdout.
    pub json: bool,
}
/// Starts the program that owns the session.
#[async_trait]
pub trait Owner: Send + Sync {
    /// Comes back when it listens, with news for the user, or with the reason why it ended.
    async fn start(&self) -> std::result::Result<Option<String>, String>;
}

impl World {
    pub fn of_user(json: bool) -> Result<Self> {
        let dirs = Dirs::of_user()?;
        Ok(Self {
            socket: icepick_control::socket(&dirs.state),
            dirs,
            clock: Arc::new(SystemClock),
            zone: |t| t.with_timezone(&Local).offset().fix(),
            terminal: Arc::new(Console::default()),
            owner: Arc::new(Background),
            json,
        })
    }
    pub(crate) fn say(&self, said: &Said) {
        if self.json {
            self.terminal.result(&said.json.to_string());
        } else {
            self.terminal.result(&said.text);
        }
    }
    pub(crate) fn end(&self, result: std::result::Result<(), Fail>) -> Code {
        let Err(fail) = result else { return Code::Done };
        if self.json {
            self.terminal.result(&fail.json().to_string());
        } else {
            self.terminal.news(&fail.text);
        }
        fail.code
    }
}
