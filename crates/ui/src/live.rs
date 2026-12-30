//! What a window follows: the newest snapshot, and a clock while something on the screen counts.
use futures::StreamExt;
use gpui::{App, AppContext, Context, Entity, Subscription, Task, Window};
use icepick_model::{Backend, Phase, Snapshot};
use std::{sync::Arc, time::Duration};

/// Notifies when the snapshot is new and once a second while its clock runs. Then the snapshot is the same `Arc` as before.
pub(crate) struct Live {
    pub snapshot: Arc<Snapshot>,
    _reading: Task<()>,
    ticking: Option<Task<()>>,
    _seen: Subscription,
}
impl Live {
    pub fn new(backend: &dyn Backend, window: &mut Window, cx: &mut App) -> Entity<Self> {
        let mut updates = backend.updates();
        cx.new(|cx: &mut Context<Self>| {
            let reading = cx.spawn_in(window, async move |this, cx| {
                while let Some(next) = updates.next().await {
                    if this.update_in(cx, |live, window, cx| live.show(next, window, cx)).is_err() {
                        break;
                    }
                }
            });
            let mut live = Self {
                snapshot: backend.snapshot(),
                _reading: reading,
                ticking: None,
                _seen: cx.observe_window_visibility(window, |live, _, window, cx| {
                    live.tick(window, cx);
                    cx.notify();
                }),
            };
            live.tick(window, cx);
            live
        })
    }
    fn show(&mut self, next: Arc<Snapshot>, window: &Window, cx: &mut Context<Self>) {
        if self.snapshot != next {
            self.snapshot = next;
            self.tick(window, cx);
            cx.notify();
        }
    }
    /// Money and times change every second, but only while there are any and somebody can see them.
    fn tick(&mut self, window: &Window, cx: &mut Context<Self>) {
        let phase = &self.snapshot.phase;
        let counts = phase.paying() || matches!(phase, Phase::Starting(_));
        if !(counts && window.is_visible()) {
            self.ticking = None;
        } else if self.ticking.is_none() {
            self.ticking = Some(cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(Duration::from_secs(1)).await;
                    if this.update(cx, |_, cx| cx.notify()).is_err() {
                        break;
                    }
                }
            }));
        }
    }
}
