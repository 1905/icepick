//! Quit from the Dock, log out and shut down come from the system and not from our menu. GPUI ends the program then. Here the
//! system asks first, and gets a no as long as the user has not decided what happens to a GPU that is on.
use super::Event;
use futures::channel::mpsc::UnboundedSender;
use objc2::{
    ffi::class_addMethod,
    runtime::{AnyClass, AnyObject, Imp, Sel},
    sel,
};
use objc2_app_kit::NSApplicationTerminateReply;
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

struct Guard {
    events: UnboundedSender<Event>,
    must_ask: Box<dyn Fn() -> bool + Send + Sync>,
}
static GUARD: OnceLock<Guard> = OnceLock::new();
static DECIDED: AtomicBool = AtomicBool::new(false);

/// `must_ask` looks at the state at the moment when the system asks.
pub fn hold(events: UnboundedSender<Event>, must_ask: impl Fn() -> bool + Send + Sync + 'static) {
    let must_ask = Box::new(must_ask);
    // There is one program, so there is one guard.
    let _ = GUARD.set(Guard { events, must_ask });
}
/// All questions are answered.
pub fn let_go() {
    DECIDED.store(true, Ordering::Relaxed);
}

type ShouldTerminate = extern "C-unwind" fn(&AnyObject, Sel, *mut AnyObject) -> NSApplicationTerminateReply;
extern "C-unwind" fn should_terminate(_: &AnyObject, _: Sel, _: *mut AnyObject) -> NSApplicationTerminateReply {
    match GUARD.get() {
        Some(guard) if !DECIDED.load(Ordering::Relaxed) && (guard.must_ask)() => {
            // Without anybody who hears it there is nobody who could ask.
            if guard.events.unbounded_send(Event::Quit).is_ok() {
                NSApplicationTerminateReply::TerminateCancel
            } else {
                NSApplicationTerminateReply::TerminateNow
            }
        }
        _ => NSApplicationTerminateReply::TerminateNow,
    }
}

/// Teaches the delegate of GPUI to answer `applicationShouldTerminate:`. Before the program runs, because the system looks at
/// the delegate when it gets it.
pub fn prepare() {
    let Some(delegate) = AnyClass::get(c"GPUIApplicationDelegate") else {
        return tracing::error!("Quit from the Dock cannot ask: GPUI has another delegate now");
    };
    let answer: ShouldTerminate = should_terminate;
    // SAFETY: all methods have the same size of a pointer, and the system calls this one only with the arguments that its
    // encoding names: `Q@:@` is an unsigned long that is returned, self, the selector, and one object. This is what
    // `applicationShouldTerminate:` has. The class exists for the whole life of the program and has no such method yet:
    // otherwise nothing is changed and the answer is no.
    let added = unsafe {
        let answer = std::mem::transmute::<ShouldTerminate, Imp>(answer);
        class_addMethod(
            std::ptr::from_ref(delegate).cast_mut(),
            sel!(applicationShouldTerminate:),
            answer,
            c"Q@:@".as_ptr(),
        )
    };
    if !added.as_bool() {
        tracing::error!("Quit from the Dock cannot ask: GPUI answers it by itself now");
    }
}
