//! What else can cost money: a provider that did not say which GPUs are on, and a second GPU. The window and the terminal use
//! the same words.
use crate::format::{hourly, names};
use icepick_model::{Check, Provider, Snapshot, Usd};

/// Somebody did not say yet whether a GPU of ours is on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Doubt {
    /// `Lium does not answer`
    pub who: String,
    /// Nobody failed yet, the answer is on its way.
    pub asking: bool,
}
impl Doubt {
    /// Below or behind `who`.
    pub const MORE: &str = "A GPU may still be running";
    /// `None`: every provider has said what is on.
    pub fn of(s: &Snapshot) -> Option<Self> {
        let silent: Vec<Provider> = s.unsure.iter().filter(|u| u.silent).map(|u| u.provider).collect();
        let refused = |p: &Provider| s.accounts.iter().any(|a| a.provider == *p && a.check == Check::Refused);
        let who = match silent[..] {
            [] if s.unsure.is_empty() => return None,
            [] => format!(
                "Checking {}…",
                names(&s.unsure.iter().map(|u| u.provider).collect::<Vec<_>>())
            ),
            [p] if refused(&p) => format!("{p} rejected the key"),
            [p] => format!("{p} didn't respond"),
            _ if silent.iter().all(refused) => format!("{} rejected the keys", names(&silent)),
            _ => format!("{} didn't respond", names(&silent)),
        };
        Some(Self {
            who,
            asking: silent.is_empty(),
        })
    }
    /// `Lium didn't respond, and a GPU may still be running`
    pub fn sentence(&self) -> String {
        format!("{}, and a GPU may still be running", self.who.trim_end_matches('…'))
    }
}

/// Where the other GPUs are, and what they cost together: `Vast, $0.45/hr`.
pub(crate) fn other_place(s: &Snapshot) -> Option<String> {
    let price: Usd = s.others.iter().map(|r| r.offer.price).sum();
    let mut at: Vec<Provider> = s.others.iter().map(|r| r.offer.provider()).collect();
    at.dedup();
    (!at.is_empty()).then(|| format!("{}, {}", names(&at), hourly(price)))
}
/// `Also running: Vast, $0.45/hr`, used in the sidebar and rail.
pub(crate) fn also_running(s: &Snapshot) -> Option<String> {
    other_place(s).map(|place| format!("Also running: {place}"))
}
/// `None`: there is no other one.
pub fn other_gpus(s: &Snapshot) -> Option<String> {
    let place = other_place(s)?;
    Some(match s.others.len() {
        1 => format!("Another GPU is running on {place}"),
        n => format!("{n} other GPUs are running on {place}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::scene;
    use icepick_fakes::scenes;
    use icepick_model::Unsure;

    fn who(silent: &[(Provider, bool)], refused: &[usize]) -> Option<Doubt> {
        let mut s = scene("off");
        s.unsure = silent.iter().map(|&(provider, silent)| Unsure { provider, silent }).collect();
        refused.iter().for_each(|i| s.accounts[*i].check = Check::Refused);
        Doubt::of(&s)
    }
    #[test]
    fn says_who_did_not_answer() {
        use Provider::{Lium, RunPod, Vast};
        let words = |silent: &[_], refused: &[usize]| who(silent, refused).map(|d| (d.who, d.asking));
        assert_eq!(words(&[], &[0]), None);
        assert_eq!(
            words(&[(Vast, false), (Lium, false)], &[]),
            Some(("Checking Vast and Lium…".into(), true))
        );
        assert_eq!(
            words(&[(Vast, false), (Lium, true)], &[]),
            Some(("Lium didn't respond".into(), false))
        );
        assert_eq!(
            words(&[(RunPod, true)], &[0]),
            Some(("RunPod rejected the key".into(), false))
        );
        assert_eq!(
            words(&[(RunPod, true), (Lium, true)], &[0]),
            Some(("RunPod and Lium didn't respond".into(), false))
        );
        assert_eq!(
            words(&[(RunPod, true), (Vast, true)], &[0, 1]),
            Some(("RunPod and Vast rejected the keys".into(), false))
        );
    }
    #[test]
    fn other_gpus_have_a_price() {
        let mut s = scene("ready");
        assert_eq!(other_gpus(&s), None);
        s.others = vec![scenes::rental(60)];
        assert_eq!(other_gpus(&s).as_deref(), Some("Another GPU is running on Lium, $0.63/hr"));
        s.others.push(scenes::rental(60));
        assert_eq!(other_gpus(&s).as_deref(), Some("2 other GPUs are running on Lium, $1.26/hr"));
    }
}
