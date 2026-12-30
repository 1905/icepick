//! How the program ends without forgetting a GPU.
use icepick_model::{Failure, Phase, Snapshot};

/// What the user has decided.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Leaving {
    #[default]
    No,
    /// "Stop GPU and quit". `seen`: the stop is under way, so a stop that is not confirmed is a new answer and not the old one.
    WhenGone {
        seen: bool,
    },
    Now,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Wait,
    /// The GPU is on and nobody stops it. The wish can be lost when another program takes the session over. Twice does no harm.
    Stop,
    /// Nothing costs money any more.
    Quit,
    /// The provider did not confirm it, another GPU is on, or nobody can say so. The user has to know, so the program stays.
    AskAgain,
}
impl Leaving {
    /// Looks at the newest state while the program waits for the end of a GPU.
    pub fn look(&mut self, s: &Snapshot) -> Next {
        let Leaving::WhenGone { seen } = self else {
            return Next::Wait;
        };
        let next = match &s.phase {
            Phase::Stopping(_) => {
                *seen = true;
                Next::Wait
            }
            // The user wanted the first one off. This is news.
            Phase::Failed(f)
                if *seen
                    && f.rental.is_some()
                    && matches!(f.why, Failure::StopUnconfirmed | Failure::OtherAccount | Failure::Leftover) =>
            {
                Next::AskAgain
            }
            phase if phase.paying() => Next::Stop,
            // After a launch nobody knows yet if a GPU is on.
            Phase::Checking { .. } => Next::Wait,
            // A start without a rental may have sent its request already.
            Phase::Starting(_) => Next::Stop,
            _ if s.unsure.iter().any(|u| !u.silent) => Next::Wait,
            _ if s.may_cost() => Next::AskAgain,
            _ => Next::Quit,
        };
        match next {
            Next::AskAgain => *self = Leaving::No,
            Next::Quit => *self = Leaving::Now,
            Next::Wait | Next::Stop => {}
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use icepick_fakes::scenes;

    fn walk(names: &[&str]) -> Vec<Next> {
        let mut leaving = Leaving::WhenGone { seen: false };
        let look = |name: &&str| leaving.look(&scenes::get(name).unwrap());
        names.iter().map(look).collect()
    }
    #[test]
    fn the_program_ends_only_when_nothing_can_cost_money() {
        for scene in scenes::all() {
            let next = Leaving::WhenGone { seen: true }.look(&scene.snapshot);
            assert_eq!(next == Next::Quit, !scene.snapshot.may_cost(), "{}", scene.name);
        }
        assert_eq!(walk(&["stopping", "stopping", "off"]), [Next::Wait, Next::Wait, Next::Quit]);
    }
    #[test]
    fn a_stop_that_is_not_confirmed_keeps_the_program_open() {
        assert_eq!(walk(&["stopping", "failed-stop"]), [Next::Wait, Next::AskAgain]);
        // The user tries once more: the old answer is not the new one.
        assert_eq!(
            walk(&["failed-stop", "stopping", "off"]),
            [Next::Stop, Next::Wait, Next::Quit]
        );
    }
    #[test]
    fn what_else_can_cost_money_is_a_new_question() {
        // The first one is off, and another one comes up. Nobody has said that this one may be deleted.
        assert_eq!(walk(&["stopping", "failed-leftover"]), [Next::Wait, Next::AskAgain]);
        // Unless it is the one that the user saw.
        assert_eq!(
            walk(&["failed-leftover", "stopping", "off"]),
            [Next::Stop, Next::Wait, Next::Quit]
        );
        assert_eq!(walk(&["stopping", "off-unsure"]), [Next::Wait, Next::AskAgain]);
        let mut asking = scenes::get("off-unsure").unwrap();
        asking.unsure[0].silent = false;
        let mut leaving = Leaving::WhenGone { seen: true };
        assert_eq!(
            (leaving.look(&asking), leaving),
            (Next::Wait, Leaving::WhenGone { seen: true })
        );
    }
    #[test]
    fn a_new_owner_hears_the_wish_again() {
        let walk = walk(&["stopping", "checking", "ready", "stopping", "off"]);
        assert_eq!(walk, [Next::Wait, Next::Wait, Next::Stop, Next::Wait, Next::Quit]);
    }
    #[test]
    fn without_a_decision_nothing_ends() {
        for scene in scenes::all() {
            assert_eq!(Leaving::No.look(&scene.snapshot), Next::Wait);
            assert_eq!(Leaving::Now.look(&scene.snapshot), Next::Wait);
        }
    }
}
