//! Many short sessions with random trouble and random commands. The truths of [`Stage::check`] hold after every step.
#![allow(clippy::unwrap_used)]
mod stage;
use icepick_fakes::cloud::{Delete, Health, Mood, Rent};
use icepick_model::{Command, Failure, Offer, Phase, Provider, Secret, Usd, ports::Error};
use stage::*;
use std::time::Duration;

/// Small, and the same numbers for the same seed on every computer.
struct Dice(u64);
impl Dice {
    fn roll(&mut self, sides: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) % sides
    }
    fn seconds(&mut self, most: u64) -> Duration {
        Duration::from_secs(self.roll(most))
    }
}

/// The account of the user, and another one of the same person.
const KEYS: [&str; 2] = ["key-of-the-right-account-a1b2", "key-of-another-account-9z9z"];
fn save_key(provider: Provider, key: &str) -> Command {
    Command::SaveProvider {
        provider,
        key: Some(Secret::new(key)),
        settings: Default::default(),
    }
}

async fn step(stage: &mut Stage, dice: &mut Dice) {
    let provider = Provider::ALL[dice.roll(3) as usize];
    match dice.roll(33) {
        32 => {
            let on = stage.now().phase.clone();
            if is_ready(&on) || failure(&on) == Some(&Failure::Lost) {
                stage.cloud.rename(&on.rental().unwrap().boot_id);
            }
        }
        31 => stage.forget(),
        24 => stage.cloud.at(provider, |s| {
            s.lag = [0, 5, 60, 150].map(Duration::from_secs)[dice.roll(4) as usize]
        }),
        25 => {
            let offer = stage.cloud.at(provider, |s| s.offers[0].clone());
            stage.cloud.add_pod(&offer, &format!("{:016x}", dice.roll(u64::MAX)));
        }
        26 => {
            let bills = [None, Some(0), Some(60), Some(300)][dice.roll(4) as usize].map(Usd::cents);
            stage.cloud.at(provider, |s| s.bills = bills);
        }
        27 => {
            // The program ends in the middle of a stop.
            stage.send(Command::Stop);
            stage.pass_dark(dice.roll(4)).await;
            stage.pass_moment().await;
            stage.crash().await;
            stage.pass_dark(dice.roll(200)).await;
            stage.launch().await;
        }
        28 => stage.cloud.at(provider, |s| s.mood = Mood::KeyRefused),
        29..=30 => {
            stage.send(save_key(provider, KEYS[dice.roll(2) as usize]));
            stage.cloud.at(provider, |s| s.mood = Mood::Good);
        }
        0..=2 => stage.send(Command::Start(None)),
        3..=4 => {
            let offers = stage.now().market.offers.clone();
            let usable: Vec<&Offer> = offers.iter().filter(|o| o.gpu.name == "RTX 5090").collect();
            if !usable.is_empty() {
                stage.send(pick(usable[dice.roll(usable.len() as u64) as usize]));
            }
        }
        5..=7 => stage.send(Command::Stop),
        8 => stage.send(Command::Dismiss),
        9 => stage.send(Command::Refresh(None)),
        10..=11 => {
            let rent = match dice.roll(11) {
                // Not longer than the engine waits for a pod that nobody answers for.
                8 => Rent::Late(dice.seconds(170)),
                7 => Rent::No(Error::MaybeRented("no clear answer".into())),
                0 => Rent::No(Error::Gone),
                6 => Rent::No(Error::Unavailable("not now".into())),
                1 => Rent::No(Error::NoMoney),
                2 => Rent::No(Error::Other("bad request".into())),
                3 => Rent::No(Error::Silent("no route".into())),
                4 => Rent::Lost(dice.seconds(100)),
                5 => Rent::Never,
                _ => Rent::After(dice.seconds(100)),
            };
            stage.cloud.at(provider, |s| s.rents.push_back(rent));
        }
        12 => {
            let health = match dice.roll(6) {
                0 => Health::Busy,
                4 => Health::NoImage,
                1 => Health::Dead,
                3 => Health::Pending,
                2 => Health::Fails("out of memory".into()),
                _ => Health::StopsAnswering(dice.roll(300) as i64),
            };
            stage.cloud.at(provider, |s| s.machines.push_back(health));
        }
        13..=14 => {
            let mood = [Mood::Good, Mood::Good, Mood::Silent, Mood::Hangs, Mood::NoList][dice.roll(5) as usize].clone();
            stage.cloud.at(provider, |s| s.mood = mood);
        }
        15 => {
            let all = [Delete::Works, Delete::Works, Delete::Fails, Delete::Ignored, Delete::Lingers];
            let delete = all[dice.roll(5) as usize].clone();
            stage.cloud.at(provider, |s| s.delete = delete);
        }
        16 => stage.launcher.offline(dice.roll(2) == 0),
        17 => stage.launcher.work(dice.roll(2) == 0),
        18 => stage.clock.laptop_sleeps(dice.seconds(3 * 3600)),
        19 => stage.cloud.end_pods(),
        20..=21 => {
            stage.crash().await;
            stage.pass_dark(dice.roll(60)).await;
            stage.launch().await;
        }
        22 => stage.cloud.move_pods(20_000 + dice.roll(100) as u16),
        _ => stage.launcher.port_in_use(dice.roll(3) == 0),
    }
    let most = [3, 30, 200, 1000][dice.roll(4) as usize];
    let seconds = dice.roll(most);
    stage.pass_fast(seconds).await;
}

async fn session(seed: u64) {
    let (mut stage, mut dice) = (Stage::off().await, Dice(seed));
    stage.cloud.everywhere(|s| s.other_account = Some(KEYS[1].into()));
    for _ in 0..30 {
        step(&mut stage, &mut dice).await;
    }
    // The world gets well again, and the user wants everything off.
    stage.cloud.everywhere(|s| {
        (s.mood, s.delete, s.bills) = (Mood::Good, Delete::Works, None);
        s.rents.clear();
    });
    // Those with another name are for the user to delete.
    stage.cloud.end_renamed();
    stage.launcher.offline(false);
    for round in 0..80 {
        if let Phase::Failed(failed) = &stage.now().phase
            && failed.why == Failure::OtherAccount
        {
            let provider = failed.rental.as_ref().unwrap().offer.provider();
            stage.send(save_key(provider, KEYS[round % 2]));
        }
        // The right key shows a forgotten one again, and then it is known once more.
        let forgotten = std::mem::take(&mut stage.forgotten);
        let known = |id: &String| {
            let s = stage.now();
            s.others.iter().chain(s.phase.rental()).any(|r| r.boot_id == *id)
        };
        stage.forgotten = forgotten.into_iter().filter(|id| !known(id)).collect();
        stage.send(Command::Refresh(None));
        stage.send(Command::Stop);
        stage.send(Command::Dismiss);
        stage.pass_fast(20).await;
        if matches!(stage.now().phase, Phase::Off { .. }) && !stage.now().may_cost() {
            break;
        }
    }
    stage.ends(1).await;
    assert_eq!(stage.launcher.folders(), [""; 0], "keys stay behind\n{}", stage.log());
}

/// Each part has its own seeds, so that they run side by side. `SESSIONS=300` plays more, `SEED=7` only one.
async fn sessions(part: u64) {
    let number = |name| std::env::var(name).ok().map(|s| s.parse::<u64>().unwrap());
    let (count, only) = (number("SESSIONS").unwrap_or(40), number("SEED"));
    for seed in (0..count).map(|n| n * PARTS + part).filter(|s| only.is_none_or(|o| o == *s)) {
        println!("seed {seed}");
        session(seed).await;
    }
}
const PARTS: u64 = 6;
macro_rules! parts {
    ($($name:ident $part:literal)*) => {$(
        #[tokio::test(start_paused = true)]
        async fn $name() {
            sessions($part).await;
        }
    )*};
}
parts!(random_1 0 random_2 1 random_3 2 random_4 3 random_5 4 random_6 5);
