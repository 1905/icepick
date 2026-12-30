//! Three providers in memory. They rent and delete like real ones, and can fail like real ones.
use async_trait::async_trait;
use chrono::TimeDelta;
use icepick_model::{
    Offer, Provider, Secret, Time, Usd,
    ports::{Clock, Error, Order, Plan, Pod, ProviderApi, Providers, Result},
};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
    time::Duration,
};

/// How a provider answers a rent request.
#[derive(Clone, Debug)]
pub enum Rent {
    /// The GPU is rented at once, the answer takes this long.
    After(Duration),
    /// Nothing is rented.
    No(Error),
    /// The answer is lost, but the GPU appears after this time.
    Lost(Duration),
    /// The GPU appears after this time, together with the answer.
    Late(Duration),
    /// Rented, and the answer never comes.
    Never,
}
/// How a provider answers everything else.
#[derive(Clone, Debug, Default)]
pub enum Mood {
    #[default]
    Good,
    /// Every request fails after some time.
    Silent,
    /// Balance and offers work, the list of our pods does not.
    NoList,
    /// Nothing comes back at all.
    Hangs,
    KeyRefused,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Delete {
    #[default]
    Works,
    Fails,
    /// Accepted, but the GPU stays on.
    Ignored,
    /// Accepted, and the pod stays in the list for days, as being deleted.
    Lingers,
}
/// What the rented machine is like.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Health {
    #[default]
    Good,
    /// Somebody else uses the GPU.
    Busy,
    /// It never answers.
    Dead,
    /// The provider lists it, but never starts it.
    Pending,
    /// It cannot load our image, and says so instead of a connection.
    NoImage,
    /// The start ends with this text.
    Fails(String),
    /// It answers until this many seconds after the rental.
    StopsAnswering(i64),
}
#[derive(Clone, Debug)]
pub struct FakePod {
    pub pod: Pod,
    pub offer: Offer,
    pub health: Health,
    /// The delete was accepted and works.
    pub deleting: bool,
    /// Another computer has rented it.
    pub foreign: bool,
    /// From here on the provider lists it.
    pub listed_from: Time,
    /// It belongs to [`Site::other_account`].
    pub other: bool,
    /// Somebody gave it another name on the website: it is on, but without our mark.
    pub renamed: bool,
    /// Since when the program that runs now knows about it.
    pub shown: Option<Time>,
}
pub struct Site {
    pub balance: Usd,
    pub offers: Vec<Offer>,
    /// For the next requests. After them every request works after two seconds.
    pub rents: VecDeque<Rent>,
    /// For the next machines. After them every machine is good.
    pub machines: VecDeque<Health>,
    pub mood: Mood,
    pub delete: Delete,
    /// How long a deleted pod stays in the list.
    pub lingers: Duration,
    /// A pod that is rented now is not in the list for this long, and a delete does not find it either.
    pub lag: Duration,
    /// The list is empty, although the pods are there.
    pub hides: bool,
    /// What the provider bills, if it is not the price of the offer.
    pub bills: Option<Usd>,
    /// This key is good, but it belongs to another account, with other pods.
    pub other_account: Option<String>,
    /// Marks of starts that left something behind here.
    pub litter: Vec<String>,
    /// How many rent requests, and how many questions for our pods.
    pub rented: u32,
    pub looked: u32,
    pub asked: u32,
    /// When it last said that no GPU of ours is on.
    pub said_none: Option<Time>,
    /// When it last listed the pods of the account of the user, and those of the other one, for the program that runs now.
    pub answered: [Option<Time>; 2],
    /// How many times a key was opened. The program drops an answer to an older one.
    opened: u32,
    pods: Vec<(FakePod, Option<Time>)>,
}

pub struct FakeCloud {
    clock: Arc<dyn Clock>,
    sites: Mutex<BTreeMap<Provider, Site>>,
    next_id: Mutex<u32>,
    last_rent: Mutex<Option<Time>>,
    wrong: Mutex<Vec<String>>,
}
impl FakeCloud {
    /// All three, with $20 each and the offers of [`offers`](crate::offers).
    pub fn new(clock: Arc<dyn Clock>) -> Arc<Self> {
        let site = |p: Provider| Site {
            balance: Usd::cents(2000),
            offers: crate::offers().into_iter().filter(|o| o.provider() == p).collect(),
            rents: VecDeque::new(),
            machines: VecDeque::new(),
            mood: Mood::Good,
            delete: Delete::Works,
            lingers: Duration::from_secs(3),
            lag: Duration::ZERO,
            hides: false,
            bills: None,
            other_account: None,
            litter: vec![],
            rented: 0,
            looked: 0,
            asked: 0,
            said_none: None,
            answered: [None; 2],
            opened: 0,
            pods: vec![],
        };
        Arc::new(Self {
            clock,
            sites: Mutex::new(Provider::ALL.into_iter().map(|p| (p, site(p))).collect()),
            next_id: Mutex::new(0),
            last_rent: Mutex::default(),
            wrong: Mutex::default(),
        })
    }
    /// Changes how a provider behaves from now on, or reads its counters.
    pub fn at<T>(&self, provider: Provider, look: impl FnOnce(&mut Site) -> T) -> T {
        look(self.sites.lock().unwrap().get_mut(&provider).unwrap())
    }
    pub fn everywhere(&self, mut change: impl FnMut(&mut Site)) {
        self.sites.lock().unwrap().values_mut().for_each(&mut change);
    }
    /// What costs money at this moment, also what is being deleted.
    pub fn pods(&self) -> Vec<FakePod> {
        let now = self.clock.now();
        let mut sites = self.sites.lock().unwrap();
        sites.values_mut().flat_map(|s| s.listed(now)).collect()
    }
    /// When the last rent request of this computer came.
    pub fn last_rent(&self) -> Option<Time> {
        *self.last_rent.lock().unwrap()
    }
    /// The next program knows nothing of what was said to this one.
    pub fn new_program(&self) {
        self.everywhere(|s| {
            s.answered = [None; 2];
            s.pods.iter_mut().for_each(|(p, _)| p.shown = None);
        });
    }
    /// Rent requests that came although the program knew that these GPUs are on.
    pub fn wrong_rents(&self) -> Vec<String> {
        self.wrong.lock().unwrap().clone()
    }
    pub(crate) fn pod(&self, boot_id: &str) -> Option<FakePod> {
        self.pods().into_iter().find(|p| p.pod.boot_id == boot_id)
    }
    /// A GPU with our mark that this program did not rent.
    pub fn add_pod(&self, offer: &Offer, boot_id: &str) {
        let mut pod = self.make(offer, boot_id, self.clock.now(), Health::Good);
        pod.foreign = true;
        self.at(offer.provider(), |s| s.pods.push((pod, None)));
    }
    /// The machine stops itself, or the provider takes it back.
    pub fn end_pods(&self) {
        self.everywhere(|s| s.pods.clear());
    }
    /// Somebody gives the pod another name on the website.
    pub fn rename(&self, boot_id: &str) {
        self.everywhere(|s| {
            let pods = s.pods.iter_mut().map(|(p, _)| p);
            pods.filter(|p| p.pod.boot_id == boot_id).for_each(|p| p.renamed = true);
        });
    }
    /// And deletes those that have one.
    pub fn end_renamed(&self) {
        self.everywhere(|s| s.pods.retain(|(p, _)| !p.renamed));
    }
    /// The provider moves its pods to another address.
    pub fn move_pods(&self, port: u16) {
        self.everywhere(|s| {
            s.pods
                .iter_mut()
                .for_each(|(p, _)| p.pod.ssh = Some(("203.0.113.8".into(), port)))
        });
    }
    fn make(&self, offer: &Offer, boot_id: &str, created: Time, health: Health) -> FakePod {
        let mut id = self.next_id.lock().unwrap();
        *id += 1;
        FakePod {
            pod: Pod {
                id: format!("{}-pod-{}", offer.provider().key(), *id),
                boot_id: boot_id.into(),
                running: health != Health::Pending,
                ssh: (health != Health::Pending).then(|| ("203.0.113.7".into(), 22_000)),
                price: offer.price,
                created,
                gpu_name: offer.gpu.name.clone(),
                deleting: false,
            },
            offer: offer.clone(),
            health,
            deleting: false,
            foreign: false,
            listed_from: created,
            other: false,
            renamed: false,
            shown: None,
        }
    }
}
impl Site {
    /// What an account can see of it, with this key.
    fn shown(&mut self, now: Time, key: &str) -> Vec<Pod> {
        let (other, bills) = (self.is_other(key), self.bills);
        let mut pods = self.listed(now);
        pods.retain(|p| p.other == other && p.listed_from <= now && !self.hides && !p.renamed);
        pods.into_iter()
            .map(|p| Pod {
                price: bills.unwrap_or(p.pod.price),
                ..p.pod
            })
            .collect()
    }
    fn is_other(&self, key: &str) -> bool {
        self.other_account.as_deref() == Some(key)
    }
    fn listed(&mut self, now: Time) -> Vec<FakePod> {
        self.pods.retain(|(_, until)| until.is_none_or(|t| t > now));
        self.pods
            .iter()
            .map(|(p, _)| p)
            .filter(|p| p.pod.created <= now)
            .cloned()
            .collect()
    }
}
/// The door of the engine to a [`FakeCloud`].
pub struct FakeProviders(pub Arc<FakeCloud>);
impl Providers for FakeProviders {
    fn open(&self, provider: Provider, key: &Secret) -> Arc<dyn ProviderApi> {
        let number = self.0.at(provider, |s| {
            s.opened += 1;
            s.opened
        });
        Arc::new(FakeProvider {
            provider,
            number,
            key: key.expose().into(),
            cloud: self.0.clone(),
        })
    }
}

struct FakeProvider {
    provider: Provider,
    number: u32,
    key: String,
    cloud: Arc<FakeCloud>,
}
impl FakeProvider {
    async fn answer(&self) -> Result<()> {
        self.cloud.clock.sleep(Duration::from_millis(300)).await;
        match self.cloud.at(self.provider, |s| s.mood.clone()) {
            Mood::Good | Mood::NoList => Ok(()),
            Mood::KeyRefused => Err(Error::Refused),
            Mood::Hangs => std::future::pending().await,
            Mood::Silent => {
                self.cloud.clock.sleep(Duration::from_secs(5)).await;
                Err(Error::Silent("connection timed out".into()))
            }
        }
    }
}
#[async_trait]
impl ProviderApi for FakeProvider {
    fn provider(&self) -> Provider {
        self.provider
    }
    async fn balance(&self) -> Result<Usd> {
        self.answer().await?;
        Ok(self.cloud.at(self.provider, |s| s.balance))
    }
    async fn offers(&self) -> Result<Vec<Offer>> {
        self.cloud.at(self.provider, |s| s.asked += 1);
        self.answer().await?;
        Ok(self.cloud.at(self.provider, |s| s.offers.clone()))
    }
    async fn rent(&self, order: &Order, _plan: &Plan) -> Result<Pod> {
        let now = self.cloud.clock.now();
        *self.cloud.last_rent.lock().unwrap() = Some(now);
        let known = self
            .cloud
            .pods()
            .into_iter()
            .filter(|p| !p.deleting && p.shown.is_some_and(|at| at < now));
        self.cloud.wrong.lock().unwrap().extend(known.map(|p| p.pod.boot_id));
        let (rent, health) = self.cloud.at(self.provider, |s| {
            s.rented += 1;
            let rent = s.rents.pop_front().unwrap_or(Rent::After(Duration::from_secs(2)));
            let health = if matches!(rent, Rent::No(_)) {
                None
            } else {
                s.machines.pop_front()
            };
            (rent, health.unwrap_or_default())
        });
        let late = if let Rent::Lost(late) | Rent::Late(late) = &rent {
            *late
        } else {
            Duration::ZERO
        };
        let created = self.cloud.clock.now() + TimeDelta::from_std(late).unwrap();
        let mut rented = self.cloud.make(&order.offer, &order.boot_id, created, health);
        let mut pod = rented.pod.clone();
        self.cloud.at(self.provider, |s| {
            pod.price = s.bills.unwrap_or(pod.price);
            rented.other = s.is_other(&self.key);
            if late.is_zero() {
                rented.listed_from = created + TimeDelta::from_std(s.lag).unwrap();
            }
            if !matches!(rent, Rent::No(_)) {
                // Also if nobody waits for the answer any more.
                s.pods.push((rented, None));
                s.litter.push(order.boot_id.clone());
            }
        });
        match rent {
            Rent::After(time) | Rent::Late(time) => {
                self.cloud.clock.sleep(time).await;
                Ok(pod)
            }
            Rent::No(e) => {
                self.cloud.clock.sleep(Duration::from_secs(1)).await;
                Err(e)
            }
            Rent::Lost(_) => {
                self.cloud.clock.sleep(Duration::from_secs(20)).await;
                Err(Error::MaybeRented("the connection broke".into()))
            }
            Rent::Never => std::future::pending().await,
        }
    }
    async fn pods(&self) -> Result<Vec<Pod>> {
        self.cloud.at(self.provider, |s| s.looked += 1);
        self.answer().await?;
        let now = self.cloud.clock.now();
        self.cloud.at(self.provider, |s| match s.mood {
            Mood::NoList => Err(Error::Silent("HTTP 503".into())),
            _ => {
                let pods = s.shown(now, &self.key);
                s.said_none = pods.iter().all(|p| p.deleting).then_some(now);
                if s.opened != self.number {
                    return Ok(pods);
                }
                s.answered[usize::from(s.is_other(&self.key))] = Some(now);
                for (pod, _) in s.pods.iter_mut().filter(|(p, _)| pods.iter().any(|q| q.id == p.pod.id)) {
                    pod.shown.get_or_insert(now);
                }
                Ok(pods)
            }
        })
    }
    async fn delete(&self, id: &str, boot_id: &str) -> Result<()> {
        self.answer().await?;
        let now = self.cloud.clock.now();
        self.cloud.at(self.provider, |s| {
            let until = now + TimeDelta::from_std(s.lingers).unwrap();
            if s.listed(now).iter().any(|p| p.renamed && p.pod.id == id) {
                return Err(Error::NotOurs);
            }
            // Like the real ones: what it does not find is gone.
            if s.shown(now, &self.key).iter().all(|p| p.id != id) {
                return Ok(());
            }
            let Some((pod, end)) = s.pods.iter_mut().find(|(p, _)| p.pod.id == id) else {
                return Ok(());
            };
            assert_eq!(pod.pod.boot_id, boot_id, "a pod may only be deleted with its own mark");
            match s.delete {
                Delete::Fails => return Err(Error::Other("the server has a problem".into())),
                Delete::Ignored => {}
                Delete::Works => (pod.deleting, *end) = (true, Some(end.unwrap_or(until))),
                Delete::Lingers => (pod.deleting, pod.pod.deleting) = (true, true),
            }
            Ok(())
        })
    }
    async fn tidy(&self, keep: &[String]) -> Result<()> {
        self.answer().await?;
        let now = self.cloud.clock.now();
        self.cloud.at(self.provider, |s| {
            let pods = s.listed(now);
            s.litter
                .retain(|id| keep.contains(id) || pods.iter().any(|p| p.pod.boot_id == *id));
        });
        Ok(())
    }
}
