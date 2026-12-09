//! Admission of queries to execution on their owner.
//!
//! A submitted query waits here until it may run: until a running slot is
//! free and the memory budget can hold the state its estimate says cannot
//! spill (hash join build sides, window buffers), next to what the running
//! queries' estimates already hold. The budget is seven eighths of the
//! node's memory pool ([`memory_budget`]): the rest stays for operators that
//! spill, which need memory to spill too, and for estimates that fall
//! short. Two classes share the slots:
//!
//! - **interactive** queries, estimated to run within
//!   [`AdmissionConfig::interactive_max_estimated_seconds`], and
//! - **heavy** queries: the rest, and queries without an estimate.
//!
//! Each class runs in arrival order, but one class may pass the other:
//! heavy queries leave [`AdmissionConfig::interactive_slots`] slots to
//! interactive ones, so a burst of heavy queries cannot hold every slot,
//! and while a heavy query waits for a slot, interactive queries leave it
//! one. The first heavy query waiting for memory reserves what it needs, so
//! interactive queries never keep it waiting forever; queries that hold no
//! state that cannot spill always fit. A query estimated to need more than
//! the whole budget runs when nothing else does. Leaving the queue (the
//! deadline passes or the query is cancelled) takes the query out of line,
//! and a query releases its slot and memory however it ends.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use tokio::sync::oneshot;

/// Which share of the slots a query competes for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryClass {
    Interactive,
    Heavy,
}

impl QueryClass {
    fn index(self) -> usize {
        match self {
            QueryClass::Interactive => 0,
            QueryClass::Heavy => 1,
        }
    }
}

impl std::fmt::Display for QueryClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            QueryClass::Interactive => "interactive",
            QueryClass::Heavy => "heavy",
        })
    }
}

/// How a node admits queries.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AdmissionConfig {
    /// Queries running at once.
    pub slots: usize,
    /// Slots heavy queries leave to interactive ones (at most `slots - 1`).
    pub interactive_slots: usize,
    /// Queries estimated to run longer, in the mode they run in, are heavy.
    pub interactive_max_estimated_seconds: f64,
    /// Bytes of estimated state that cannot spill the running queries may
    /// hold together (see [`memory_budget`]). `None` admits by slots alone.
    pub memory_bytes: Option<u64>,
}

/// The memory budget for a node's memory pool of `pool_bytes`: seven
/// eighths of it. The last eighth stays for operators that spill, which need
/// memory to spill too (an aggregation sorts its state before writing it
/// out), however much state that cannot spill the running queries hold, and
/// for estimates that fall short.
pub fn memory_budget(pool_bytes: u64) -> u64 {
    pool_bytes - pool_bytes / 8
}

/// What one query asks to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Demand {
    pub class: QueryClass,
    /// Estimated state that cannot spill, in bytes.
    pub memory_bytes: u64,
}

/// How a query was admitted, for its metadata.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Admitted {
    pub class: QueryClass,
    /// Estimated state that cannot spill the query holds in the node's
    /// budget while it runs (at most the budget).
    pub memory_bytes: u64,
}

/// The node's admission queue.
#[derive(Debug)]
pub struct Admission {
    config: AdmissionConfig,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    /// Running queries per class.
    running: [usize; 2],
    /// Memory the running queries hold.
    memory: u64,
    waiting: VecDeque<Waiter>,
    next: u64,
    closed: bool,
}

#[derive(Debug)]
struct Waiter {
    id: u64,
    demand: Demand,
    grant: oneshot::Sender<Grant>,
}

/// A running query's slot and memory, given back when dropped.
#[derive(Debug)]
pub struct Grant {
    admission: Arc<Admission>,
    demand: Demand,
}

impl Grant {
    pub fn admitted(&self) -> Admitted {
        Admitted {
            class: self.demand.class,
            memory_bytes: self.demand.memory_bytes,
        }
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        self.admission.release(self.demand);
    }
}

/// The queue is closed: the node is shutting down.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Closed;

/// Takes a waiter out of line unless it was admitted.
struct Leave<'a> {
    admission: &'a Arc<Admission>,
    id: u64,
}

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        let mut state = self.admission.lock();
        if let Some(position) = state.waiting.iter().position(|w| w.id == self.id) {
            state.waiting.remove(position);
            // Its place may have held up others.
            let refused = self.admission.dispatch(&mut state);
            drop(state);
            drop(refused);
        }
    }
}

impl Admission {
    pub fn new(config: AdmissionConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            state: Mutex::new(State::default()),
        })
    }

    pub fn config(&self) -> &AdmissionConfig {
        &self.config
    }

    /// What a query estimated to run `seconds` (`None` when it has no
    /// estimate) and to hold `memory_bytes` of state that cannot spill asks
    /// for: its class, and the memory it holds while it runs (at most the
    /// budget, and none without one).
    pub fn demand(&self, seconds: Option<f64>, memory_bytes: f64) -> Demand {
        let memory_bytes = match self.config.memory_bytes {
            Some(budget) if memory_bytes.is_finite() && memory_bytes > 0.0 => {
                (memory_bytes.ceil() as u64).min(budget)
            }
            _ => 0,
        };
        Demand {
            class: self.classify(seconds),
            memory_bytes,
        }
    }

    /// The class of a query estimated to run `seconds` (`None` when it has
    /// no estimate).
    pub fn classify(&self, seconds: Option<f64>) -> QueryClass {
        match seconds {
            Some(seconds) if seconds <= self.config.interactive_max_estimated_seconds => {
                QueryClass::Interactive
            }
            _ => QueryClass::Heavy,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Wait until `demand` (from [`Admission::demand`]) may run. Dropping
    /// the future leaves the queue.
    pub async fn admit(self: &Arc<Self>, demand: Demand) -> Result<Grant, Closed> {
        let demand = Demand {
            memory_bytes: match self.config.memory_bytes {
                Some(budget) => demand.memory_bytes.min(budget),
                None => 0,
            },
            ..demand
        };
        let (sender, receiver) = oneshot::channel();
        let id = {
            let mut state = self.lock();
            if state.closed {
                return Err(Closed);
            }
            let id = state.next;
            state.next += 1;
            state.waiting.push_back(Waiter {
                id,
                demand,
                grant: sender,
            });
            let refused = self.dispatch(&mut state);
            drop(state);
            drop(refused);
            id
        };
        let leave = Leave {
            admission: self,
            id,
        };
        let grant = receiver.await.map_err(|_| Closed);
        drop(leave);
        grant
    }

    /// Admit `demand` only if it may run at once: it never waits, and never
    /// runs ahead of a query waiting in its class.
    pub fn try_admit(self: &Arc<Self>, demand: Demand) -> Option<Grant> {
        let demand = Demand {
            memory_bytes: match self.config.memory_bytes {
                Some(budget) => demand.memory_bytes.min(budget),
                None => 0,
            },
            ..demand
        };
        let (sender, mut receiver) = oneshot::channel();
        let mut state = self.lock();
        if state.closed {
            return None;
        }
        let id = state.next;
        state.next += 1;
        state.waiting.push_back(Waiter {
            id,
            demand,
            grant: sender,
        });
        let mut refused = self.dispatch(&mut state);
        let granted = receiver.try_recv().ok();
        if granted.is_none() {
            if let Some(position) = state.waiting.iter().position(|w| w.id == id) {
                state.waiting.remove(position);
            }
            // Report the queue without it.
            refused.extend(self.dispatch(&mut state));
        }
        drop(state);
        drop(refused);
        granted
    }

    /// Queries waiting, per class.
    pub fn waiting(&self) -> [usize; 2] {
        let state = self.lock();
        let mut waiting = [0, 0];
        for waiter in &state.waiting {
            waiting[waiter.demand.class.index()] += 1;
        }
        waiting
    }

    /// Queries running, per class, and the memory they hold.
    pub fn running(&self) -> ([usize; 2], u64) {
        let state = self.lock();
        (state.running, state.memory)
    }

    /// Whether the queue refuses queries.
    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// Refuse every waiting and future query.
    pub fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        // Dropping the senders wakes the waiters with `Closed`.
        let waiting = std::mem::take(&mut state.waiting);
        crate::telemetry::admission([0, 0], state.memory);
        drop(state);
        drop(waiting);
    }

    fn release(self: &Arc<Self>, demand: Demand) {
        let mut state = self.lock();
        let class = demand.class.index();
        state.running[class] = state.running[class].saturating_sub(1);
        state.memory = state.memory.saturating_sub(demand.memory_bytes);
        let refused = self.dispatch(&mut state);
        drop(state);
        drop(refused);
    }

    /// Admit every waiter that may run now. Returns the grants of waiters
    /// that left meanwhile, to drop once the lock is released.
    fn dispatch(self: &Arc<Self>, state: &mut State) -> Vec<Grant> {
        let mut refused = Vec::new();
        let slots = self.config.slots.max(1);
        let heavy_cap = slots
            .saturating_sub(self.config.interactive_slots.min(slots - 1))
            .max(1);
        let mut blocked = [false, false];
        // The first heavy query waiting for memory reserves what it needs.
        let mut reserved = 0;
        let mut index = 0;
        while index < state.waiting.len() {
            let demand = state.waiting[index].demand;
            let class = demand.class.index();
            let running = state.running[0] + state.running[1];
            let heavy_waits_for_slot =
                state.waiting.iter().any(|w| {
                    w.demand.class == QueryClass::Heavy && w.id != state.waiting[index].id
                }) && state.running[1] < heavy_cap;
            let slot = !blocked[class]
                && running < slots
                && match demand.class {
                    QueryClass::Heavy => state.running[1] < heavy_cap,
                    // Leave a heavy query waiting for a slot the last one.
                    QueryClass::Interactive => !(heavy_waits_for_slot && running + 1 >= slots),
                };
            let memory = match self.config.memory_bytes {
                None => true,
                Some(budget) => {
                    let reserve = if demand.class == QueryClass::Interactive {
                        reserved
                    } else {
                        0
                    };
                    demand.memory_bytes == 0
                        || running == 0
                        || state.memory + demand.memory_bytes + reserve <= budget
                }
            };
            if slot && memory {
                let waiter = state.waiting.remove(index).expect("index is in range");
                state.running[class] += 1;
                state.memory += demand.memory_bytes;
                let grant = Grant {
                    admission: Arc::clone(self),
                    demand,
                };
                if let Err(grant) = waiter.grant.send(grant) {
                    refused.push(grant);
                }
                continue;
            }
            if slot && !memory && demand.class == QueryClass::Heavy && !blocked[class] {
                reserved = demand.memory_bytes;
            }
            blocked[class] = true;
            index += 1;
        }
        let mut waiting = [0, 0];
        for waiter in &state.waiting {
            waiting[waiter.demand.class.index()] += 1;
        }
        crate::telemetry::admission(waiting, state.memory);
        refused
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn config(slots: usize, interactive_slots: usize, memory: Option<u64>) -> AdmissionConfig {
        AdmissionConfig {
            slots,
            interactive_slots,
            interactive_max_estimated_seconds: 10.0,
            memory_bytes: memory,
        }
    }

    fn heavy(memory_bytes: u64) -> Demand {
        Demand {
            class: QueryClass::Heavy,
            memory_bytes,
        }
    }

    fn interactive(memory_bytes: u64) -> Demand {
        Demand {
            class: QueryClass::Interactive,
            memory_bytes,
        }
    }

    /// Admit `demand` if it can run without waiting.
    async fn now(admission: &Arc<Admission>, demand: Demand) -> Option<Grant> {
        tokio::time::timeout(Duration::from_millis(50), admission.admit(demand))
            .await
            .ok()
            .map(|grant| grant.expect("open"))
    }

    #[tokio::test]
    async fn immediate_admission_never_waits_or_overtakes_its_class() {
        let admission = Admission::new(config(2, 0, Some(100)));
        let first = admission.try_admit(heavy(60)).expect("a free slot");
        // The memory budget cannot take a second 60 bytes next to the first.
        assert!(admission.try_admit(heavy(60)).is_none());
        assert_eq!(admission.waiting(), [0, 0]);
        let second = admission.try_admit(heavy(40)).expect("fits");
        // No slot is left.
        assert!(admission.try_admit(interactive(0)).is_none());
        drop(second);
        // A query waiting in a class keeps its place against immediate
        // admission in that class.
        let waiting = {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.admit(heavy(60)).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(admission.waiting(), [0, 1]);
        assert!(admission.try_admit(heavy(0)).is_none());
        assert_eq!(admission.waiting(), [0, 1]);
        drop(first);
        let third = waiting.await.unwrap().expect("open");
        assert_eq!(admission.running(), ([0, 1], 60));
        drop(third);
        admission.close();
        assert!(admission.try_admit(heavy(0)).is_none());
        assert_eq!(admission.running(), ([0, 0], 0));
    }

    #[tokio::test]
    async fn heavy_queries_leave_slots_to_interactive_ones() {
        let admission = Admission::new(config(3, 1, None));
        let first = now(&admission, heavy(0)).await.expect("a slot");
        let _second = now(&admission, heavy(0)).await.expect("a slot");
        // The third slot is left to interactive queries.
        assert!(now(&admission, heavy(0)).await.is_none());
        let quick = now(&admission, interactive(0))
            .await
            .expect("the left slot");
        assert_eq!(admission.running().0, [1, 2]);
        drop(quick);
        // A heavy query that waits holds its place, and runs once a heavy
        // slot frees.
        let waiting = {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.admit(heavy(0)).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(admission.waiting(), [0, 1]);
        drop(first);
        let third = waiting.await.unwrap().expect("open");
        assert_eq!(third.admitted().class, QueryClass::Heavy);
        assert_eq!(admission.running().0, [0, 2]);
    }

    #[tokio::test]
    async fn interactive_queries_leave_a_waiting_heavy_query_the_last_slot() {
        // Three slots; heavy queries may use two.
        let admission = Admission::new(config(3, 1, None));
        let first = now(&admission, interactive(0)).await.expect("a slot");
        let second = now(&admission, interactive(0)).await.expect("a slot");
        let _heavy = now(&admission, heavy(0)).await.expect("a slot");
        let spawn = |demand| {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.admit(demand).await })
        };
        // An interactive query, then a heavy one, wait for a slot.
        let quick = spawn(interactive(0));
        tokio::time::sleep(Duration::from_millis(20)).await;
        let slow = spawn(heavy(0));
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(admission.waiting(), [1, 1]);
        // The first slot to free is the last one free: the heavy query,
        // which may use another slot, takes it although it came second.
        drop(first);
        let slow = slow.await.unwrap().expect("open");
        assert_eq!(slow.admitted().class, QueryClass::Heavy);
        assert_eq!(admission.waiting(), [1, 0]);
        // With no heavy query waiting, the interactive one takes the next.
        drop(second);
        let quick = quick.await.unwrap().expect("open");
        assert_eq!(quick.admitted().class, QueryClass::Interactive);
        assert_eq!(admission.running().0, [1, 2]);
    }

    #[tokio::test]
    async fn memory_admits_what_fits_and_the_first_heavy_query_reserves() {
        let admission = Admission::new(config(8, 2, Some(100)));
        let big = now(&admission, heavy(70)).await.expect("fits");
        // 30 bytes are free: a heavy query needing 50 waits and reserves.
        let waiting = {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.admit(heavy(50)).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(admission.waiting(), [0, 1]);
        // An interactive query needing 20 would fit in the 30 free bytes,
        // but not next to the 50 the heavy one reserved.
        assert!(now(&admission, interactive(20)).await.is_none());
        // Queries without state that cannot spill always fit.
        let _scan = now(&admission, interactive(0)).await.expect("fits");
        drop(big);
        let second = waiting.await.unwrap().expect("open");
        assert_eq!(second.admitted().memory_bytes, 50);
        let quick = now(&admission, interactive(20)).await.expect("fits now");
        assert_eq!(admission.running().1, 70);
        drop(quick);
        drop(second);
        // A query needing more than the budget is capped at it: it runs
        // next to queries that hold no memory, and holds off the rest.
        let huge = now(&admission, heavy(500))
            .await
            .expect("the budget is free");
        assert_eq!(huge.admitted().memory_bytes, 100);
        assert!(now(&admission, heavy(1)).await.is_none());
        drop(huge);
        assert_eq!(admission.running(), ([1, 0], 0));
    }

    #[tokio::test]
    async fn leaving_the_queue_and_closing_release_everything() {
        let admission = Admission::new(config(1, 0, Some(10)));
        let running = now(&admission, heavy(10)).await.expect("a slot");
        // A waiter that gives up leaves no trace.
        assert!(now(&admission, heavy(5)).await.is_none());
        assert_eq!(admission.waiting(), [0, 0]);
        let waiting = {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.admit(heavy(5)).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        admission.close();
        assert_eq!(waiting.await.unwrap().unwrap_err(), Closed);
        assert_eq!(admission.admit(heavy(0)).await.unwrap_err(), Closed);
        drop(running);
        assert_eq!(admission.running(), ([0, 0], 0));
    }

    #[test]
    fn classes_follow_the_estimate() {
        let admission = Admission::new(config(4, 1, None));
        assert_eq!(admission.classify(Some(9.0)), QueryClass::Interactive);
        assert_eq!(admission.classify(Some(10.0)), QueryClass::Interactive);
        assert_eq!(admission.classify(Some(10.5)), QueryClass::Heavy);
        assert_eq!(admission.classify(None), QueryClass::Heavy);
        // Without a memory budget, queries hold no memory.
        assert_eq!(admission.demand(Some(1.0), 5e9).memory_bytes, 0);
        let budgeted = Admission::new(config(4, 1, Some(1000)));
        let demand = budgeted.demand(Some(20.0), 400.2);
        assert_eq!(demand.class, QueryClass::Heavy);
        assert_eq!(demand.memory_bytes, 401);
        assert_eq!(budgeted.demand(None, 5e9).memory_bytes, 1000);
        assert_eq!(budgeted.demand(None, f64::NAN).memory_bytes, 0);
    }

    #[test]
    fn the_budget_leaves_an_eighth_of_the_pool_to_spilling() {
        let gib = 1u64 << 30;
        assert_eq!(memory_budget(16 * gib), 14 * gib);
        assert_eq!(memory_budget(14 * gib), 14 * gib - 14 * gib / 8);
        assert_eq!(memory_budget(7), 7);
        assert_eq!(memory_budget(0), 0);
    }
}
