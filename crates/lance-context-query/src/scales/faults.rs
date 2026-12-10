//! Fault injection for staged execution, to test that it recovers.
//!
//! A [`FaultInjector`] is consulted at the points where staged execution
//! must survive a failure: before a task attempt runs (it can fail or be
//! slow), while and after it writes its outputs, when a consumer reads a
//! committed object, after a stage commits (its outputs can be lost), when
//! an attempt is dispatched (it can be duplicated) and when the coordinator
//! adapts a stage to its inputs' committed outputs or chooses where the
//! ranges a stage routes rows to split (either decision can fail).
//! Members consult the injector of their own
//! [`ScalesRuntime`](super::ScalesRuntime); none is set unless a test or a
//! fault drill sets one.
//!
//! [`SeededFaults`] injects faults at configured rates. Its choices are a
//! function of the seed and of what is being done (the attempt, the object,
//! the stage), so every member of a pool running the same build makes the
//! same choices and a run can be repeated. Faults stop before a task's last attempts, a committed
//! generation is lost at most once, an object fails to read at most once
//! per member and a stage that fails to adapt runs as planned, so a query
//! with enough attempts always succeeds.

use std::collections::HashSet;
use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use super::storage::{AttemptId, PartitionObject, StageManifest};
use crate::error::{ErrorCode, QueryError};

/// Where staged execution asks whether to fail. Every method's default
/// injects nothing.
pub trait FaultInjector: fmt::Debug + Send + Sync {
    /// Before a task attempt runs on its member: how long it waits first (a
    /// straggler, or a member that is lost while it works).
    fn task_delay(&self, _attempt: &AttemptId) -> Option<Duration> {
        None
    }

    /// Before a task attempt runs on its member: an error fails the attempt.
    fn before_task(&self, _attempt: &AttemptId) -> Option<QueryError> {
        None
    }

    /// After a task attempt wrote `batches` batches of output `partition`:
    /// an error fails the attempt with its outputs partly written.
    fn while_writing(
        &self,
        _attempt: &AttemptId,
        _partition: usize,
        _batches: u64,
    ) -> Option<QueryError> {
        None
    }

    /// After a task attempt wrote all its outputs, before it reports them:
    /// an error fails an attempt whose outputs are complete.
    fn after_write(&self, _attempt: &AttemptId) -> Option<QueryError> {
        None
    }

    /// Before a consumer reads a committed object: an error fails the read.
    fn before_read(&self, _object: &PartitionObject) -> Option<QueryError> {
        None
    }

    /// After a stage committed `manifest`: the paths of committed objects to
    /// lose (they are deleted).
    fn lost_after_commit(&self, _manifest: &StageManifest) -> Vec<String> {
        Vec::new()
    }

    /// Whether the coordinator runs a second attempt of a task at the same
    /// time as `attempt`, to keep the first that succeeds.
    fn duplicate(&self, _attempt: &AttemptId) -> bool {
        false
    }

    /// After the coordinator decided how stage `stage` of `query` runs from
    /// its inputs' committed outputs, before it applies the decision: an
    /// error fails the decision, and the stage runs as planned.
    fn while_adapting(&self, _query: &str, _stage: usize) -> Option<QueryError> {
        None
    }

    /// After the coordinator chose, from the committed outputs of its input,
    /// where the ranges that stage `stage` of `query` routes rows to split,
    /// before it applies the choice: an error fails the decision, and every
    /// row goes to the first range.
    fn while_routing(&self, _query: &str, _stage: usize) -> Option<QueryError> {
        None
    }
}

/// The points [`SeededFaults`] injects at, with the fraction of chances at
/// each that fail.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FaultRates {
    /// Fraction of attempts that wait [`SeededFaults::with_delay`] first.
    pub slow: f64,
    pub before_task: f64,
    pub while_writing: f64,
    pub after_write: f64,
    pub before_read: f64,
    /// Fraction of committed tasks whose outputs are lost (one object each).
    pub lose: f64,
    /// Fraction of committed tasks whose shared partition index is lost.
    pub lose_index: f64,
    pub duplicate: f64,
    /// Fraction of adaptive stage decisions, and of choices of where a
    /// stage's ranges split, that fail (each drawn on its own).
    pub adapt: f64,
}

/// What [`SeededFaults`] injected so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InjectedFaults {
    pub slow: u64,
    pub before_task: u64,
    pub while_writing: u64,
    pub after_write: u64,
    pub before_read: u64,
    pub lost: u64,
    pub duplicates: u64,
    /// Failed adaptive decisions and choices of split points.
    pub adapt: u64,
}

/// Injects faults at configured rates, deterministically from a seed (see
/// the module documentation).
pub struct SeededFaults {
    seed: u64,
    rates: FaultRates,
    /// Attempts numbered from this one get no task faults.
    faulty_attempts: u32,
    /// How long slow attempts wait.
    delay: Duration,
    /// Objects this member already failed to read once.
    failed_reads: Mutex<HashSet<String>>,
    slow: AtomicU64,
    before_task: AtomicU64,
    while_writing: AtomicU64,
    after_write: AtomicU64,
    before_read: AtomicU64,
    lost: AtomicU64,
    duplicates: AtomicU64,
    adapt: AtomicU64,
}

impl fmt::Debug for SeededFaults {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SeededFaults")
            .field("seed", &self.seed)
            .field("rates", &self.rates)
            .field("faulty_attempts", &self.faulty_attempts)
            .field("delay", &self.delay)
            .finish_non_exhaustive()
    }
}

impl SeededFaults {
    /// Faults at `rates` for the first `faulty_attempts` attempts of every
    /// task (at least 1).
    pub fn new(seed: u64, rates: FaultRates, faulty_attempts: u32) -> Self {
        Self {
            seed,
            rates,
            faulty_attempts: faulty_attempts.max(1),
            delay: Duration::from_secs(1),
            failed_reads: Mutex::new(HashSet::new()),
            slow: AtomicU64::new(0),
            before_task: AtomicU64::new(0),
            while_writing: AtomicU64::new(0),
            after_write: AtomicU64::new(0),
            before_read: AtomicU64::new(0),
            lost: AtomicU64::new(0),
            duplicates: AtomicU64::new(0),
            adapt: AtomicU64::new(0),
        }
    }

    /// Slow attempts wait `delay` (default 1 s).
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Parse `seed=<n>,attempts=<n>,delay_ms=<n>,<point>=<rate>,...`, where
    /// the points are `slow`, `before_task`, `while_writing`, `after_write`,
    /// `before_read`, `lose`, `lose_index`, `duplicate` and `adapt`, and rates
    /// are fractions from 0 to 1. `attempts` (default 1) is how many attempts of a task may fail
    /// or be slow; `delay_ms` (default 1000) is how long slow ones wait.
    pub fn parse(spec: &str) -> Result<Self, QueryError> {
        let invalid = |detail: String| {
            QueryError::invalid_request(format!("invalid fault specification {spec:?}: {detail}"))
        };
        let mut seed = None;
        let mut attempts = 1;
        let mut delay = Duration::from_secs(1);
        let mut rates = FaultRates::default();
        for item in spec
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
        {
            let Some((key, value)) = item.split_once('=') else {
                return Err(invalid(format!("{item:?} is not key=value")));
            };
            let (key, value) = (key.trim(), value.trim());
            let rate = || -> Result<f64, QueryError> {
                let rate: f64 = value
                    .parse()
                    .map_err(|_| invalid(format!("{key} rate {value:?} is not a number")))?;
                if !(0.0..=1.0).contains(&rate) {
                    return Err(invalid(format!("{key} rate {rate} is not within 0..=1")));
                }
                Ok(rate)
            };
            match key {
                "seed" => {
                    seed = Some(
                        value
                            .parse()
                            .map_err(|_| invalid(format!("seed {value:?} is not a number")))?,
                    )
                }
                "attempts" => {
                    attempts = value
                        .parse()
                        .ok()
                        .filter(|attempts| *attempts > 0)
                        .ok_or_else(|| invalid(format!("attempts {value:?} is not positive")))?
                }
                "delay_ms" => {
                    delay = Duration::from_millis(
                        value
                            .parse()
                            .map_err(|_| invalid(format!("delay_ms {value:?} is not a number")))?,
                    )
                }
                "slow" => rates.slow = rate()?,
                "before_task" => rates.before_task = rate()?,
                "while_writing" => rates.while_writing = rate()?,
                "after_write" => rates.after_write = rate()?,
                "before_read" => rates.before_read = rate()?,
                "lose" => rates.lose = rate()?,
                "lose_index" => rates.lose_index = rate()?,
                "duplicate" => rates.duplicate = rate()?,
                "adapt" => rates.adapt = rate()?,
                other => return Err(invalid(format!("unknown key {other:?}"))),
            }
        }
        let seed = seed.ok_or_else(|| invalid("no seed".to_string()))?;
        Ok(Self::new(seed, rates, attempts).with_delay(delay))
    }

    pub fn rates(&self) -> &FaultRates {
        &self.rates
    }

    /// The faults injected so far on this member.
    pub fn injected(&self) -> InjectedFaults {
        InjectedFaults {
            slow: self.slow.load(Ordering::Relaxed),
            before_task: self.before_task.load(Ordering::Relaxed),
            while_writing: self.while_writing.load(Ordering::Relaxed),
            after_write: self.after_write.load(Ordering::Relaxed),
            before_read: self.before_read.load(Ordering::Relaxed),
            lost: self.lost.load(Ordering::Relaxed),
            duplicates: self.duplicates.load(Ordering::Relaxed),
            adapt: self.adapt.load(Ordering::Relaxed),
        }
    }

    /// Whether the chance named by `key` fails at `rate`.
    fn hit(&self, rate: f64, key: impl Hash) -> bool {
        if rate <= 0.0 {
            return false;
        }
        let mut hasher = DefaultHasher::new();
        self.seed.hash(&mut hasher);
        key.hash(&mut hasher);
        // The top 53 bits as a fraction in [0, 1).
        let draw = (hasher.finish() >> 11) as f64 / (1u64 << 53) as f64;
        draw < rate
    }

    /// A failure, at the `adapt` rate, of the decision named by `point`
    /// about stage `stage` of `query`.
    fn decision_fault(
        &self,
        point: &str,
        doing: &str,
        query: &str,
        stage: usize,
    ) -> Option<QueryError> {
        if !self.hit(self.rates.adapt, (point, query, stage)) {
            return None;
        }
        self.adapt.fetch_add(1, Ordering::Relaxed);
        Some(QueryError::new(
            ErrorCode::IntermediateUnavailable,
            format!("injected fault while {doing} stage {stage} of {query}"),
        ))
    }

    fn task_fault(
        &self,
        point: &str,
        rate: f64,
        attempt: &AttemptId,
        extra: u64,
        counter: &AtomicU64,
    ) -> Option<QueryError> {
        if attempt.attempt >= self.faulty_attempts || !self.hit(rate, (point, attempt, extra)) {
            return None;
        }
        counter.fetch_add(1, Ordering::Relaxed);
        Some(QueryError::new(
            ErrorCode::IntermediateUnavailable,
            format!("injected fault {point} in {attempt}"),
        ))
    }
}

impl FaultInjector for SeededFaults {
    fn task_delay(&self, attempt: &AttemptId) -> Option<Duration> {
        if attempt.attempt >= self.faulty_attempts || !self.hit(self.rates.slow, ("slow", attempt))
        {
            return None;
        }
        self.slow.fetch_add(1, Ordering::Relaxed);
        Some(self.delay)
    }

    fn before_task(&self, attempt: &AttemptId) -> Option<QueryError> {
        self.task_fault(
            "before_task",
            self.rates.before_task,
            attempt,
            0,
            &self.before_task,
        )
    }

    fn while_writing(
        &self,
        attempt: &AttemptId,
        partition: usize,
        batches: u64,
    ) -> Option<QueryError> {
        // At most once per attempt and partition: after its first batch.
        if batches != 1 {
            return None;
        }
        self.task_fault(
            "while_writing",
            self.rates.while_writing,
            attempt,
            partition as u64,
            &self.while_writing,
        )
    }

    fn after_write(&self, attempt: &AttemptId) -> Option<QueryError> {
        self.task_fault(
            "after_write",
            self.rates.after_write,
            attempt,
            0,
            &self.after_write,
        )
    }

    fn before_read(&self, object: &PartitionObject) -> Option<QueryError> {
        if !self.hit(self.rates.before_read, ("before_read", &object.path)) {
            return None;
        }
        let mut failed = self
            .failed_reads
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !failed.insert(object.path.clone()) {
            return None;
        }
        self.before_read.fetch_add(1, Ordering::Relaxed);
        Some(QueryError::new(
            ErrorCode::IntermediateUnavailable,
            format!("injected fault before_read of {}", object.path),
        ))
    }

    fn lost_after_commit(&self, manifest: &StageManifest) -> Vec<String> {
        // Recomputed generations are not lost again.
        if manifest.generation > 0 {
            return Vec::new();
        }
        let mut lost: Vec<String> = manifest
            .tasks
            .iter()
            .filter(|task| {
                self.hit(
                    self.rates.lose,
                    ("lose", &manifest.query, manifest.stage, task.task),
                )
            })
            .filter_map(|task| task.partitions.first())
            .map(|object| object.path.clone())
            .collect();
        lost.extend(
            manifest
                .tasks
                .iter()
                .filter(|task| {
                    self.hit(
                        self.rates.lose_index,
                        ("lose_index", &manifest.query, manifest.stage, task.task),
                    )
                })
                .filter_map(|task| task.partitions.first()?.index.as_ref())
                .map(|index| index.path.clone()),
        );
        self.lost.fetch_add(lost.len() as u64, Ordering::Relaxed);
        lost
    }

    fn duplicate(&self, attempt: &AttemptId) -> bool {
        if attempt.attempt != 0 || !self.hit(self.rates.duplicate, ("duplicate", attempt)) {
            return false;
        }
        self.duplicates.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn while_adapting(&self, query: &str, stage: usize) -> Option<QueryError> {
        // A stage adapts once per query, so its adaptive decision fails at
        // most once.
        self.decision_fault("adapt", "adapting", query, stage)
    }

    fn while_routing(&self, query: &str, stage: usize) -> Option<QueryError> {
        // A stage's split points are chosen once per query, so their choice
        // fails at most once too; its key differs from the adaptive
        // decision's, so a stage that also adapts draws for each apart.
        self.decision_fault("route", "choosing the split points of", query, stage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attempt(task: usize, attempt: u32) -> AttemptId {
        AttemptId {
            query: "q".into(),
            stage: 1,
            task,
            attempt,
        }
    }

    #[test]
    fn specifications_parse_and_are_checked() {
        let faults = SeededFaults::parse(
            "seed=7, attempts=2, delay_ms=250, slow=0.1, before_task=0.5, lose=1, duplicate=0, \
             adapt=0.25",
        )
        .unwrap();
        assert_eq!(faults.seed, 7);
        assert_eq!(faults.faulty_attempts, 2);
        assert_eq!(faults.delay, Duration::from_millis(250));
        assert_eq!(
            faults.rates(),
            &FaultRates {
                slow: 0.1,
                before_task: 0.5,
                lose: 1.0,
                adapt: 0.25,
                ..FaultRates::default()
            }
        );
        for bad in [
            "",
            "before_task=0.1",
            "seed=x",
            "seed=1,before_task=2",
            "seed=1,attempts=0",
            "seed=1,typo=0.1",
            "seed=1,before_task",
            "seed=1,delay_ms=soon",
            "seed=1,adapt=-0.5",
        ] {
            assert!(SeededFaults::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn choices_follow_the_seed_and_spare_the_last_attempts() {
        let rates = FaultRates {
            before_task: 0.5,
            ..FaultRates::default()
        };
        let one = SeededFaults::new(1, rates.clone(), 1);
        let same = SeededFaults::new(1, rates.clone(), 1);
        let other = SeededFaults::new(2, rates, 1);
        let choices = |faults: &SeededFaults| -> Vec<bool> {
            (0..64)
                .map(|task| faults.before_task(&attempt(task, 0)).is_some())
                .collect()
        };
        let first = choices(&one);
        assert_eq!(first, choices(&same));
        assert_ne!(first, choices(&other));
        let hits = first.iter().filter(|hit| **hit).count();
        assert!((16..=48).contains(&hits), "{hits} of 64 at rate 0.5");
        // Attempts past the faulty ones never fail.
        assert!((0..64).all(|task| one.before_task(&attempt(task, 1)).is_none()));
        assert_eq!(one.injected().before_task, hits as u64);
    }

    #[test]
    fn adaptive_decisions_fail_by_query_and_stage() {
        let rates = FaultRates {
            adapt: 0.5,
            ..FaultRates::default()
        };
        let one = SeededFaults::new(1, rates.clone(), 1);
        let same = SeededFaults::new(1, rates, 1);
        let choices = |faults: &SeededFaults, query: &str| -> Vec<bool> {
            (0..64)
                .map(|stage| faults.while_adapting(query, stage).is_some())
                .collect()
        };
        let first = choices(&one, "q");
        let hits = first.iter().filter(|hit| **hit).count();
        assert!((16..=48).contains(&hits), "{hits} of 64 at rate 0.5");
        assert_eq!(one.injected().adapt, hits as u64);
        // The same seed fails the same decisions; another query's, others.
        assert_eq!(first, choices(&same, "q"));
        assert_ne!(first, choices(&one, "other"));
        let error = SeededFaults::new(
            2,
            FaultRates {
                adapt: 1.0,
                ..FaultRates::default()
            },
            1,
        )
        .while_adapting("q", 3)
        .unwrap();
        assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
        assert!(error.message.contains("stage 3 of q"), "{}", error.message);
        assert!(SeededFaults::new(1, FaultRates::default(), 1)
            .while_adapting("q", 0)
            .is_none());
    }

    #[test]
    fn split_points_fail_apart_from_adaptive_decisions() {
        let faults = SeededFaults::new(
            1,
            FaultRates {
                adapt: 0.5,
                ..FaultRates::default()
            },
            1,
        );
        let failed = |decide: &dyn Fn(usize) -> bool| -> Vec<usize> {
            (0..64).filter(|stage| decide(*stage)).collect()
        };
        let adapted = failed(&|stage| faults.while_adapting("q", stage).is_some());
        let routed = failed(&|stage| faults.while_routing("q", stage).is_some());
        // A stage that adapts and routes draws for each decision apart, and
        // every failed decision counts once.
        assert_ne!(adapted, routed);
        assert!(
            (16..=48).contains(&routed.len()),
            "{routed:?} of 64 at rate 0.5"
        );
        assert_eq!(
            faults.injected().adapt,
            (adapted.len() + routed.len()) as u64
        );
        let error = faults.while_routing("q", routed[0]).unwrap();
        assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
        let stage = format!("split points of stage {} of q", routed[0]);
        assert!(error.message.contains(&stage), "{}", error.message);
        assert!(SeededFaults::new(1, FaultRates::default(), 1)
            .while_routing("q", 0)
            .is_none());
    }

    #[test]
    fn losses_and_failed_reads_happen_once() {
        let faults = SeededFaults::new(
            3,
            FaultRates {
                before_read: 1.0,
                lose: 1.0,
                ..FaultRates::default()
            },
            1,
        );
        let object = PartitionObject {
            path: "q/s1/t0/a0/p0.arrow".into(),
            bytes: 1,
            rows: 1,
            batches: 1,
            index: None,
        };
        let error = faults.before_read(&object).unwrap();
        assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
        assert!(faults.before_read(&object).is_none());
        let mut manifest = StageManifest {
            query: "q".into(),
            stage: 1,
            generation: 0,
            tasks: vec![crate::scales::CommittedTask {
                task: 0,
                attempt: 0,
                worker: "w".into(),
                partitions: vec![object.clone()],
            }],
        };
        assert_eq!(faults.lost_after_commit(&manifest), vec![object.path]);
        manifest.generation = 1;
        assert!(faults.lost_after_commit(&manifest).is_empty());
        assert_eq!(
            faults.injected(),
            InjectedFaults {
                before_read: 1,
                lost: 1,
                ..InjectedFaults::default()
            }
        );
    }
}
