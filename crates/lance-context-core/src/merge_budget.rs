//! Process-wide byte budget for MemWAL merges.
//!
//! A merge reads up to `merge_max_bytes` of Arrow batches into memory before it
//! commits. That bounds one merge. Nothing bounded how many merges a process
//! ran at once: every merge entry point -- the worker's flush and cleanup
//! sweepers, the count trigger, the manual `/merge-wal` route, and the master's
//! fan-out -- reserved memory independently. With the master scheduling merges
//! for every store and fanning out to every worker, a worker could be asked to
//! hold a dozen 1 GiB merge reads at once, and 17 of 20 production workers
//! OOMKilled within ninety seconds of each other.
//!
//! [`MergeMemoryBudget`] is the missing bound. It is measured in **bytes**, not
//! merges: twenty tiny merges and one huge merge are priced by what they hold.
//! A merge reserves from it before reading and grows its reservation as it
//! reads; when the budget is exhausted the next merge **waits** for a release
//! rather than being rejected, so a master fanning out to a busy worker sees a
//! slower worker, not a failure. The reservation is RAII and travels inside
//! [`crate::store_base::PreparedMerge`], so it is released exactly when the
//! merged batches are dropped after commit.
//!
//! # Growth must never wait while holding a reservation
//!
//! Atomic initial reservations do not prevent a hold-and-wait cycle: six
//! 2-GiB readers can fill a 12-GiB budget, then all need one more batch to
//! finish their last generation. Growth therefore uses a nonblocking acquire.
//! On contention the caller must discard the incomplete generation and commit
//! an already complete prefix, or release the read and retry if no prefix fits.
//! An oversized generation can still proceed when it is the sole holder.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::{fmt::Debug, future::Future, pin::Pin};

use tokio::sync::Semaphore;

/// Reservation granularity. One permit is one MiB; the semaphore's permit
/// count is bounded (`Semaphore::MAX_PERMITS`), and byte-granular permits would
/// overflow it for budgets past a few GiB.
const PERMIT_BYTES: usize = 1024 * 1024;

pub type ReservationResult =
    Result<Box<dyn MemoryReservation>, Box<dyn std::error::Error + Send + Sync>>;

/// Actual allocation admission supplied by an embedding executor. All budget
/// views of this pool compete for the same bytes; views reserve no idle quota.
pub trait MemoryPool: Debug + Send + Sync {
    fn limit(&self) -> usize;
    fn reserved(&self) -> usize;
    /// Nonblocking and all-or-nothing, including allocation growth.
    fn try_reserve(&self, bytes: usize) -> Option<Box<dyn MemoryReservation>>;
    /// Initial admission only. Cancellation must retain no partial charge.
    fn reserve(&self, bytes: usize)
        -> Pin<Box<dyn Future<Output = ReservationResult> + Send + '_>>;
    /// Register with the executor's existing cache reclamation path. The
    /// adapter retains its bridge, but must not keep the cache owner alive.
    fn register_cache(&self, cache: Weak<dyn MemoryCache>);
}

/// Best-effort reclamation on the executor's existing blocking reclaim path.
pub trait MemoryCache: Send + Sync {
    fn reclaim(&self, bytes: usize);
}

/// A unique charge for actual retained allocations. Shrink follows buffer
/// release; failed growth preserves the old charge and must never wait.
pub trait MemoryReservation: Debug + Send + Sync {
    fn shrink_to(&mut self, bytes: usize);
    fn try_grow_to(&mut self, bytes: usize) -> bool;
    /// Transfer already admitted backing without releasing or acquiring bytes.
    fn split_off(&mut self, bytes: usize) -> Option<Box<dyn MemoryReservation>>;
    /// Record backing after allocation; unallocated workspace stays distinct.
    fn set_backed_bytes(&mut self, bytes: usize);
}

/// Byte budget shared by every merge in a process.
#[derive(Debug)]
pub struct MergeMemoryBudget {
    permits: Semaphore,
    limit: usize,
    /// Bytes currently reserved, for the gauge. Tracked separately because
    /// `Semaphore::available_permits` rounds to MiB.
    reserved: AtomicUsize,
    pool: Option<Arc<dyn MemoryPool>>,
    batch_limit: usize,
}

/// RAII reservation held by an in-flight merge. Releases on drop.
#[derive(Debug)]
pub struct MergeReservation {
    budget: Arc<MergeMemoryBudget>,
    permits: u32,
    bytes: usize,
    lifetime: Arc<ReservationLifetime>,
    external: Option<Box<dyn MemoryReservation>>,
}

/// Keeps the final reservation charged while detached encoder children finish.
/// It does not duplicate permits or allow concurrent mutation of a reservation.
#[derive(Debug)]
pub struct MergeReservationHold {
    _lifetime: Arc<ReservationLifetime>,
}

#[derive(Debug)]
struct ReservationLifetime {
    budget: Arc<MergeMemoryBudget>,
    finished: Mutex<Option<(u32, usize, Option<Box<dyn MemoryReservation>>)>>,
    parent: Option<MergeReservationHold>,
}

impl Drop for ReservationLifetime {
    fn drop(&mut self) {
        if let Some((permits, bytes, external)) = self.finished.get_mut().unwrap().take() {
            if self.budget.pool.is_none() {
                self.budget.reserved.fetch_sub(bytes, Ordering::AcqRel);
                self.budget.permits.add_permits(permits as usize);
            }
            drop(external);
        }
    }
}

impl MergeMemoryBudget {
    /// A budget admitting up to `limit` bytes of concurrently buffered merge
    /// data. `limit` is rounded up to whole MiB.
    #[must_use]
    pub fn new(limit: usize) -> Arc<Self> {
        let permits = Self::permits_for(limit).max(1);
        Arc::new(Self {
            permits: Semaphore::new(permits as usize),
            limit: permits as usize * PERMIT_BYTES,
            reserved: AtomicUsize::new(0),
            pool: None,
            batch_limit: permits as usize * PERMIT_BYTES,
        })
    }

    /// Use executor admission, retaining the previous work-batch target without
    /// reserving or partitioning that many bytes for this owner.
    pub fn with_pool(pool: Arc<dyn MemoryPool>, batch_limit: usize) -> Arc<Self> {
        Arc::new(Self {
            permits: Semaphore::new(0),
            limit: pool.limit(),
            reserved: AtomicUsize::new(0),
            pool: Some(pool),
            batch_limit,
        })
    }

    /// Preserve an external pool when deriving a lookup or frame work target.
    /// Standalone users retain their existing independent byte budgets.
    pub fn for_batch_limit(&self, bytes: usize) -> Arc<Self> {
        match &self.pool {
            Some(pool) => Self::with_pool(pool.clone(), bytes),
            None => Self::new(bytes),
        }
    }

    /// Work-batch sizing only; this is not an admission quota.
    pub fn batch_limit(&self) -> usize {
        self.batch_limit
    }

    pub fn uses_external_pool(&self) -> bool {
        self.pool.is_some()
    }

    pub fn register_cache(&self, cache: Weak<dyn MemoryCache>) {
        if let Some(pool) = &self.pool {
            pool.register_cache(cache);
        }
    }

    /// Admission capacity in bytes. Standalone limits round up to whole MiB;
    /// an external pool exposes its actual executor capacity.
    #[must_use]
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Bytes currently charged to admission, including other executor users
    /// when this budget is backed by an external pool.
    #[must_use]
    pub fn reserved(&self) -> usize {
        self.pool.as_ref().map_or_else(
            || self.reserved.load(Ordering::Acquire),
            |pool| pool.reserved(),
        )
    }

    fn permits_for(bytes: usize) -> u32 {
        let permits = bytes.div_ceil(PERMIT_BYTES);
        u32::try_from(permits).unwrap_or(u32::MAX)
    }

    /// Reserve `bytes`, waiting until they fit. A request larger than the whole
    /// budget waits for the budget to be idle and then takes all of it: an
    /// oversized merge must still make progress, so it is admitted alone.
    /// External allocations must fit the executor capacity; callers holding
    /// allocations use nonblocking admission rather than waiting here.
    pub async fn reserve(self: &Arc<Self>, bytes: usize) -> MergeReservation {
        if let Some(pool) = &self.pool {
            assert!(
                bytes <= self.limit,
                "allocation exceeds executor memory capacity"
            );
            let external = if bytes == 0 {
                None
            } else {
                Some(
                    pool.reserve(bytes)
                        .await
                        .expect("executor memory admission failed"),
                )
            };
            return self.external_reservation(bytes, external);
        }
        let want = Self::permits_for(bytes);
        let total = self.permits_total();
        let permits = want.min(total);
        // `acquire_many` only fails if the semaphore is closed, which we never do.
        let permit = self
            .permits
            .acquire_many(permits)
            .await
            .expect("merge memory budget semaphore is never closed");
        permit.forget();
        self.reserved.fetch_add(bytes, Ordering::AcqRel);
        MergeReservation {
            budget: Arc::clone(self),
            permits,
            bytes,
            lifetime: Arc::new(ReservationLifetime {
                budget: self.clone(),
                finished: Mutex::new(None),
                parent: None,
            }),
            external: None,
        }
    }

    /// Admit speculative work only if capacity is available now. A caller
    /// holding prepared batches must never wait for the next reservation.
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<MergeReservation> {
        if let Some(pool) = &self.pool {
            if bytes > self.limit {
                return None;
            }
            let external = if bytes == 0 {
                None
            } else {
                Some(pool.try_reserve(bytes)?)
            };
            return Some(self.external_reservation(bytes, external));
        }
        let permits = Self::permits_for(bytes).min(self.permits_total());
        let permit = self.permits.try_acquire_many(permits).ok()?;
        permit.forget();
        self.reserved.fetch_add(bytes, Ordering::AcqRel);
        Some(MergeReservation {
            budget: self.clone(),
            permits,
            bytes,
            lifetime: Arc::new(ReservationLifetime {
                budget: self.clone(),
                finished: Mutex::new(None),
                parent: None,
            }),
            external: None,
        })
    }

    fn external_reservation(
        self: &Arc<Self>,
        bytes: usize,
        external: Option<Box<dyn MemoryReservation>>,
    ) -> MergeReservation {
        MergeReservation {
            budget: self.clone(),
            permits: 0,
            bytes,
            lifetime: Arc::new(ReservationLifetime {
                budget: self.clone(),
                finished: Mutex::new(None),
                parent: None,
            }),
            external,
        }
    }

    fn permits_total(&self) -> u32 {
        Self::permits_for(self.limit)
    }
}

impl MergeReservation {
    /// Transfer backing to a new owner within the external pool. Standalone
    /// MiB-permit reservations keep their existing behavior and return None.
    pub fn split_off(&mut self, bytes: usize) -> Option<Self> {
        if bytes > self.bytes {
            return None;
        }
        let external = self.external.as_mut()?.split_off(bytes)?;
        self.bytes -= bytes;
        Some(self.budget.external_reservation(bytes, Some(external)))
    }

    /// Identify already allocated backing without changing admission.
    pub fn set_backed_bytes(&mut self, bytes: usize) {
        assert!(bytes <= self.bytes, "backing exceeds reservation");
        if let Some(external) = &mut self.external {
            external.set_backed_bytes(bytes);
        }
    }

    /// Keep a clone of already charged backing alive without charging it twice.
    /// The returned zero-byte handle may itself be retained by async children.
    pub fn share(&self) -> Self {
        let mut shared = self.budget.try_reserve(0).expect("zero-byte reservation");
        Arc::get_mut(&mut shared.lifetime).unwrap().parent = Some(self.retain());
        shared
    }

    /// Delay release on owner drop until this hold is also dropped. Growth and
    /// shrinkage still belong solely to the owner; the hold retains its final
    /// accounting, including oversized reservations.
    pub fn retain(&self) -> MergeReservationHold {
        MergeReservationHold {
            _lifetime: self.lifetime.clone(),
        }
    }

    pub(crate) fn belongs_to(&self, budget: &Arc<MergeMemoryBudget>) -> bool {
        Arc::ptr_eq(&self.budget, budget)
    }

    /// Bytes this reservation currently accounts for.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Release capacity after the covered allocations have been dropped.
    /// A larger value leaves the reservation unchanged; growth requires
    /// `try_grow_to` so shrinking can never wait while holding permits.
    pub fn shrink_to(&mut self, new_total: usize) {
        if new_total >= self.bytes {
            return;
        }
        if self.budget.pool.is_some() {
            if let Some(external) = &mut self.external {
                external.shrink_to(new_total);
            }
            self.bytes = new_total;
            return;
        }
        let keep = MergeMemoryBudget::permits_for(new_total).min(self.budget.permits_total());
        let release = self.permits - keep;
        self.budget
            .reserved
            .fetch_sub(self.bytes - new_total, Ordering::AcqRel);
        self.bytes = new_total;
        self.permits = keep;
        self.budget.permits.add_permits(release as usize);
    }

    /// Try to cover `new_total` without waiting while holding permits.
    /// False leaves the reservation unchanged. The caller must release any
    /// unaccounted batches and either commit a complete prefix or retry later.
    #[must_use]
    pub fn try_grow_to(&mut self, new_total: usize) -> bool {
        if new_total <= self.bytes {
            return true;
        }
        if let Some(pool) = &self.budget.pool {
            if new_total > self.budget.limit {
                return false;
            }
            if let Some(external) = &mut self.external {
                if !external.try_grow_to(new_total) {
                    return false;
                }
            } else {
                let Some(external) = pool.try_reserve(new_total) else {
                    return false;
                };
                self.external = Some(external);
            }
            self.bytes = new_total;
            return true;
        }
        let want_total = MergeMemoryBudget::permits_for(new_total).min(self.budget.permits_total());
        let extra = want_total.saturating_sub(self.permits);
        if extra > 0 {
            let Ok(permit) = self.budget.permits.try_acquire_many(extra) else {
                return false;
            };
            permit.forget();
            self.permits += extra;
        }
        self.budget
            .reserved
            .fetch_add(new_total - self.bytes, Ordering::AcqRel);
        self.bytes = new_total;
        true
    }
}

impl Drop for MergeReservation {
    fn drop(&mut self) {
        *self.lifetime.finished.lock().unwrap() =
            Some((self.permits, self.bytes, self.external.take()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn retained_reservation_releases_final_charge_only_after_last_holder() {
        let mib = PERMIT_BYTES;
        let budget = MergeMemoryBudget::new(4 * mib);
        for (start, grown, shrunk) in [(mib, 3 * mib, mib + 1), (10 * mib, 12 * mib, 7 * mib)] {
            let mut reservation = budget.reserve(start).await;
            let first = reservation.retain();
            let second = reservation.retain();
            assert!(reservation.try_grow_to(grown));
            reservation.shrink_to(shrunk);
            let available = budget.permits.available_permits();
            drop(reservation);
            assert_eq!(budget.reserved(), shrunk);
            assert_eq!(budget.permits.available_permits(), available);
            drop(first);
            assert_eq!(budget.reserved(), shrunk);
            drop(second);
            assert_eq!(budget.reserved(), 0);
            assert_eq!(budget.permits.available_permits(), 4);
        }
        let reservation = budget.reserve(mib).await;
        drop(reservation.retain());
        assert_eq!(
            budget.reserved(),
            mib,
            "a returned committer still owns its reservation"
        );
        drop(reservation);
        assert_eq!(budget.reserved(), 0);
    }

    #[tokio::test]
    async fn reservations_release_on_drop() {
        let budget = MergeMemoryBudget::new(4 * PERMIT_BYTES);
        let a = budget.reserve(2 * PERMIT_BYTES).await;
        assert_eq!(budget.reserved(), 2 * PERMIT_BYTES);
        drop(a);
        assert_eq!(budget.reserved(), 0);
        assert_eq!(budget.permits.available_permits(), 4);
    }

    #[tokio::test]
    async fn releasing_workspace_admits_a_waiter_while_payload_remains_held() {
        let budget = MergeMemoryBudget::new(4 * PERMIT_BYTES);
        let mut held = budget.reserve(3 * PERMIT_BYTES).await;
        let next = budget.reserve(2 * PERMIT_BYTES);
        tokio::pin!(next);
        assert!(tokio::time::timeout(Duration::from_millis(20), &mut next)
            .await
            .is_err());

        // Retain a partial-MiB payload charge while freeing its decode workspace.
        held.shrink_to(PERMIT_BYTES + 1);
        let admitted = tokio::time::timeout(Duration::from_secs(1), next)
            .await
            .expect("the waiter must use released workspace before payload drop");
        assert_eq!(budget.reserved(), 3 * PERMIT_BYTES + 1);
        assert_eq!(budget.permits.available_permits(), 0);
        held.shrink_to(4 * PERMIT_BYTES);
        assert_eq!(held.bytes(), PERMIT_BYTES + 1);
        drop((held, admitted));
        assert_eq!(budget.reserved(), 0);
        assert_eq!(budget.permits.available_permits(), 4);
    }

    #[tokio::test]
    async fn oversized_reservation_can_shrink_then_grow_without_losing_permits() {
        let budget = MergeMemoryBudget::new(2 * PERMIT_BYTES);
        let mut held = budget.reserve(10 * PERMIT_BYTES).await;
        held.shrink_to(3 * PERMIT_BYTES);
        assert_eq!(budget.reserved(), 3 * PERMIT_BYTES);
        assert_eq!(budget.permits.available_permits(), 0);
        held.shrink_to(1);
        assert_eq!(budget.permits.available_permits(), 1);
        assert!(held.try_grow_to(2 * PERMIT_BYTES));
        held.shrink_to(0);
        assert_eq!(budget.reserved(), 0);
        assert_eq!(budget.permits.available_permits(), 2);
        drop(held);
        assert_eq!(budget.permits.available_permits(), 2);
    }

    /// The property that matters in production: with the budget full, the next
    /// merge waits instead of proceeding, and resumes when a holder releases.
    #[tokio::test]
    async fn exhausted_budget_makes_the_next_merge_wait() {
        let budget = MergeMemoryBudget::new(2 * PERMIT_BYTES);
        let held = budget.reserve(2 * PERMIT_BYTES).await;

        let waiter = {
            let budget = budget.clone();
            tokio::spawn(async move { budget.reserve(PERMIT_BYTES).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiter.is_finished(), "must wait while the budget is full");

        drop(held);
        let got = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("waiter must proceed once bytes are released")
            .unwrap();
        assert_eq!(got.bytes(), PERMIT_BYTES);
    }

    /// A single merge larger than the whole budget is admitted (alone) rather
    /// than waiting forever; an oversized generation must be folded whole.
    #[tokio::test]
    async fn oversized_request_takes_the_whole_budget_and_proceeds() {
        let budget = MergeMemoryBudget::new(2 * PERMIT_BYTES);
        let big = tokio::time::timeout(Duration::from_secs(2), budget.reserve(10 * PERMIT_BYTES))
            .await
            .expect("an oversized request must not wait forever on an idle budget");
        assert_eq!(budget.permits.available_permits(), 0);
        drop(big);
        assert_eq!(budget.permits.available_permits(), 2);
    }

    #[tokio::test]
    async fn full_budget_growth_fails_without_holding_and_waiting() {
        let budget = MergeMemoryBudget::new(12 * PERMIT_BYTES);
        let mut held = Vec::new();
        for _ in 0..6 {
            held.push(budget.reserve(2 * PERMIT_BYTES).await);
        }
        for reservation in &mut held {
            assert!(!reservation.try_grow_to(2 * PERMIT_BYTES + 1));
            assert_eq!(reservation.bytes(), 2 * PERMIT_BYTES);
        }
        assert_eq!(budget.reserved(), 12 * PERMIT_BYTES);
        drop(held.pop());
        assert!(held[0].try_grow_to(2 * PERMIT_BYTES + 1));
        drop(held);
        assert_eq!(budget.reserved(), 0);
        assert_eq!(budget.permits.available_permits(), 12);
    }

    #[tokio::test]
    async fn queued_initial_reservation_cannot_deadlock_a_growing_holder() {
        let budget = MergeMemoryBudget::new(3 * PERMIT_BYTES);
        let mut held = budget.reserve(2 * PERMIT_BYTES).await;
        let waiter_budget = budget.clone();
        let waiter = tokio::spawn(async move { waiter_budget.reserve(2 * PERMIT_BYTES).await });
        tokio::task::yield_now().await;
        // The fair semaphore may have assigned the free permit to the waiter.
        assert!(!held.try_grow_to(3 * PERMIT_BYTES));
        drop(held);
        let mut next = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .unwrap()
            .unwrap();
        assert!(next.try_grow_to(10 * PERMIT_BYTES));
        assert!(next.try_grow_to(PERMIT_BYTES));
        assert_eq!(next.bytes(), 10 * PERMIT_BYTES);
        drop(next);
        assert_eq!(budget.reserved(), 0);
        assert_eq!(budget.permits.available_permits(), 3);
    }
}
