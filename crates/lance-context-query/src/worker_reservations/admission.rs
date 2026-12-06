//! One bounded FIFO for pipeline reservations and independent staged tasks.
//!
//! A large request at the head accumulates free capacity without later small
//! requests taking it away. Only a complete request receives permits. Dropping
//! a waiter removes its position; dropping a permit dispatches the next work.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;
use tonic::Status;

pub(super) struct TaskQueue {
    tasks: Arc<Semaphore>,
    max_tasks: usize,
    max_queued: usize,
    max_wait: Duration,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    waiting: VecDeque<Waiter>,
    next: u64,
    closed: bool,
    waited: Duration,
}

struct Waiter {
    id: u64,
    slots: u32,
    queued: Instant,
    sender: oneshot::Sender<Result<CapacityPermit, Status>>,
}

/// Real semaphore capacity, retained by a lease or by an executing task.
pub(crate) struct CapacityPermit {
    permit: Option<OwnedSemaphorePermit>,
    queue: Arc<TaskQueue>,
}

impl CapacityPermit {
    pub fn num_permits(&self) -> usize {
        self.permit
            .as_ref()
            .map_or(0, |permit| permit.num_permits())
    }

    pub fn split(&mut self, slots: usize) -> Option<Self> {
        self.permit.as_mut()?.split(slots).map(|permit| Self {
            permit: Some(permit),
            queue: Arc::clone(&self.queue),
        })
    }
}

impl Drop for CapacityPermit {
    fn drop(&mut self) {
        // Return capacity before trying the head of the queue again.
        if let Some(permit) = self.permit.take() {
            drop(permit);
            self.queue.dispatch();
        }
    }
}

pub(super) struct Waiting {
    queue: Arc<TaskQueue>,
    id: Option<u64>,
    receiver: Option<oneshot::Receiver<Result<CapacityPermit, Status>>>,
    ready: Option<CapacityPermit>,
    deadline: Instant,
}

impl Waiting {
    pub async fn wait(mut self) -> Result<CapacityPermit, Status> {
        if let Some(permit) = self.ready.take() {
            return Ok(permit);
        }
        let receiver = self.receiver.as_mut().expect("queued capacity receiver");
        match tokio::time::timeout_at(self.deadline, receiver).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(closed()),
            Err(_) => Err(timed_out()),
        }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            self.queue.cancel(id);
        }
        // A grant racing cancellation may already be in the receiver. Its
        // CapacityPermit returns the slots after this queue lock is released.
    }
}

impl TaskQueue {
    pub fn new(
        tasks: Arc<Semaphore>,
        max_tasks: usize,
        max_queued: usize,
        max_wait: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            tasks,
            max_tasks,
            max_queued,
            max_wait,
            state: Mutex::new(State::default()),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Register the queue position synchronously, before returning a future.
    /// An unpolled/dropped future cannot leave a hidden request in the queue.
    pub fn acquire(self: &Arc<Self>, slots: u32) -> Result<Waiting, Status> {
        if slots == 0 || slots as usize > self.max_tasks {
            return Err(Status::resource_exhausted(
                "the requested task slots exceed this worker's capacity",
            ));
        }
        let mut state = self.lock();
        if state.closed {
            return Err(closed());
        }
        self.dispatch_locked(&mut state);
        let queued = Instant::now();
        let deadline = queued + self.max_wait;
        if state.waiting.is_empty() {
            if let Ok(permit) = Arc::clone(&self.tasks).try_acquire_many_owned(slots) {
                return Ok(Waiting {
                    queue: Arc::clone(self),
                    id: None,
                    receiver: None,
                    ready: Some(CapacityPermit {
                        permit: Some(permit),
                        queue: Arc::clone(self),
                    }),
                    deadline,
                });
            }
        }
        if state.waiting.len() >= self.max_queued {
            return Err(Status::resource_exhausted(
                "the worker capacity queue is full",
            ));
        }
        let id = state.next;
        state.next = state.next.checked_add(1).ok_or_else(|| {
            Status::resource_exhausted("the worker capacity queue exhausted its identities")
        })?;
        let (sender, receiver) = oneshot::channel();
        state.waiting.push_back(Waiter {
            id,
            slots,
            queued,
            sender,
        });
        Ok(Waiting {
            queue: Arc::clone(self),
            id: Some(id),
            receiver: Some(receiver),
            ready: None,
            deadline,
        })
    }

    pub fn snapshot(&self) -> (usize, usize, u64) {
        let state = self.lock();
        (
            state.waiting.len(),
            state
                .waiting
                .iter()
                .map(|waiter| waiter.slots as usize)
                .sum(),
            u64::try_from(
                state
                    .waiting
                    .iter()
                    .fold(state.waited, |total, waiter| {
                        total.saturating_add(waiter.queued.elapsed())
                    })
                    .as_millis(),
            )
            .unwrap_or(u64::MAX),
        )
    }

    pub fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        let waiting = std::mem::take(&mut state.waiting);
        for waiter in &waiting {
            state.waited = state.waited.saturating_add(waiter.queued.elapsed());
        }
        drop(state);
        drop(waiting);
    }

    fn cancel(self: &Arc<Self>, id: u64) {
        let mut state = self.lock();
        if let Some(index) = state.waiting.iter().position(|waiter| waiter.id == id) {
            let waiter = state.waiting.remove(index).unwrap();
            state.waited = state.waited.saturating_add(waiter.queued.elapsed());
            self.dispatch_locked(&mut state);
            drop(state);
            drop(waiter);
        }
    }

    fn dispatch(self: &Arc<Self>) {
        let mut state = self.lock();
        self.dispatch_locked(&mut state);
    }

    /// Also called by the independent worker reaper, so an unpolled waiter's
    /// deadline cannot strand its queue position indefinitely.
    pub fn expire(self: &Arc<Self>) {
        self.dispatch();
    }

    #[cfg(test)]
    pub fn available(&self) -> usize {
        self.tasks.available_permits()
    }

    fn dispatch_locked(self: &Arc<Self>, state: &mut State) {
        while !state.closed {
            let Some(waiter) = state.waiting.front() else {
                break;
            };
            if waiter.sender.is_closed() || waiter.queued.elapsed() >= self.max_wait {
                let waiter = state.waiting.pop_front().unwrap();
                state.waited = state.waited.saturating_add(waiter.queued.elapsed());
                let _ = waiter.sender.send(Err(timed_out()));
                continue;
            }
            let Ok(permit) = Arc::clone(&self.tasks).try_acquire_many_owned(waiter.slots) else {
                break;
            };
            let waiter = state.waiting.pop_front().unwrap();
            state.waited = state.waited.saturating_add(waiter.queued.elapsed());
            let permit = CapacityPermit {
                permit: Some(permit),
                queue: Arc::clone(self),
            };
            if let Err(Ok(mut permit)) = waiter.sender.send(Ok(permit)) {
                // Return the raw semaphore permit without recursively
                // dispatching. The loop can use this capacity immediately,
                // even during a large cancellation storm.
                drop(permit.permit.take());
            }
        }
    }
}

fn closed() -> Status {
    Status::unavailable("the worker capacity queue is closed for draining")
}

fn timed_out() -> Status {
    Status::resource_exhausted("the worker capacity queue wait reached its limit")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn queue(slots: usize, queued: usize) -> Arc<TaskQueue> {
        TaskQueue::new(
            Arc::new(Semaphore::new(slots)),
            slots,
            queued,
            Duration::from_secs(1),
        )
    }

    #[tokio::test]
    async fn a_large_head_accumulates_capacity_without_small_arrivals_bypassing_it() {
        let queue = queue(3, 4);
        let mut occupied = queue.acquire(3).unwrap().wait().await.unwrap();
        let piece = occupied.split(1).unwrap();
        let large = queue.acquire(3).unwrap();
        let small = queue.acquire(1).unwrap();
        drop(occupied);
        assert_eq!(queue.available(), 2);
        assert_eq!(queue.snapshot().0, 2);
        assert_eq!(queue.snapshot().1, 4);
        // Even a new one-slot request joins behind the waiting three-slot
        // request while two actual permits are available.
        let later = queue.acquire(1).unwrap();
        assert_eq!(queue.available(), 2);
        drop(piece);
        let large = large.wait().await.unwrap();
        assert_eq!(large.num_permits(), 3);
        assert_eq!(queue.available(), 0);
        assert_eq!(queue.snapshot().0, 2);
        drop(large);
        let small = small.wait().await.unwrap();
        let later = later.wait().await.unwrap();
        assert_eq!(queue.available(), 1);
        drop((small, later));
        assert_eq!(queue.available(), 3);
    }

    #[tokio::test]
    async fn cancelling_head_and_middle_requests_preserves_fifo_and_real_capacity() {
        let queue = queue(2, 4);
        let occupied = queue.acquire(1).unwrap().wait().await.unwrap();
        let head = queue.acquire(2).unwrap();
        let middle = queue.acquire(1).unwrap();
        let last = queue.acquire(1).unwrap();
        drop(middle);
        assert_eq!(queue.snapshot().0, 2);
        drop(head);
        let last = last.wait().await.unwrap();
        assert_eq!(queue.available(), 0);
        assert_eq!(queue.snapshot().0, 0);
        drop((occupied, last));
        assert_eq!(queue.available(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn bounds_and_deadlines_apply_from_registration_even_without_polling() {
        let queue = queue(1, 1);
        let occupied = queue.acquire(1).unwrap().wait().await.unwrap();
        let waiting = queue.acquire(1).unwrap();
        assert_eq!(
            queue.acquire(1).err().unwrap().code(),
            tonic::Code::ResourceExhausted
        );
        assert_eq!(
            queue.acquire(2).err().unwrap().code(),
            tonic::Code::ResourceExhausted
        );
        tokio::time::advance(Duration::from_millis(1001)).await;
        queue.expire();
        assert_eq!(queue.snapshot(), (0, 0, 1001));
        assert_eq!(
            waiting.wait().await.err().unwrap().code(),
            tonic::Code::ResourceExhausted
        );
        let next = queue.acquire(1).unwrap();
        drop(occupied);
        let next = next.wait().await.unwrap();
        drop(next);
        assert_eq!(queue.available(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn delayed_polling_does_not_restart_the_wait_timeout() {
        let queue = queue(1, 1);
        let _occupied = queue.acquire(1).unwrap().wait().await.unwrap();
        let waiting = queue.acquire(1).unwrap();
        tokio::time::advance(Duration::from_millis(900)).await;
        let started = Instant::now();
        assert_eq!(
            waiting.wait().await.err().unwrap().code(),
            tonic::Code::ResourceExhausted
        );
        assert!(started.elapsed() < Duration::from_millis(110));
        assert_eq!(queue.snapshot().0, 0);
    }

    #[tokio::test]
    async fn zero_queue_limit_preserves_immediate_refusal() {
        let queue = queue(1, 0);
        let occupied = queue.acquire(1).unwrap().wait().await.unwrap();
        assert_eq!(
            queue.acquire(1).err().unwrap().code(),
            tonic::Code::ResourceExhausted
        );
        drop(occupied);
        drop(queue.acquire(1).unwrap().wait().await.unwrap());
        assert_eq!(queue.available(), 1);
    }

    #[tokio::test]
    async fn draining_cancels_waiters_but_never_returns_granted_capacity_early() {
        let queue = queue(2, 2);
        let mut granted = queue.acquire(2).unwrap().wait().await.unwrap();
        let waiting = queue.acquire(1).unwrap();
        queue.close();
        assert_eq!(
            waiting.wait().await.err().unwrap().code(),
            tonic::Code::Unavailable
        );
        assert_eq!(
            queue.acquire(1).err().unwrap().code(),
            tonic::Code::Unavailable
        );
        let claimed = granted.split(1).unwrap();
        drop(granted);
        assert_eq!(queue.available(), 1);
        drop(claimed);
        assert_eq!(queue.available(), 2);
    }

    #[tokio::test]
    async fn abandoned_receivers_do_not_lose_permits_or_recurse_through_dispatch() {
        let queue = queue(1, 4096);
        let occupied = queue.acquire(1).unwrap().wait().await.unwrap();
        let mut waiting: Vec<_> = (0..4096).map(|_| queue.acquire(1).unwrap()).collect();
        // Model receiver cancellation concurrent with capacity returning,
        // before each waiter's own cancellation guard has been dropped.
        for waiter in &mut waiting {
            waiter.receiver.take();
        }
        drop(occupied);
        assert_eq!(queue.snapshot().0, 0);
        assert_eq!(queue.available(), 1);
        drop(waiting);
        assert_eq!(queue.available(), 1);
    }
}
