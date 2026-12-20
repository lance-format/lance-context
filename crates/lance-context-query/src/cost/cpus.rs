//! How many reference nodes' worth of CPUs the tasks of a distributed stage
//! run on when pool members share CPUs.
//!
//! The cost model prices a distributed stage's work as divided among its
//! tasks, each on a reference node of its own. Members that share a CPU pool
//! (the cgroup whose quota binds them) or a host share those CPUs instead:
//! four members in one container with a 15-CPU quota run four tasks on 15
//! CPUs, one reference node's worth when each member alone could use all 15.
//! Each ready member may report the CPUs it can use and the host and pool it
//! shares them through ([`CpuShare`]).
//!
//! A stage's tasks go round-robin over the ready members from a start that
//! advances with every stage (`service::pipeline`). For `t` tasks from one
//! start, the tasks on each pool count up to the pool's CPUs in members (its
//! CPUs over the members' mean, at least one), the pools of each host count
//! up to the host's CPUs in members, and the hosts add up. Averaged over the
//! starts as their times are (a harmonic mean), that is how many reference
//! nodes `t` tasks run on. A member that reports nothing is a pool and a host
//! of its own, as every member was before members reported their CPUs.

use crate::resources::CpuShare;

/// How the ready members' CPUs spread the tasks of a distributed stage, when
/// some of them share CPUs.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct CpuSpread {
    /// Ready members, and how many of them reported their CPUs.
    pub members: usize,
    pub reported: usize,
    /// Distinct hosts and CPU pools among the reports.
    pub hosts: usize,
    pub pools: usize,
    /// The reporting members' mean CPUs: a reference node's.
    pub member_cpus: f64,
    /// Reference nodes a stage of `t` tasks runs on, for `t` from one to
    /// the members.
    pub nodes: Vec<f64>,
}

/// A host or CPU pool the members' tasks share, and how many members' worth
/// of CPUs it has.
struct Group {
    /// The reported identity; `None` for a member that reported none.
    key: Option<(u64, u64)>,
    room: f64,
}

impl CpuSpread {
    /// The spread of the CPUs `members` reported, in the order tasks are
    /// placed on them (each's report, if it made one). `None` when no
    /// member reported its CPUs, or when none of their tasks share CPUs, so
    /// that every task is priced on a reference node of its own.
    pub fn of(members: &[Option<CpuShare>]) -> Option<Self> {
        let reports: Vec<&CpuShare> = members.iter().flatten().collect();
        if reports.is_empty() {
            return None;
        }
        let member_cpus =
            reports.iter().map(|share| share.cpus()).sum::<f64>() / reports.len() as f64;
        let room = |cpus: f64| (cpus / member_cpus).max(1.0);
        let mut hosts: Vec<Group> = Vec::new();
        // Each pool, its host and its room.
        let mut pools: Vec<(Group, usize)> = Vec::new();
        let mut pool_of = Vec::with_capacity(members.len());
        for member in members {
            let (host, pool) = match member {
                Some(share) => (
                    Group {
                        key: Some((share.host.id, 0)),
                        room: room(share.host.cpus()),
                    },
                    Group {
                        key: Some((share.host.id, share.pool.id)),
                        room: room(share.pool.cpus()),
                    },
                ),
                None => (
                    Group {
                        key: None,
                        room: 1.0,
                    },
                    Group {
                        key: None,
                        room: 1.0,
                    },
                ),
            };
            let host = join(&mut hosts, host);
            let index = match pool
                .key
                .and_then(|key| pools.iter().position(|(other, _)| other.key == Some(key)))
            {
                Some(index) => {
                    pools[index].0.room = pools[index].0.room.min(pool.room);
                    index
                }
                None => {
                    pools.push((pool, host));
                    pools.len() - 1
                }
            };
            pool_of.push(index);
        }
        let n = members.len();
        // Without sharing, every member's task counts in full.
        let mut on_pool = vec![0usize; pools.len()];
        for pool in &pool_of {
            on_pool[*pool] += 1;
        }
        let mut on_host = vec![0.0f64; hosts.len()];
        for ((pool, host), tasks) in pools.iter().zip(&on_pool) {
            on_host[*host] += (*tasks as f64).min(pool.room);
        }
        let all: f64 = on_host
            .iter()
            .zip(&hosts)
            .map(|(tasks, host)| tasks.min(host.room))
            .sum();
        if all >= n as f64 {
            return None;
        }
        // The inverse nodes of each task count, summed over the starts, one
        // start's window growing a member at a time.
        let mut inverse = vec![0.0f64; n + 1];
        for start in 0..n {
            let mut on_pool = vec![0usize; pools.len()];
            let mut on_host = vec![0.0f64; hosts.len()];
            let mut nodes = 0.0f64;
            for (tasks, inverse) in inverse.iter_mut().enumerate().skip(1) {
                let index = pool_of[(start + tasks - 1) % n];
                let (pool, host) = &pools[index];
                let before = (on_pool[index] as f64).min(pool.room);
                on_pool[index] += 1;
                let added = (on_pool[index] as f64).min(pool.room) - before;
                let room = hosts[*host].room;
                let counted = on_host[*host].min(room);
                on_host[*host] += added;
                nodes += on_host[*host].min(room) - counted;
                *inverse += 1.0 / nodes;
            }
        }
        let nodes = inverse
            .iter()
            .skip(1)
            .map(|inverse| n as f64 / inverse)
            .collect();
        Some(Self {
            members: n,
            reported: reports.len(),
            hosts: hosts.iter().filter(|host| host.key.is_some()).count(),
            pools: pools.iter().filter(|(pool, _)| pool.key.is_some()).count(),
            member_cpus,
            nodes,
        })
    }

    /// Reference nodes `tasks` tasks of one stage run on (at least one, and
    /// at most as many as on every member).
    pub fn nodes(&self, tasks: usize) -> f64 {
        let last = self.nodes.len().saturating_sub(1);
        self.nodes
            .get(tasks.saturating_sub(1).min(last))
            .copied()
            .unwrap_or(1.0)
    }

    /// How the members share CPUs, for EXPLAIN.
    pub fn describe(&self) -> String {
        let unreported = match self.members - self.reported {
            0 => String::new(),
            1 => " (the other counts as a member of its own)".to_string(),
            _ => " (the others count as members of their own)".to_string(),
        };
        format!(
            "{} ready members, {} of which reported their CPUs: {:.1} each on average, in {} \
             CPU pool(s) on {} host(s){unreported}. A stage's tasks on all of them run on {:.2} \
             members' worth of CPUs, and two tasks on {:.2}",
            self.members,
            self.reported,
            self.member_cpus,
            self.pools,
            self.hosts,
            self.nodes(self.members),
            self.nodes(2),
        )
    }
}

/// The index of `group` among `groups`, which it joins (with the smaller
/// room of the two) when its key is already there.
fn join(groups: &mut Vec<Group>, group: Group) -> usize {
    match group
        .key
        .and_then(|key| groups.iter().position(|other| other.key == Some(key)))
    {
        Some(index) => {
            groups[index].room = groups[index].room.min(group.room);
            index
        }
        None => {
            groups.push(group);
            groups.len() - 1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::CpuGroup;

    /// A member with `millicpus` of a pool of `pool_millicpus` on a host of
    /// 96 CPUs.
    fn member(host: u64, pool: u64, millicpus: u32, pool_millicpus: u32) -> Option<CpuShare> {
        Some(CpuShare {
            millicpus,
            host: CpuGroup {
                id: host,
                millicpus: 96_000,
            },
            pool: CpuGroup {
                id: pool,
                millicpus: pool_millicpus,
            },
        })
    }

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < 1e-9
    }

    #[test]
    fn members_of_one_quota_run_one_nodes_worth_of_tasks() {
        // Four processes of one container with a 15-CPU quota.
        let spread = CpuSpread::of(&[member(1, 7, 15_000, 15_000); 4]).unwrap();
        assert_eq!((spread.members, spread.reported), (4, 4));
        assert_eq!((spread.hosts, spread.pools), (1, 1));
        for tasks in 1..=4 {
            assert!(close(spread.nodes(tasks), 1.0), "{tasks}: {spread:?}");
        }
        // More tasks than members run on all of them.
        assert!(close(spread.nodes(9), 1.0));
        assert_eq!(
            spread.describe(),
            "4 ready members, 4 of which reported their CPUs: 15.0 each on average, in 1 CPU \
             pool(s) on 1 host(s). A stage's tasks on all of them run on 1.00 members' worth of \
             CPUs, and two tasks on 1.00"
        );
        // Members that each use 8 of the 15 CPUs run on 15 of them.
        let spread = CpuSpread::of(&[member(1, 7, 8_000, 15_000); 4]).unwrap();
        assert!(close(spread.nodes(1), 1.0));
        assert!(close(spread.nodes(2), 15.0 / 8.0));
        assert!(close(spread.nodes(4), 15.0 / 8.0));
    }

    #[test]
    fn tasks_spread_over_pools_by_where_placement_starts() {
        // Two pools of two members each, in placement order A A B B: two
        // tasks run in one pool from half of the starts and in both from
        // the other half.
        let a = member(1, 7, 15_000, 15_000);
        let b = member(2, 8, 15_000, 15_000);
        let spread = CpuSpread::of(&[a, a, b, b]).unwrap();
        assert_eq!((spread.hosts, spread.pools), (2, 2));
        assert!(close(spread.nodes(1), 1.0));
        assert!(close(spread.nodes(2), 4.0 / 3.0), "{spread:?}");
        assert!(close(spread.nodes(3), 2.0));
        assert!(close(spread.nodes(4), 2.0));
        // In order A B A B, two tasks always run in both.
        let spread = CpuSpread::of(&[a, b, a, b]).unwrap();
        assert!(close(spread.nodes(2), 2.0));
        assert!(close(spread.nodes(4), 2.0));
    }

    #[test]
    fn a_host_bounds_the_pools_it_runs() {
        // Three pools of 8 CPUs on a host of 16, members of 8: three tasks
        // run on two nodes' worth.
        let host = |pool| {
            Some(CpuShare {
                millicpus: 8_000,
                host: CpuGroup {
                    id: 3,
                    millicpus: 16_000,
                },
                pool: CpuGroup {
                    id: pool,
                    millicpus: 8_000,
                },
            })
        };
        let spread = CpuSpread::of(&[host(1), host(2), host(4)]).unwrap();
        assert_eq!((spread.hosts, spread.pools), (1, 3));
        assert!(close(spread.nodes(2), 2.0));
        assert!(close(spread.nodes(3), 2.0));
    }

    #[test]
    fn members_that_share_nothing_are_priced_as_before() {
        // Separate hosts, a pool each, or a pool roomy enough for all.
        assert!(
            CpuSpread::of(&[member(1, 7, 15_000, 15_000), member(2, 7, 15_000, 15_000)]).is_none()
        );
        assert!(CpuSpread::of(&[member(1, 7, 16_000, 64_000); 4]).is_none());
        // Nothing reported.
        assert!(CpuSpread::of(&[None, None]).is_none());
        assert!(CpuSpread::of(&[]).is_none());
        // A member that reports nothing is a node of its own beside the
        // members that share a pool.
        let shared = member(1, 7, 15_000, 15_000);
        let spread = CpuSpread::of(&[shared, None, shared]).unwrap();
        assert_eq!((spread.members, spread.reported), (3, 2));
        assert!(close(spread.nodes(3), 2.0));
        // Starts 0, 1, 2 place two tasks on {shared, none}, {none, shared}
        // and {shared, shared}: 2, 2 and 1 nodes.
        assert!(close(spread.nodes(2), 3.0 / (0.5 + 0.5 + 1.0)));
        assert!(
            spread
                .describe()
                .contains("(the other counts as a member of its own)"),
            "{}",
            spread.describe()
        );
    }
}
