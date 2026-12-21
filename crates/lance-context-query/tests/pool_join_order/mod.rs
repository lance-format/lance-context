//! A streaming query's inner joins are joined in another order when that is
//! estimated to move and join far fewer bytes: t joined to dim, then to the
//! one row of fk the query keeps, is joined to fk first. The plan that runs
//! has the stages predicted for it, and returns the reference rows. One
//! candidate, the default, keeps the order DataFusion plans.

use super::*;

/// t joined to every dim row of its key, then to fk's row with x 42 (id 9):
/// written in an order that joins every row of t to dim first.
const WRITTEN: &str = "SELECT t.id, dim.label, fk.x FROM t JOIN dim ON t.k = dim.k \
                       JOIN fk ON t.id = fk.id WHERE fk.x = 42.0";

/// Members whose joins all partition both inputs (every build side is
/// above one byte, and the build step keeps them so), on a network slow
/// enough that exchanges dominate estimates.
fn partitioning(order_candidates: Option<usize>) -> PoolOptions {
    PoolOptions {
        nodes: 2,
        join_collect_max_bytes: Some(1),
        network_bytes_per_second: Some(0.01),
        build_candidates: Some(1),
        order_candidates,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_written_in_a_costly_order_join_the_selective_input_first() {
    let expected = common::row_multiset(&reference(WRITTEN).await);
    assert_eq!(expected.len(), 1, "{expected:?}");
    let pool = Pool::start(partitioning(Some(3))).await;
    let (info, rows) = run(&pool.nodes[0], WRITTEN, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert_eq!(info.execution.mode, Backend::Streaming);
    assert!(info.execution.build.is_none(), "{:?}", info.execution);
    let order = info.execution.join_order.as_ref().unwrap();
    assert_eq!(order.tasks_per_stage, 2, "{order:?}");
    assert_eq!(order.regions.len(), 1, "{order:?}");
    let region = &order.regions[0];
    assert_eq!(region.inputs, ["t", "dim", "fk"]);
    assert_eq!(region.routed, "t ⋈ dim ⋈ fk");
    assert_eq!(region.orders, Some(2), "{region:?}");
    assert_eq!(order.initial.orders, ["t ⋈ dim ⋈ fk"]);
    assert_eq!(order.chosen.orders, ["t ⋈ fk ⋈ dim"], "{order:?}");
    assert!(
        order.chosen.proxy_bytes < order.initial.proxy_bytes,
        "{order:?}"
    );
    // Priced with the routed threshold alone: the build step is off.
    assert_eq!(order.initial.plans.len(), 1, "{order:?}");
    assert_eq!(order.chosen.plans.len(), 1, "{order:?}");
    let seconds =
        |variant: &lance_context_query::service::OrderVariant| variant.plans[0].topology.seconds;
    assert!(
        seconds(&order.chosen) <= seconds(&order.initial) * 0.8,
        "{order:?}"
    );
    assert!(
        order
            .reason
            .starts_with("t ⋈ fk ⋈ dim instead of t ⋈ dim ⋈ fk: it is estimated at"),
        "{}",
        order.reason
    );
    assert_eq!(order.revalidated, Some(true), "{order:?}");
    assert!(!order.truncated);
    assert!(order.chosen.plans[0].planning_micros.is_some(), "{order:?}");
    // The plan that ran is the chosen order's, in its predicted stages.
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert_eq!(distribution.stages, order.chosen.plans[0].topology.stages);
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_order_candidate_keeps_the_order_datafusion_plans() {
    let expected = common::row_multiset(&reference(WRITTEN).await);
    let pool = Pool::start(partitioning(None)).await;
    let (info, rows) = run(&pool.nodes[0], WRITTEN, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert!(info.execution.join_order.is_none(), "{:?}", info.execution);
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explain_shows_the_order_the_statement_would_join_in() {
    let pool = Pool::start(partitioning(Some(3))).await;
    let (info, batches) = run(
        &pool.nodes[0],
        &format!("EXPLAIN {WRITTEN}"),
        ExecutionMode::Streaming,
    )
    .await
    .unwrap();
    let order = info.execution.join_order.as_ref().unwrap();
    assert_eq!(order.chosen.orders, ["t ⋈ fk ⋈ dim"], "{order:?}");
    assert_eq!(order.revalidated, Some(true), "{order:?}");
    let rows = explain_rows(&batches);
    let routing = plan_of(&rows, "routing").unwrap();
    assert!(
        routing.contains("join order: t ⋈ fk ⋈ dim instead of t ⋈ dim ⋈ fk")
            && routing.contains("its plan has the predicted stages")
            && routing.contains("join trees: t ⋈ dim ⋈ fk (2 orders on keys)"),
        "{routing}"
    );
    // The explained plan joins t to fk first.
    let logical = plan_of(&rows, "logical_plan").unwrap();
    assert!(logical.contains("Inner Join: t.id = fk.id"), "{logical}");
    pool.wait_until_idle().await;
}
