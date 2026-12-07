/// The old owner can observe the successor at a read barrier, Plan or Prepare.
/// Match the underlying failure, preserving any runtime or reconciliation context.
pub(in crate::tests) fn is_takeover_fence(error: &anyhow::Error) -> bool {
    matches!(
        error.root_cause().to_string().as_str(),
        "publisher fenced or table incarnation changed"
            | "annotation view is behind source closure; reconnect to its durable checkpoint"
            | "publication selection rejected: Commit(Committed(Publisher(Rejected(Authority))))"
            | "materialization result rejected: Commit(Committed(Publisher(Rejected(Authority))))"
    )
}

#[test]
fn takeover_fence_recognizes_wrapped_authority_failures() {
    use lance_context_wal::replication::{
        publication as p, runtime::client::Reply, Applied, Outcome,
    };

    let reply = Reply::Commit(Outcome::Committed(Applied::Publisher(p::Reply::Rejected(
        p::Rejection::Authority,
    ))));
    for reason in [
        "publisher fenced or table incarnation changed".to_owned(),
        "annotation view is behind source closure; reconnect to its durable checkpoint".to_owned(),
        format!("publication selection rejected: {reply:?}"),
        format!("materialization result rejected: {reply:?}"),
    ] {
        let error = anyhow::anyhow!(reason);
        assert!(is_takeover_fence(&error), "{error:#}");
        let error = error
            .context("original preparation not confirmed")
            .context("annotation publisher stopped");
        assert!(is_takeover_fence(&error), "{error:#}");
    }
}

#[test]
fn takeover_fence_rejects_unrelated_failures_and_context() {
    use lance_context_wal::replication::{
        publication as p, runtime::client::Reply, Applied, Outcome,
    };

    let reply = Reply::Commit(Outcome::Committed(Applied::Publisher(p::Reply::Rejected(
        p::Rejection::Capacity,
    ))));
    for reason in [
        "storage read failed while fenced".to_owned(),
        "storage error: view is behind source closure".to_owned(),
        "materialization result rejected: Publisher(Rejected(Authority))".to_owned(),
        format!("publication selection rejected: {reply:?}"),
        format!("materialization result rejected: {reply:?}"),
        format!("materialization result rejected: {:?}", Reply::Unknown),
    ] {
        let error = anyhow::anyhow!(reason).context("annotation publisher stopped");
        assert!(!is_takeover_fence(&error), "{error:#}");
    }
    let error = anyhow::Error::new(std::io::Error::other("storage read failed"))
        .context("publisher fenced or table incarnation changed");
    assert!(!is_takeover_fence(&error), "{error:#}");
}
