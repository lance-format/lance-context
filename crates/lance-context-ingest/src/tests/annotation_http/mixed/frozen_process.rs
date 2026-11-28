use super::*;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;

const ROLE: &str =
    "tests::annotation_http::mixed::frozen_process::mixed_frozen_prepare_process_role";
const ROOT: &str = "LANCE_CONTEXT_TEST_MIXED_FROZEN_PROCESS_ROOT";

#[derive(serde::Serialize, serde::Deserialize)]
struct Receipt {
    old_head: u64,
    status: MutationReply,
    score: MutationReply,
    reimport: MutationReply,
}

fn patch(status: Option<&str>, score: Option<f32>) -> Result<Bytes> {
    fixture::encoded(annotations::mixed::wire::patches(
        &fixture::patch(&["T"], status, score)?,
        &fixture::limits(),
    )?)
}

fn reimport() -> Result<Bytes> {
    fixture::encoded(fixture::create(&["T", "U"], &["changed", "s"], &[9, 2])?)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "child of mixed_frozen_prepare_sigkill_preserves_independent_fields"]
async fn mixed_frozen_prepare_process_role() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os(ROOT).context("missing child root")?);
    let mut c = network::Cluster::open_signed(&root, annotation_publication::one_shard()).await?;
    let narrow = fixture::storage(&root, "annotations.lance").await?;
    let body = fixture::storage(&root, "body.lance").await?;
    fixture::seed(&c, &narrow, &body).await?;

    let (a, runtime) = fixture::owner(&c, &narrow, &body).await?;
    let (stop, task) = annotation_runtime::run_owner(runtime);
    let lane = crate::tests::annotations::producer(&a, 1).await?;
    let seed = fixture::encoded(fixture::create(&["T"], &["s"], &[1])?)?;
    let seed = crate::tests::annotations::request(&a, &lane, 1, seed).await?;
    let seeded = a.submit(&seed, Duration::from_secs(10)).await?;
    annotation_runtime::drained(&c, &a, seeded.index).await?;
    stop.send(()).unwrap();
    task.await??;
    drop(a);

    let proxy = Proxy::open(&c, &root).await?;
    let direct = std::mem::replace(&mut c.client, proxy.client.clone());
    let (service, runtime) = fixture::owner(&c, &narrow, &body).await?;
    let owner = Owner::new(&runtime, keys()?, options())?;
    let (_stop, _task) = annotation_runtime::run_owner(runtime);
    let server = Server::start(owner.router(), None).await?;
    let a = frontend(&c, &server.uri(), &narrow, &body, &root).await?;
    let b = frontend(&c, &server.uri(), &narrow, &body, &root).await?;
    let client = reqwest::Client::builder()
        .retry(reqwest::retry::never())
        .build()?;
    let p = open(&client, &a, 2).await?;
    let q = open(&client, &b, 3).await?;
    let r = open(&client, &a, 4).await?;
    let old_head = annotation_publication::state(&c)
        .await?
        .manifests
        .unwrap()
        .head;
    let status = submit(&client, &a, &p, 1, &patch(Some("reviewed"), None)?).await?;
    tokio::time::timeout(Duration::from_secs(20), proxy.committed.notified()).await?;

    // The quorum committed Prepare for the frozen status update, while the
    // old publisher is still waiting for its reply. The score and import go
    // into the next generation on completely separate HTTP requests.
    let score = submit(&client, &b, &q, 1, &patch(None, Some(0.9))?).await?;
    let reimport = submit(&client, &a, &r, 1, &reimport()?).await?;
    let annotation = point(&client, &b).await?.context("acked turn missing")?;
    assert_eq!(annotation.status.as_deref(), Some("reviewed"));
    assert_eq!(annotation.score, Some(0.9));
    fixture::check(&service, "T", "s", 1, "reviewed", Some(0.9)).await?;

    c.client = direct;
    let state = annotation_publication::state(&c).await?;
    assert_eq!(state.manifests.unwrap().head, old_head);
    assert!(state.progress.prepared.is_some());
    let pending = state.progress.pending.context("missing captured plan")?;
    assert_eq!(
        pending.plan.sources[&10].records.last().unwrap().0,
        status.completion.index
    );
    assert!(score.completion.index > status.completion.index);
    assert!(reimport.completion.index > score.completion.index);
    let receipt = Receipt {
        old_head,
        status,
        score,
        reimport,
    };
    std::fs::write(root.join("receipt.json"), serde_json::to_vec(&receipt)?)?;
    std::fs::write(
        root.join("ready"),
        b"frozen Prepare reply held, later writes acknowledged",
    )?;
    std::future::pending::<Result<()>>().await
}

struct Child(std::process::Child);
impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_frozen_prepare_sigkill_preserves_independent_fields() -> Result<()> {
    tokio::time::timeout(Duration::from_secs(90), exercise_kill()).await?
}

async fn exercise_kill() -> Result<()> {
    let root = tempfile::tempdir()?;
    let log_path = root.path().join("child.log");
    let log = std::fs::File::create(&log_path)?;
    let mut child = Child(
        std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", ROLE, "--ignored", "--nocapture"])
            .env(ROOT, root.path())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()?,
    );
    while !root.path().join("ready").exists() {
        if let Some(exit) = child.0.try_wait()? {
            bail!(
                "child exited {exit}: {}",
                std::fs::read_to_string(&log_path)?
            );
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    child.0.kill()?;
    assert_eq!(child.0.wait()?.signal(), Some(9));
    let receipt = serde_json::from_slice(&std::fs::read(root.path().join("receipt.json"))?)?;
    recover(root.path(), receipt).await
}

async fn recover(root: &Path, receipt: Receipt) -> Result<()> {
    let c = network::Cluster::open_signed(root, annotation_publication::one_shard()).await?;
    let narrow = fixture::storage(root, "annotations.lance").await?;
    let body = fixture::storage(root, "body.lance").await?;
    let state = annotation_publication::state(&c).await?;
    assert_eq!(state.manifests.unwrap().head, receipt.old_head);
    assert!(state.progress.prepared.is_some());
    let (service, mut runtime) = fixture::owner(&c, &narrow, &body).await?;
    let read = service.clone();
    let before_suffix_publication = tokio::spawn(async move {
        fixture::check(&read, "T", "s", 1, "reviewed", Some(0.9)).await?;
        fixture::check(&read, "U", "s", 2, "pending", None).await
    });
    while !before_suffix_publication.is_finished() {
        runtime.apply_once_for_test().await?;
        tokio::task::yield_now().await;
    }
    before_suffix_publication.await??;
    assert!(service.observation().await.0.materialized < receipt.score.completion.index);

    let owner = Owner::new(&runtime, keys()?, options())?;
    let (stop, task) = annotation_runtime::run_owner(runtime);
    let server = Server::start(owner.router(), None).await?;
    let ingress = frontend(&c, &server.uri(), &narrow, &body, root).await?;
    let client = reqwest::Client::builder()
        .retry(reqwest::retry::never())
        .build()?;
    let p = open(&client, &ingress, 2).await?;
    let q = open(&client, &ingress, 3).await?;
    let r = open(&client, &ingress, 4).await?;
    for (lane, seq, bytes, original) in [
        (&p, 1, patch(Some("reviewed"), None)?, &receipt.status),
        (&q, 1, patch(None, Some(0.9))?, &receipt.score),
        (&r, 1, reimport()?, &receipt.reimport),
    ] {
        assert_eq!(
            &submit(&client, &ingress, lane, seq, &bytes).await?,
            original
        );
    }
    annotation_runtime::drained(&c, &service, receipt.reimport.completion.index).await?;
    assert_eq!(service.retained_body_frames(), (0, 0));
    fixture::check(&service, "T", "s", 1, "reviewed", Some(0.9)).await?;
    fixture::check(&service, "U", "s", 2, "pending", None).await?;
    let selected = annotation_publication::read(&c, &narrow, None).await?;
    assert_eq!(selected.count_rows(None).await?, 2);
    assert!(matches!(
        c.client
            .request_routed(Request::Fetch {
                group: 10,
                index: receipt.score.completion.index
            })
            .await?
            .reply,
        Reply::Record(None)
    ));
    ingress.shutdown().await?;
    owner.shutdown().await;
    server.shutdown().await?;
    stop.send(()).unwrap();
    task.await??;
    c.shutdown().await
}
