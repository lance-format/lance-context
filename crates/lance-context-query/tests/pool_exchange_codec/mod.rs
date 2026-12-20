//! The codec of a streaming query's exchanges: its owner's
//! (`StreamingConfig::compression`, the server's `SQL_EXCHANGE_COMPRESSION`)
//! unless the request names another. Every codec returns the reference's
//! rows, the query reports the codec it used, and that codec is what its
//! exchanges send.

use super::*;
use common::Compare;
use lance_context_query::service::Compression;

/// The owners' codec in these tests. It is not the default, so a query that
/// reports it took it from its owner.
const OWNER: Compression = Compression::Zstd;

/// A partitioned join whose output, about 26,000 rows of integers and short
/// strings, crosses the network to the owner: enough repetitive bytes that
/// every codec sends fewer of them than uncompressed exchanges.
const COMPRESSIBLE: &str = "SELECT a.id, b.id, a.s FROM t a JOIN t b ON a.k = b.k";

/// A grouping over a partitioned join, merged in order on the owner. Its
/// messages are small, so a codec need not make them smaller.
const ORDERED: &str = "SELECT a.k, count(*), sum(b.id) FROM t a JOIN t b ON a.k = b.k \
                       GROUP BY a.k ORDER BY a.k";

fn options(intermediate: &std::path::Path) -> PoolOptions {
    PoolOptions {
        partition_joins: true,
        compression: Some(OWNER),
        scales: Some(scales_config(intermediate)),
        ..Default::default()
    }
}

/// `sql` as a streaming query asking for `requested`.
fn codec_request(sql: &str, requested: Option<Compression>) -> SubmitRequest {
    let mut submitted = request(sql, ExecutionMode::Streaming);
    submitted.query.exchange_compression = requested;
    submitted
}

/// Every codec, asked for by the request or taken from the owner, returns
/// the reference's rows from either owner and is the codec the query
/// reports. Uncompressed exchanges send more bytes than compressed ones, so
/// the request's codec reached the wire.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_exchange_codec_returns_the_reference_rows() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(options(intermediate.path())).await;
    for (index, (compare, sql)) in [
        (Compare::Multiset, COMPRESSIBLE),
        (Compare::Ordered, ORDERED),
    ]
    .into_iter()
    .enumerate()
    {
        let expected = reference(sql).await;
        let owner = &pool.nodes[index % pool.nodes.len()];
        let mut sent = Vec::new();
        for requested in [
            None,
            Some(Compression::Lz4),
            Some(Compression::Zstd),
            Some(Compression::None),
        ] {
            let context = format!("{requested:?} on {}: {sql}", owner.id);
            let (info, actual) = run_request(owner, codec_request(sql, requested))
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_ran_distributed(&info);
            let used = requested.unwrap_or(OWNER);
            assert_eq!(
                info.execution
                    .distribution
                    .as_ref()
                    .unwrap()
                    .exchange_compression,
                Some(used),
                "{context}"
            );
            common::assert_same_rows(compare, &actual, &expected, &context);
            sent.push((used, info.stats.shuffle_bytes.unwrap()));
            // What the exchanges' bodies were before compression: the same as
            // received without it, more with it when they shrink.
            let exchange = info.stats.exchange.as_ref().unwrap();
            if used == Compression::None {
                assert_eq!(
                    exchange.uncompressed_bytes, exchange.wire_bytes,
                    "{context}: {exchange:?}"
                );
            } else if sql == COMPRESSIBLE {
                assert!(
                    exchange.uncompressed_bytes > exchange.wire_bytes,
                    "{context}: {exchange:?}"
                );
            }
        }
        eprintln!("{sql}: bytes exchanged per codec: {sent:?}");
        if sql == COMPRESSIBLE {
            let uncompressed = sent
                .iter()
                .find(|(codec, _)| *codec == Compression::None)
                .unwrap()
                .1;
            for (codec, bytes) in &sent {
                if *codec != Compression::None {
                    assert!(
                        *bytes < uncompressed,
                        "{codec:?} sent {bytes} bytes, uncompressed {uncompressed}: {sent:?}"
                    );
                }
            }
        }
    }
}

/// The codec is part of the distribution a query reports over HTTP and of
/// its EXPLAIN routing. A staged query's exchanges are objects in the
/// intermediate storage, compressed as its `ScalesConfig` says, so it
/// reports no exchange codec and ignores the request's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queries_report_their_exchange_codec() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(options(intermediate.path())).await;
    for (body, reported) in [
        (
            json!({"sql": COMPRESSIBLE, "execution": "streaming"}),
            json!("zstd"),
        ),
        (
            json!({"sql": COMPRESSIBLE, "execution": "streaming", "exchange_compression": "none"}),
            json!("none"),
        ),
        (
            json!({"sql": COMPRESSIBLE, "execution": "scales", "exchange_compression": "lz4"}),
            Value::Null,
        ),
    ] {
        let response = pool
            .client
            .post(pool.url("node-0", "/api/v1/sql"))
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED, "{body}");
        let submitted: Value = response.json().await.unwrap();
        let distribution = &submitted["execution"]["distribution"];
        assert_eq!(distribution["distributed"], true, "{body}: {submitted}");
        assert_eq!(
            distribution["exchange_compression"], reported,
            "{body}: {submitted}"
        );
        let (status, _, results) = pool
            .get("node-0", submitted["results_url"].as_str().unwrap())
            .await;
        assert_eq!(status, StatusCode::OK, "{body}: {results}");
    }
    wait_until_removed(intermediate.path()).await;

    let explain = format!("EXPLAIN {ORDERED}");
    for (mode, requested, named) in [
        (ExecutionMode::Streaming, None, Some("zstd exchanges")),
        (
            ExecutionMode::Streaming,
            Some(Compression::Lz4),
            Some("lz4 exchanges"),
        ),
        (
            ExecutionMode::Streaming,
            Some(Compression::None),
            Some("uncompressed exchanges"),
        ),
        (ExecutionMode::Scales, Some(Compression::Zstd), None),
    ] {
        let context = format!("{mode:?} asking for {requested:?}");
        let mut submitted = codec_request(&explain, requested);
        submitted.execution = mode;
        let (info, batches) = run_request(&pool.nodes[1], submitted)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        let distribution = info.execution.distribution.as_ref().unwrap();
        assert!(distribution.distributed, "{context}: {distribution:?}");
        let rows = explain_rows(&batches);
        let routing = plan_of(&rows, "routing").unwrap();
        match named {
            Some(named) => {
                assert!(
                    routing.contains(&format!("; {named}; 2 ready members")),
                    "{context}: {routing}"
                );
                assert_eq!(
                    distribution.exchange_compression,
                    Some(requested.unwrap_or(OWNER)),
                    "{context}"
                );
            }
            None => {
                assert!(!routing.contains("exchanges;"), "{context}: {routing}");
                assert_eq!(distribution.exchange_compression, None, "{context}");
            }
        }
    }
}
