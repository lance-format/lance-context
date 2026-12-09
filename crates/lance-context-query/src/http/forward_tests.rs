//! Forwarded control requests (status, cancel, history) must never wait
//! behind a forwarded result body, which stays open for as long as its reader
//! takes. These tests check the structure that ensures it, from the
//! connections an owner sees: no two result requests share a connection, and
//! no connection serves both control and result requests. They cannot provoke
//! the HTTP/1 client race that put a request behind a stream
//! (hyperium/hyper#4207), which is rare and depends on thread timing.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::connect_info::{ConnectInfo, Connected};
use axum::serve::IncomingStream;
use futures::StreamExt;
use tokio::net::TcpListener;

use super::*;

/// Bound on each forwarded request and body: far above a loopback round trip,
/// far below a wait behind a stream that never ends.
const STEP: Duration = Duration::from_secs(10);

const STATUS: &str = r#"{"state":"running"}"#;

/// The connection a request arrived on, numbered as the owner accepts them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Connection(u64);

impl Connected<IncomingStream<'_, TcpListener>> for Connection {
    fn connect_info(_: IncomingStream<'_, TcpListener>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// The path and connection of every request an owner served.
type Served = Arc<Mutex<Vec<(String, Connection)>>>;

/// A stand-in for a query's owner: `/stream` sends one line and stays open,
/// `/result` sends a body in two parts, anything else a short status.
async fn owner() -> (Url, Served) {
    async fn serve(
        State(served): State<Served>,
        ConnectInfo(connection): ConnectInfo<Connection>,
        uri: axum::http::Uri,
    ) -> Response {
        let path = uri.path().to_string();
        served.lock().unwrap().push((path.clone(), connection));
        match path.as_str() {
            "/stream" => Body::from_stream(
                futures::stream::once(async {
                    Ok::<_, Infallible>(Bytes::from_static(b"{\"schema\":{}}\n"))
                })
                .chain(futures::stream::pending()),
            )
            .into_response(),
            "/result" => Body::from_stream(futures::stream::iter(["[1,", "2]"]).then(
                |part| async move {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    Ok::<_, Infallible>(Bytes::from_static(part.as_bytes()))
                },
            ))
            .into_response(),
            _ => STATUS.into_response(),
        }
    }
    let served = Served::default();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
    let app = Router::new()
        .fallback(serve)
        .with_state(Arc::clone(&served));
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<Connection>(),
        )
        .await
        .unwrap();
    });
    (url, served)
}

/// Forward `GET path` to `owner`: a control request when `bounded`, else a
/// result request.
async fn forward(forwarder: &Forwarder, owner: &Url, path: &str, bounded: bool) -> Response {
    tokio::time::timeout(
        STEP,
        forwarder.forward("owner", owner, Method::GET, path, bounded),
    )
    .await
    .unwrap_or_else(|_| panic!("forwarding {path} took over {STEP:?}"))
    .unwrap()
}

async fn read_all(response: Response) -> Bytes {
    tokio::time::timeout(STEP, axum::body::to_bytes(response.into_body(), usize::MAX))
        .await
        .unwrap_or_else(|_| panic!("a forwarded body took over {STEP:?}"))
        .unwrap()
}

/// The connections that served `path`, in order.
fn connections(served: &Served, path: &str) -> Vec<Connection> {
    let served = served.lock().unwrap();
    served
        .iter()
        .filter(|(served_path, _)| served_path == path)
        .map(|(_, connection)| *connection)
        .collect()
}

/// A status request forwarded while every result stream forwarded so far is
/// open and unread finishes promptly, and no connection serves both a stream
/// and a status request. (With the forwarder's former single client, each
/// stream took the pooled connection of the status request before it.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn forwarded_status_requests_never_wait_behind_open_result_streams() {
    let (owner, served) = owner().await;
    let forwarder = Forwarder::new("forwarding");
    let mut streams = Vec::new();
    for _ in 0..100 {
        let response = forward(&forwarder, &owner, "/stream", false).await;
        let mut stream = response.into_body().into_data_stream();
        let mut line = Vec::new();
        while !line.ends_with(b"\n") {
            let part = tokio::time::timeout(STEP, stream.next())
                .await
                .unwrap_or_else(|_| panic!("a stream's first line took over {STEP:?}"))
                .expect("the stream stays open")
                .unwrap();
            line.extend_from_slice(&part);
        }
        assert_eq!(line, b"{\"schema\":{}}\n");
        // Left open and unread.
        streams.push(stream);
        let status = forward(&forwarder, &owner, "/status", true).await;
        assert_eq!(read_all(status).await, STATUS);
    }
    let streamed: HashSet<_> = connections(&served, "/stream").into_iter().collect();
    assert_eq!(
        streamed.len(),
        100,
        "each stream has a connection of its own"
    );
    let status = connections(&served, "/status");
    assert_eq!(status.len(), 100);
    assert!(
        status
            .iter()
            .all(|connection| !streamed.contains(connection)),
        "a connection served both a stream and a status request: streams {streamed:?}, \
         status requests {status:?}"
    );
}

/// Each result request is forwarded on a new connection, which no later
/// request uses, result or control. The pauses let a pooled connection return
/// to its pool, as the forwarder's single client once let a result's
/// connection return and serve the next request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn forwarded_results_each_use_a_connection_of_their_own() {
    let (owner, served) = owner().await;
    let forwarder = Forwarder::new("forwarding");
    for _ in 0..3 {
        let result = forward(&forwarder, &owner, "/result", false).await;
        assert_eq!(read_all(result).await, "[1,2]");
        tokio::time::sleep(Duration::from_millis(50)).await;
        let status = forward(&forwarder, &owner, "/status", true).await;
        assert_eq!(read_all(status).await, STATUS);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let results = connections(&served, "/result");
    let distinct: HashSet<_> = results.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        3,
        "result requests reused a connection: {results:?}"
    );
    let status = connections(&served, "/status");
    assert!(
        status
            .iter()
            .all(|connection| !distinct.contains(connection)),
        "a connection served both a result and a status request: results {results:?}, \
         status requests {status:?}"
    );
}
