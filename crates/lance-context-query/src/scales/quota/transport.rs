//! Byte charges share the worker listener's control connection and fences.

use std::sync::Arc;

use tonic::codegen::{http, BoxFuture, Context, Poll, Service};
use tonic::server::{NamedService, UnaryService};
use tonic::{Request, Response, Status};

use super::StorageBudgets;
use crate::pool::WorkerTransport;
use crate::worker_reservations::ProstCodec;

const SERVICE: &str = "lance.context.query.StorageBudgets";
const METHOD: &str = "/lance.context.query.StorageBudgets/Debit";
const MESSAGE_LIMIT: usize = 4096;

#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct StorageDebit {
    #[prost(string, tag = "1")]
    pub query: String,
    #[prost(string, tag = "2")]
    pub token: String,
    #[prost(uint64, tag = "3")]
    pub bytes: u64,
}

#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct StorageDebitReply {
    #[prost(uint64, tag = "1")]
    pub charged_bytes: u64,
}

#[derive(Clone)]
pub(crate) struct StorageBudgetServer(Arc<StorageBudgets>);

impl StorageBudgetServer {
    pub(crate) fn new(budgets: Arc<StorageBudgets>) -> Self {
        Self(budgets)
    }
}

impl NamedService for StorageBudgetServer {
    const NAME: &'static str = SERVICE;
}

impl<B> Service<http::Request<B>> for StorageBudgetServer
where
    B: http_body::Body + Send + 'static,
    B::Error: Into<tonic::codegen::StdError> + Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        if request.uri().path() != METHOD {
            return Box::pin(async {
                Ok(Status::unimplemented("unknown storage budget method").into_http())
            });
        }
        let service = self.clone();
        Box::pin(async move {
            let mut grpc =
                tonic::server::Grpc::new(ProstCodec::<StorageDebitReply, StorageDebit>::default())
                    .max_decoding_message_size(MESSAGE_LIMIT)
                    .max_encoding_message_size(MESSAGE_LIMIT);
            Ok(grpc.unary(service, request).await)
        })
    }
}

impl UnaryService<StorageDebit> for StorageBudgetServer {
    type Response = StorageDebitReply;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<StorageDebit>) -> Self::Future {
        let budgets = Arc::clone(&self.0);
        Box::pin(async move {
            budgets
                .debit(request.into_inner())
                .map(|charged_bytes| Response::new(StorageDebitReply { charged_bytes }))
        })
    }
}

pub(crate) async fn debit_call(
    transport: WorkerTransport,
    request: StorageDebit,
) -> Result<(), Status> {
    let mut grpc = tonic::client::Grpc::new(transport)
        .max_decoding_message_size(MESSAGE_LIMIT)
        .max_encoding_message_size(MESSAGE_LIMIT);
    grpc.ready().await.map_err(|error| {
        Status::unavailable(format!("storage budget connection failed: {error}"))
    })?;
    // No automatic retry: a lost response may have charged bytes already.
    let _: Response<StorageDebitReply> = grpc
        .unary(
            Request::new(request),
            http::uri::PathAndQuery::from_static(METHOD),
            ProstCodec::<StorageDebit, StorageDebitReply>::default(),
        )
        .await?;
    Ok(())
}
