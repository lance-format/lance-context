//! A small internal unary gRPC service on the existing worker listener.
//! Authentication, protocol and process fencing are applied by WorkerGuard.

use std::marker::PhantomData;
use std::sync::Arc;

use prost::Message;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{http, BoxFuture, Context, Poll, Service};
use tonic::server::{NamedService, UnaryService};
use tonic::{Request, Response, Status};

use super::{ReservationReply, ReservationRequest, WorkerReservations};
use crate::pool::WorkerTransport;

const SERVICE: &str = "lance.context.query.WorkerReservations";
const METHOD: &str = "/lance.context.query.WorkerReservations/Update";
const MESSAGE_LIMIT: usize = 4096;

#[derive(Clone)]
pub(crate) struct ReservationServer(Arc<WorkerReservations>);

impl ReservationServer {
    pub fn new(reservations: Arc<WorkerReservations>) -> Self {
        Self(reservations)
    }
}

impl NamedService for ReservationServer {
    const NAME: &'static str = SERVICE;
}

impl<B> Service<http::Request<B>> for ReservationServer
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
                Ok(Status::unimplemented("unknown reservation method").into_http())
            });
        }
        let service = self.clone();
        Box::pin(async move {
            let mut grpc = tonic::server::Grpc::new(ProstCodec::<
                ReservationReply,
                ReservationRequest,
            >::default())
            .max_decoding_message_size(MESSAGE_LIMIT)
            .max_encoding_message_size(MESSAGE_LIMIT);
            Ok(grpc.unary(service, request).await)
        })
    }
}

impl UnaryService<ReservationRequest> for ReservationServer {
    type Response = ReservationReply;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<ReservationRequest>) -> Self::Future {
        let reservations = Arc::clone(&self.0);
        Box::pin(async move {
            reservations
                .request(request.into_inner())
                .await
                .map(Response::new)
        })
    }
}

pub(crate) async fn reservation_call(
    transport: WorkerTransport,
    request: ReservationRequest,
) -> Result<ReservationReply, Status> {
    let mut grpc = tonic::client::Grpc::new(transport)
        .max_decoding_message_size(MESSAGE_LIMIT)
        .max_encoding_message_size(MESSAGE_LIMIT);
    grpc.ready().await.map_err(|error| {
        Status::unavailable(format!("worker reservation connection failed: {error}"))
    })?;
    let response: Response<ReservationReply> = grpc
        .unary(
            Request::new(request),
            http::uri::PathAndQuery::from_static(METHOD),
            ProstCodec::<ReservationRequest, ReservationReply>::default(),
        )
        .await?;
    Ok(response.into_inner())
}

// The workspace already uses prost and tonic. This codec is the ordinary
// protobuf message encoding, keeping this narrow control service independent
// of DFD's generated/private protobuf bindings.
pub(crate) struct ProstCodec<E, D>(PhantomData<fn() -> (E, D)>);

impl<E, D> Default for ProstCodec<E, D> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<E, D> Codec for ProstCodec<E, D>
where
    E: Message + Send + 'static,
    D: Message + Default + Send + 'static,
{
    type Encode = E;
    type Decode = D;
    type Encoder = ProstCodec<E, D>;
    type Decoder = ProstCodec<E, D>;

    fn encoder(&mut self) -> Self::Encoder {
        Self::default()
    }

    fn decoder(&mut self) -> Self::Decoder {
        Self::default()
    }
}

impl<E: Message, D> Encoder for ProstCodec<E, D> {
    type Item = E;
    type Error = Status;

    fn encode(&mut self, item: E, buffer: &mut EncodeBuf<'_>) -> Result<(), Status> {
        item.encode(buffer)
            .map_err(|error| Status::internal(format!("invalid control message: {error}")))
    }
}

impl<E, D: Message + Default> Decoder for ProstCodec<E, D> {
    type Item = D;
    type Error = Status;

    fn decode(&mut self, buffer: &mut DecodeBuf<'_>) -> Result<Option<D>, Status> {
        D::decode(buffer)
            .map(Some)
            .map_err(|error| Status::invalid_argument(format!("invalid control message: {error}")))
    }
}
