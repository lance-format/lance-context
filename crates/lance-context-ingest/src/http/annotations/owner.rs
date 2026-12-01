use super::*;
use crate::materializer::observation::Phase;

#[derive(Clone)]
pub struct Owner {
    service: Service,
    authority: p::Authority,
    recovery_cut: u64,
    gate: Gateway,
    reply_limit: usize,
}
impl Owner {
    /// Bind HTTP to this runtime's actual service and fenced publisher identity.
    /// Successful annotation writes in this epoch must await this runtime's
    /// applier, through these routes or its shared Service handle.
    pub fn new(runtime: &Runtime, keys: ReceiptKeys, options: Options) -> Result<Self> {
        let (service, authority, recovery_cut) = runtime.http_binding();
        let ingress = service.ingress().clone();
        let reply_limit = reply_limit(&ingress)?;
        let gate = Gateway::new(
            BTreeMap::from([(ingress.scope.contract.qualified_table.clone(), ingress)]),
            keys,
            options,
        )?;
        Ok(Self {
            service,
            authority,
            recovery_cut,
            gate,
            reply_limit,
        })
    }
    pub fn router(&self) -> Router {
        Router::new()
            .route("/api/v1/health", get(health))
            .route("/api/v1/annotations/{table}/producer", post(open))
            .route(
                "/api/v1/annotations/{table}/replace-producer",
                post(replace),
            )
            .route("/api/v1/annotations/{table}/update", post(update))
            .route("/api/v1/annotations/{table}/applied", post(applied))
            .route("/api/v1/annotations/{table}/read", post(read))
            .route("/api/v1/annotations/{table}/read-body", post(read_body))
            .route(
                "/api/v1/annotations/{table}/selected-body",
                post(selected_body),
            )
            .route(
                "/api/v1/annotations/{table}/filter-status",
                post(filter_status),
            )
            .route("/api/v1/annotations/{table}/close", post(close))
            .with_state(self.clone())
    }
    pub fn observation(&self) -> Observation {
        self.gate.observation()
    }
    pub async fn shutdown(&self) {
        self.gate.shutdown().await;
    }

    #[cfg(all(test, feature = "service", feature = "http-client"))]
    pub(crate) async fn read_body_for_test(&self, request: Request) -> Response {
        self.clone()
            .dispatch(
                self.service
                    .ingress()
                    .scope
                    .contract
                    .qualified_table
                    .clone(),
                request,
                Operation::ReadBody,
            )
            .await
    }

    async fn dispatch(self, table: String, request: Request, operation: Operation) -> Response {
        let version = request.version();
        let guard = match self.gate.enter(matches!(operation, Operation::Update)) {
            Ok(guard) => guard,
            Err(error) => return early(error, request.version()),
        };
        // A cancelled body read may release its view immediately; writes keep
        // their existing detached completion/reconciliation behavior below.
        if matches!(operation, Operation::ReadBody) {
            return match self.process(&table, request, operation).await {
                Ok((response, reservation)) => hold_response(response, guard, reservation),
                Err(error) => early(error, version),
            };
        }
        match tokio::spawn(async move {
            let (response, reservation) = self.process(&table, request, operation).await?;
            Ok::<_, Failure>(hold_response(response, guard, reservation))
        })
        .await
        {
            Ok(Ok(response)) => response,
            Ok(Err(error)) => early(error, version),
            Err(_) => Failure::unavailable("annotation_handler_failed", "unknown").into_response(),
        }
    }

    async fn process(
        &self,
        table: &str,
        request: Request,
        operation: Operation,
    ) -> HttpResult<(Response, Option<MergeReservation>)> {
        let ingress = self.service.ingress();
        if table != ingress.scope.contract.qualified_table {
            return Err(Failure {
                status: StatusCode::NOT_FOUND,
                code: "unknown_table",
                outcome: "not_submitted",
            });
        }
        let check_apply_capacity = |commit_ack: bool| -> HttpResult<()> {
            // Commit-ack requests are bounded by WAL capacity rather than the
            // owner's Applied window.
            if !commit_ack && self.service.apply_backpressure().is_some() {
                return Err(Failure::unavailable(
                    "annotation_apply_capacity",
                    "not_submitted",
                ));
            }
            Ok(())
        };
        let update = if matches!(operation, Operation::Update) {
            let (producer, sequence) = producer(ingress, &self.gate.0.keys, &request)?;
            let commit_ack = match request.headers().get_all(ACK_MODE).iter().count() {
                0 => false,
                1 if request.headers()[ACK_MODE] == ACK_COMMIT => true,
                _ => return Err(Failure::bad("invalid_ack_mode")),
            };
            let length = body::length(
                &request,
                ingress.scope.contract.max_record_bytes as usize,
                ARROW_FILE,
            )?;
            // A local refusal does not consume the body or propose to the
            // WAL, so it needs no owner quorum read.
            check_apply_capacity(commit_ack)?;
            Some((producer, sequence, commit_ack, length))
        } else {
            None
        };
        if operation.is_write() {
            self.service
                .check_owner(&self.authority)
                .await
                .map_err(|_| {
                    Failure::unavailable("annotation_owner_unavailable", "not_submitted")
                })?;
        }
        let options = &self.gate.0.options;
        let mut reservation = None;
        let response = if let Some((producer, sequence, commit_ack, length)) = update {
            // Apply may have blocked while the owner check was in flight.
            check_apply_capacity(commit_ack)?;
            let upload = if request.version() == axum::http::Version::HTTP_2 {
                // A waiting stream can consume the connection receive window
                // and prevent admitted uploads from finishing and freeing memory.
                self.service
                    .try_reserve_upload(length)
                    .await
                    .map_err(|_| Failure::bad("invalid_upload_size"))?
                    .ok_or_else(|| self.gate.write_memory_refusal())?
            } else {
                tokio::time::timeout(
                    options.admission_timeout,
                    self.service.reserve_upload(length),
                )
                .await
                .map_err(|_| self.gate.write_memory_refusal())?
                .map_err(|_| Failure::bad("invalid_upload_size"))?
            };
            let payload_memory = ingress.client.payload_memory_pool();
            let backing = crate::payload_memory::reserve(payload_memory.as_deref(), length)
                .map_err(|error| {
                    if error.is::<lance_context_wal::replication::runtime::client::payload_memory::Unavailable>() {
                        self.gate.write_memory_refusal()
                    } else {
                        Failure {
                            status: StatusCode::INTERNAL_SERVER_ERROR,
                            code: "upload_memory_admission_failed",
                            outcome: "not_submitted",
                        }
                    }
                })?;
            let (bytes, capacity) = self
                .service
                .phase_counters()
                .measure(
                    Phase::AnnotationUploadRead,
                    body::read_exact_admitted(request, length, options, backing),
                )
                .await?;
            let prepared = self
                .service
                .prepare_received(upload, bytes, capacity, &producer, sequence)
                .await
                .map_err(|_| Failure::bad("invalid_annotation_ipc"))?;
            let map_append = |error: anyhow::Error| match error.downcast_ref::<AppendFailure>() {
                Some(AppendFailure::DiskBudgetNotSubmitted) => {
                    Failure::unavailable("wal_disk_capacity", "not_submitted")
                }
                Some(AppendFailure::PendingCapacityNotSubmitted) => {
                    Failure::unavailable("request_capacity", "not_submitted")
                }
                // This is a committed WAL decision, not a local capacity
                // guess or an ambiguous transport failure. Exact retained
                // requests resolve before the WAL checks capacity.
                Some(AppendFailure::Capacity) => Failure::unavailable("wal_capacity", "rejected"),
                Some(AppendFailure::Sequence { .. } | AppendFailure::ProducerFenced) => Failure {
                    status: StatusCode::CONFLICT,
                    code: "producer_sequence_rejected",
                    outcome: "rejected",
                },
                _ => {
                    let meta = prepared.meta();
                    eprintln!(
                            "annotation mutation outcome unknown: table={} bucket={} producer={} sequence={}: {error:#}",
                            meta.stream, meta.bucket, meta.producer, meta.sequence
                        );
                    Failure::unavailable("annotation_outcome_unknown", "unknown")
                }
            };
            if commit_ack {
                let accepted = self
                    .service
                    .commit(&prepared, options.body_total_timeout)
                    .await
                    .map_err(map_append)?;
                drop(prepared);
                let receipt = self
                    .gate
                    .0
                    .keys
                    .encode(&accepted)
                    .map_err(|_| Failure::unavailable("receipt_unavailable", "unknown"))?;
                let reply = CommitReply {
                    receipt,
                    index: accepted.position().index,
                    meta: accepted.meta().clone(),
                };
                return self
                    .fenced(
                        operation,
                        (StatusCode::ACCEPTED, Json(reply)).into_response(),
                    )
                    .await
                    .map(|response| (response, None));
            }
            let completion = self
                .service
                .submit(&prepared, options.body_total_timeout)
                .await
                .map_err(map_append)?;
            let accepted = AcceptedAppend {
                scope: ingress.scope.clone(),
                position: Receipt {
                    cluster: ingress.scope.cluster,
                    layout: ingress.scope.layout,
                    group: ingress
                        .group(self.service.bucket())
                        .map_err(|_| Failure::bad("invalid_shard"))?,
                    index: completion.index,
                },
                meta: completion.meta.clone(),
                rows: prepared.rows(),
            };
            let receipt = self
                .gate
                .0
                .keys
                .encode(&accepted)
                .map_err(|_| Failure::unavailable("receipt_unavailable", "unknown"))?;
            let status = if matches!(completion.result, MutationResult::Applied) {
                StatusCode::OK
            } else {
                StatusCode::UNPROCESSABLE_ENTITY
            };
            (
                status,
                Json(MutationReply {
                    receipt,
                    completion,
                }),
            )
                .into_response()
        } else {
            let maximum = if matches!(
                operation,
                Operation::Read | Operation::ReadBody | Operation::FilterStatus
            ) {
                self.reply_limit
            } else {
                32 << 10
            };
            let bytes = body::read(request, maximum, "application/json", options).await?;
            match operation {
                Operation::ReadBody => {
                    let query: PointRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_body_read"))?;
                    body_read::read(
                        &self.service,
                        query,
                        self.recovery_cut,
                        options.body_total_timeout,
                    )
                    .await?
                }
                Operation::Open => {
                    let open: ProducerOpen =
                        serde_json::from_slice(&bytes).map_err(|_| Failure::bad("invalid_open"))?;
                    let producer = self
                        .service
                        .open_producer(open)
                        .await
                        .map_err(|_| Failure::unavailable("open_outcome_unknown", "unknown"))?;
                    Json(Opened {
                        producer: self.gate.0.keys.encode_producer(&producer).map_err(|_| {
                            Failure::unavailable("credential_unavailable", "unknown")
                        })?,
                        generation: producer.generation(),
                        scope: receipt::scope_hash(&ingress.scope)
                            .map_err(|_| Failure::bad("invalid_scope"))?,
                    })
                    .into_response()
                }
                Operation::Replace => {
                    let request: ReplaceProducerRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_replacement"))?;
                    let previous = ingress
                        .restore_producer(&self.gate.0.keys, &request.producer)
                        .map_err(|_| Failure::bad("invalid_producer"))?;
                    if previous.bucket() != self.service.bucket()
                        || request.operation.is_nil()
                        || request.operation == previous.open.operation
                        || previous.generation() == u64::MAX
                        || ingress.scope.contract.policy != WritePolicy::TurnIngestion
                    {
                        return Err(Failure::bad("invalid_replacement"));
                    }
                    let replaced = ingress
                        .replace_producer(&previous, request.operation)
                        .await
                        .map_err(|error| {
                            if error.is::<ProducerReplacementFenced>() {
                                Failure {
                                    status: StatusCode::CONFLICT,
                                    code: "producer_replacement_fenced",
                                    outcome: "rejected",
                                }
                            } else {
                                Failure::unavailable("replacement_outcome_unknown", "unknown")
                            }
                        })?;
                    let reply = match replaced {
                        ProducerReplacement::WaitingForRetirement { last } => {
                            // The closed tail retires only through a signed
                            // source closure; do not let batching delay it.
                            self.service.demand_retirement();
                            ReplaceProducerReply::WaitingForRetirement { last }
                        }
                        ProducerReplacement::Opened(next) => ReplaceProducerReply::Opened {
                            open: next.open.clone(),
                            credential: Opened {
                                producer: self.gate.0.keys.encode_producer(&next).map_err(
                                    |_| Failure::unavailable("credential_unavailable", "unknown"),
                                )?,
                                generation: next.generation(),
                                scope: receipt::scope_hash(&ingress.scope)
                                    .map_err(|_| Failure::bad("invalid_scope"))?,
                            },
                        },
                    };
                    Json(reply).into_response()
                }
                Operation::Applied => {
                    let query: AppliedRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_applied_request"))?;
                    if query.bucket != self.service.bucket() {
                        return Err(Failure::bad("foreign_applied_shard"));
                    }
                    let accepted = ingress
                        .restore_receipt(&self.gate.0.keys, &query.receipt)
                        .map_err(|_| Failure::bad("invalid_receipt"))?;
                    // Bounded per request; the caller simply waits again.
                    let completion = self
                        .service
                        .wait_applied(&accepted, options.body_total_timeout / 2)
                        .await
                        .map_err(|error| {
                            if error.is::<crate::annotations::PriorRejected>() {
                                Failure {
                                    status: StatusCode::CONFLICT,
                                    code: "prior_request_rejected",
                                    outcome: "rejected",
                                }
                            } else if error.is::<crate::annotations::ReceiptSuperseded>() {
                                Failure {
                                    status: StatusCode::CONFLICT,
                                    code: "receipt_superseded",
                                    outcome: "unknown",
                                }
                            } else {
                                Failure::unavailable("applied_pending", "unknown")
                            }
                        })?;
                    let status = if matches!(completion.result, MutationResult::Applied) {
                        StatusCode::OK
                    } else {
                        StatusCode::UNPROCESSABLE_ENTITY
                    };
                    (
                        status,
                        Json(MutationReply {
                            receipt: query.receipt,
                            completion,
                        }),
                    )
                        .into_response()
                }
                Operation::Read => {
                    let point: PointRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_point_read"))?;
                    let value = self
                        .service
                        .get_owned(&point.turn, self.recovery_cut, options.body_total_timeout)
                        .await
                        .map_err(|_| {
                            Failure::unavailable("annotation_read_unavailable", "not_submitted")
                        })?;
                    Json(value).into_response()
                }
                Operation::FilterStatus => {
                    let query: StatusRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_status_filter"))?;
                    self.service
                        .validate_status_filter(query.bucket, query.status.as_deref(), query.limit)
                        .map_err(|_| Failure::bad("invalid_status_filter"))?;
                    let (result, held) = self
                        .service
                        .filter_status_owned(
                            query.status,
                            query.limit,
                            self.reply_limit,
                            self.recovery_cut,
                            options.body_total_timeout,
                        )
                        .await
                        .map_err(|error| {
                            eprintln!("annotation status filter failed: {error:#}");
                            Failure::unavailable("status_filter_unavailable", "not_submitted")
                        })?
                        .ok_or_else(|| self.gate.status_memory_refusal())?;
                    reservation = Some(held);
                    Json(result).into_response()
                }
                Operation::SelectedBody => {
                    let query: SelectedBodyRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_selected_body_request"))?;
                    if query.bucket != self.service.bucket() {
                        return Err(Failure::bad("foreign_selected_body_shard"));
                    }
                    if self.service.is_single_body() {
                        let selected = self
                            .service
                            .selected_full_body(options.body_total_timeout)
                            .await
                            .map_err(|_| {
                                Failure::unavailable("selected_body_unavailable", "not_submitted")
                            })?;
                        Json(selected).into_response()
                    } else {
                        let selected = self
                            .service
                            .selected_body(options.body_total_timeout)
                            .await
                            .map_err(|_| {
                                Failure::unavailable("selected_body_unavailable", "not_submitted")
                            })?;
                        Json(selected).into_response()
                    }
                }
                Operation::Close => {
                    let close: CloseRequest = serde_json::from_slice(&bytes)
                        .map_err(|_| Failure::bad("invalid_close"))?;
                    let producer = ingress
                        .restore_producer(&self.gate.0.keys, &close.producer)
                        .map_err(|_| Failure::bad("invalid_producer"))?;
                    let accepted = close
                        .receipt
                        .as_ref()
                        .map(|r| ingress.restore_receipt(&self.gate.0.keys, r))
                        .transpose()
                        .map_err(|_| Failure::bad("invalid_receipt"))?;
                    ingress
                        .close_producer(&producer, accepted.as_ref())
                        .await
                        .map_err(|_| Failure::unavailable("close_outcome_unknown", "unknown"))?;
                    StatusCode::NO_CONTENT.into_response()
                }
                Operation::Update => unreachable!(),
            }
        };
        self.fenced(operation, response)
            .await
            .map(|response| (response, reservation))
    }

    async fn fenced(&self, operation: Operation, response: Response) -> HttpResult<Response> {
        // Writes were fenced before submission and their WAL commit validates
        // the owner epoch; a second quorum read per write only adds latency.
        if operation.is_write() {
            return Ok(response);
        }
        // Reads need one quorum fence after resolving their captured view. A
        // successor cannot restore this owner's epoch, so this rejects both
        // an already stale owner and a takeover during storage IO. Checking
        // before a read as well would add a redundant network round trip.
        // Writes retain the earlier check before any mutation is submitted.
        self.service
            .check_owner(&self.authority)
            .await
            .map_err(|_| {
                Failure::unavailable(
                    "annotation_owner_changed",
                    if operation.is_write() {
                        "unknown"
                    } else {
                        "not_submitted"
                    },
                )
            })?;
        Ok(response)
    }
}

async fn health(State(owner): State<Owner>) -> StatusCode {
    let Ok(_guard) = owner.gate.enter(false) else {
        return StatusCode::SERVICE_UNAVAILABLE;
    };
    if owner.service.check_owner(&owner.authority).await.is_ok() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn open(State(owner): State<Owner>, Path(table): Path<String>, request: Request) -> Response {
    owner.dispatch(table, request, Operation::Open).await
}
async fn replace(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner.dispatch(table, request, Operation::Replace).await
}
async fn update(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner.dispatch(table, request, Operation::Update).await
}
async fn applied(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner.dispatch(table, request, Operation::Applied).await
}
async fn read(State(owner): State<Owner>, Path(table): Path<String>, request: Request) -> Response {
    owner.dispatch(table, request, Operation::Read).await
}
async fn read_body(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner.dispatch(table, request, Operation::ReadBody).await
}
async fn close(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner.dispatch(table, request, Operation::Close).await
}

async fn selected_body(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner
        .dispatch(table, request, Operation::SelectedBody)
        .await
}

async fn filter_status(
    State(owner): State<Owner>,
    Path(table): Path<String>,
    request: Request,
) -> Response {
    owner
        .dispatch(table, request, Operation::FilterStatus)
        .await
}
