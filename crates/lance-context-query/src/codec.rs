//! Physical extension codec for the query engine's custom plan nodes.
//!
//! The codec is registered on every node, coordinators and workers alike, at
//! the same position in DataFusion Distributed's codec list. Plans reference
//! data by URI and version only; each node opens datasets (and the
//! intermediate storage of staged execution) with its own storage
//! configuration.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::config::ConfigOptions;
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Expr;
use datafusion::physical_expr::window::SlidingAggregateWindowExpr;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::joins::{
    HashJoinExec, NestedLoopJoinExec, NestedLoopJoinExecBuilder,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::windows::{
    BoundedWindowAggExec, PlainAggregateWindowExpr, WindowAggExec, WindowExpr,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::NetworkBoundaryExt;
use datafusion_proto::bytes::Serializeable;
use datafusion_proto::physical_plan::from_proto::{
    parse_physical_sort_exprs, parse_protobuf_partitioning,
};
use datafusion_proto::physical_plan::to_proto::{
    serialize_partitioning, serialize_physical_sort_exprs,
};
use datafusion_proto::physical_plan::{
    AsExecutionPlan, DefaultPhysicalExtensionCodec, DefaultPhysicalProtoConverter,
    PhysicalExtensionCodec, PhysicalPlanDecodeContext,
};
use datafusion_proto::protobuf;
use datafusion_proto::protobuf::PhysicalPlanNode;
use prost::Message;

use crate::error::{wire_error, ErrorCode, QueryError};
use crate::scales::{
    splitters_schema, CompactBatchesExec, ExchangeKind, ManifestInput, MaterializeExec,
    MaterializedReadExec, ProducerRanges, RangeRouteExec, ScalesRuntime, TaskGroups,
    TaskOutputSpec, TaskVariantsExec,
};
use crate::source::{DatasetOpener, LanceScanExec, LanceScanSpec, ScanOptions, VersionRef};

/// Version of the encoded plan-node format. A node rejects any other version
/// explicitly instead of guessing at an incompatible encoding. Version 2 adds
/// adaptive task groups and planned producer counts to staged readers; a
/// version-1 node would ignore them and read the wrong partitions. Version 3
/// adds range partitioning, which a version-2 node cannot decode, and
/// version 4 compacted batches, which a version-3 node cannot.
pub const PLAN_FORMAT_VERSION: u32 = 4;

/// Envelope for every custom plan node of this engine.
#[derive(Clone, PartialEq, Message)]
pub struct QueryPlanNodeProto {
    #[prost(uint32, tag = "1")]
    pub format_version: u32,
    #[prost(oneof = "query_plan_node_proto::Node", tags = "2, 3, 4, 5, 6, 7")]
    pub node: Option<query_plan_node_proto::Node>,
}

pub mod query_plan_node_proto {
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Node {
        #[prost(message, tag = "2")]
        LanceScan(super::LanceScanProto),
        #[prost(message, tag = "3")]
        Materialize(super::MaterializeProto),
        #[prost(message, tag = "4")]
        MaterializedRead(super::MaterializedReadProto),
        #[prost(message, tag = "5")]
        TaskVariants(super::TaskVariantsProto),
        #[prost(message, tag = "6")]
        RangeRoute(super::RangeRouteProto),
        #[prost(message, tag = "7")]
        CompactBatches(super::CompactBatchesProto),
    }
}

/// Wire form of [`CompactBatchesExec`]: the rows of a batch.
#[derive(Clone, PartialEq, Message)]
pub struct CompactBatchesProto {
    #[prost(uint64, tag = "1")]
    pub rows: u64,
}

/// Wire form of [`RangeRouteExec`]: the sort keys, the number of ranges, and
/// the split points as an Arrow IPC stream with one column per key (the row
/// format they are compared in is not stable across Arrow versions).
#[derive(Clone, PartialEq, Message)]
pub struct RangeRouteProto {
    #[prost(message, repeated, tag = "1")]
    pub keys: Vec<datafusion_proto::protobuf::PhysicalSortExprNode>,
    #[prost(uint32, tag = "2")]
    pub ranges: u32,
    #[prost(bytes = "vec", tag = "3")]
    pub splitters: Vec<u8>,
}

/// Wire form of [`TaskVariantsExec`]: its inputs are the original plan and
/// then the variants.
#[derive(Clone, PartialEq, Message)]
pub struct TaskVariantsProto {
    #[prost(uint32, tag = "1")]
    pub variants: u32,
}

/// Wire form of [`MaterializeExec`].
#[derive(Clone, PartialEq, Message)]
pub struct MaterializeProto {
    /// [`TaskOutputSpec`] as JSON.
    #[prost(string, tag = "1")]
    pub spec: String,
    /// The task's plan, encoded: decoded where the task runs.
    #[prost(bytes = "bytes", tag = "2")]
    pub plan: bytes::Bytes,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct MaterializeSpec {
    #[serde(flatten)]
    output: TaskOutputSpec,
    #[serde(default)]
    capture_metrics: bool,
}

/// Wire form of [`MaterializedReadExec`].
#[derive(Clone, PartialEq, Message)]
pub struct MaterializedReadProto {
    /// [`ExchangeKind`] as JSON.
    #[prost(string, tag = "1")]
    pub kind: String,
    #[prost(string, tag = "2")]
    pub storage_uri: String,
    /// The committed [`crate::scales::StageManifest`] it reads, as JSON.
    #[prost(string, tag = "3")]
    pub input: String,
    #[prost(message, optional, tag = "4")]
    pub schema: Option<protobuf::Schema>,
    #[prost(message, optional, tag = "5")]
    pub partitioning: Option<protobuf::Partitioning>,
    /// Adaptive task group boundaries ([`TaskGroups`]); empty when the
    /// consumer runs its planned tasks.
    #[prost(uint64, repeated, tag = "6")]
    pub task_groups: Vec<u64>,
    /// The producer stage's planned task count when it ran as fewer tasks;
    /// 0 when it ran its planned tasks.
    #[prost(uint64, tag = "7")]
    pub planned_input_tasks: u64,
    /// Executing tasks of each task group, when a group runs as several
    /// (a split skewed planned task); empty when every group runs as one.
    #[prost(uint64, repeated, tag = "8")]
    pub task_group_parts: Vec<u64>,
    /// Start and end of the producers each executing task reads, as pairs
    /// (`0, 0` for every producer), when split groups split this input;
    /// empty otherwise.
    #[prost(uint64, repeated, tag = "9")]
    pub producer_ranges: Vec<u64>,
}

/// Wire form of [`LanceScanSpec`].
#[derive(Clone, PartialEq, Message)]
pub struct LanceScanProto {
    #[prost(string, tag = "1")]
    pub table: String,
    #[prost(string, tag = "2")]
    pub uri: String,
    #[prost(uint64, tag = "3")]
    pub version: u64,
    #[prost(uint64, tag = "4")]
    pub manifest_timestamp_high: u64,
    #[prost(uint64, tag = "5")]
    pub manifest_timestamp_low: u64,
    #[prost(string, repeated, tag = "6")]
    pub columns: Vec<String>,
    /// DataFusion logical expression, encoded with `datafusion-proto`.
    #[prost(bytes = "vec", optional, tag = "7")]
    pub filter: Option<Vec<u8>>,
    #[prost(uint64, optional, tag = "8")]
    pub limit: Option<u64>,
    #[prost(message, repeated, tag = "9")]
    pub partitions: Vec<FragmentGroupProto>,
    #[prost(message, optional, tag = "10")]
    pub schema: Option<protobuf::Schema>,
    #[prost(uint64, optional, tag = "11")]
    pub batch_size: Option<u64>,
    #[prost(uint64, optional, tag = "12")]
    pub fragment_readahead: Option<u64>,
}

/// The fragments read by one output partition.
#[derive(Clone, PartialEq, Message)]
pub struct FragmentGroupProto {
    #[prost(uint64, repeated, tag = "1")]
    pub fragment_ids: Vec<u64>,
}

/// Encodes and decodes this engine's plan nodes.
#[derive(Debug, Clone)]
pub struct LanceQueryCodec {
    opener: Arc<dyn DatasetOpener>,
    scales: Option<Arc<ScalesRuntime>>,
}

impl LanceQueryCodec {
    /// `opener` opens datasets on the decoding node.
    pub fn new(opener: Arc<dyn DatasetOpener>) -> Self {
        Self {
            opener,
            scales: None,
        }
    }

    /// Decode staged-execution nodes to run with this node's `runtime`.
    pub fn with_scales(mut self, runtime: Arc<ScalesRuntime>) -> Self {
        self.scales = Some(runtime);
        self
    }

    pub(crate) fn storage_budgets(&self) -> Option<Arc<crate::scales::quota::StorageBudgets>> {
        self.scales.as_ref().map(|runtime| runtime.output_budgets())
    }

    fn scales_runtime(&self) -> Result<Arc<ScalesRuntime>> {
        // A pool misconfiguration, not the query's fault: the code travels
        // with the error to the query's owner.
        self.scales.clone().ok_or_else(|| {
            wire_error(QueryError::new(
                ErrorCode::Internal,
                "this member has no intermediate storage for staged (scales) execution; every \
                 pool member must configure the same intermediate storage",
            ))
        })
    }

    pub fn encode_scan(spec: &LanceScanSpec) -> Result<LanceScanProto> {
        let filter = match &spec.filter {
            Some(expr) => Some(expr.to_bytes()?.to_vec()),
            None => None,
        };
        let schema: protobuf::Schema = spec.schema.as_ref().try_into()?;
        let timestamp = spec.dataset.manifest_timestamp_nanos;
        Ok(LanceScanProto {
            table: spec.table.clone(),
            uri: spec.dataset.uri.clone(),
            version: spec.dataset.version,
            manifest_timestamp_high: (timestamp >> 64) as u64,
            manifest_timestamp_low: timestamp as u64,
            columns: spec.columns.clone(),
            filter,
            limit: spec.limit.map(|limit| limit as u64),
            partitions: spec
                .partitions
                .iter()
                .map(|ids| FragmentGroupProto {
                    fragment_ids: ids.clone(),
                })
                .collect(),
            schema: Some(schema),
            batch_size: spec.options.batch_size.map(|v| v as u64),
            fragment_readahead: spec.options.fragment_readahead.map(|v| v as u64),
        })
    }

    pub fn decode_scan(proto: LanceScanProto, ctx: &TaskContext) -> Result<LanceScanSpec> {
        let schema: Schema = proto
            .schema
            .as_ref()
            .ok_or_else(|| {
                DataFusionError::Internal("LanceScanProto is missing its schema".into())
            })?
            .try_into()?;
        let filter = match proto.filter {
            Some(bytes) => Some(Expr::from_bytes_with_ctx(&bytes, ctx)?),
            None => None,
        };
        if proto.partitions.is_empty() {
            return internal_err!("LanceScanProto for {} has no partitions", proto.table);
        }
        Ok(LanceScanSpec {
            table: proto.table,
            dataset: VersionRef {
                uri: proto.uri,
                version: proto.version,
                manifest_timestamp_nanos: ((proto.manifest_timestamp_high as u128) << 64)
                    | proto.manifest_timestamp_low as u128,
            },
            columns: proto.columns,
            filter,
            limit: proto.limit.map(|limit| limit as usize),
            partitions: proto
                .partitions
                .into_iter()
                .map(|group| group.fragment_ids)
                .collect(),
            schema: Arc::new(schema),
            options: ScanOptions {
                batch_size: proto.batch_size.map(|v| v as usize),
                fragment_readahead: proto.fragment_readahead.map(|v| v as usize),
            },
        })
    }
}

impl PhysicalExtensionCodec for LanceQueryCodec {
    fn try_decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        ctx: &TaskContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let envelope = QueryPlanNodeProto::decode(buf).map_err(|e| {
            DataFusionError::Internal(format!("cannot decode lance-context-query plan node: {e}"))
        })?;
        if envelope.format_version != PLAN_FORMAT_VERSION {
            return Err(DataFusionError::Plan(format!(
                "incompatible lance-context-query plan format {} (this node supports {})",
                envelope.format_version, PLAN_FORMAT_VERSION
            )));
        }
        match envelope.node {
            Some(query_plan_node_proto::Node::LanceScan(scan)) => {
                if !inputs.is_empty() {
                    return internal_err!("LanceScanExec has no inputs, got {}", inputs.len());
                }
                let spec = Self::decode_scan(scan, ctx)?;
                Ok(Arc::new(LanceScanExec::new(
                    spec,
                    Arc::clone(&self.opener),
                    None,
                )?))
            }
            Some(query_plan_node_proto::Node::Materialize(materialize)) => {
                if !inputs.is_empty() {
                    return internal_err!("MaterializeExec has no inputs, got {}", inputs.len());
                }
                let spec: MaterializeSpec = from_json(&materialize.spec, "MaterializeExec")?;
                Ok(Arc::new(
                    MaterializeExec::encoded(materialize.plan, spec.output, self.scales_runtime()?)
                        .with_metrics_capture(spec.capture_metrics),
                ))
            }
            Some(query_plan_node_proto::Node::MaterializedRead(read)) => {
                if !inputs.is_empty() {
                    return internal_err!(
                        "MaterializedReadExec has no inputs, got {}",
                        inputs.len()
                    );
                }
                let kind: ExchangeKind = from_json(&read.kind, "MaterializedReadExec")?;
                let input =
                    ManifestInput::decode(&read.input, ctx.memory_pool()).map_err(wire_error)?;
                let schema: Schema = read
                    .schema
                    .as_ref()
                    .ok_or_else(|| {
                        DataFusionError::Internal(
                            "MaterializedReadExec is missing its schema".into(),
                        )
                    })?
                    .try_into()?;
                let codec = DefaultPhysicalExtensionCodec {};
                let decode = PhysicalPlanDecodeContext::new(ctx, &codec);
                let partitioning = parse_protobuf_partitioning(
                    read.partitioning.as_ref(),
                    &decode,
                    &schema,
                    &DefaultPhysicalProtoConverter {},
                )?
                .ok_or_else(|| {
                    DataFusionError::Internal(
                        "MaterializedReadExec is missing its partitioning".into(),
                    )
                })?;
                let sizes = |values: &[u64], what: &str| {
                    values
                        .iter()
                        .map(|value| usize::try_from(*value))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| {
                            DataFusionError::Internal(format!(
                                "MaterializedReadExec {what} overflow"
                            ))
                        })
                };
                let task_groups = if read.task_groups.is_empty() {
                    None
                } else {
                    let boundaries = sizes(&read.task_groups, "task groups")?;
                    let parts = sizes(&read.task_group_parts, "task group parts")?;
                    Some(
                        if parts.is_empty() {
                            TaskGroups::new(boundaries)
                        } else {
                            TaskGroups::with_parts(boundaries, &parts)
                        }
                        .map_err(wire_error)?,
                    )
                };
                let producer_ranges = match (&task_groups, read.producer_ranges.is_empty()) {
                    (_, true) => None,
                    (None, false) => {
                        return Err(DataFusionError::Internal(
                            "MaterializedReadExec producer ranges without task groups".into(),
                        ));
                    }
                    (Some(groups), false) => {
                        let bounds = sizes(&read.producer_ranges, "producer ranges")?;
                        let (pairs, rest) = bounds.as_chunks::<2>();
                        if !rest.is_empty() {
                            return Err(DataFusionError::Internal(
                                "MaterializedReadExec producer ranges must be pairs".into(),
                            ));
                        }
                        // A range is never empty, so `0, 0` marks a task
                        // that reads every producer.
                        let ranges = pairs
                            .iter()
                            .map(|&[start, end]| (start, end) != (0, 0))
                            .zip(pairs)
                            .map(|(some, &[start, end])| some.then_some(start..end))
                            .collect();
                        Some(ProducerRanges::new(groups, ranges).map_err(wire_error)?)
                    }
                };
                let planned_input_tasks = match read.planned_input_tasks {
                    0 => None,
                    planned => Some(usize::try_from(planned).map_err(|_| {
                        DataFusionError::Internal(
                            "MaterializedReadExec planned input tasks overflow".into(),
                        )
                    })?),
                };
                Ok(Arc::new(
                    MaterializedReadExec::decoded_input(
                        kind,
                        read.storage_uri,
                        input,
                        Arc::new(schema),
                        partitioning,
                        self.scales_runtime()?,
                    )
                    .with_task_groups(task_groups)
                    .with_planned_input_tasks(planned_input_tasks)
                    .with_producer_ranges(producer_ranges),
                ))
            }
            Some(query_plan_node_proto::Node::TaskVariants(variants)) => {
                if inputs.len() != variants.variants as usize + 1 {
                    return internal_err!(
                        "TaskVariantsExec has {} variants and its original plan, got {} inputs",
                        variants.variants,
                        inputs.len()
                    );
                }
                Ok(Arc::new(TaskVariantsExec::try_new(
                    Arc::clone(&inputs[0]),
                    inputs[1..].to_vec(),
                )?))
            }
            Some(query_plan_node_proto::Node::RangeRoute(route)) => {
                let [input] = inputs else {
                    return internal_err!("RangeRouteExec has one input, got {}", inputs.len());
                };
                let codec = DefaultPhysicalExtensionCodec {};
                let decode = PhysicalPlanDecodeContext::new(ctx, &codec);
                let keys = parse_physical_sort_exprs(
                    &route.keys,
                    &decode,
                    &input.schema(),
                    &DefaultPhysicalProtoConverter {},
                )?;
                let splitters = decode_splitters(&route.splitters)?;
                Ok(Arc::new(RangeRouteExec::try_new(
                    Arc::clone(input),
                    keys,
                    splitters,
                    route.ranges as usize,
                )?))
            }
            Some(query_plan_node_proto::Node::CompactBatches(compact)) => {
                let [input] = inputs else {
                    return internal_err!("CompactBatchesExec has one input, got {}", inputs.len());
                };
                let rows = usize::try_from(compact.rows).map_err(|_| {
                    DataFusionError::Internal("CompactBatchesExec rows overflow".into())
                })?;
                Ok(Arc::new(CompactBatchesExec::try_new(
                    Arc::clone(input),
                    rows,
                )?))
            }
            None => internal_err!("lance-context-query plan node is empty"),
        }
    }

    fn try_encode(&self, node: Arc<dyn ExecutionPlan>, buf: &mut Vec<u8>) -> Result<()> {
        // Only write to `buf` for our own nodes: a composed codec reuses the
        // buffer when it falls through to the next codec.
        let node = if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
            query_plan_node_proto::Node::LanceScan(Self::encode_scan(scan.spec())?)
        } else if let Some(materialize) = node.downcast_ref::<MaterializeExec>() {
            query_plan_node_proto::Node::Materialize(MaterializeProto {
                spec: to_json(&MaterializeSpec {
                    output: materialize.spec().clone(),
                    capture_metrics: materialize.captures_metrics(),
                })?,
                plan: materialize.plan_bytes().clone(),
            })
        } else if let Some(variants) = node.downcast_ref::<TaskVariantsExec>() {
            query_plan_node_proto::Node::TaskVariants(TaskVariantsProto {
                variants: variants.variants().len() as u32,
            })
        } else if let Some(route) = node.downcast_ref::<RangeRouteExec>() {
            let codec = DefaultPhysicalExtensionCodec {};
            query_plan_node_proto::Node::RangeRoute(RangeRouteProto {
                keys: serialize_physical_sort_exprs(
                    route.keys().iter().cloned(),
                    &codec,
                    &DefaultPhysicalProtoConverter {},
                )?,
                ranges: route.ranges() as u32,
                splitters: encode_splitters(
                    &splitters_schema(route.keys(), &route.input().schema())?,
                    route.splitters(),
                )?,
            })
        } else if let Some(compact) = node.downcast_ref::<CompactBatchesExec>() {
            query_plan_node_proto::Node::CompactBatches(CompactBatchesProto {
                rows: compact.rows() as u64,
            })
        } else if let Some(read) = node.downcast_ref::<MaterializedReadExec>() {
            let codec = DefaultPhysicalExtensionCodec {};
            query_plan_node_proto::Node::MaterializedRead(MaterializedReadProto {
                kind: to_json(&read.kind())?,
                storage_uri: read.storage_uri().to_string(),
                input: to_json(read.input())?,
                schema: Some(read.schema().as_ref().try_into()?),
                partitioning: Some(serialize_partitioning(
                    read.properties().output_partitioning(),
                    &codec,
                    &DefaultPhysicalProtoConverter {},
                )?),
                task_groups: read
                    .task_groups()
                    .map(|groups| {
                        groups
                            .boundaries()
                            .iter()
                            .map(|boundary| *boundary as u64)
                            .collect()
                    })
                    .unwrap_or_default(),
                planned_input_tasks: read.planned_input_tasks().unwrap_or(0) as u64,
                task_group_parts: read
                    .task_groups()
                    .filter(|groups| groups.splits())
                    .map(|groups| groups.parts().map(|parts| parts as u64).collect())
                    .unwrap_or_default(),
                producer_ranges: read
                    .producer_ranges()
                    .map(|ranges| {
                        ranges
                            .ranges()
                            .iter()
                            .flat_map(|range| match range {
                                Some(range) => [range.start as u64, range.end as u64],
                                None => [0, 0],
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
            })
        } else {
            return Err(DataFusionError::NotImplemented(format!(
                "LanceQueryCodec does not encode {}",
                node.name()
            )));
        };
        let envelope = QueryPlanNodeProto {
            format_version: PLAN_FORMAT_VERSION,
            node: Some(node),
        };
        envelope.encode(buf).map_err(|e| {
            DataFusionError::Internal(format!("cannot encode a lance-context-query node: {e}"))
        })
    }
}

/// Split points as an Arrow IPC stream of one batch.
fn encode_splitters(schema: &SchemaRef, splitters: &[ArrayRef]) -> Result<Vec<u8>> {
    let batch = RecordBatch::try_new(Arc::clone(schema), splitters.to_vec())?;
    let mut bytes = Vec::new();
    let mut writer = StreamWriter::try_new(&mut bytes, schema)?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    Ok(bytes)
}

fn decode_splitters(bytes: &[u8]) -> Result<Vec<ArrayRef>> {
    let mut reader = StreamReader::try_new(bytes, None)?;
    match reader.next() {
        Some(batch) => Ok(batch?.columns().to_vec()),
        None => internal_err!("RangeRouteExec is missing its split points"),
    }
}

fn to_json<T: serde::Serialize>(value: &T) -> Result<String> {
    serde_json::to_string(value)
        .map_err(|error| DataFusionError::Internal(format!("cannot encode a plan node: {error}")))
}

fn from_json<T: serde::de::DeserializeOwned>(text: &str, node: &str) -> Result<T> {
    serde_json::from_str(text)
        .map_err(|error| DataFusionError::Internal(format!("cannot decode {node}: {error}")))
}

/// Moves the empty projection of each hash join and nested-loop join into a
/// projection of no columns above it, so that tasks run the join as planned.
///
/// A join projects no columns when only its row count is needed:
/// `SELECT count(*) FROM (SELECT a.id FROM a JOIN b ON a.k = b.k LIMIT 10)`.
/// DataFusion's plan encoding (`datafusion-proto` 54) writes a join's
/// projection as a list of column indices and reads an empty list back as no
/// projection, so a task decoding such a join would return every column of
/// its inputs, and the stage reading them, which expects none, would fail. A
/// projection of no columns encodes as it is. The rule runs after
/// DataFusion's own, which embed projections in joins.
#[derive(Debug, Default)]
pub struct EmptyJoinProjections;

impl PhysicalOptimizerRule for EmptyJoinProjections {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let empty = |projection: Option<&[usize]>| projection.is_some_and(<[usize]>::is_empty);
        plan.transform_up(|node| {
            let hash = node
                .downcast_ref::<HashJoinExec>()
                .filter(|join| empty(join.projection.as_deref()));
            let nested = node
                .downcast_ref::<NestedLoopJoinExec>()
                .filter(|join| empty(join.projection().as_deref()));
            let join: Arc<dyn ExecutionPlan> = match (hash, nested) {
                (Some(join), _) => join.builder().with_projection_ref(None).build_exec()?,
                (None, Some(join)) => Arc::new(
                    NestedLoopJoinExecBuilder::from(join)
                        .with_projection_ref(None)
                        .build()?,
                ),
                (None, None) => return Ok(Transformed::no(node)),
            };
            let nothing: Vec<ProjectionExpr> = Vec::new();
            Ok(Transformed::yes(
                Arc::new(ProjectionExec::try_new(nothing, join)?) as Arc<dyn ExecutionPlan>,
            ))
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "empty_join_projections"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// The name of a window aggregate with a FILTER clause in `plan`, if any.
///
/// DataFusion's plan encoding (`datafusion-proto` 54) has no field for the
/// FILTER clause of a window aggregate and decodes every window aggregate
/// without one, so a task running a decoded plan would aggregate every row
/// of each frame: `count(*) FILTER (WHERE v > 5) OVER (PARTITION BY k)`
/// would count all rows. DataFusion 54 offers no way to read the clause
/// back either, so it cannot be carried separately. Plans with such windows
/// are therefore never encoded: [`encode_plan`] refuses them, and
/// distributed planning refuses a window aggregate with FILTER in any stage
/// that its tasks run ([`task_window_filter`]).
pub fn window_filter(plan: &Arc<dyn ExecutionPlan>) -> Option<String> {
    let mut found = None;
    // The closure never fails.
    let _ = plan.apply(|node| {
        let windows = if let Some(window) = node.downcast_ref::<BoundedWindowAggExec>() {
            window.window_expr()
        } else if let Some(window) = node.downcast_ref::<WindowAggExec>() {
            window.window_expr()
        } else {
            return Ok(TreeNodeRecursion::Continue);
        };
        found = windows
            .iter()
            .find(|window| filters(window.as_ref()))
            .map(|window| window.name().to_string());
        Ok(match found {
            Some(_) => TreeNodeRecursion::Stop,
            None => TreeNodeRecursion::Continue,
        })
    });
    found
}

/// The name of a window aggregate with a FILTER clause in a stage of the
/// distributed `plan` that tasks run: in any stage below a network
/// boundary, which DataFusion Distributed and staged execution send to
/// their tasks encoded. The stage above every boundary runs on the owner as
/// planned, so its windows keep their filters.
pub fn task_window_filter(plan: &Arc<dyn ExecutionPlan>) -> Option<String> {
    let mut found = None;
    // The closure never fails.
    let _ = plan.apply(|node| {
        if !node.is_network_boundary() {
            return Ok(TreeNodeRecursion::Continue);
        }
        // The boundary's stage, and every stage below it.
        found = window_filter(node);
        Ok(match found {
            Some(_) => TreeNodeRecursion::Stop,
            None => TreeNodeRecursion::Jump,
        })
    });
    found
}

/// Whether `window` aggregates only the rows its FILTER clause selects.
///
/// DataFusion 54 keeps the clause of the two aggregate window expressions
/// behind a private trait, so it is read from their derived `Debug` form,
/// whose last field it is. A form that does not end in `filter: None }`
/// counts as a filter: should the form change, windows are refused rather
/// than computed without their filters. Other window expressions take no
/// FILTER clause (DataFusion rejects one when it plans the query).
fn filters(window: &dyn WindowExpr) -> bool {
    let any = window.as_any();
    (any.is::<PlainAggregateWindowExpr>() || any.is::<SlidingAggregateWindowExpr>())
        && !format!("{window:?}").ends_with("filter: None }")
}

/// `plan`, encoded with `codec` for a task to decode and run.
///
/// A plan with a window aggregate with FILTER is refused with
/// `unsupported_mode`: the encoding would drop the clause
/// ([`window_filter`]).
pub fn encode_plan(
    plan: Arc<dyn ExecutionPlan>,
    codec: &dyn PhysicalExtensionCodec,
) -> Result<PhysicalPlanNode> {
    if let Some(window) = window_filter(&plan) {
        return Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            format!(
                "the window aggregate {window} cannot run in a distributed task: DataFusion \
                 54's plan encoding drops the FILTER clause of a window aggregate; run the \
                 query in single or auto mode"
            ),
        )
        .into_datafusion());
    }
    PhysicalPlanNode::try_from_physical_plan(plan, codec)
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field};
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    use datafusion::common::NullEquality;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::PartitionMode;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_distributed::{DistributedExec, NetworkCoalesceExec};

    use super::*;

    fn keys(values: Vec<i32>) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(values))],
        )
        .unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// A plan after an encoding round trip.
    fn round_trip(plan: Arc<dyn ExecutionPlan>, ctx: &SessionContext) -> Arc<dyn ExecutionPlan> {
        let codec = DefaultPhysicalExtensionCodec {};
        let bytes = PhysicalPlanNode::try_from_physical_plan(plan, &codec)
            .unwrap()
            .encode_to_vec();
        PhysicalPlanNode::try_decode(&bytes)
            .unwrap()
            .try_into_physical_plan(&ctx.task_ctx(), &codec)
            .unwrap()
    }

    #[tokio::test]
    async fn joins_that_project_nothing_keep_projecting_nothing_once_encoded() {
        let ctx = SessionContext::new();
        let on = vec![(
            Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
            Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
        )];
        let hash = Arc::new(
            HashJoinExec::try_new(
                keys(vec![1, 2, 2]),
                keys(vec![2, 3]),
                on,
                None,
                &JoinType::Inner,
                Some(vec![]),
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNothing,
                false,
            )
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>;
        let nested = Arc::new(
            NestedLoopJoinExec::try_new(
                keys(vec![1, 2, 2]),
                keys(vec![2, 3]),
                None,
                &JoinType::Inner,
                Some(vec![]),
            )
            .unwrap(),
        ) as Arc<dyn ExecutionPlan>;
        for (join, rows) in [(hash, 2), (nested, 6)] {
            assert_eq!(join.schema().fields().len(), 0);
            // Encoded as it is, the join comes back with every column.
            assert_eq!(
                round_trip(Arc::clone(&join), &ctx).schema().fields().len(),
                2
            );
            let rewritten = EmptyJoinProjections
                .optimize(join, ctx.state().config_options())
                .unwrap();
            let decoded = round_trip(rewritten, &ctx);
            assert_eq!(decoded.schema().fields().len(), 0, "{decoded:?}");
            let batches = collect(decoded, ctx.task_ctx()).await.unwrap();
            let counted: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(counted, rows);
            assert!(batches.iter().all(|batch| batch.num_columns() == 0));
        }
    }

    #[tokio::test]
    async fn range_routes_keep_their_keys_and_split_points_once_encoded() {
        use datafusion::arrow::compute::SortOptions;
        use datafusion::physical_expr::PhysicalSortExpr;
        use datafusion::physical_plan::{collect_partitioned, displayable};

        use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

        let ctx = SessionContext::new();
        // Descending keys: the split points ascend in that order.
        let key = PhysicalSortExpr {
            expr: Arc::new(Column::new("k", 0)),
            options: SortOptions {
                descending: true,
                nulls_first: false,
            },
        };
        let splitters: Vec<ArrayRef> = vec![Arc::new(Int32Array::from(vec![70, 30]))];
        let route = Arc::new(
            RangeRouteExec::try_new(keys((0..100).collect()), vec![key], splitters, 3).unwrap(),
        ) as Arc<dyn ExecutionPlan>;
        let codec = LanceQueryCodec::new(Arc::new(LanceDatasetOpener::new(
            DatasetOpenerConfig::default(),
        )));
        // As staged execution encodes the plans of its tasks.
        let bytes = encode_plan(Arc::clone(&route), &codec)
            .unwrap()
            .encode_to_vec();
        let decoded = PhysicalPlanNode::try_decode(&bytes)
            .unwrap()
            .try_into_physical_plan(&ctx.task_ctx(), &codec)
            .unwrap();
        let shown =
            |plan: &Arc<dyn ExecutionPlan>| displayable(plan.as_ref()).indent(false).to_string();
        assert_eq!(shown(&decoded), shown(&route));
        let decoded_route = decoded.downcast_ref::<RangeRouteExec>().unwrap();
        assert_eq!(decoded_route.ranges(), 3);
        assert!(decoded_route.keys()[0].options.descending);
        assert!(!decoded_route.keys()[0].options.nulls_first);
        let points = decoded_route.splitters()[0]
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(points, &Int32Array::from(vec![70, 30]));
        // Range 0 takes 99..=70, range 1 69..=30 and range 2 29..=0.
        let ranges = collect_partitioned(decoded, ctx.task_ctx()).await.unwrap();
        let counts: Vec<usize> = ranges
            .iter()
            .map(|batches| batches.iter().map(RecordBatch::num_rows).sum())
            .collect();
        assert_eq!(counts, [30, 40, 30]);
    }

    /// Every row of `batches`, its cells joined by `|`.
    fn rendered(batches: &[RecordBatch]) -> Vec<String> {
        let options = FormatOptions::default().with_null("NULL");
        let mut rows = Vec::new();
        for batch in batches {
            let cells: Vec<ArrayFormatter> = batch
                .columns()
                .iter()
                .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
                .collect();
            for row in 0..batch.num_rows() {
                let row: Vec<String> = cells
                    .iter()
                    .map(|cell| cell.value(row).to_string())
                    .collect();
                rows.push(row.join("|"));
            }
        }
        rows
    }

    /// A session with table `t (k, v)`: `k` 1 has `v` 1, 6 and 7, `k` 2 has
    /// `v` 2 and 8.
    fn keyed_values() -> SessionContext {
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2])),
                Arc::new(Int32Array::from(vec![1, 6, 7, 2, 8])),
            ],
        )
        .unwrap();
        ctx.register_batch("t", batch).unwrap();
        ctx
    }

    async fn planned(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
        ctx.sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap()
    }

    const FILTERED: &str = "SELECT k, v, count(*) FILTER (WHERE v > 5) OVER (PARTITION BY k) AS c \
                            FROM t ORDER BY k, v";

    #[tokio::test]
    async fn datafusion_plan_encoding_drops_window_filters() {
        let ctx = keyed_values();
        let plan = planned(&ctx, FILTERED).await;
        let run = |plan| collect(plan, ctx.task_ctx());
        let rows = rendered(&run(Arc::clone(&plan)).await.unwrap());
        assert_eq!(rows, ["1|1|2", "1|6|2", "1|7|2", "2|2|1", "2|8|1"]);
        // Decoded, the window counts every row of its partition.
        let decoded = rendered(&run(round_trip(plan, &ctx)).await.unwrap());
        assert_eq!(decoded, ["1|1|3", "1|6|3", "1|7|3", "2|2|2", "2|8|2"]);
    }

    #[tokio::test]
    async fn plans_with_window_filters_are_never_encoded() {
        let ctx = keyed_values();
        let codec = DefaultPhysicalExtensionCodec {};
        // A cumulative and a sliding window aggregate with FILTER.
        let sliding = "SELECT k, v, sum(v) FILTER (WHERE v > 5) OVER (PARTITION BY k ORDER BY v \
                       ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS s FROM t";
        for (sql, window) in [
            (
                FILTERED,
                "count(Int64(1)) FILTER (WHERE t.v > Int64(5)) PARTITION BY [t.k] ROWS BETWEEN \
                 UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
            ),
            (
                sliding,
                "sum(t.v) FILTER (WHERE t.v > Int64(5)) PARTITION BY [t.k] ORDER BY [t.v ASC \
                 NULLS LAST] ROWS BETWEEN 1 PRECEDING AND CURRENT ROW",
            ),
        ] {
            let plan = planned(&ctx, sql).await;
            assert_eq!(window_filter(&plan).as_deref(), Some(window), "{sql}");
            let error = QueryError::from(encode_plan(plan, &codec).unwrap_err());
            let message = format!(
                "the window aggregate {window} cannot run in a distributed task: DataFusion \
                 54's plan encoding drops the FILTER clause of a window aggregate; run the \
                 query in single or auto mode"
            );
            assert_eq!(
                error,
                QueryError::new(ErrorCode::UnsupportedMode, message),
                "{sql}"
            );
        }
        // Without FILTER, the same window encodes and keeps its results.
        let plan = planned(
            &ctx,
            "SELECT k, v, count(*) OVER (PARTITION BY k) AS c FROM t ORDER BY k, v",
        )
        .await;
        assert_eq!(window_filter(&plan), None);
        let bytes = encode_plan(plan, &codec).unwrap().encode_to_vec();
        let decoded = PhysicalPlanNode::try_decode(&bytes)
            .unwrap()
            .try_into_physical_plan(&ctx.task_ctx(), &codec)
            .unwrap();
        let rows = rendered(&collect(decoded, ctx.task_ctx()).await.unwrap());
        assert_eq!(rows, ["1|1|3", "1|6|3", "1|7|3", "2|2|2", "2|8|2"]);
    }

    #[tokio::test]
    async fn only_windows_below_a_network_boundary_run_in_tasks() {
        let ctx = keyed_values();
        let plan = planned(&ctx, FILTERED).await;
        let window = window_filter(&plan);
        assert!(window.is_some());
        // A plan that is not distributed runs on the owner as planned.
        assert_eq!(task_window_filter(&plan), None);
        // Below a boundary, tasks run the window from an encoded plan.
        let boundary = NetworkCoalesceExec::try_new(Arc::clone(&plan), 1, 1).unwrap();
        let below: Arc<dyn ExecutionPlan> = Arc::new(DistributedExec::new(Arc::new(boundary)));
        assert_eq!(task_window_filter(&below), window);
        // Above the boundary that reads the table, the owner runs it.
        let above = plan
            .transform_up(|node| {
                if !node.children().is_empty() {
                    return Ok(Transformed::no(node));
                }
                let boundary: Arc<dyn ExecutionPlan> =
                    Arc::new(NetworkCoalesceExec::try_new(node, 1, 1)?);
                Ok(Transformed::yes(boundary))
            })
            .unwrap()
            .data;
        let mut boundaries = 0;
        above
            .apply(|node| {
                boundaries += usize::from(node.is_network_boundary());
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        assert_eq!(boundaries, 1);
        assert_eq!(window_filter(&above), window);
        assert_eq!(task_window_filter(&above), None);
    }

    #[tokio::test]
    async fn compacted_batches_keep_their_rows_once_encoded() {
        use datafusion::physical_plan::displayable;

        use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

        let ctx = SessionContext::new();
        let compact = Arc::new(CompactBatchesExec::try_new(keys((0..100).collect()), 30).unwrap())
            as Arc<dyn ExecutionPlan>;
        let codec = LanceQueryCodec::new(Arc::new(LanceDatasetOpener::new(
            DatasetOpenerConfig::default(),
        )));
        // As staged execution encodes the plans of its tasks.
        let bytes = encode_plan(Arc::clone(&compact), &codec)
            .unwrap()
            .encode_to_vec();
        let decoded = PhysicalPlanNode::try_decode(&bytes)
            .unwrap()
            .try_into_physical_plan(&ctx.task_ctx(), &codec)
            .unwrap();
        let shown =
            |plan: &Arc<dyn ExecutionPlan>| displayable(plan.as_ref()).indent(false).to_string();
        assert_eq!(shown(&decoded), shown(&compact));
        assert_eq!(
            decoded.downcast_ref::<CompactBatchesExec>().unwrap().rows(),
            30
        );
        let rows: Vec<usize> = collect(decoded, ctx.task_ctx())
            .await
            .unwrap()
            .iter()
            .map(RecordBatch::num_rows)
            .collect();
        assert_eq!(rows, [30, 30, 30, 10]);
    }

    /// A node refuses a plan node of another plan format, older or newer,
    /// instead of reading it as its own.
    #[test]
    fn plan_nodes_of_another_format_are_refused() {
        use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

        let ctx = SessionContext::new();
        let inputs = [keys((0..10).collect())];
        let compact = Arc::new(CompactBatchesExec::try_new(Arc::clone(&inputs[0]), 4).unwrap());
        let codec = LanceQueryCodec::new(Arc::new(LanceDatasetOpener::new(
            DatasetOpenerConfig::default(),
        )));
        let mut bytes = Vec::new();
        codec.try_encode(compact, &mut bytes).unwrap();
        let envelope = QueryPlanNodeProto::decode(bytes.as_slice()).unwrap();
        assert_eq!(envelope.format_version, PLAN_FORMAT_VERSION);
        let decoded = codec.try_decode(&bytes, &inputs, &ctx.task_ctx()).unwrap();
        assert_eq!(
            decoded.downcast_ref::<CompactBatchesExec>().unwrap().rows(),
            4
        );
        for version in [0, PLAN_FORMAT_VERSION - 1, PLAN_FORMAT_VERSION + 1] {
            let other = QueryPlanNodeProto {
                format_version: version,
                ..envelope.clone()
            };
            let err = codec
                .try_decode(&other.encode_to_vec(), &inputs, &ctx.task_ctx())
                .unwrap_err();
            assert!(
                matches!(&err, DataFusionError::Plan(message) if message
                == &format!(
                    "incompatible lance-context-query plan format {version} \
                     (this node supports {PLAN_FORMAT_VERSION})"
                )),
                "{version}: {err}"
            );
        }
    }
}
