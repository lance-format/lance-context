//! Physical extension codec for the query engine's custom plan nodes.
//!
//! The codec is registered on every node, coordinators and workers alike, at
//! the same position in DataFusion Distributed's codec list. Plans reference
//! data by URI and version only; each node opens datasets (and the
//! intermediate storage of staged execution) with its own storage
//! configuration.

use std::sync::Arc;

use arrow_schema::Schema;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{internal_err, Result};
use datafusion::config::ConfigOptions;
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Expr;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::joins::{
    HashJoinExec, NestedLoopJoinExec, NestedLoopJoinExecBuilder,
};
use datafusion::physical_plan::projection::{ProjectionExec, ProjectionExpr};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_proto::bytes::Serializeable;
use datafusion_proto::physical_plan::from_proto::parse_protobuf_partitioning;
use datafusion_proto::physical_plan::to_proto::serialize_partitioning;
use datafusion_proto::physical_plan::{
    DefaultPhysicalExtensionCodec, DefaultPhysicalProtoConverter, PhysicalExtensionCodec,
    PhysicalPlanDecodeContext,
};
use datafusion_proto::protobuf;
use prost::Message;

use crate::error::{wire_error, ErrorCode, QueryError};
use crate::scales::{
    ExchangeKind, ManifestInput, MaterializeExec, MaterializedReadExec, ProducerRanges,
    ScalesRuntime, TaskGroups, TaskOutputSpec, TaskVariantsExec,
};
use crate::source::{DatasetOpener, LanceScanExec, LanceScanSpec, ScanOptions, VersionRef};

/// Version of the encoded plan-node format. A node rejects any other version
/// explicitly instead of guessing at an incompatible encoding. Version 2 adds
/// adaptive task groups and planned producer counts to staged readers; a
/// version-1 node would ignore them and read the wrong partitions.
pub const PLAN_FORMAT_VERSION: u32 = 2;

/// Envelope for every custom plan node of this engine.
#[derive(Clone, PartialEq, Message)]
pub struct QueryPlanNodeProto {
    #[prost(uint32, tag = "1")]
    pub format_version: u32,
    #[prost(oneof = "query_plan_node_proto::Node", tags = "2, 3, 4, 5")]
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
    }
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

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field};
    use datafusion::common::NullEquality;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::PhysicalExpr;
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::PartitionMode;
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::protobuf::PhysicalPlanNode;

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
}
