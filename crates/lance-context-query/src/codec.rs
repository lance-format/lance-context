//! Physical extension codec for the query engine's custom plan nodes.
//!
//! The codec is registered on every node, coordinators and workers alike, at
//! the same position in DataFusion Distributed's codec list. Plans reference
//! data by URI and version only; each node opens datasets (and the
//! intermediate storage of staged execution) with its own storage
//! configuration.

use std::sync::Arc;

use arrow_schema::Schema;
use datafusion::common::{internal_err, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::Expr;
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
    ExchangeKind, MaterializeExec, MaterializedReadExec, ScalesRuntime, StageManifest,
    TaskOutputSpec, TaskVariantsExec,
};
use crate::source::{DatasetOpener, LanceScanExec, LanceScanSpec, ScanOptions, VersionRef};

/// Version of the encoded plan-node format. A node rejects any other version
/// explicitly instead of guessing at an incompatible encoding.
pub const PLAN_FORMAT_VERSION: u32 = 1;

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

/// Wire form of [`MaterializedReadExec`].
#[derive(Clone, PartialEq, Message)]
pub struct MaterializedReadProto {
    /// [`ExchangeKind`] as JSON.
    #[prost(string, tag = "1")]
    pub kind: String,
    #[prost(string, tag = "2")]
    pub storage_uri: String,
    /// The committed [`StageManifest`] it reads, as JSON.
    #[prost(string, tag = "3")]
    pub input: String,
    #[prost(message, optional, tag = "4")]
    pub schema: Option<protobuf::Schema>,
    #[prost(message, optional, tag = "5")]
    pub partitioning: Option<protobuf::Partitioning>,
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
                let spec: TaskOutputSpec = from_json(&materialize.spec, "MaterializeExec")?;
                Ok(Arc::new(MaterializeExec::encoded(
                    materialize.plan,
                    spec,
                    self.scales_runtime()?,
                )))
            }
            Some(query_plan_node_proto::Node::MaterializedRead(read)) => {
                if !inputs.is_empty() {
                    return internal_err!(
                        "MaterializedReadExec has no inputs, got {}",
                        inputs.len()
                    );
                }
                let kind: ExchangeKind = from_json(&read.kind, "MaterializedReadExec")?;
                let input: StageManifest = from_json(&read.input, "MaterializedReadExec")?;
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
                Ok(Arc::new(MaterializedReadExec::decoded(
                    kind,
                    read.storage_uri,
                    Arc::new(input),
                    Arc::new(schema),
                    partitioning,
                    self.scales_runtime()?,
                )))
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
                spec: to_json(materialize.spec())?,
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
