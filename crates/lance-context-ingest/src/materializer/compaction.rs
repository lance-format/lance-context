//! Rewrite bounded small-file groups through the existing managed publication.
//! Old files remain available to captured snapshots; this does not run object GC.
use super::*;
use datafusion_common::DataFusionError;
use lance::dataset::{
    optimize::{CompactionMode, CompactionOptions, CompactionTask, RewriteResult, TaskData},
    transaction::{Operation, RewriteGroup, Transaction},
};
use lance::index::DatasetIndexExt;
use lance_file::version::ConcreteFileVersion;
use lance_table::format::{Fragment, IndexMetadata};
use prost::Message;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SmallFileCompaction {
    pub target_file_bytes: usize,
    pub min_fragments: usize,
    /// Rewrite each task's rows ordered by these top-level columns, e.g.
    /// `["session_id", "id"]`, so per-fragment and per-zone min/max ranges are
    /// narrow and a ZoneMap on the leading column can prune. Empty keeps source
    /// order (binary copy when possible). A sorted rewrite always re-encodes,
    /// sorts within the admitted workspace (spilling beyond it), and refuses
    /// tables whose covered indices need an address remap (e.g. BTree turn IDs).
    pub sort_by: Vec<String>,
}
impl Default for SmallFileCompaction {
    fn default() -> Self {
        Self {
            target_file_bytes: 128 << 20,
            min_fragments: 4,
            sort_by: Vec::new(),
        }
    }
}
impl SmallFileCompaction {
    pub(super) fn workspace(&self, record_bytes: usize) -> Result<usize> {
        // One task admits at most twice the target on disk. Also allow for
        // four late-materialization batches and decode/encoding workspace.
        // These are targets, not an allocator/RSS cap on Lance internals.
        self.target_file_bytes
            .checked_mul(6)
            .and_then(|bytes| {
                record_bytes
                    .checked_mul(12)
                    .and_then(|rows| bytes.checked_add(rows))
            })
            .context("compaction workspace overflow")
    }
    pub(super) fn validate(&self, record_bytes: usize, budget: usize) -> Result<()> {
        ensure!(
            (64 << 10..=1 << 30).contains(&self.target_file_bytes)
                && (2..=64).contains(&self.min_fragments),
            "invalid small-file compaction bounds"
        );
        ensure!(
            self.sort_by.len() <= 4
                && self.sort_by.iter().all(|c| !c.is_empty())
                && self.sort_by.iter().collect::<BTreeSet<_>>().len() == self.sort_by.len(),
            "invalid compaction sort key"
        );
        ensure!(
            self.workspace(record_bytes)? <= budget,
            "compaction workspace exceeds shared budget"
        );
        Ok(())
    }
    fn fragments(
        &self,
        dataset: &Dataset,
        indices: &[IndexMetadata],
        row_limit: Option<usize>,
    ) -> Option<Vec<Fragment>> {
        // Lance withdraws fragment-address coverage for these skipping indices.
        // Remapped and row-ID indices still need uniform coverage in each segment.
        let retained_indices: Vec<_> = indices
            .iter()
            .filter(|index| !lance_context_core::native_compaction::withdraws_coverage(index))
            .collect();
        let mut groups: BTreeMap<Vec<bool>, (Vec<Fragment>, usize, usize)> = BTreeMap::new();
        for fragment in dataset.manifest().fragments.iter() {
            // Managed ingest creates append-only, sized fragments. Unknown
            // sizes and deletion rewrites need separate planning policies.
            if fragment.deletion_file.is_some() || fragment.physical_rows.is_none_or(|n| n == 0) {
                continue;
            }
            let size = fragment.files.iter().try_fold(0usize, |n, file| {
                n.checked_add(usize::try_from(file.file_size_bytes.get()?.get()).ok()?)
            });
            let Some(size) = size.filter(|n| *n > 0 && *n < self.target_file_bytes / 2) else {
                continue;
            };
            let coverage = retained_indices
                .iter()
                .map(|index| {
                    index
                        .fragment_bitmap
                        .as_ref()
                        .unwrap()
                        .contains(fragment.id as u32)
                })
                .collect();
            let (selected, bytes, rows) = groups.entry(coverage).or_default();
            let count = fragment.physical_rows.unwrap();
            if size > self.target_file_bytes * 2 - *bytes {
                continue;
            }
            if row_limit.is_some_and(|limit| count > limit.saturating_sub(*rows)) {
                continue;
            }
            selected.push(fragment.clone());
            *bytes += size;
            *rows = rows.checked_add(count)?;
            if selected.len() == 64 {
                return Some(std::mem::take(selected));
            }
        }
        groups
            .into_values()
            .map(|(fragments, _, _)| fragments)
            .find(|fragments| fragments.len() >= self.min_fragments)
    }

    /// The sort key this dataset's rewrite can use: `sort_by` when the table
    /// has stable row IDs, holds every key column, has no blob columns, and no
    /// index needs an address remap (a sorted rewrite reorders rows). Shared
    /// options also reach narrow annotation tables; those keep source order.
    pub(crate) fn sort_for(&self, dataset: &Dataset, indices: &[IndexMetadata]) -> Vec<String> {
        let schema = dataset.schema();
        let usable = !self.sort_by.is_empty()
            && dataset.manifest().uses_stable_row_ids()
            && self.sort_by.iter().all(|c| schema.field(c).is_some())
            && !schema.fields_pre_order().any(|f| f.is_blob())
            && indices
                .iter()
                .all(|i| !lance_index::is_system_index(i) && !i.supports_eager_remap());
        if usable {
            self.sort_by.clone()
        } else {
            Vec::new()
        }
    }

    /// Native rewrite options for one admitted task of `rows` source rows.
    /// A sorted rewrite re-encodes, and its sort pool is part of the same
    /// admitted workspace: twice the target file size, spilling beyond it.
    pub(crate) fn native_options(
        &self,
        rows: usize,
        record_bytes: usize,
        single_row: bool,
        sort_by: Vec<String>,
    ) -> CompactionOptions {
        let sorted = !sort_by.is_empty();
        CompactionOptions {
            target_rows_per_fragment: rows,
            max_bytes_per_file: Some(self.target_file_bytes),
            num_threads: Some(1),
            batch_size: single_row.then_some(1),
            io_buffer_size: Some(record_bytes as u64),
            compaction_mode: Some(if sorted {
                CompactionMode::Reencode
            } else {
                CompactionMode::TryBinaryCopy
            }),
            binary_copy_read_batch_bytes: Some(record_bytes),
            sort_by,
            sort_memory_bytes: sorted.then_some(2 * self.target_file_bytes as u64),
            ..Default::default()
        }
    }
}

async fn supported_indices(dataset: &Dataset) -> Result<Arc<Vec<IndexMetadata>>> {
    let indices = dataset.load_indices().await?;
    ensure!(
        indices.is_empty() || dataset.manifest().uses_stable_row_ids(),
        "indexed compaction requires stable row IDs"
    );
    ensure!(
        indices.iter().all(|i| i.fragment_bitmap.is_some()),
        "compaction index coverage is unknown"
    );
    Ok(indices)
}

pub(crate) async fn read_compaction_base(publisher: &Publisher, version: u64) -> Result<Dataset> {
    if matches!(
        publisher.ingress.scope.contract.policy,
        WritePolicy::TurnAnnotations | WritePolicy::TurnIngestion
    ) {
        // Annotation bases contain the original turn schema plus narrow columns;
        // they do not have the immutable rollout ingress's exact Arrow schema.
        // This byte target belongs only to maintenance readers. The live read
        // view and the existing publication workspace reservation are unchanged.
        let mut read_params = lance::dataset::ReadParams::default();
        read_params
            .file_reader_options
            .get_or_insert_with(Default::default)
            .batch_size_bytes = Some(u64::from(publisher.ingress.scope.contract.max_record_bytes));
        Ok((*crate::annotations::checkpoint::load_with_read_params(
            &publisher.ingress,
            &publisher.storage,
            version,
            read_params,
        )
        .await?)
            .clone())
    } else {
        publisher.read_dataset(Some(version)).await
    }
}

pub(crate) async fn has_work(publisher: &Publisher, version: u64) -> Result<bool> {
    let Some(options) = &publisher.options.compaction else {
        return Ok(false);
    };
    let dataset = read_compaction_base(publisher, version).await?;
    let indices = supported_indices(&dataset).await?;
    Ok(options
        .fragments(
            &dataset,
            &indices,
            publisher
                .options
                .turn_id_index
                .as_ref()
                .map(|_| turn_id_index::MAX_BUILD_ROWS),
        )
        .is_some())
}

pub(crate) async fn has_work_on(dataset: &Dataset, options: &SmallFileCompaction) -> Result<bool> {
    let indices = supported_indices(dataset).await?;
    Ok(options.fragments(dataset, &indices, None).is_some())
}

pub(crate) async fn plan(publisher: &Publisher, view: &p::Table) -> Result<Option<p::Plan>> {
    let version = view.progress.minimum_read_version;
    if !has_work(publisher, version).await? {
        return Ok(None);
    }
    Ok(Some(p::Plan {
        transaction: Uuid::new_v4(),
        read_version: version,
        sources: BTreeMap::new(),
        next_group: publisher.maintenance_group()?,
    }))
}

pub(crate) async fn prepare_task(
    publisher: &Publisher,
    dataset: &Dataset,
    resume_existing_plan: bool,
) -> Result<Option<CompactionTask>> {
    let options = publisher
        .options
        .compaction
        .as_ref()
        .context("compaction options missing")?;
    let indices = supported_indices(dataset).await?;
    let index = publisher.options.turn_id_index.as_ref();
    let row_limit = index.map(|_| turn_id_index::MAX_BUILD_ROWS);
    let mut fragments = options.fragments(dataset, &indices, row_limit);
    // An already recorded plan may predate the skipping index's row limit.
    // Finish it under the original byte and fragment bounds. Reads still
    // scan any output fragment that the skipping index cannot cover.
    if fragments.is_none()
        && resume_existing_plan
        && index.is_some_and(|index| index.index_type != TurnIdIndexType::Btree)
    {
        fragments = options.fragments(dataset, &indices, None);
    }
    let Some(fragments) = fragments else {
        return Ok(None);
    };
    let rows = fragments
        .iter()
        .try_fold(0usize, |n, f| n.checked_add(f.physical_rows?))
        .context("compaction row count overflow")?;
    let record_bytes = publisher.ingress.scope.contract.max_record_bytes as usize;
    // V1, blob materialization and overlays may collect rows before byte-based
    // output splitting. Keep the prior row ceiling for those paths and for
    // non-annotation readers, which do not configure the byte target above.
    let mut single_row = !matches!(
        publisher.ingress.scope.contract.policy,
        WritePolicy::TurnAnnotations | WritePolicy::TurnIngestion
    ) || dataset.schema().fields_pre_order().any(|f| f.is_blob())
        || fragments.iter().any(|f| !f.overlays.is_empty());
    for file in fragments.iter().flat_map(|f| f.referenced_lance_files()) {
        single_row |= file.file_version()? == ConcreteFileVersion::V1;
    }
    let task = CompactionTask {
        task: TaskData { fragments },
        read_version: dataset.version_id(),
        options: options.native_options(
            rows,
            record_bytes,
            single_row,
            options.sort_for(dataset, &indices),
        ),
    };
    Ok(Some(task))
}

/// Retry an exhausted sorted rewrite without sorting the same captured inputs.
/// Both executions precede durable preparation, so only a completed rewrite
/// can be selected. Existing reclamation handles any files left unselected.
pub(crate) async fn execute_rewrite(
    mut task: CompactionTask,
    dataset: &Dataset,
) -> Result<RewriteResult> {
    let error = match task.execute(dataset).await {
        Ok(result) => return Ok(result),
        Err(error) => anyhow::Error::from(error),
    };
    if task.options.sort_by.is_empty()
        || !error.chain().any(|cause| {
            matches!(
                cause.downcast_ref::<DataFusionError>(),
                Some(DataFusionError::ResourcesExhausted(_))
            )
        })
    {
        return Err(error);
    }
    task.options.sort_by.clear();
    task.options.sort_memory_bytes = None;
    task.options.compaction_mode = Some(CompactionMode::TryBinaryCopy);
    task.execute(dataset)
        .await
        .context("compaction without sorting after sorted rewrite exhausted resources")
}

pub(super) async fn prepare(
    publisher: &Publisher,
    pending: &p::PendingPlan,
) -> Result<p::Descriptors> {
    let options = publisher
        .options
        .compaction
        .as_ref()
        .context("pending compaction needs configured limits")?;
    let dataset = read_compaction_base(publisher, pending.plan.read_version).await?;
    let task = prepare_task(publisher, &dataset, true)
        .await?
        .context("pending compaction has no eligible fragments under configured limits")?;
    let record_bytes = publisher.ingress.scope.contract.max_record_bytes as usize;
    let reservation = publisher
        .phases
        .measure(Phase::Admission, async {
            Ok::<_, anyhow::Error>(
                publisher
                    .budget
                    .reserve(options.workspace(record_bytes)?)
                    .await,
            )
        })
        .await?;
    let phases = publisher.phases.clone();
    let selection = crate::annotation_publication::Selection {
        table: publisher.authority.table,
        incarnation: publisher.ingress.scope.incarnation,
        pending: pending.clone(),
    };
    let storage = publisher.storage.clone();
    let maximum = publisher.ingress.client.max_descriptor_bytes();
    let annotations = matches!(
        publisher.ingress.scope.contract.policy,
        WritePolicy::TurnAnnotations | WritePolicy::TurnIngestion
    );
    // The detached task retains admission if the scheduling caller is dropped.
    // No prepared output is deleted on an error or an ambiguous later commit.
    tokio::spawn(async move {
        let _reservation = reservation;
        let mut result = phases
            .measure(
                Phase::BlobWrite,
                phases.measure(Phase::NativeCompaction, execute_rewrite(task, &dataset)),
            )
            .await?;
        // The catalog fixes the read and target versions and fences other
        // writers. Persist real IDs now, including unindexed native rewrites,
        // without a separate reservation commit.
        for (ordinal, fragment) in result.new_fragments.iter_mut().enumerate() {
            ensure!(
                fragment.id == 0,
                "native compaction assigned unexpected fragment IDs"
            );
            fragment.id = next_fragment_id(&dataset, ordinal)?;
        }
        validate_result(&dataset, &result).await?;
        // Address evidence is consumed by the native remapper. Do not encode
        // that potentially large bitmap as JSON only to discard the encoding.
        if result.row_addrs.is_some() {
            return if annotations {
                crate::annotation_publication::compaction::descriptors(
                    &dataset, result, &selection, &storage, maximum, &phases,
                )
                .await
            } else {
                native_descriptors(&dataset, result, &selection, &storage, maximum).await
            };
        }
        let bytes = serde_json::to_vec(&result)?;
        if annotations && bytes.len() as u64 > maximum {
            crate::annotation_publication::compaction::descriptors(
                &dataset, result, &selection, &storage, maximum, &phases,
            )
            .await
        } else {
            p::Descriptors::lance_compaction(Bytes::from(bytes))
        }
    })
    .await?
}

/// Keep the returned admission guard through native body selection and
/// descriptor persistence; returning the rewrite does not release its budget.
pub(crate) async fn prepare_body_dataset(
    dataset: Dataset,
    options: SmallFileCompaction,
    record_bytes: usize,
    budget: Arc<MergeMemoryBudget>,
    phases: Arc<PhaseCounters>,
) -> Result<(RewriteResult, MergeReservation)> {
    options.validate(record_bytes, budget.limit())?;
    let indices = supported_indices(&dataset).await?;
    let fragments = options
        .fragments(&dataset, &indices, None)
        .context("pending compaction has no eligible fragments under configured limits")?;
    let rows = fragments
        .iter()
        .try_fold(0usize, |n, f| n.checked_add(f.physical_rows?))
        .context("compaction row count overflow")?;
    let task = CompactionTask {
        task: TaskData { fragments },
        read_version: dataset.version_id(),
        options: options.native_options(
            rows,
            record_bytes,
            true,
            options.sort_for(&dataset, &indices),
        ),
    };
    let reservation = phases
        .measure(Phase::Admission, async {
            Ok::<_, anyhow::Error>(budget.reserve(options.workspace(record_bytes)?).await)
        })
        .await?;
    // The detached task retains admission if the scheduling caller is dropped.
    // No prepared output is deleted on an error or an ambiguous later commit.
    tokio::spawn(async move {
        let mut result = phases
            .measure(
                Phase::BlobWrite,
                phases.measure(Phase::NativeBodyCompaction, execute_rewrite(task, &dataset)),
            )
            .await?;
        // The catalog fixes the read and target versions and fences other
        // writers. Persist real IDs now so bitmap maintenance sees the same
        // IDs as the selected manifest, without a separate reservation commit.
        for (ordinal, fragment) in result.new_fragments.iter_mut().enumerate() {
            ensure!(
                fragment.id == 0,
                "native compaction assigned unexpected fragment IDs"
            );
            fragment.id = next_fragment_id(&dataset, ordinal)?;
        }
        validate_result(&dataset, &result).await?;
        Ok((result, reservation))
    })
    .await?
}

pub(crate) async fn validate_result(dataset: &Dataset, result: &RewriteResult) -> Result<()> {
    ensure!(
        result.read_version == dataset.version().version
            && result.original_fragments.len() >= 2
            && !result.new_fragments.is_empty()
            && result.new_fragments.len() < result.original_fragments.len(),
        "invalid or ineffective compaction result"
    );
    let indices = supported_indices(dataset).await?;
    if !indices.is_empty() {
        for (ordinal, fragment) in result.new_fragments.iter().enumerate() {
            ensure!(
                fragment.id == next_fragment_id(dataset, ordinal)?,
                "compaction fragment IDs differ from fixed snapshot"
            );
        }
        for index in indices
            .iter()
            .filter(|index| !lance_context_core::native_compaction::withdraws_coverage(index))
        {
            let bitmap = index.fragment_bitmap.as_ref().unwrap();
            let covered = bitmap.contains(result.original_fragments[0].id as u32);
            ensure!(
                result
                    .original_fragments
                    .iter()
                    .all(|f| bitmap.contains(f.id as u32) == covered),
                "compaction mixes index coverage"
            );
        }
    }
    let mut ids = BTreeSet::new();
    for fragment in &result.original_fragments {
        ensure!(
            ids.insert(fragment.id)
                && fragment.deletion_file.is_none()
                && dataset.manifest().fragments.iter().any(|f| f == fragment),
            "compaction source differs from fixed snapshot"
        );
    }
    let rows = |fragments: &[Fragment]| {
        fragments
            .iter()
            .try_fold(0usize, |n, f| n.checked_add(f.physical_rows?))
    };
    ensure!(
        rows(&result.original_fragments).is_some()
            && rows(&result.original_fragments) == rows(&result.new_fragments)
            && result
                .new_fragments
                .iter()
                .all(|f| f.deletion_file.is_none() && !f.files.is_empty()),
        "compaction changed row count"
    );
    Ok(())
}

pub(crate) fn next_fragment_id(dataset: &Dataset, ordinal: usize) -> Result<u64> {
    let base = dataset
        .manifest()
        .max_fragment_id
        .context("missing fragment high-water mark")?;
    let id = base
        .checked_add(1)
        .and_then(|id| id.checked_add(u32::try_from(ordinal).ok()?))
        .context("compaction fragment ID space exhausted")?;
    Ok(u64::from(id))
}

pub(super) async fn operation(
    dataset: &Dataset,
    descriptors: &p::Descriptors,
) -> Result<Operation> {
    ensure!(
        descriptors.format == 2,
        "unexpected compaction descriptor format"
    );
    let result: RewriteResult = serde_json::from_slice(&descriptors.bytes)?;
    validate_result(dataset, &result).await?;
    ensure!(
        result.row_addrs.is_none(),
        "legacy compaction descriptors cannot omit index remaps"
    );
    let operation = Operation::Rewrite {
        groups: vec![RewriteGroup {
            old_fragments: result.original_fragments,
            new_fragments: result.new_fragments,
        }],
        rewritten_indices: Vec::new(),
        frag_reuse_index: None,
    };
    lance_context_core::native_compaction::validate_index_remaps(dataset, &operation).await?;
    Ok(operation)
}

async fn native_descriptors(
    base: &Dataset,
    result: RewriteResult,
    selection: &crate::annotation_publication::Selection,
    storage: &Storage,
    maximum: u64,
) -> Result<p::Descriptors> {
    let mut transaction = Transaction::new_from_version(
        base.version_id(),
        lance_context_core::native_compaction::prepare_rewrite(
            base,
            result,
            crate::annotation_publication::metadata::MAX_NATIVE_BYTES,
        )
        .await?,
    );
    transaction.uuid = selection.pending.plan.transaction.to_string();
    validate_native_transaction(base, &transaction, &selection.pending).await?;
    crate::annotation_publication::persist_transaction(
        base,
        &transaction,
        selection,
        storage,
        maximum,
    )
    .await
}

/// Decode the exact persisted operation; never remap indexes during publication
/// or when reconciling its result after a lost response.
pub(super) async fn native_transaction(
    base: &Dataset,
    descriptors: &p::Descriptors,
    selection: &crate::annotation_publication::Selection,
    storage: &Storage,
) -> Result<Transaction> {
    descriptors.validate(p::MAX_DESCRIPTOR_BYTES as u64)?;
    let bytes = match descriptors.format {
        4 => descriptors.bytes.clone(),
        5 => {
            crate::annotation_publication::metadata::load(base, storage, selection, descriptors)
                .await?
        }
        _ => anyhow::bail!("not native compaction descriptors"),
    };
    ensure!(
        bytes.len() <= crate::annotation_publication::metadata::MAX_NATIVE_BYTES,
        "native compaction metadata too large"
    );
    let transaction = Transaction::try_from(lance_table::format::pb::Transaction::decode(bytes)?)?;
    validate_native_transaction(base, &transaction, &selection.pending).await?;
    Ok(transaction)
}

async fn validate_native_transaction(
    base: &Dataset,
    transaction: &Transaction,
    pending: &p::PendingPlan,
) -> Result<()> {
    ensure!(
        pending.plan.is_maintenance()
            && transaction.read_version == base.version_id()
            && transaction.read_version == pending.plan.read_version
            && transaction.uuid == pending.plan.transaction.to_string()
            && transaction.tag.is_none()
            && transaction.transaction_properties.is_none(),
        "foreign native compaction identity"
    );
    let Operation::Rewrite {
        groups,
        frag_reuse_index: None,
        ..
    } = &transaction.operation
    else {
        anyhow::bail!("native compaction is not a plain rewrite");
    };
    ensure!(
        groups.len() == 1,
        "native compaction requires one source group"
    );
    validate_result(
        base,
        &RewriteResult {
            metrics: Default::default(),
            read_version: transaction.read_version,
            original_fragments: groups[0].old_fragments.clone(),
            new_fragments: groups[0].new_fragments.clone(),
            row_addrs: None,
        },
    )
    .await?;
    lance_context_core::native_compaction::validate_index_remaps(base, &transaction.operation)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{RecordBatch, RecordBatchIterator, StringArray};
    use lance::dataset::WriteParams;
    use lance_index::{
        scalar::{BuiltinIndexType, ScalarIndexParams},
        IndexType,
    };

    #[tokio::test]
    async fn small_file_selection_crosses_skipping_index_segment_boundaries() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("turns.lance");
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as arrow_array::ArrayRef,
        )])?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            path.to_str().context("test path is not UTF-8")?,
            Some(WriteParams {
                max_rows_per_file: 1,
                max_rows_per_group: 1,
                enable_stable_row_ids: true,
                skip_auto_cleanup: true,
                ..Default::default()
            }),
        )
        .await?;
        let ids = dataset
            .fragments()
            .iter()
            .map(|f| f.id as u32)
            .collect::<Vec<_>>();
        assert_eq!(ids.len(), 4);
        for (name, kind, builtin, fragment_ids) in [
            (
                "id_bloom",
                IndexType::BloomFilter,
                BuiltinIndexType::BloomFilter,
                vec![ids[0], ids[1]],
            ),
            (
                "id_zonemap",
                IndexType::ZoneMap,
                BuiltinIndexType::ZoneMap,
                vec![ids[0], ids[2]],
            ),
        ] {
            let params = ScalarIndexParams::for_builtin(builtin);
            dataset
                .create_index_builder(&["id"], kind, &params)
                .name(name.into())
                .fragments(fragment_ids)
                .await?;
        }
        let options = SmallFileCompaction {
            target_file_bytes: 64 << 10,
            min_fragments: 4,
            ..Default::default()
        };
        let indices = supported_indices(&dataset).await?;
        assert_eq!(indices.len(), 2);
        assert!(indices
            .iter()
            .all(|index| index.fragment_bitmap.as_ref().unwrap().len() == 2));
        let picked = options
            .fragments(&dataset, &indices, None)
            .context("no eligible small files")?;
        assert_eq!(picked.iter().map(|f| f.id as u32).collect::<Vec<_>>(), ids);

        dataset
            .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
            .name("id_btree".into())
            .fragments(ids[..2].to_vec())
            .await?;
        let indices = supported_indices(&dataset).await?;
        assert!(options.fragments(&dataset, &indices, None).is_none());
        Ok(())
    }
}
