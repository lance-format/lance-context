//! Admit decoded manifest allocations before constructing worker input metadata.

use std::cell::RefCell;
use std::fmt;
use std::mem::size_of;
use std::ops::Deref;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

use super::{CommittedTask, PartitionIndex, PartitionObject, StageManifest};
use crate::error::{ErrorCode, QueryError};

#[derive(Debug)]
struct DecodedManifest {
    manifest: StageManifest,
    // Drop metadata before releasing its reservation.
    _memory: MemoryReservation,
}

#[derive(Debug)]
struct ConstructedManifest {
    manifest: StageManifest,
    _memory: super::metadata::Allocation,
}

#[derive(Clone, Debug)]
enum Owner {
    Existing(Arc<StageManifest>),
    Decoded(Arc<DecodedManifest>),
    Constructed(Arc<ConstructedManifest>),
}

/// A plan, queued selection and active reader share the same metadata owner.
/// Existing low-level callers retain their original explicit ownership contract.
#[derive(Clone, Debug)]
pub(crate) struct ManifestInput(Owner);

impl From<Arc<StageManifest>> for ManifestInput {
    fn from(value: Arc<StageManifest>) -> Self {
        Self(Owner::Existing(value))
    }
}

impl Deref for ManifestInput {
    type Target = StageManifest;

    fn deref(&self) -> &Self::Target {
        match &self.0 {
            Owner::Existing(manifest) => manifest,
            Owner::Decoded(owner) => &owner.manifest,
            Owner::Constructed(owner) => &owner.manifest,
        }
    }
}

fn exhausted(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::ResourcesExhausted, message)
}

impl ManifestInput {
    pub(super) fn constructed(
        manifest: StageManifest,
        memory: super::metadata::Allocation,
    ) -> Result<Self, QueryError> {
        let mut owner = ConstructedManifest {
            manifest,
            _memory: memory,
        };
        owner
            ._memory
            .grow(size_of::<ConstructedManifest>() + 2 * size_of::<usize>())?;
        Ok(Self(Owner::Constructed(Arc::new(owner))))
    }

    pub(crate) fn decode(text: &str, pool: &Arc<dyn MemoryPool>) -> Result<Self, QueryError> {
        // The slice deserializer reuses one scratch Vec for escaped strings.
        // Decoding cannot expand a string past its JSON input. Geometric
        // growth may briefly retain both old and new allocations, so admit
        // that overlap and the minimum capacity before parsing starts.
        let scratch_bytes = text
            .len()
            .checked_mul(3)
            .and_then(|bytes| bytes.checked_add(16))
            .ok_or_else(|| exhausted("manifest decode scratch size overflow"))?;
        let scratch = MemoryConsumer::new("ScalesManifestDecodeScratch").register(pool);
        scratch.try_grow(scratch_bytes).map_err(QueryError::from)?;
        let memory = DecodeMemory {
            reservation: MemoryConsumer::new("ScalesManifestMetadata").register(pool),
            error: RefCell::new(None),
        };
        // Arc's two reference counters accompany the fixed owner allocation.
        memory
            .reservation
            .try_grow(size_of::<DecodedManifest>() + 2 * size_of::<usize>())
            .map_err(QueryError::from)?;
        let mut parser = serde_json::Deserializer::from_str(text);
        let parsed = ManifestSeed(&memory)
            .deserialize(&mut parser)
            .and_then(|manifest| {
                parser.end()?;
                Ok(manifest)
            });
        let manifest = parsed.map_err(|error| {
            memory.error.borrow_mut().take().unwrap_or_else(|| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("cannot decode MaterializedReadExec manifest: {error}"),
                )
            })
        })?;
        drop(parser);
        drop(scratch);
        Ok(Self(Owner::Decoded(Arc::new(DecodedManifest {
            manifest,
            _memory: memory.reservation,
        }))))
    }
}

struct DecodeMemory {
    reservation: MemoryReservation,
    error: RefCell<Option<QueryError>>,
}

impl DecodeMemory {
    fn fail<E: de::Error>(&self, error: QueryError) -> E {
        *self.error.borrow_mut() = Some(error);
        E::custom("manifest metadata allocation refused")
    }

    fn grow<E: de::Error>(&self, bytes: usize) -> Result<(), E> {
        self.reservation
            .try_grow(bytes)
            .map_err(|error| self.fail::<E>(QueryError::from(error)))
    }

    fn string<E: de::Error>(&self, value: &str) -> Result<String, E> {
        self.grow::<E>(value.len())?;
        let mut owned = String::new();
        owned.try_reserve_exact(value.len()).map_err(|error| {
            self.fail::<E>(exhausted(format!(
                "cannot allocate a manifest string: {error}"
            )))
        })?;
        self.grow::<E>(owned.capacity() - value.len())?;
        owned.push_str(value);
        Ok(owned)
    }

    fn slot<T, E: de::Error>(&self, values: &mut Vec<T>) -> Result<(), E> {
        if values.len() < values.capacity() {
            return Ok(());
        }
        let old_capacity = values.capacity();
        let capacity = old_capacity
            .checked_mul(2)
            .map(|capacity| capacity.max(4))
            .ok_or_else(|| self.fail::<E>(exhausted("manifest vector capacity overflow")))?;
        let bytes = capacity
            .checked_mul(size_of::<T>())
            .ok_or_else(|| self.fail::<E>(exhausted("manifest vector memory size overflow")))?;
        // A reallocation may hold the old and new buffers simultaneously.
        // Keep the old charge until allocation succeeds and the old buffer is gone.
        self.grow::<E>(bytes)?;
        values
            .try_reserve_exact(capacity - values.len())
            .map_err(|error| {
                self.fail::<E>(exhausted(format!("cannot grow a manifest vector: {error}")))
            })?;
        let actual = values
            .capacity()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| self.fail::<E>(exhausted("allocated manifest vector size overflow")))?;
        self.grow::<E>(actual - bytes)?;
        self.reservation.shrink(old_capacity * size_of::<T>());
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct StringSeed<'a>(&'a DecodeMemory);

impl<'de> DeserializeSeed<'de> for StringSeed<'_> {
    type Value = String;

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for StringSeed<'_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a manifest string")
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<String, E> {
        self.0.string(value)
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<String, E> {
        self.0.string(value)
    }
}

struct VecSeed<'a, S> {
    memory: &'a DecodeMemory,
    element: S,
}

impl<'de, S: Copy + DeserializeSeed<'de>> DeserializeSeed<'de> for VecSeed<'_, S> {
    type Value = Vec<S::Value>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_seq(self)
    }
}

impl<'de, S: Copy + DeserializeSeed<'de>> Visitor<'de> for VecSeed<'_, S> {
    type Value = Vec<S::Value>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a manifest sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        let mut output = Vec::new();
        while let Some(value) = values.next_element_seed(self.element)? {
            self.memory.slot::<_, A::Error>(&mut output)?;
            output.push(value);
        }
        Ok(output)
    }
}

struct OptionSeed<S>(S);

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for OptionSeed<S> {
    type Value = Option<S::Value>;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_option(self)
    }
}

impl<'de, S: DeserializeSeed<'de>> Visitor<'de> for OptionSeed<S> {
    type Value = Option<S::Value>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an optional partition index")
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0.deserialize(deserializer).map(Some)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum Field {
    Query,
    Stage,
    Generation,
    Tasks,
    Task,
    Attempt,
    Worker,
    Partitions,
    Path,
    Bytes,
    Rows,
    Batches,
    Index,
    Sha256,
    DataBytes,
    Partition,
    #[serde(other)]
    Other,
}

fn required<T, E: de::Error>(value: Option<T>, field: &'static str) -> Result<T, E> {
    value.ok_or_else(|| E::missing_field(field))
}

// Match derived deserialization's required fields and duplicate-field errors,
// while allocating owned strings and vectors only through the admission seeds.
macro_rules! field {
    ($slot:ident, $name:literal, $value:expr) => {{
        if $slot.is_some() {
            return Err(de::Error::duplicate_field($name));
        }
        $slot = Some($value?);
    }};
}

#[derive(Clone, Copy)]
struct ManifestSeed<'a>(&'a DecodeMemory);

impl<'de> DeserializeSeed<'de> for ManifestSeed<'_> {
    type Value = StageManifest;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "StageManifest",
            &["query", "stage", "generation", "tasks"],
            self,
        )
    }
}

impl<'a> ManifestSeed<'a> {
    fn tasks(self) -> VecSeed<'a, TaskSeed<'a>> {
        VecSeed {
            memory: self.0,
            element: TaskSeed(self.0),
        }
    }
}

impl<'de> Visitor<'de> for ManifestSeed<'_> {
    type Value = StageManifest;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a stage manifest")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        Ok(StageManifest {
            query: required::<_, A::Error>(values.next_element_seed(StringSeed(self.0))?, "query")?,
            stage: required::<_, A::Error>(values.next_element()?, "stage")?,
            generation: values.next_element()?.unwrap_or_default(),
            tasks: required::<_, A::Error>(values.next_element_seed(self.tasks())?, "tasks")?,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        let (mut query, mut stage, mut generation, mut tasks) = (None, None, None, None);
        while let Some(key) = values.next_key::<Field>()? {
            match key {
                Field::Query => field!(query, "query", values.next_value_seed(StringSeed(self.0))),
                Field::Stage => field!(stage, "stage", values.next_value()),
                Field::Generation => field!(generation, "generation", values.next_value()),
                Field::Tasks => field!(tasks, "tasks", values.next_value_seed(self.tasks())),
                _ => {
                    values.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(StageManifest {
            query: required::<_, A::Error>(query, "query")?,
            stage: required::<_, A::Error>(stage, "stage")?,
            generation: generation.unwrap_or_default(),
            tasks: required::<_, A::Error>(tasks, "tasks")?,
        })
    }
}

#[derive(Clone, Copy)]
struct TaskSeed<'a>(&'a DecodeMemory);

impl<'a> TaskSeed<'a> {
    fn partitions(self) -> VecSeed<'a, PartitionSeed<'a>> {
        VecSeed {
            memory: self.0,
            element: PartitionSeed(self.0),
        }
    }
}

impl<'de> DeserializeSeed<'de> for TaskSeed<'_> {
    type Value = CommittedTask;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "CommittedTask",
            &["task", "attempt", "worker", "partitions"],
            self,
        )
    }
}

impl<'de> Visitor<'de> for TaskSeed<'_> {
    type Value = CommittedTask;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a committed task")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        Ok(CommittedTask {
            task: required::<_, A::Error>(values.next_element()?, "task")?,
            attempt: required::<_, A::Error>(values.next_element()?, "attempt")?,
            worker: required::<_, A::Error>(
                values.next_element_seed(StringSeed(self.0))?,
                "worker",
            )?,
            partitions: required::<_, A::Error>(
                values.next_element_seed(self.partitions())?,
                "partitions",
            )?,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        let (mut task, mut attempt, mut worker, mut partitions) = (None, None, None, None);
        while let Some(key) = values.next_key::<Field>()? {
            match key {
                Field::Task => field!(task, "task", values.next_value()),
                Field::Attempt => field!(attempt, "attempt", values.next_value()),
                Field::Worker => {
                    field!(worker, "worker", values.next_value_seed(StringSeed(self.0)))
                }
                Field::Partitions => field!(
                    partitions,
                    "partitions",
                    values.next_value_seed(self.partitions())
                ),
                _ => {
                    values.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(CommittedTask {
            task: required::<_, A::Error>(task, "task")?,
            attempt: required::<_, A::Error>(attempt, "attempt")?,
            worker: required::<_, A::Error>(worker, "worker")?,
            partitions: required::<_, A::Error>(partitions, "partitions")?,
        })
    }
}

#[derive(Clone, Copy)]
struct PartitionSeed<'a>(&'a DecodeMemory);

impl<'de> DeserializeSeed<'de> for PartitionSeed<'_> {
    type Value = PartitionObject;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "PartitionObject",
            &["path", "bytes", "rows", "batches", "index"],
            self,
        )
    }
}

impl<'de> Visitor<'de> for PartitionSeed<'_> {
    type Value = PartitionObject;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an output partition")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        Ok(PartitionObject {
            path: required::<_, A::Error>(values.next_element_seed(StringSeed(self.0))?, "path")?,
            bytes: required::<_, A::Error>(values.next_element()?, "bytes")?,
            rows: required::<_, A::Error>(values.next_element()?, "rows")?,
            batches: required::<_, A::Error>(values.next_element()?, "batches")?,
            index: values
                .next_element_seed(OptionSeed(IndexSeed(self.0)))?
                .flatten(),
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        let (mut path, mut bytes, mut rows, mut batches, mut index) =
            (None, None, None, None, None);
        while let Some(key) = values.next_key::<Field>()? {
            match key {
                Field::Path => field!(path, "path", values.next_value_seed(StringSeed(self.0))),
                Field::Bytes => field!(bytes, "bytes", values.next_value()),
                Field::Rows => field!(rows, "rows", values.next_value()),
                Field::Batches => field!(batches, "batches", values.next_value()),
                Field::Index => field!(
                    index,
                    "index",
                    values.next_value_seed(OptionSeed(IndexSeed(self.0)))
                ),
                _ => {
                    values.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(PartitionObject {
            path: required::<_, A::Error>(path, "path")?,
            bytes: required::<_, A::Error>(bytes, "bytes")?,
            rows: required::<_, A::Error>(rows, "rows")?,
            batches: required::<_, A::Error>(batches, "batches")?,
            index: index.flatten(),
        })
    }
}

#[derive(Clone, Copy)]
struct IndexSeed<'a>(&'a DecodeMemory);

impl<'de> DeserializeSeed<'de> for IndexSeed<'_> {
    type Value = PartitionIndex;

    fn deserialize<D: de::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_struct(
            "PartitionIndex",
            &[
                "path",
                "bytes",
                "sha256",
                "data_bytes",
                "partition",
                "partitions",
            ],
            self,
        )
    }
}

impl<'de> Visitor<'de> for IndexSeed<'_> {
    type Value = PartitionIndex;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a partition index")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        Ok(PartitionIndex {
            path: required::<_, A::Error>(values.next_element_seed(StringSeed(self.0))?, "path")?,
            bytes: required::<_, A::Error>(values.next_element()?, "bytes")?,
            sha256: required::<_, A::Error>(values.next_element()?, "sha256")?,
            data_bytes: required::<_, A::Error>(values.next_element()?, "data_bytes")?,
            partition: required::<_, A::Error>(values.next_element()?, "partition")?,
            partitions: required::<_, A::Error>(values.next_element()?, "partitions")?,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut values: A) -> Result<Self::Value, A::Error> {
        let (mut path, mut bytes, mut sha256, mut data_bytes, mut partition, mut partitions) =
            (None, None, None, None, None, None);
        while let Some(key) = values.next_key::<Field>()? {
            match key {
                Field::Path => field!(path, "path", values.next_value_seed(StringSeed(self.0))),
                Field::Bytes => field!(bytes, "bytes", values.next_value()),
                Field::Sha256 => field!(sha256, "sha256", values.next_value()),
                Field::DataBytes => field!(data_bytes, "data_bytes", values.next_value()),
                Field::Partition => field!(partition, "partition", values.next_value()),
                Field::Partitions => field!(partitions, "partitions", values.next_value()),
                _ => {
                    values.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(PartitionIndex {
            path: required::<_, A::Error>(path, "path")?,
            bytes: required::<_, A::Error>(bytes, "bytes")?,
            sha256: required::<_, A::Error>(sha256, "sha256")?,
            data_bytes: required::<_, A::Error>(data_bytes, "data_bytes")?,
            partition: required::<_, A::Error>(partition, "partition")?,
            partitions: required::<_, A::Error>(partitions, "partitions")?,
        })
    }
}

#[cfg(test)]
mod tests;
