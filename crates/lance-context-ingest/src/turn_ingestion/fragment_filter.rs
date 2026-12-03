//! Process-level per-fragment key membership filters for history lookups.
//!
//! Lance's ZoneMap/Bloom scalar index evaluates a key `IN (...)` list per zone;
//! with thousands of random keys nearly every zone matches and nothing is
//! pruned. Here each immutable fragment gets one blocked Bloom filter over its
//! canonical business keys, built once by a key-only scan of that fragment.
//! A lookup hashes each key once, tests it against every cached filter and
//! scans only fragments some key may hit, with only those keys.
//!
//! Exactness: a filter is used only when its fingerprint equals the current
//! fragment's data files and overlays. Deletions only remove rows, so a filter
//! built before a deletion is still a superset. Fragments without a valid filter
//! are always scanned (and a background build is scheduled). False positives
//! only cause extra scans.
//!
//! Knobs: `TRACE_LOOKUP_FILTER=0` disables, `TRACE_LOOKUP_FILTER_BYTES` is the
//! global RAM budget (default 2 GiB, LRU), `TRACE_LOOKUP_FILTER_DIR` optionally
//! persists filters (e.g. on a PVC) so restarts do not rebuild them.
use super::*;
use futures::TryStreamExt;
use lance::Dataset;
use lance_table::format::Fragment;
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex, OnceLock,
    },
    time::Instant,
};
use xxhash_rust::xxh3::xxh3_128;

/// ~9.6 bits per key with k=7 in 512-bit blocks gives roughly 1% FPR.
const BITS_PER_KEY: usize = 10;
const HASHES: u32 = 7;
const BLOCK_WORDS: usize = 8; // 512 bits
const MAGIC: &[u8; 8] = b"LCFBLM01";
/// Concurrent background fragment filter builds per process.
const MAX_BUILDS: usize = 8;

pub(crate) fn key_hash(key: &str) -> u128 {
    xxh3_128(key.as_bytes())
}

/// Blocked Bloom filter: one 512-bit block chosen by the high hash bits, k bits
/// set within it from the low bits (double hashing).
pub(crate) struct BlockedBloom {
    words: Vec<u64>,
}

impl BlockedBloom {
    fn with_capacity(items: usize) -> Self {
        let bits = items.max(1).saturating_mul(BITS_PER_KEY);
        let blocks = bits.div_ceil(BLOCK_WORDS * 64).max(1);
        Self {
            words: vec![0; blocks * BLOCK_WORDS],
        }
    }

    fn blocks(&self) -> usize {
        self.words.len() / BLOCK_WORDS
    }

    fn positions(&self, hash: u128) -> (usize, [u32; HASHES as usize]) {
        let hi = (hash >> 64) as u64;
        let lo = hash as u64;
        let block = ((hi as u128 * self.blocks() as u128) >> 64) as usize;
        let h1 = lo as u32;
        let h2 = (lo >> 32) as u32 | 1;
        let mut bits = [0u32; HASHES as usize];
        for (i, bit) in bits.iter_mut().enumerate() {
            *bit = h1.wrapping_add((i as u32).wrapping_mul(h2)) & 511;
        }
        (block, bits)
    }

    fn insert(&mut self, hash: u128) {
        let (block, bits) = self.positions(hash);
        let base = block * BLOCK_WORDS;
        for bit in bits {
            self.words[base + (bit >> 6) as usize] |= 1u64 << (bit & 63);
        }
    }

    pub(crate) fn may_contain(&self, hash: u128) -> bool {
        let (block, bits) = self.positions(hash);
        let base = block * BLOCK_WORDS;
        bits.iter()
            .all(|bit| self.words[base + (bit >> 6) as usize] & (1u64 << (bit & 63)) != 0)
    }

    fn bytes(&self) -> usize {
        self.words.len() * 8 + 64
    }

    fn encode(&self, fingerprint: u128) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 16 + 8 + self.words.len() * 8);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&fingerprint.to_le_bytes());
        out.extend_from_slice(&(self.words.len() as u64).to_le_bytes());
        for word in &self.words {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn decode(bytes: &[u8], fingerprint: u128) -> Option<Self> {
        if bytes.len() < 32 || &bytes[..8] != MAGIC {
            return None;
        }
        if u128::from_le_bytes(bytes[8..24].try_into().ok()?) != fingerprint {
            return None;
        }
        let words = u64::from_le_bytes(bytes[24..32].try_into().ok()?) as usize;
        if words == 0 || words % BLOCK_WORDS != 0 || bytes.len() != 32 + words * 8 {
            return None;
        }
        Some(Self {
            words: bytes[32..]
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        })
    }
}

/// Identity of a fragment's key contents: its id, data files (paths, fields,
/// versions) and overlays. Deletion files are excluded on purpose (superset).
fn fingerprint(fragment: &Fragment) -> u128 {
    xxh3_128(format!("{}|{:?}|{:?}", fragment.id, fragment.files, fragment.overlays).as_bytes())
}

struct Entry {
    fingerprint: u128,
    filter: Arc<BlockedBloom>,
    last_used: u64,
}

#[derive(Default)]
struct Cache {
    entries: HashMap<(String, u64), Entry>,
    bytes: usize,
    building: HashSet<(String, u64, u128)>,
}

struct Global {
    enabled: bool,
    budget: usize,
    dir: Option<PathBuf>,
    cache: Mutex<Cache>,
    tick: AtomicU64,
    builds: Arc<tokio::sync::Semaphore>,
}

fn global() -> &'static Global {
    static GLOBAL: OnceLock<Global> = OnceLock::new();
    GLOBAL.get_or_init(|| Global {
        enabled: std::env::var("TRACE_LOOKUP_FILTER").map_or(true, |v| v.trim() != "0"),
        budget: std::env::var("TRACE_LOOKUP_FILTER_BYTES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2usize << 30),
        dir: std::env::var("TRACE_LOOKUP_FILTER_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from),
        cache: Mutex::new(Cache::default()),
        tick: AtomicU64::new(0),
        builds: Arc::new(tokio::sync::Semaphore::new(MAX_BUILDS)),
    })
}

pub(crate) fn enabled() -> bool {
    global().enabled
}

pub(crate) fn cache_bytes() -> usize {
    global().cache.lock().map_or(0, |c| c.bytes)
}

fn persist_path(dir: &PathBuf, uri: &str, id: u64, fp: u128) -> PathBuf {
    dir.join(format!("{:032x}", xxh3_128(uri.as_bytes())))
        .join(format!("{id}-{fp:032x}.bloom"))
}

fn insert(uri: &str, id: u64, fp: u128, filter: Arc<BlockedBloom>) {
    let g = global();
    let Ok(mut cache) = g.cache.lock() else { return };
    let size = filter.bytes();
    if size > g.budget {
        return;
    }
    let tick = g.tick.fetch_add(1, Ordering::Relaxed);
    if let Some(old) = cache.entries.insert(
        (uri.to_owned(), id),
        Entry {
            fingerprint: fp,
            filter,
            last_used: tick,
        },
    ) {
        cache.bytes -= old.filter.bytes();
    }
    cache.bytes += size;
    while cache.bytes > g.budget {
        let Some(victim) = cache
            .entries
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| k.clone())
        else {
            break;
        };
        if let Some(e) = cache.entries.remove(&victim) {
            cache.bytes -= e.filter.bytes();
        }
    }
}

/// Result of gating one lookup window through the per-fragment filters.
pub(crate) struct FilterPlan {
    /// Fragments that must be scanned (filtered hits plus unfiltered ones).
    pub fragments: Vec<Fragment>,
    /// Keys (by index into the input) that may exist in some fragment.
    pub candidate_keys: Vec<bool>,
    /// Fragments that had a valid filter.
    pub filtered_fragments: usize,
    /// Fragments without a valid filter (always scanned).
    pub unfiltered_fragments: usize,
}

/// Test each key hash against every fragment filter of `base`. Fragments
/// lacking a valid filter are always included and a build is scheduled.
pub(crate) fn plan(spec: &TurnIngestionSpec, base: &Arc<Dataset>, hashes: &[u128]) -> FilterPlan {
    let g = global();
    let uri = base.uri().to_owned();
    let fragments = base.fragments();
    let tick = g.tick.fetch_add(1, Ordering::Relaxed);
    let mut filters = Vec::with_capacity(fragments.len());
    let mut missing = Vec::new();
    {
        let mut cache = g.cache.lock().unwrap_or_else(|e| e.into_inner());
        for fragment in fragments.iter() {
            let fp = fingerprint(fragment);
            match cache.entries.get_mut(&(uri.clone(), fragment.id)) {
                Some(entry) if entry.fingerprint == fp => {
                    entry.last_used = tick;
                    filters.push(Some(entry.filter.clone()));
                }
                _ => {
                    filters.push(None);
                    if cache.building.insert((uri.clone(), fragment.id, fp)) {
                        missing.push((fragment.clone(), fp));
                    }
                }
            }
        }
    }
    for (fragment, fp) in missing {
        schedule_build(spec.clone(), base.clone(), fragment, fp);
    }
    let mut candidate_keys = vec![false; hashes.len()];
    let mut selected = Vec::new();
    let mut filtered_fragments = 0;
    let mut unfiltered_fragments = 0;
    for (fragment, filter) in fragments.iter().zip(filters) {
        match filter {
            Some(filter) => {
                filtered_fragments += 1;
                let mut hit = false;
                for (i, hash) in hashes.iter().enumerate() {
                    if filter.may_contain(*hash) {
                        candidate_keys[i] = true;
                        hit = true;
                    }
                }
                if hit {
                    selected.push(fragment.clone());
                }
            }
            None => {
                unfiltered_fragments += 1;
                selected.push(fragment.clone());
            }
        }
    }
    if unfiltered_fragments > 0 {
        // Any key may live in an unfiltered fragment.
        candidate_keys.iter_mut().for_each(|c| *c = true);
    }
    FilterPlan {
        fragments: selected,
        candidate_keys,
        filtered_fragments,
        unfiltered_fragments,
    }
}

static BUILD_US: AtomicU64 = AtomicU64::new(0);

/// Cumulative microseconds spent building (or loading) fragment filters.
pub(crate) fn build_us() -> u64 {
    BUILD_US.load(Ordering::Relaxed)
}

fn schedule_build(spec: TurnIngestionSpec, base: Arc<Dataset>, fragment: Fragment, fp: u128) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        if let Ok(mut c) = global().cache.lock() {
            c.building.remove(&(base.uri().to_owned(), fragment.id, fp));
        }
        return;
    };
    runtime.spawn(async move {
        let g = global();
        let uri = base.uri().to_owned();
        let id = fragment.id;
        let _permit = g.builds.clone().acquire_owned().await;
        let started = Instant::now();
        match build(&spec, &base, &uri, fragment, fp).await {
            Ok(filter) => insert(&uri, id, fp, Arc::new(filter)),
            Err(error) => {
                eprintln!("lookup fragment filter build failed for {uri} fragment {id}: {error:#}")
            }
        }
        BUILD_US.fetch_add(
            started.elapsed().as_micros().try_into().unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        if let Ok(mut c) = g.cache.lock() {
            c.building.remove(&(uri, id, fp));
        }
    });
}

async fn build(
    spec: &TurnIngestionSpec,
    base: &Arc<Dataset>,
    uri: &str,
    fragment: Fragment,
    fp: u128,
) -> Result<BlockedBloom> {
    let id = fragment.id;
    let path = global().dir.as_ref().map(|dir| persist_path(dir, uri, id, fp));
    if let Some(path) = &path {
        if let Ok(bytes) = tokio::fs::read(path).await {
            if let Some(filter) = BlockedBloom::decode(&bytes, fp) {
                return Ok(filter);
            }
        }
    }
    // Hashes are collected first so the filter is sized from actual rows.
    let mut hashes = Vec::with_capacity(fragment.physical_rows.unwrap_or(0));
    let mut scan = base.scan();
    scan.with_fragments(vec![fragment]);
    scan.project(
        &spec
            .primary_key()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
    )?;
    scan.batch_size(8192);
    let mut stream = scan.try_into_stream().await?;
    while let Some(batch) = stream.try_next().await? {
        let columns = batch
            .columns()
            .iter()
            .map(|column| {
                column
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .context("invalid body key projection")
            })
            .collect::<Result<Vec<_>>>()?;
        for row in 0..batch.num_rows() {
            if columns.iter().any(|c| c.is_null(row)) {
                continue;
            }
            let values = columns.iter().map(|c| c.value(row)).collect::<Vec<_>>();
            // Rows whose key cannot be encoded can never match a lookup key.
            if let Ok(key) = spec.business_key(&values, usize::MAX) {
                hashes.push(key_hash(&key));
            }
        }
    }
    let mut filter = BlockedBloom::with_capacity(hashes.len());
    for hash in hashes {
        filter.insert(hash);
    }
    if let Some(path) = &path {
        let bytes = filter.encode(fp);
        let tmp = path.with_extension("tmp");
        let persisted = async {
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::write(&tmp, &bytes).await?;
            tokio::fs::rename(&tmp, path).await
        }
        .await;
        if let Err(error) = persisted {
            eprintln!("lookup fragment filter persist failed at {}: {error}", path.display());
        }
    }
    Ok(filter)
}
