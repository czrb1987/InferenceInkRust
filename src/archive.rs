//! The state archive: engine state of conversation prefixes on SSD, written as it is produced and
//! read back instead of recomputed (DECISIONS D-020, task T806).
//!
//! # What is stored
//!
//! A sequence's state at position `P` is (a) the K/V rows `0..P` of the *global* visits, which are
//! append-only, and (b) a *snapshot* of the rest: the convolution states of every visit and the
//! newest `window - 1` K/V rows of every sliding visit, as they stand at `P` (see
//! [`crate::model::state::State::export_snapshot`]). Nothing is recomputed or approximated: the
//! bytes the engine holds are the bytes that are written and read back.
//!
//! # Entries
//!
//! The rows of one sequence live in one append-only *entry* file `e<id>.rows`. A sequence that
//! continues from a restored prefix, or from the engine's restore point (`mark`), starts a child
//! entry whose header names the parent entry and the position it branches at, so a shared prefix
//! (the system prompt and tool declarations Claude Code starts every session with) is stored
//! once. The chain of an entry is its ancestors' rows up to each branch point, then its own.
//!
//! ```text
//! e<id16hex>.rows      header (128 B) | record | record | ...
//! record               header (32 B: kind, token count, start position, payload length, checksum
//!                      of those) | payload | payload checksum (8 B)
//! payload              the token ids (u32 LE) of the record's positions, then per global visit
//!                      the keys of those rows, then the values (row = 2048 B of BF16 bits)
//! e<id16hex>.<pos>.snap  header (128 B) | payload | (checksum in the header)
//! ```
//!
//! A record is committed when its trailer is on disk; a scan that finds a record cut short (a
//! killed server) truncates the file there, so the entry is valid up to the last complete record.
//! A snapshot is written to a temporary name and renamed, so it exists whole or not at all. Both
//! headers carry a checksum, the model fingerprint, the engine's state-format version and the
//! geometry that fixes the layout; the bulk payloads carry a checksum verified when they are read
//! back. Anything that fails a check is deleted and ignored, never loaded.
//!
//! # Concurrency
//!
//! One writer thread owns every write; the engine thread only copies rows out of the GPU buffers
//! (a memcpy of shared memory) and queues them, so no disk write sits between two decode steps.
//! The index (what exists, for lookup, eviction and pinning) is behind a mutex that the writer
//! holds only to update bookkeeping. A directory is locked (`LOCK`) while an archive has it open,
//! so a second server is refused instead of sharing it.
//!
//! # Durability
//!
//! Nothing is synced to disk. The archive is a cache: after a power loss a file may be short or
//! hold stale blocks, and the scan truncates or deletes it (record trailers and checksums), so
//! the worst case is recomputing a prefix, never loading a wrong state. An fsync per snapshot
//! would only shorten that list, at the cost of a flush on the writer thread.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};

pub use crate::model::state::ArchiveGeometry;

/// Bumped when the file layout or the meaning of the state changes. Part of every header.
pub const FORMAT_VERSION: u32 = 1;

const ROWS_MAGIC: [u8; 8] = *b"INKROWS1";
const SNAP_MAGIC: [u8; 8] = *b"INKSNAP1";
const HEADER_LEN: usize = 128;
const RECORD_HEADER_LEN: usize = 32;
const RECORD_APPEND: u32 = 1;
const TRAILER_LEN: usize = 8;
/// Messages the writer queue holds before the engine thread waits for it.
const QUEUE_DEPTH: usize = 4;
/// Messages the writer takes off the channel at a time (to skip snapshots a newer one replaces).
const LOCAL_QUEUE: usize = 8;
/// Buffers kept for reuse: a fresh allocation of a snapshot's size costs more than copying it.
const POOL_KEEP: usize = 3;

/// Snapshots of a chain that are not anchors and stay (D-022): the end of the last prompt and the
/// end of its answer, which is where a restarted server resumes.
const KEEP_NEWEST: usize = 2;

/// Default disk budget of `--archive-max-gb`.
pub const DEFAULT_MAX_GB: f64 = 20.0;

// ---------------------------------------------------------------------------------------------
// Hashes

/// Folds one token id into a rolling hash of a token prefix.
pub fn hash_step(h: u64, token: u32) -> u64 {
    let x = (h ^ (u64::from(token).wrapping_add(0x9E37_79B9_7F4A_7C15)))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 31)
}

/// Hash of a token prefix (the rolling hash after all of `tokens`).
pub fn prefix_hash(tokens: &[u32]) -> u64 {
    tokens
        .iter()
        .fold(0x1234_5678_9ABC_DEF0, |h, &t| hash_step(h, t))
}

const HASH_SEED: u64 = 0x1234_5678_9ABC_DEF0;

/// A fast 64-bit checksum of a byte string (four independent lanes, one multiply per word): about
/// as fast as a copy, for detecting torn or damaged files, not for adversaries.
pub fn checksum(data: &[u8]) -> u64 {
    const K: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x85EB_CA77_C2B2_AE63,
    ];
    let mut lane = [1u64, 2, 3, 4];
    let mut chunks = data.chunks_exact(32);
    for chunk in &mut chunks {
        for i in 0..4 {
            let word = u64::from_le_bytes(chunk[8 * i..8 * i + 8].try_into().expect("8 bytes"));
            lane[i] = (lane[i] ^ word).wrapping_mul(K[i]);
            lane[i] ^= lane[i] >> 29;
        }
    }
    for &b in chunks.remainder() {
        lane[0] = (lane[0] ^ u64::from(b)).wrapping_mul(K[0]);
    }
    let mut h = data.len() as u64;
    for i in 0..4 {
        h = (h ^ lane[i]).wrapping_mul(K[(i + 1) % 4]);
        h ^= h >> 32;
    }
    h
}

fn tokens_bytes(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().flat_map(|t| t.to_le_bytes()).collect()
}

fn payload_sum(token_bytes: &[u8], rows: &[u8]) -> u64 {
    checksum(rows).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ checksum(token_bytes)
}

// ---------------------------------------------------------------------------------------------
// Model fingerprint

/// The shader sources: a change to any kernel can change the numbers, and an archive is only
/// worth having if the engine that reads it computes what the engine that wrote it computed.
const SHADERS: [&str; 8] = [
    include_str!("../shaders/affine.metal"),
    include_str!("../shaders/attention.metal"),
    include_str!("../shaders/blocks.metal"),
    include_str!("../shaders/common.metal"),
    include_str!("../shaders/dynconv.metal"),
    include_str!("../shaders/experts.metal"),
    include_str!("../shaders/state.metal"),
    include_str!("../shaders/test.metal"),
];

/// A cheap identity of the checkpoint and the engine that produced a state: the bytes of
/// `config.json` and of `model.safetensors.index.json` (which names every tensor and shard), the
/// names and sizes of the `*.safetensors` files (a re-quantised or truncated shard changes its
/// size), each shard's safetensors header (dtypes, shapes, offsets) and three samples of its
/// tensor bytes (beginning, middle and end, [`SAMPLE_LEN`] each), the state-format version and
/// the kernel sources. Hashing all 17 GB would take as long as the prefill it saves; the samples
/// catch a same-sized checkpoint swap (a fine-tune, an in-place update), which changes nearly
/// every weight, at the cost of a few reads.
pub fn fingerprint(model_dir: &Path) -> Result<u64> {
    let mut h = checksum(&FORMAT_VERSION.to_le_bytes());
    let mut fold =
        |bytes: &[u8]| h = h.rotate_left(17) ^ checksum(bytes).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for name in ["config.json", "model.safetensors.index.json"] {
        let path = model_dir.join(name);
        let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        fold(&bytes);
    }
    let mut shards = Vec::new();
    for entry in
        fs::read_dir(model_dir).with_context(|| format!("listing {}", model_dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") {
            shards.push((name, entry.metadata()?.len()));
        }
    }
    shards.sort();
    for (name, size) in shards {
        fold(name.as_bytes());
        fold(&size.to_le_bytes());
        let path = model_dir.join(&name);
        for piece in
            shard_identity(&path, size).with_context(|| format!("reading {}", path.display()))?
        {
            fold(&piece);
        }
    }
    for shader in SHADERS {
        fold(shader.as_bytes());
    }
    Ok(h)
}

/// The file whose `flock` marks an archive directory as open (see `Shared::_lock`).
const LOCK_FILE: &str = "LOCK";

/// Bytes of each tensor-data sample in [`fingerprint`].
const SAMPLE_LEN: u64 = 64 << 10;

/// A shard's safetensors header and three samples of its data (fewer for a small file).
fn shard_identity(path: &Path, size: u64) -> Result<Vec<Vec<u8>>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path)?;
    let mut read_at = |offset: u64, len: u64| -> Result<Vec<u8>> {
        let len = len.min(size.saturating_sub(offset));
        let mut bytes = vec![0; usize::try_from(len)?];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    };
    if size < 8 {
        // Not a safetensors file; its name and size are all there is to fold.
        return Ok(vec![read_at(0, size)?]);
    }
    let mut length = [0u8; 8];
    length.copy_from_slice(&read_at(0, 8)?);
    let header_len = u64::from_le_bytes(length).min(size.saturating_sub(8));
    let data = 8 + header_len;
    let span = size - data;
    let mut pieces = vec![read_at(8, header_len)?];
    for offset in [
        data,
        data + span / 2,
        size.saturating_sub(SAMPLE_LEN).max(data),
    ] {
        pieces.push(read_at(offset, SAMPLE_LEN)?);
    }
    Ok(pieces)
}

// ---------------------------------------------------------------------------------------------
// Headers

struct Put(Vec<u8>);

impl Put {
    fn new() -> Self {
        Self(Vec::with_capacity(HEADER_LEN))
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    /// Pads to `len - 8` and appends the checksum of what is there.
    fn seal(mut self, len: usize) -> Vec<u8> {
        self.0.resize(len - 8, 0);
        let sum = checksum(&self.0);
        self.0.extend_from_slice(&sum.to_le_bytes());
        self.0
    }
}

struct Get<'a>(&'a [u8], usize);

impl<'a> Get<'a> {
    /// Checks the trailing checksum of a sealed block of `bytes`.
    fn sealed(bytes: &'a [u8]) -> Option<Self> {
        let (body, sum) = bytes.split_at(bytes.len().checked_sub(8)?);
        (checksum(body) == u64::from_le_bytes(sum.try_into().ok()?)).then_some(Self(body, 0))
    }
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.0[self.1..self.1 + 4].try_into().expect("4 bytes"));
        self.1 += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.0[self.1..self.1 + 8].try_into().expect("8 bytes"));
        self.1 += 8;
        v
    }
    fn bytes8(&mut self) -> [u8; 8] {
        let v: [u8; 8] = self.0[self.1..self.1 + 8].try_into().expect("8 bytes");
        self.1 += 8;
        v
    }
}

fn put_geometry(p: &mut Put, g: &ArchiveGeometry) {
    p.u32(g.window as u32);
    p.u32(g.global_visits as u32);
    p.u32(g.sliding_visits as u32);
    p.u32(g.row_bytes as u32);
}

fn get_geometry(g: &mut Get) -> ArchiveGeometry {
    ArchiveGeometry {
        window: g.u32() as usize,
        global_visits: g.u32() as usize,
        sliding_visits: g.u32() as usize,
        row_bytes: g.u32() as usize,
    }
}

fn rows_header(
    fingerprint: u64,
    geometry: &ArchiveGeometry,
    id: u64,
    parent: u64,
    base: usize,
) -> Vec<u8> {
    let mut p = Put::new();
    p.0.extend_from_slice(&ROWS_MAGIC);
    p.u32(FORMAT_VERSION);
    p.u32(0);
    p.u64(fingerprint);
    put_geometry(&mut p, geometry);
    p.u64(id);
    p.u64(parent);
    p.u64(base as u64);
    p.seal(HEADER_LEN)
}

struct RowsHeader {
    id: u64,
    parent: u64,
    base: usize,
}

fn parse_rows_header(
    bytes: &[u8],
    fingerprint: u64,
    geometry: &ArchiveGeometry,
) -> Option<RowsHeader> {
    let mut g = Get::sealed(bytes)?;
    if g.bytes8() != ROWS_MAGIC || g.u32() != FORMAT_VERSION {
        return None;
    }
    g.u32();
    if g.u64() != fingerprint || get_geometry(&mut g) != *geometry {
        return None;
    }
    Some(RowsHeader {
        id: g.u64(),
        parent: g.u64(),
        base: usize::try_from(g.u64()).ok()?,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapKind {
    /// The latest state of a sequence (a prefill chunk, the end of a generation): a newer one of
    /// the same entry replaces it.
    Tip,
    /// The engine's restore point (the end of a prompt): a newer one of the same entry replaces it.
    /// Kept apart from the tip because the words a model generated come back re-rendered by the
    /// template, rarely as the same tokens, so the end of the prompt is where a conversation that
    /// continues after a restart most often resumes.
    Mark,
    /// A state at a place later conversations are likely to branch from (the end of the system
    /// prompt and tool declarations): kept until the entry is evicted.
    Anchor,
}

struct SnapHeader {
    entry: u64,
    pos: usize,
    kind: SnapKind,
    hash: u64,
    payload_len: usize,
    payload_sum: u64,
}

fn snap_header(fingerprint: u64, geometry: &ArchiveGeometry, h: &SnapHeader) -> Vec<u8> {
    let mut p = Put::new();
    p.0.extend_from_slice(&SNAP_MAGIC);
    p.u32(FORMAT_VERSION);
    p.u32(match h.kind {
        SnapKind::Tip => 0,
        SnapKind::Anchor => 1,
        SnapKind::Mark => 2,
    });
    p.u64(fingerprint);
    put_geometry(&mut p, geometry);
    p.u64(h.entry);
    p.u64(h.pos as u64);
    p.u64(h.hash);
    p.u64(h.payload_len as u64);
    p.u64(h.payload_sum);
    p.seal(HEADER_LEN)
}

fn parse_snap_header(
    bytes: &[u8],
    fingerprint: u64,
    geometry: &ArchiveGeometry,
) -> Option<SnapHeader> {
    let mut g = Get::sealed(bytes)?;
    if g.bytes8() != SNAP_MAGIC || g.u32() != FORMAT_VERSION {
        return None;
    }
    let kind = match g.u32() {
        0 => SnapKind::Tip,
        1 => SnapKind::Anchor,
        2 => SnapKind::Mark,
        _ => return None,
    };
    if g.u64() != fingerprint || get_geometry(&mut g) != *geometry {
        return None;
    }
    Some(SnapHeader {
        entry: g.u64(),
        pos: usize::try_from(g.u64()).ok()?,
        kind,
        hash: g.u64(),
        payload_len: usize::try_from(g.u64()).ok()?,
        payload_sum: g.u64(),
    })
}

fn record_header(count: usize, start: usize, payload_len: usize) -> Vec<u8> {
    let mut p = Vec::with_capacity(RECORD_HEADER_LEN);
    p.extend_from_slice(&RECORD_APPEND.to_le_bytes());
    p.extend_from_slice(&(count as u32).to_le_bytes());
    p.extend_from_slice(&(start as u64).to_le_bytes());
    p.extend_from_slice(&(payload_len as u64).to_le_bytes());
    let sum = checksum(&p);
    p.extend_from_slice(&sum.to_le_bytes());
    p
}

struct RecordHeader {
    count: usize,
    start: usize,
    payload_len: usize,
}

fn parse_record_header(bytes: &[u8]) -> Option<RecordHeader> {
    let mut g = Get::sealed(bytes)?;
    if g.u32() != RECORD_APPEND {
        return None;
    }
    Some(RecordHeader {
        count: g.u32() as usize,
        start: usize::try_from(g.u64()).ok()?,
        payload_len: usize::try_from(g.u64()).ok()?,
    })
}

/// Bytes of a record's payload: token ids, then keys and values of every global visit.
fn record_payload_len(g: &ArchiveGeometry, count: usize) -> usize {
    count * 4 + count * g.global_bytes_per_token()
}

fn rows_name(id: u64) -> String {
    format!("e{id:016x}.rows")
}

fn snap_name(id: u64, pos: usize) -> String {
    format!("e{id:016x}.{pos}.snap")
}

fn parse_name(name: &str) -> Option<(u64, Option<usize>)> {
    let rest = name.strip_prefix('e')?;
    let (id, rest) = rest.split_once('.')?;
    let id = u64::from_str_radix(id, 16)
        .ok()
        .filter(|_| id.len() == 16)?;
    if rest == "rows" {
        Some((id, None))
    } else {
        let pos = rest.strip_suffix(".snap")?;
        Some((id, Some(pos.parse().ok()?)))
    }
}

fn now_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

// ---------------------------------------------------------------------------------------------
// The engine side

/// What the archive needs from an engine: where to read the state it appends and where to write
/// a restored one. Implemented by the native engine (and by scripted engines in tests).
pub trait StateIo {
    fn geometry(&self) -> ArchiveGeometry;
    /// Whether a snapshot can be taken now (no speculative step in flight).
    fn can_snapshot(&self) -> bool;
    /// Appends the K/V rows `from..to` of the global visits to `out` (per visit the keys, then
    /// the values).
    fn export_rows(&mut self, from: usize, to: usize, out: &mut Vec<u8>) -> Result<()>;
    /// Appends the snapshot payload at the current position to `out`; returns that position.
    fn export_snapshot(&mut self, out: &mut Vec<u8>) -> Result<usize>;
    /// Bytes `export_snapshot` appends at `position`.
    fn snapshot_bytes(&self, position: usize) -> usize;
    /// Starts a restore: forgets the sequence.
    fn import_begin(&mut self) -> Result<()>;
    /// Writes the first `use_rows` rows of each block of `count` rows (the `export_rows` layout)
    /// from row `start`.
    fn import_rows(
        &mut self,
        start: usize,
        count: usize,
        use_rows: usize,
        rows: &[u8],
    ) -> Result<()>;
    /// Ends the restore at `position` with the snapshot `payload`.
    fn import_snapshot(&mut self, position: usize, payload: &[u8]) -> Result<()>;
}

/// An archived state found for a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    pub entry: u64,
    pub position: usize,
    pub kind: SnapKind,
}

/// What a restore cost.
#[derive(Debug, Clone, Copy, Default)]
pub struct RestoreStats {
    /// Bytes read from the files (rows and snapshot).
    pub bytes: u64,
    /// Time reading and verifying them.
    pub read: std::time::Duration,
    /// Time the engine took to write them into its buffers.
    pub import: std::time::Duration,
}

/// Why a restore did not happen. `Corrupt` means a file failed a check and was deleted.
#[derive(Debug)]
pub enum RestoreError {
    Gone,
    /// `entry`: the entry whose rows failed (it and its descendants were deleted); `None`: the
    /// snapshot file (only that file was deleted).
    Corrupt {
        entry: Option<u64>,
        why: String,
    },
    Engine(anyhow::Error),
}

impl std::fmt::Display for RestoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gone => f.write_str("the archived state is gone"),
            Self::Corrupt { why, .. } => {
                write!(f, "archived state failed a check and was deleted: {why}")
            }
            Self::Engine(e) => write!(f, "the engine refused the archived state: {e:#}"),
        }
    }
}

impl std::error::Error for RestoreError {}

// ---------------------------------------------------------------------------------------------
// Index

struct RecordLoc {
    start: usize,
    count: usize,
    offset: u64,
}

struct SnapMeta {
    kind: SnapKind,
    hash: u64,
    bytes: u64,
    /// Commit order (larger is newer): what "the newest snapshots of a chain" means.
    seq: u64,
}

struct Entry {
    parent: Option<u64>,
    base: usize,
    /// Token ids of positions `base..rows_end`.
    tokens: Vec<u32>,
    /// Rows queued for the writer so far (at least `rows_end`): what a child may branch from.
    queued_end: usize,
    records: Vec<RecordLoc>,
    snaps: BTreeMap<usize, SnapMeta>,
    /// Size of the rows file (committed length).
    file_bytes: u64,
    used: u64,
    children: usize,
    pins: usize,
    /// Restores reading this entry's snapshots right now: retention leaves them alone.
    restoring: usize,
    open: bool,
}

impl Entry {
    fn rows_end(&self) -> usize {
        self.base + self.tokens.len()
    }
}

struct Index {
    entries: HashMap<u64, Entry>,
    /// Snapshots by (position, prefix hash): the entries that hold one.
    by_snap: HashMap<(usize, u64), Vec<u64>>,
    /// How many snapshots exist at each position.
    positions: BTreeMap<usize, usize>,
    next_id: u64,
    next_seq: u64,
    total_bytes: u64,
}

impl Index {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            by_snap: HashMap::new(),
            positions: BTreeMap::new(),
            next_id: 1,
            next_seq: 1,
            total_bytes: 0,
        }
    }

    /// Ancestors first, then `id`. Parents have smaller ids than their children, so this ends.
    fn chain(&self, id: u64) -> Option<Vec<u64>> {
        let mut chain = Vec::new();
        let mut at = Some(id);
        while let Some(current) = at {
            let entry = self.entries.get(&current)?;
            chain.push(current);
            at = entry.parent;
        }
        chain.reverse();
        Some(chain)
    }

    /// The pieces that make up positions `0..pos` of the chain of `id`, as (entry, from, to): each
    /// entry contributes its own rows up to where its child on the chain branches off. `None` when
    /// the chain does not cover `pos`.
    fn segments(&self, id: u64, pos: usize) -> Option<Vec<(u64, usize, usize)>> {
        let chain = self.chain(id)?;
        let mut out = Vec::with_capacity(chain.len());
        let mut covered = 0;
        for (i, &link) in chain.iter().enumerate() {
            let entry = &self.entries[&link];
            let limit = chain
                .get(i + 1)
                .map_or(pos, |c| self.entries[c].base.min(pos));
            if entry.base != covered || limit > entry.rows_end() {
                return None;
            }
            if limit > covered {
                out.push((link, covered, limit));
            }
            covered = limit;
        }
        (covered == pos).then_some(out)
    }

    /// Whether positions `0..pos` of the chain of `id` hold exactly `prompt[..pos]`.
    fn tokens_match(&self, id: u64, pos: usize, prompt: &[u32]) -> bool {
        self.segments(id, pos).is_some_and(|segments| {
            prompt.len() >= pos
                && segments.iter().all(|&(link, from, to)| {
                    let entry = &self.entries[&link];
                    prompt[from..to] == entry.tokens[from - entry.base..to - entry.base]
                })
        })
    }

    /// Rolling hash of the first `pos` tokens of the chain of `id`.
    fn chain_hash(&self, id: u64, pos: usize) -> Option<u64> {
        let segments = self.segments(id, pos)?;
        Some(segments.iter().fold(HASH_SEED, |h, &(link, from, to)| {
            let entry = &self.entries[&link];
            entry.tokens[from - entry.base..to - entry.base]
                .iter()
                .fold(h, |h, &t| hash_step(h, t))
        }))
    }

    fn add_snap(&mut self, id: u64, pos: usize, mut meta: SnapMeta) {
        meta.seq = self.next_seq;
        self.next_seq += 1;
        let key = (pos, meta.hash);
        self.total_bytes += meta.bytes;
        self.by_snap.entry(key).or_default().push(id);
        *self.positions.entry(pos).or_default() += 1;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.snaps.insert(pos, meta);
        }
    }

    fn remove_snap(&mut self, id: u64, pos: usize) -> Option<SnapMeta> {
        let meta = self.entries.get_mut(&id)?.snaps.remove(&pos)?;
        self.total_bytes -= meta.bytes;
        if let Some(list) = self.by_snap.get_mut(&(pos, meta.hash)) {
            list.retain(|&e| e != id);
            if list.is_empty() {
                self.by_snap.remove(&(pos, meta.hash));
            }
        }
        if let Some(n) = self.positions.get_mut(&pos) {
            *n -= 1;
            if *n == 0 {
                self.positions.remove(&pos);
            }
        }
        Some(meta)
    }

    /// Retention (D-022): of the snapshots that are not anchors, in `id` and in every entry it
    /// descends from, only the newest `KEEP_NEWEST` stay; the others are removed from the index
    /// and returned as the files to delete (rows are never touched). A snapshot a restore is
    /// reading is spared until the next pass.
    fn enforce_retention(&mut self, id: u64) -> Vec<String> {
        let Some(chain) = self.chain(id) else {
            return Vec::new();
        };
        let mut found: Vec<(u64, u64, usize)> = chain
            .iter()
            .flat_map(|&link| {
                self.entries[&link]
                    .snaps
                    .iter()
                    .filter(|(_, m)| m.kind != SnapKind::Anchor)
                    .map(move |(&pos, m)| (m.seq, link, pos))
            })
            .collect();
        found.sort_unstable_by_key(|&(seq, _, _)| std::cmp::Reverse(seq));
        let mut files = Vec::new();
        for &(_, link, pos) in found.iter().skip(KEEP_NEWEST) {
            if self.entries[&link].restoring == 0 {
                self.remove_snap(link, pos);
                files.push(snap_name(link, pos));
            }
        }
        files
    }

    /// Removes `id` and its snapshots from the index; returns the files to delete.
    fn remove_entry(&mut self, id: u64) -> Vec<String> {
        let mut files = Vec::new();
        let positions: Vec<usize> = self
            .entries
            .get(&id)
            .map(|e| e.snaps.keys().copied().collect())
            .unwrap_or_default();
        for pos in positions {
            self.remove_snap(id, pos);
            files.push(snap_name(id, pos));
        }
        if let Some(entry) = self.entries.remove(&id) {
            self.total_bytes -= entry.file_bytes;
            files.push(rows_name(id));
            if let Some(parent) = entry.parent.and_then(|p| self.entries.get_mut(&p)) {
                parent.children -= 1;
            }
        }
        files
    }

    /// `id` and everything that descends from it.
    fn with_descendants(&self, id: u64) -> Vec<u64> {
        let mut out = vec![id];
        let mut i = 0;
        while i < out.len() {
            let at = out[i];
            out.extend(
                self.entries
                    .iter()
                    .filter(|(_, e)| e.parent == Some(at))
                    .map(|(&k, _)| k),
            );
            i += 1;
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Archive

enum Msg {
    Open {
        id: u64,
        parent: u64,
        base: usize,
    },
    Append {
        id: u64,
        start: usize,
        tokens: Vec<u32>,
        rows: Vec<u8>,
    },
    Snap {
        id: u64,
        pos: usize,
        kind: SnapKind,
        hash: u64,
        payload: Vec<u8>,
    },
    Close(u64),
    Flush(SyncSender<()>),
    Stop,
}

struct Shared {
    dir: PathBuf,
    fingerprint: u64,
    geometry: ArchiveGeometry,
    max_bytes: u64,
    index: Mutex<Index>,
    pool: Mutex<Vec<Vec<u8>>>,
    /// Entries the writer failed to write: ignored from then on.
    failed: Mutex<Vec<u64>>,
    /// Held (an exclusive `flock`) for as long as the archive is open: a second process on the
    /// same directory would delete the first one's temporary files and truncate the rows files
    /// it appends to.
    _lock: fs::File,
}

impl Shared {
    fn index(&self) -> MutexGuard<'_, Index> {
        self.index
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn recycle(&self, mut buffer: Vec<u8>) {
        buffer.clear();
        let mut pool = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pool.len() < POOL_KEEP {
            pool.push(buffer);
        }
    }

    fn remove_files(&self, files: &[String]) {
        for name in files {
            let _ = fs::remove_file(self.dir.join(name));
        }
    }

    /// Deletes least-recently-used leaf entries until the budget holds (an open or pinned entry,
    /// and any entry that has children, is never taken). Returns the number evicted.
    fn evict(&self, index: &mut Index) -> usize {
        let mut evicted = 0;
        while index.total_bytes > self.max_bytes {
            let victim = index
                .entries
                .iter()
                .filter(|(_, e)| e.children == 0 && e.pins == 0 && !e.open)
                .min_by_key(|(&id, e)| (e.used, id))
                .map(|(&id, _)| id);
            let Some(victim) = victim else { break };
            let files = index.remove_entry(victim);
            self.remove_files(&files);
            evicted += 1;
        }
        evicted
    }

    /// Deletes one snapshot (file and index entry).
    fn drop_snapshot(&self, id: u64, pos: usize) {
        self.index().remove_snap(id, pos);
        let _ = fs::remove_file(self.dir.join(snap_name(id, pos)));
    }

    /// Deletes `id` and all its descendants (they continue rows that cannot be trusted).
    fn purge(&self, id: u64) {
        let mut index = self.index();
        let mut doomed = index.with_descendants(id);
        doomed.reverse();
        for victim in doomed {
            let files = index.remove_entry(victim);
            self.remove_files(&files);
        }
    }
}

/// The archive directory: lookup, restore, and the queue to the writer thread.
pub struct Archive {
    shared: Arc<Shared>,
    tx: SyncSender<Msg>,
    writer: Mutex<Option<JoinHandle<()>>>,
}

/// Keeps an entry from being evicted while a sequence plans to branch from it.
pub struct Pin {
    shared: Arc<Shared>,
    id: u64,
}

impl Pin {
    pub fn entry(&self) -> u64 {
        self.id
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        if let Some(e) = self.shared.index().entries.get_mut(&self.id) {
            e.pins = e.pins.saturating_sub(1);
        }
    }
}

/// Summary for logs and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub entries: usize,
    pub snapshots: usize,
    pub bytes: u64,
}

impl Archive {
    /// Opens (creating, mode 0700) the archive directory, deleting everything in it that fails a
    /// check, and starts the writer thread. `max_bytes` is the disk budget.
    pub fn open(
        dir: &Path,
        fingerprint: u64,
        geometry: ArchiveGeometry,
        max_bytes: u64,
    ) -> Result<Arc<Self>> {
        match fs::metadata(dir) {
            Ok(meta) => {
                ensure!(meta.is_dir(), "{} is not a directory", dir.display());
                let mode = meta.permissions().mode() & 0o777;
                if mode & 0o077 != 0 {
                    // The directory holds conversation content as model state: tighten it, but
                    // only when it is ours (empty, or nothing but archive files), never a
                    // directory someone else keeps other things in.
                    let ours = fs::read_dir(dir)?.all(|e| {
                        e.is_ok_and(|e| {
                            let name = e.file_name().to_string_lossy().into_owned();
                            name == LOCK_FILE
                                || name.starts_with('e')
                                    && (parse_name(&name).is_some() || name.ends_with(".tmp"))
                        })
                    });
                    ensure!(
                        ours,
                        "the archive directory {} is accessible to other users (mode {mode:o}) and holds other \
                         files; it would hold conversation content: chmod 700 it or choose another directory",
                        dir.display()
                    );
                    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
                    eprintln!("[archive] {} was mode {mode:o}; now 700", dir.display());
                }
            }
            Err(_) => {
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(dir)
                    .with_context(|| format!("creating {}", dir.display()))?;
                // `recursive` applies the mode to every level it creates; make sure of the last.
                fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
            }
        }
        let lock_path = dir.join(LOCK_FILE);
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(&lock_path)
            .with_context(|| format!("opening {}", lock_path.display()))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => bail!(
                "the archive directory {} is in use by another process (another server?)",
                dir.display()
            ),
            Err(fs::TryLockError::Error(e)) => {
                return Err(
                    anyhow::Error::from(e).context(format!("locking {}", lock_path.display()))
                )
            }
        }
        let shared = Arc::new(Shared {
            _lock: lock,
            dir: dir.to_path_buf(),
            fingerprint,
            geometry,
            max_bytes,
            index: Mutex::new(Index::new()),
            pool: Mutex::new(Vec::new()),
            failed: Mutex::new(Vec::new()),
        });
        scan(&shared)?;
        {
            let mut index = shared.index();
            shared.evict(&mut index);
        }
        let (tx, rx) = sync_channel(QUEUE_DEPTH);
        let writer = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("archive-writer".into())
                .spawn(move || Writer::new(shared).run(&rx))
                .context("starting the archive writer")?
        };
        Ok(Arc::new(Self {
            shared,
            tx,
            writer: Mutex::new(Some(writer)),
        }))
    }

    pub fn geometry(&self) -> ArchiveGeometry {
        self.shared.geometry
    }

    pub fn stats(&self) -> Stats {
        let index = self.shared.index();
        Stats {
            entries: index.entries.len(),
            snapshots: index.entries.values().map(|e| e.snaps.len()).sum(),
            bytes: index.total_bytes,
        }
    }

    /// Positions of the snapshots that exist (for tests and logs).
    pub fn snapshot_positions(&self) -> Vec<usize> {
        self.shared.index().positions.keys().copied().collect()
    }

    /// A buffer for a payload (reused when one is free).
    pub fn take_buffer(&self) -> Vec<u8> {
        self.shared
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
            .unwrap_or_default()
    }

    /// The longest archived state that is a proper prefix of `prompt`: a snapshot whose position
    /// is below `prompt.len()` and whose token ids (verified, not only hashed) equal the start of
    /// the prompt.
    ///
    /// With `whole` the prompt itself may be the archived prefix (a preload of exactly that part).
    pub fn lookup(&self, prompt: &[u32], whole: bool) -> Option<Hit> {
        let index = self.shared.index();
        if index.positions.is_empty() {
            return None;
        }
        let limit = prompt.len() + usize::from(whole);
        // One pass over the prompt, noting the hash at every position that holds a snapshot.
        let mut wanted = index.positions.range(..limit).map(|(&p, _)| p).peekable();
        let mut seen = Vec::new();
        let mut h = HASH_SEED;
        let mut next = wanted.next();
        if next == Some(0) {
            next = wanted.next();
        }
        for (i, &token) in prompt.iter().enumerate() {
            let Some(at) = next else { break };
            h = hash_step(h, token);
            if i + 1 == at {
                seen.push((at, h));
                next = wanted.next();
            }
        }
        for &(pos, hash) in seen.iter().rev() {
            let Some(holders) = index.by_snap.get(&(pos, hash)) else {
                continue;
            };
            let mut holders = holders.clone();
            holders
                .sort_by_key(|id| std::cmp::Reverse(index.entries.get(id).map_or(0, |e| e.used)));
            for id in holders {
                if index.tokens_match(id, pos, prompt) {
                    let kind = index.entries[&id].snaps[&pos].kind;
                    return Some(Hit {
                        entry: id,
                        position: pos,
                        kind,
                    });
                }
            }
        }
        None
    }

    /// Whether some entry holds a snapshot at the end of exactly `tokens` (by hash).
    pub fn has_snapshot_at(&self, tokens: &[u32]) -> bool {
        self.shared
            .index()
            .by_snap
            .contains_key(&(tokens.len(), prefix_hash(tokens)))
    }

    /// Pins an entry (it cannot be evicted while the pin lives); `None` if it is gone.
    pub fn pin(&self, id: u64) -> Option<Pin> {
        let mut index = self.shared.index();
        index.entries.get_mut(&id)?.pins += 1;
        Some(Pin {
            shared: Arc::clone(&self.shared),
            id,
        })
    }

    /// Restores `hit` into the engine behind `sink`: the rows `0..hit.position` of the chain, then
    /// the snapshot. `prompt` must start with the hit's tokens (checked against the stored ones).
    /// A file that fails a check is deleted (with what descends from it) and `Corrupt` returned;
    /// the engine is then in an undefined state and must be reset.
    pub fn restore(
        &self,
        hit: &Hit,
        prompt: &[u32],
        sink: &mut dyn StateIo,
    ) -> std::result::Result<RestoreStats, RestoreError> {
        let shared = &self.shared;
        // Plan under the lock, pinning the chain so the writer's eviction leaves it alone.
        let (chain, plan, snap_bytes) = {
            let mut index = shared.index();
            if !index
                .entries
                .get(&hit.entry)
                .is_some_and(|e| e.snaps.contains_key(&hit.position))
                || !index.tokens_match(hit.entry, hit.position, prompt)
            {
                return Err(RestoreError::Gone);
            }
            let segments = index
                .segments(hit.entry, hit.position)
                .ok_or(RestoreError::Gone)?;
            let chain: Vec<u64> = segments.iter().map(|s| s.0).collect();
            let stamp = now_nanos();
            let mut plan = Vec::new();
            for &(link, _, to) in &segments {
                let entry = index.entries.get_mut(&link).expect("chain entries exist");
                entry.pins += 1;
                entry.used = stamp;
                for rec in entry.records.iter().filter(|r| r.start < to) {
                    plan.push((
                        link,
                        rec.start,
                        rec.count,
                        rec.offset,
                        to.min(rec.start + rec.count) - rec.start,
                    ));
                }
            }
            // A snapshot that serves a restore is the one the next restart needs again: it counts
            // as the newest for retention (D-022), ahead of the end-of-answer snapshots written
            // after it, which a re-rendered conversation rarely matches.
            let seq = index.next_seq;
            index.next_seq += 1;
            let holder = index.entries.get_mut(&hit.entry).expect("checked above");
            holder.restoring += 1;
            let snap = holder.snaps.get_mut(&hit.position).expect("checked above");
            snap.seq = seq;
            let snap_bytes = snap.bytes;
            (chain, plan, snap_bytes)
        };
        let result = self.restore_pinned(hit, prompt, &plan, snap_bytes, sink);
        {
            let mut index = shared.index();
            for link in &chain {
                if let Some(e) = index.entries.get_mut(link) {
                    e.pins = e.pins.saturating_sub(1);
                }
            }
            if let Some(e) = index.entries.get_mut(&hit.entry) {
                e.restoring = e.restoring.saturating_sub(1);
            }
        }
        if let Err(RestoreError::Corrupt { entry, why }) = &result {
            match entry {
                Some(entry) => {
                    eprintln!(
                        "[archive] {why}; deleting entry {entry:016x} and what descends from it"
                    );
                    self.shared.purge(*entry);
                }
                None => {
                    eprintln!("[archive] {why}; deleting that snapshot");
                    self.shared.drop_snapshot(hit.entry, hit.position);
                }
            }
        }
        if result.is_ok() {
            for link in &chain {
                if let Ok(f) = OpenOptions::new()
                    .write(true)
                    .open(shared.dir.join(rows_name(*link)))
                {
                    let _ = f.set_modified(SystemTime::now());
                }
            }
        }
        result
    }

    fn restore_pinned(
        &self,
        hit: &Hit,
        prompt: &[u32],
        plan: &[(u64, usize, usize, u64, usize)],
        snap_bytes: u64,
        sink: &mut dyn StateIo,
    ) -> std::result::Result<RestoreStats, RestoreError> {
        let g = self.shared.geometry;
        let corrupt_snap = |why: String| RestoreError::Corrupt { entry: None, why };
        let mut stats = RestoreStats::default();
        let started = std::time::Instant::now();
        let mut files: HashMap<u64, File> = HashMap::new();
        let mut buf = Vec::new();
        sink.import_begin().map_err(RestoreError::Engine)?;
        for &(entry, start, count, offset, use_rows) in plan {
            let corrupt_rows = |why: String| RestoreError::Corrupt {
                entry: Some(entry),
                why,
            };
            let file = match files.entry(entry) {
                std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::hash_map::Entry::Vacant(v) => {
                    let path = self.shared.dir.join(rows_name(entry));
                    v.insert(
                        open_read(&path)
                            .map_err(|e| corrupt_rows(format!("{}: {e}", path.display())))?,
                    )
                }
            };
            let payload_len = record_payload_len(&g, count);
            buf.resize(RECORD_HEADER_LEN + payload_len + TRAILER_LEN, 0);
            file.read_exact_at(&mut buf, offset)
                .map_err(|e| corrupt_rows(format!("entry {entry:016x} record at {start}: {e}")))?;
            let (head, rest) = buf.split_at(RECORD_HEADER_LEN);
            let (payload, trailer) = rest.split_at(payload_len);
            let ok = parse_record_header(head).is_some_and(|h| {
                h.start == start && h.count == count && h.payload_len == payload_len
            });
            if !ok {
                return Err(corrupt_rows(format!(
                    "entry {entry:016x} record at {start}: bad header"
                )));
            }
            let (token_bytes, rows) = payload.split_at(count * 4);
            if payload_sum(token_bytes, rows)
                != u64::from_le_bytes(trailer.try_into().expect("8 bytes"))
            {
                return Err(corrupt_rows(format!(
                    "entry {entry:016x} record at {start}: checksum"
                )));
            }
            let want = &prompt[start..start + use_rows];
            if !token_bytes
                .chunks_exact(4)
                .take(use_rows)
                .zip(want)
                .all(|(b, &t)| u32::from_le_bytes(b.try_into().expect("4 bytes")) == t)
            {
                return Err(corrupt_rows(format!(
                    "entry {entry:016x} record at {start}: token ids differ"
                )));
            }
            stats.bytes += buf.len() as u64;
            let imported = std::time::Instant::now();
            sink.import_rows(start, count, use_rows, rows)
                .map_err(RestoreError::Engine)?;
            stats.import += imported.elapsed();
        }
        // The snapshot.
        let path = self.shared.dir.join(snap_name(hit.entry, hit.position));
        let file =
            open_read(&path).map_err(|e| corrupt_snap(format!("{}: {e}", path.display())))?;
        let want = usize::try_from(snap_bytes).unwrap_or(usize::MAX);
        buf.resize(want, 0);
        file.read_exact_at(&mut buf, 0)
            .map_err(|e| corrupt_snap(format!("{}: {e}", path.display())))?;
        let header = parse_snap_header(&buf[..HEADER_LEN], self.shared.fingerprint, &g)
            .filter(|h| {
                h.entry == hit.entry
                    && h.pos == hit.position
                    && h.payload_len + HEADER_LEN == want
                    && h.hash == prefix_hash(&prompt[..hit.position])
            })
            .ok_or_else(|| corrupt_snap(format!("{}: bad header", path.display())))?;
        let payload = &buf[HEADER_LEN..];
        if checksum(payload) != header.payload_sum {
            return Err(corrupt_snap(format!("{}: checksum", path.display())));
        }
        stats.bytes += buf.len() as u64;
        let imported = std::time::Instant::now();
        sink.import_snapshot(hit.position, payload)
            .map_err(RestoreError::Engine)?;
        stats.import += imported.elapsed();
        stats.read = started.elapsed().saturating_sub(stats.import);
        Ok(stats)
    }

    // --- writing ---

    /// Starts an entry that continues `parent` (the entry and the position it branches at: the
    /// first row of the new entry is `base`) or starts from nothing (`base == 0`).
    pub fn begin_entry(&self, parent: Option<&Pin>, base: usize) -> Result<u64> {
        let id = {
            let mut index = self.shared.index();
            if let Some(parent) = parent {
                let p = index
                    .entries
                    .get(&parent.id)
                    .context("the parent entry is gone")?;
                ensure!(
                    base <= p.queued_end,
                    "branching at {base} past the {} rows of the parent",
                    p.queued_end
                );
            } else {
                ensure!(base == 0, "an entry without parent starts at 0");
            }
            let id = index.next_id;
            index.next_id += 1;
            if let Some(p) = parent.and_then(|p| index.entries.get_mut(&p.id)) {
                p.children += 1;
            }
            index.entries.insert(
                id,
                Entry {
                    parent: parent.map(|p| p.id),
                    base,
                    tokens: Vec::new(),
                    queued_end: base,
                    records: Vec::new(),
                    snaps: BTreeMap::new(),
                    file_bytes: HEADER_LEN as u64,
                    used: now_nanos(),
                    children: 0,
                    pins: 0,
                    restoring: 0,
                    open: true,
                },
            );
            index.total_bytes += HEADER_LEN as u64;
            id
        };
        self.send(Msg::Open {
            id,
            parent: parent.map_or(0, |p| p.id),
            base,
        });
        Ok(id)
    }

    /// Queues rows `start..start + tokens.len()` of `entry`: `rows` is the `export_rows` layout.
    pub fn append(&self, entry: u64, start: usize, tokens: &[u32], rows: Vec<u8>) {
        if let Some(e) = self.shared.index().entries.get_mut(&entry) {
            e.queued_end = e.queued_end.max(start + tokens.len());
        }
        self.send(Msg::Append {
            id: entry,
            start,
            tokens: tokens.to_vec(),
            rows,
        });
    }

    /// Queues a snapshot of `entry` at `pos` (its rows must have been queued before); `hash` is
    /// `prefix_hash` of the `pos` tokens.
    pub fn snapshot(&self, entry: u64, pos: usize, kind: SnapKind, hash: u64, payload: Vec<u8>) {
        self.send(Msg::Snap {
            id: entry,
            pos,
            kind,
            hash,
            payload,
        });
    }

    /// Marks `entry` as no longer written to (it can be evicted when least recently used).
    pub fn close_entry(&self, entry: u64) {
        self.send(Msg::Close(entry));
    }

    fn send(&self, msg: Msg) {
        // A dead writer (it panicked) leaves the archive read-only; the server carries on.
        let _ = self.tx.send(msg);
    }

    /// Waits until everything queued so far is on disk.
    pub fn flush(&self) {
        let (ack, wait) = sync_channel(1);
        if self.tx.send(Msg::Flush(ack)).is_ok() {
            let _ = wait.recv();
        }
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        let _ = self.tx.send(Msg::Stop);
        let handle = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

/// With request logging on: one line per large write (checksum included), for the write speed.
fn log_write(what: &str, bytes: usize, started: std::time::Instant) {
    if bytes >= 8_000_000 && crate::anthropic::logging() {
        let secs = started.elapsed().as_secs_f64();
        eprintln!(
            "[archive] wrote {what} {:.1} MB in {:.0} ms ({:.2} GB/s)",
            bytes as f64 / 1e6,
            secs * 1e3,
            bytes as f64 / 1e9 / secs
        );
    }
}

fn open_read(path: &Path) -> std::io::Result<File> {
    let file = File::open(path)?;
    if nocache() {
        no_cache(&file);
    }
    Ok(file)
}

/// `INKLING_ARCHIVE_NOCACHE` set: reads and writes of archive files bypass the page cache, so that
/// a restart measurement reads from the SSD and not from memory the writer left warm.
fn nocache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("INKLING_ARCHIVE_NOCACHE").is_some())
}

/// Bypasses the page cache for reads of `file` (test and measurement hook, macOS `F_NOCACHE`): a
/// restart measurement that reads from the SSD, not from memory the writer left warm.
fn no_cache(file: &File) {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_NOCACHE: i32 = 48;
    // SAFETY: `fcntl(F_NOCACHE, 1)` on an open descriptor only sets a flag.
    unsafe {
        fcntl(file.as_raw_fd(), F_NOCACHE, 1);
    }
}

// ---------------------------------------------------------------------------------------------
// Writer thread

struct OpenFile {
    file: File,
    len: u64,
    next: usize,
}

struct Writer {
    shared: Arc<Shared>,
    files: HashMap<u64, OpenFile>,
}

impl Writer {
    fn new(shared: Arc<Shared>) -> Self {
        Self {
            shared,
            files: HashMap::new(),
        }
    }

    fn run(mut self, rx: &Receiver<Msg>) {
        let mut queue: VecDeque<Msg> = VecDeque::new();
        loop {
            if queue.is_empty() {
                match rx.recv() {
                    Ok(msg) => queue.push_back(msg),
                    Err(_) => return,
                }
            }
            // What waits here is memory (up to 170 MB a message): the rest stays in the channel,
            // whose bound makes a producer that outpaces the disk wait.
            while queue.len() < LOCAL_QUEUE {
                let Ok(msg) = rx.try_recv() else { break };
                queue.push_back(msg);
            }
            let Some(msg) = queue.pop_front() else {
                continue;
            };
            // A snapshot that a later one of the same entry replaces before it was written is
            // not worth writing (a prefill that outpaces the disk).
            if let Msg::Snap {
                id,
                kind: SnapKind::Tip,
                ..
            } = &msg
            {
                let id = *id;
                let newer = queue
                    .iter()
                    .any(|m| matches!(m, Msg::Snap { id: i, kind: SnapKind::Tip, .. } if *i == id));
                if newer {
                    if let Msg::Snap { payload, .. } = msg {
                        self.shared.recycle(payload);
                    }
                    continue;
                }
            }
            match msg {
                Msg::Stop => return,
                Msg::Flush(ack) => {
                    let _ = ack.send(());
                }
                Msg::Close(id) => {
                    self.files.remove(&id);
                    let mut index = self.shared.index();
                    if let Some(e) = index.entries.get_mut(&id) {
                        e.open = false;
                    }
                    self.shared.evict(&mut index);
                }
                Msg::Open { id, parent, base } => {
                    if let Err(e) = self.open_entry(id, parent, base) {
                        self.fail(id, &e);
                    }
                }
                Msg::Append {
                    id,
                    start,
                    tokens,
                    rows,
                } => {
                    let started = std::time::Instant::now();
                    if let Err(e) = self.append(id, start, &tokens, &rows) {
                        self.fail(id, &e);
                    }
                    log_write("rows", rows.len(), started);
                    self.shared.recycle(rows);
                }
                Msg::Snap {
                    id,
                    pos,
                    kind,
                    hash,
                    payload,
                } => {
                    let started = std::time::Instant::now();
                    if let Err(e) = self.snapshot(id, pos, kind, hash, &payload) {
                        eprintln!(
                            "[archive] snapshot of entry {id:016x} at {pos} not written: {e:#}"
                        );
                    }
                    log_write("snapshot", payload.len(), started);
                    self.shared.recycle(payload);
                }
            }
        }
    }

    fn fail(&mut self, id: u64, error: &anyhow::Error) {
        eprintln!("[archive] entry {id:016x} dropped: {error:#}");
        self.files.remove(&id);
        self.shared
            .failed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(id);
        self.shared.purge(id);
    }

    fn open_entry(&mut self, id: u64, parent: u64, base: usize) -> Result<()> {
        let path = self.shared.dir.join(rows_name(id));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("creating {}", path.display()))?;
        let header = rows_header(
            self.shared.fingerprint,
            &self.shared.geometry,
            id,
            parent,
            base,
        );
        file.write_all_at(&header, 0)?;
        self.files.insert(
            id,
            OpenFile {
                file,
                len: HEADER_LEN as u64,
                next: base,
            },
        );
        Ok(())
    }

    fn append(&mut self, id: u64, start: usize, tokens: &[u32], rows: &[u8]) -> Result<()> {
        let Some(open) = self.files.get_mut(&id) else {
            // Dropped earlier, or evicted: nothing to do.
            return Ok(());
        };
        ensure!(
            open.next == start,
            "rows at {start} where {} were expected",
            open.next
        );
        let count = tokens.len();
        let g = self.shared.geometry;
        let token_bytes = tokens_bytes(tokens);
        ensure!(
            rows.len() == count * g.global_bytes_per_token(),
            "{} bytes of rows for {count} tokens",
            rows.len()
        );
        let payload_len = record_payload_len(&g, count);
        let mut head = record_header(count, start, payload_len);
        head.extend_from_slice(&token_bytes);
        let trailer = payload_sum(&token_bytes, rows).to_le_bytes();
        let offset = open.len;
        // The trailer goes last: the record is committed when it is there.
        open.file.write_all_at(&head, offset)?;
        open.file.write_all_at(rows, offset + head.len() as u64)?;
        open.file
            .write_all_at(&trailer, offset + head.len() as u64 + rows.len() as u64)?;
        let written = (RECORD_HEADER_LEN + payload_len + TRAILER_LEN) as u64;
        open.len += written;
        open.next += count;
        let mut index = self.shared.index();
        if let Some(entry) = index.entries.get_mut(&id) {
            entry.records.push(RecordLoc {
                start,
                count,
                offset,
            });
            entry.tokens.extend_from_slice(tokens);
            entry.file_bytes += written;
            entry.used = now_nanos();
            index.total_bytes += written;
        }
        self.shared.evict(&mut index);
        Ok(())
    }

    fn snapshot(
        &mut self,
        id: u64,
        pos: usize,
        kind: SnapKind,
        hash: u64,
        payload: &[u8],
    ) -> Result<()> {
        {
            let index = self.shared.index();
            let entry = index.entries.get(&id).context("the entry is gone")?;
            ensure!(
                pos <= entry.rows_end() && pos >= entry.base,
                "a snapshot at {pos} outside the rows {}..{} of its entry",
                entry.base,
                entry.rows_end()
            );
            // The mark of a prompt that ends where the anchor does (the engine marks right after
            // the anchor was queued) must not turn the anchor into a droppable snapshot.
            if kind != SnapKind::Anchor
                && entry
                    .snaps
                    .get(&pos)
                    .is_some_and(|m| m.kind == SnapKind::Anchor)
            {
                return Ok(());
            }
        }
        let g = self.shared.geometry;
        let header = snap_header(
            self.shared.fingerprint,
            &g,
            &SnapHeader {
                entry: id,
                pos,
                kind,
                hash,
                payload_len: payload.len(),
                payload_sum: checksum(payload),
            },
        );
        let final_path = self.shared.dir.join(snap_name(id, pos));
        let temp = self.shared.dir.join(format!("{}.tmp", snap_name(id, pos)));
        {
            let file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&temp)
                .with_context(|| format!("creating {}", temp.display()))?;
            if nocache() {
                no_cache(&file);
            }
            file.write_all_at(&header, 0)?;
            file.write_all_at(payload, HEADER_LEN as u64)?;
        }
        fs::rename(&temp, &final_path)?;
        let bytes = (HEADER_LEN + payload.len()) as u64;
        let mut index = self.shared.index();
        if !index.entries.contains_key(&id) {
            drop(index);
            let _ = fs::remove_file(&final_path);
            return Ok(());
        }
        // The snapshot at this position that was there is replaced (same entry, same position).
        index.remove_snap(id, pos);
        // A newer snapshot of the same kind (not an anchor) replaces the older ones of the entry.
        let mut old_tips = Vec::new();
        if kind != SnapKind::Anchor {
            let entry = &index.entries[&id];
            old_tips = entry
                .snaps
                .iter()
                .filter(|(&p, m)| m.kind == kind && p != pos)
                .map(|(&p, _)| p)
                .collect();
        }
        for p in &old_tips {
            index.remove_snap(id, *p);
        }
        index.add_snap(
            id,
            pos,
            SnapMeta {
                kind,
                hash,
                bytes,
                seq: 0,
            },
        );
        let stale = index.enforce_retention(id);
        self.shared.evict(&mut index);
        drop(index);
        for p in old_tips {
            let _ = fs::remove_file(self.shared.dir.join(snap_name(id, p)));
        }
        self.shared.remove_files(&stale);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Scan at startup

struct Scanned {
    id: u64,
    parent: u64,
    base: usize,
    tokens: Vec<u32>,
    records: Vec<RecordLoc>,
    bytes: u64,
    used: u64,
}

fn scan(shared: &Shared) -> Result<()> {
    let g = shared.geometry;
    let mut rows_files = Vec::new();
    let mut snap_files = Vec::new();
    for entry in
        fs::read_dir(&shared.dir).with_context(|| format!("listing {}", shared.dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('e') && name.ends_with(".tmp") {
            let _ = fs::remove_file(entry.path());
            continue;
        }
        match parse_name(&name) {
            Some((id, None)) => rows_files.push((id, entry.path())),
            Some((id, Some(pos))) => snap_files.push((id, pos, entry.path())),
            None => {}
        }
    }
    rows_files.sort();
    let mut scanned: Vec<Scanned> = Vec::new();
    for (id, path) in rows_files {
        match scan_rows(&path, id, shared.fingerprint, &g) {
            Ok(Some(s)) => scanned.push(s),
            Ok(None) | Err(_) => {
                let _ = fs::remove_file(&path);
            }
        }
    }
    // Parents before children (ids grow); an entry whose parent is missing or too short goes.
    let mut index = shared.index();
    for s in scanned {
        let parent_ok = s.parent == 0
            || (s.parent < s.id
                && index
                    .entries
                    .get(&s.parent)
                    .is_some_and(|p| s.base <= p.rows_end()));
        let base_ok = s.parent != 0 || s.base == 0;
        if !(parent_ok && base_ok) {
            let _ = fs::remove_file(shared.dir.join(rows_name(s.id)));
            continue;
        }
        if s.parent != 0 {
            index.entries.get_mut(&s.parent).expect("checked").children += 1;
        }
        index.next_id = index.next_id.max(s.id + 1);
        index.total_bytes += s.bytes;
        index.entries.insert(
            s.id,
            Entry {
                parent: (s.parent != 0).then_some(s.parent),
                base: s.base,
                queued_end: s.base + s.tokens.len(),
                tokens: s.tokens,
                records: s.records,
                snaps: BTreeMap::new(),
                file_bytes: s.bytes,
                used: s.used,
                children: 0,
                pins: 0,
                restoring: 0,
                open: false,
            },
        );
    }
    // Oldest first, so that the commit order retention goes by is the order the files were written.
    snap_files.sort_by_cached_key(|(_, _, path)| {
        fs::metadata(path)
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH)
    });
    for (id, pos, path) in snap_files {
        let keep = (|| -> Option<(SnapMeta, usize)> {
            let file = File::open(&path).ok()?;
            let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
            let mut head = vec![0u8; HEADER_LEN];
            file.read_exact_at(&mut head, 0).ok()?;
            let h = parse_snap_header(&head, shared.fingerprint, &g)?;
            if h.entry != id || h.pos != pos || h.payload_len + HEADER_LEN != size {
                return None;
            }
            let entry = index.entries.get(&id)?;
            if pos > entry.rows_end() || pos < entry.base {
                return None;
            }
            // The hash of the tokens the snapshot says it was taken after, against the chain's.
            let hash = index.chain_hash(id, pos)?;
            (hash == h.hash).then_some((
                SnapMeta {
                    kind: h.kind,
                    hash,
                    bytes: size as u64,
                    seq: 0,
                },
                pos,
            ))
        })();
        match keep {
            Some((meta, pos)) => index.add_snap(id, pos, meta),
            None => {
                let _ = fs::remove_file(&path);
            }
        }
    }
    // An archive written before retention existed (D-022) is brought under the rule: every leaf's
    // chain keeps its anchors and its newest snapshots.
    let leaves: Vec<u64> = index
        .entries
        .iter()
        .filter(|(_, e)| e.children == 0)
        .map(|(&id, _)| id)
        .collect();
    for leaf in leaves {
        let stale = index.enforce_retention(leaf);
        shared.remove_files(&stale);
    }
    // An entry nothing was ever committed to is not worth keeping.
    let empty: Vec<u64> = index
        .entries
        .iter()
        .filter(|(_, e)| e.tokens.is_empty() && e.children == 0)
        .map(|(&id, _)| id)
        .collect();
    for id in empty {
        let files = index.remove_entry(id);
        shared.remove_files(&files);
    }
    Ok(())
}

/// Reads one rows file: its header and every complete record; truncates a torn tail.
fn scan_rows(
    path: &Path,
    id: u64,
    fingerprint: u64,
    g: &ArchiveGeometry,
) -> Result<Option<Scanned>> {
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    let meta = file.metadata()?;
    let len = meta.len();
    if len < HEADER_LEN as u64 {
        return Ok(None);
    }
    let mut head = vec![0u8; HEADER_LEN];
    file.read_exact_at(&mut head, 0)?;
    let Some(h) = parse_rows_header(&head, fingerprint, g) else {
        return Ok(None);
    };
    if h.id != id {
        return Ok(None);
    }
    let mut offset = HEADER_LEN as u64;
    let mut tokens: Vec<u32> = Vec::new();
    let mut records = Vec::new();
    let mut next = h.base;
    let mut rec = vec![0u8; RECORD_HEADER_LEN];
    while offset + RECORD_HEADER_LEN as u64 <= len {
        if file.read_exact_at(&mut rec, offset).is_err() {
            break;
        }
        let Some(r) = parse_record_header(&rec) else {
            break;
        };
        let total = (RECORD_HEADER_LEN + r.payload_len + TRAILER_LEN) as u64;
        if r.start != next
            || r.count == 0
            || r.payload_len != record_payload_len(g, r.count)
            || offset + total > len
        {
            break;
        }
        let mut token_bytes = vec![0u8; r.count * 4];
        if file
            .read_exact_at(&mut token_bytes, offset + RECORD_HEADER_LEN as u64)
            .is_err()
        {
            break;
        }
        tokens.extend(
            token_bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes"))),
        );
        records.push(RecordLoc {
            start: r.start,
            count: r.count,
            offset,
        });
        next += r.count;
        offset += total;
    }
    if offset < len {
        // A torn tail (a killed server): the entry is valid up to the last complete record.
        file.set_len(offset)?;
    }
    Ok(Some(Scanned {
        id,
        parent: h.parent,
        base: h.base,
        tokens,
        records,
        bytes: offset,
        used: u64::try_from(meta.mtime()).unwrap_or(0) * 1_000_000_000
            + u64::try_from(meta.mtime_nsec()).unwrap_or(0),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The index trusts a hash only to find candidates: a snapshot whose hash equals that of
    /// another token sequence (forged here, 2^-64 by accident) is rejected by the token compare.
    #[test]
    fn a_hash_collision_is_caught_by_comparing_token_ids() {
        let dir = std::env::temp_dir().join(format!("inkling-archive-unit-{}", std::process::id()));
        let geometry = ArchiveGeometry {
            window: 8,
            global_visits: 1,
            sliding_visits: 1,
            row_bytes: 16,
        };
        let archive = Archive::open(&dir, 1, geometry, u64::MAX).unwrap();
        let a: Vec<u32> = (0..40).collect();
        let b: Vec<u32> = (100..140).collect();
        {
            let mut index = archive.shared.index();
            index.entries.insert(
                1,
                Entry {
                    parent: None,
                    base: 0,
                    tokens: a.clone(),
                    queued_end: 40,
                    records: Vec::new(),
                    snaps: BTreeMap::new(),
                    file_bytes: 0,
                    used: 0,
                    children: 0,
                    pins: 0,
                    restoring: 0,
                    open: false,
                },
            );
            // A snapshot of tokens `a` filed under the hash of `b`.
            index.add_snap(
                1,
                40,
                SnapMeta {
                    kind: SnapKind::Tip,
                    hash: prefix_hash(&b),
                    bytes: 0,
                    seq: 0,
                },
            );
        }
        let mut prompt_b = b.clone();
        prompt_b.push(0);
        assert_eq!(
            archive.lookup(&prompt_b, false),
            None,
            "the hash matched but the tokens differ"
        );
        let mut prompt_a = a.clone();
        prompt_a.push(0);
        assert_eq!(
            archive.lookup(&prompt_a, false),
            None,
            "the filed hash is not a's"
        );
        archive.shared.index().entries.clear();
        drop(archive);
        let _ = fs::remove_dir_all(&dir);
    }
}
