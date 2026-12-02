//! The state archive (D-020, T806) with a scripted engine: no GPU, no checkpoint. The fake engine's
//! state is a pure function of the tokens it was fed, kept in the same shapes the real engine has
//! (append-only rows of global visits, a snapshot of the rest), so that "the restored state equals
//! the state of the same tokens fed" is a byte-for-byte comparison.
//!
//! The real-model tests (identity of continuations, restart, torn tail) are in
//! `archive_real.rs` (ignored by default).

use std::fs;
use std::os::unix::fs::{FileExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Result;
use inkling::archive::{checksum, hash_step, Archive, ArchiveGeometry, RestoreError, StateIo};
use inkling::archiving::{ArchiveOptions, Archived};
use inkling::generate::{Step, TokenEngine};
use inkling::server::{Backend, LocalBackend};

mod common;
use common::{ByteCodec, EOS, MARKERS};

const GEO: ArchiveGeometry = ArchiveGeometry {
    window: 8,
    global_visits: 2,
    sliding_visits: 3,
    row_bytes: 16,
};
const OPTS: ArchiveOptions = ArchiveOptions {
    min_tokens: 0,
    snapshot_every: 512,
    decode_batch: 4,
};
const FP: u64 = 0xF00D;

// ---- the fake engine ----

#[derive(Clone, PartialEq, Debug, Default)]
struct FState {
    /// Keys and values of the two global visits: g0 K, g0 V, g1 K, g1 V; 16 bytes per position.
    rows: [Vec<u8>; 4],
    /// The newest 7 positions of the three sliding visits' keys and values.
    slide: [Vec<u8>; 6],
    conv: u64,
    pos: usize,
}

fn row(kind: u64, pos: usize, conv: u64) -> [u8; 16] {
    let a = hash_step(conv ^ kind, pos as u32);
    let b = hash_step(a, kind as u32);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..].copy_from_slice(&b.to_le_bytes());
    out
}

impl FState {
    fn feed(&mut self, token: u32) {
        self.conv = hash_step(self.conv, token);
        for (i, rows) in self.rows.iter_mut().enumerate() {
            rows.extend_from_slice(&row(i as u64, self.pos, self.conv));
        }
        for (i, rows) in self.slide.iter_mut().enumerate() {
            rows.extend_from_slice(&row(10 + i as u64, self.pos, self.conv));
            if rows.len() > 7 * 16 {
                rows.drain(..16);
            }
        }
        self.pos += 1;
    }
}

#[derive(Default)]
struct Fake {
    state: FState,
    mark: Option<FState>,
}

impl Fake {
    fn fed(tokens: &[u32]) -> FState {
        let mut f = Fake::default();
        for &t in tokens {
            f.state.feed(t);
        }
        f.state
    }
}

impl TokenEngine for Fake {
    fn reset(&mut self) -> Result<()> {
        *self = Fake::default();
        Ok(())
    }
    fn feed(&mut self, token: u32) -> Result<()> {
        self.state.feed(token);
        Ok(())
    }
    fn step(&mut self, token: u32, _logits: bool) -> Result<Step> {
        self.state.feed(token);
        let h = self.state.conv;
        let token = if h.is_multiple_of(16) {
            EOS
        } else {
            u32::from(b'a') + (h % 26) as u32
        };
        Ok(Step {
            token,
            logits: None,
        })
    }
    fn context(&self) -> usize {
        1 << 20
    }
    fn position(&self) -> Option<usize> {
        Some(self.state.pos)
    }
    fn marked_position(&self) -> Option<usize> {
        self.mark.as_ref().map(|m| m.pos)
    }
    fn mark(&mut self) -> Result<()> {
        self.mark = Some(self.state.clone());
        Ok(())
    }
    fn rewind_to_mark(&mut self) -> Result<()> {
        self.state = self
            .mark
            .clone()
            .ok_or_else(|| anyhow::anyhow!("no mark"))?;
        Ok(())
    }
}

impl StateIo for Fake {
    fn geometry(&self) -> ArchiveGeometry {
        GEO
    }
    fn can_snapshot(&self) -> bool {
        true
    }
    fn export_rows(&mut self, from: usize, to: usize, out: &mut Vec<u8>) -> Result<()> {
        for rows in &self.state.rows {
            out.extend_from_slice(&rows[from * 16..to * 16]);
        }
        Ok(())
    }
    fn export_snapshot(&mut self, out: &mut Vec<u8>) -> Result<usize> {
        out.extend_from_slice(&self.state.conv.to_le_bytes());
        for rows in &self.state.slide {
            out.extend_from_slice(rows);
        }
        Ok(self.state.pos)
    }
    fn snapshot_bytes(&self, position: usize) -> usize {
        8 + 6 * position.min(7) * 16
    }
    fn import_begin(&mut self) -> Result<()> {
        *self = Fake::default();
        Ok(())
    }
    fn import_rows(
        &mut self,
        start: usize,
        count: usize,
        use_rows: usize,
        rows: &[u8],
    ) -> Result<()> {
        anyhow::ensure!(self.state.rows[0].len() == start * 16, "rows out of order");
        for (i, dst) in self.state.rows.iter_mut().enumerate() {
            dst.extend_from_slice(&rows[i * count * 16..][..use_rows * 16]);
        }
        Ok(())
    }
    fn import_snapshot(&mut self, position: usize, payload: &[u8]) -> Result<()> {
        anyhow::ensure!(
            payload.len() == self.snapshot_bytes(position),
            "payload size"
        );
        anyhow::ensure!(self.state.rows[0].len() == position * 16, "rows missing");
        self.state.conv = u64::from_le_bytes(payload[..8].try_into().unwrap());
        let n = position.min(7) * 16;
        for (i, dst) in self.state.slide.iter_mut().enumerate() {
            *dst = payload[8 + i * n..][..n].to_vec();
        }
        self.state.pos = position;
        Ok(())
    }
}

// ---- helpers ----

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inkling-archive-test-{}-{tag}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
    /// The archive's files (not its `LOCK`).
    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .map(|d| {
                d.map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .filter(|name| name != "LOCK")
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }
    fn rows_file(&self) -> PathBuf {
        self.0.join(
            self.files()
                .into_iter()
                .find(|n| n.ends_with(".rows"))
                .unwrap(),
        )
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn open(dir: &Path, fingerprint: u64, max: u64) -> Arc<Archive> {
    Archive::open(dir, fingerprint, GEO, max).unwrap()
}

fn toks(seed: u32, n: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) % 1000
        })
        .collect()
}

/// Feeds `tokens` in chunks of 1024 through an archived fake, with an anchor at 1024, and lets the
/// writer finish. Leaves anchor 1024 and a tip at the end for 3000 tokens.
fn write_conversation(archive: &Arc<Archive>, tokens: &[u32]) {
    let mut a = Archived::new(Fake::default(), Arc::clone(archive), OPTS);
    a.archive_anchor(Some(1024));
    for chunk in tokens.chunks(1024) {
        a.feed_batched(chunk).unwrap();
    }
    a.archive_sync();
    drop(a);
    archive.flush();
}

fn restore(archive: &Arc<Archive>, prompt: &[u32]) -> (usize, Fake) {
    let mut a = Archived::new(Fake::default(), Arc::clone(archive), OPTS);
    let n = a.restore_archived(prompt, false).unwrap();
    // Hand the fake back without its wrapper.
    let state = a.inner().state.clone();
    (n, Fake { state, mark: None })
}

// ---- tests ----

#[test]
fn round_trip_after_a_restart_and_the_longest_prefix_wins() {
    let dir = TempDir::new("roundtrip");
    let tokens = toks(1, 3000);
    {
        let archive = open(dir.path(), FP, u64::MAX);
        write_conversation(&archive, &tokens);
        assert_eq!(archive.snapshot_positions(), vec![1024, 3000]);
    }
    // A new process: everything comes from the files.
    let archive = open(dir.path(), FP, u64::MAX);
    assert_eq!(archive.snapshot_positions(), vec![1024, 3000]);
    let mut longer = tokens.clone();
    longer.extend(toks(2, 50));
    let (n, fake) = restore(&archive, &longer);
    assert_eq!(n, 3000);
    assert_eq!(
        fake.state,
        Fake::fed(&tokens),
        "restored state differs from the fed one"
    );

    // Diverges at 2500: the anchor at 1024 is the longest that is a prefix.
    let mut forked = tokens[..2500].to_vec();
    forked.extend(toks(3, 100));
    let (n, fake) = restore(&archive, &forked);
    assert_eq!(n, 1024);
    assert_eq!(fake.state, Fake::fed(&tokens[..1024]));

    // The restored engine continues exactly like one that was fed the same tokens.
    let mut a = fake;
    let mut b = Fake {
        state: Fake::fed(&tokens[..1024]),
        mark: None,
    };
    for &t in &forked[1024..1100] {
        assert_eq!(
            a.step(t, false).unwrap().token,
            b.step(t, false).unwrap().token
        );
    }
    assert_eq!(a.state, b.state);

    // Diverging at 500: nothing. Exactly the archived prefix: only when asked for.
    let mut early = tokens[..500].to_vec();
    early.extend(toks(4, 100));
    assert_eq!(restore(&archive, &early).0, 0);
    let a = Archived::new(Fake::default(), Arc::clone(&archive), OPTS);
    assert_eq!(a.archived_prefix(&tokens[..1024], false), 0);
    assert_eq!(a.archived_prefix(&tokens[..1024], true), 1024);
    assert_eq!(a.archived_prefix(&tokens[..3000], false), 1024);
    assert_eq!(a.archived_prefix(&longer, false), 3000);
}

#[test]
fn a_torn_tail_keeps_everything_committed_before_it() {
    let dir = TempDir::new("torn");
    let tokens = toks(5, 3000);
    {
        let archive = open(dir.path(), FP, u64::MAX);
        write_conversation(&archive, &tokens);
    }
    let rows = dir.rows_file();
    let len = fs::metadata(&rows).unwrap().len();
    // Cut into the middle of the last record (the one that holds positions 2048..3000).
    let record = (32 + 952 * (4 + 2 * 2 * 16) + 8) as u64;
    fs::OpenOptions::new()
        .write(true)
        .open(&rows)
        .unwrap()
        .set_len(len - record / 2)
        .unwrap();
    let archive = open(dir.path(), FP, u64::MAX);
    // The tip at 3000 lost its rows and went; the anchor at 1024 stays; the file ends where the
    // last complete record does.
    assert_eq!(archive.snapshot_positions(), vec![1024]);
    assert_eq!(fs::metadata(&rows).unwrap().len(), len - record);
    let (n, fake) = restore(&archive, &tokens);
    assert_eq!(n, 1024);
    assert_eq!(fake.state, Fake::fed(&tokens[..1024]));
}

#[test]
fn a_header_cut_short_or_a_missing_trailer_is_ignored() {
    let dir = TempDir::new("trailer");
    let tokens = toks(6, 3000);
    {
        let archive = open(dir.path(), FP, u64::MAX);
        write_conversation(&archive, &tokens);
    }
    let rows = dir.rows_file();
    let len = fs::metadata(&rows).unwrap().len();
    // One byte missing from the last record: its trailer is incomplete, so the record is not
    // committed.
    fs::OpenOptions::new()
        .write(true)
        .open(&rows)
        .unwrap()
        .set_len(len - 1)
        .unwrap();
    let archive = open(dir.path(), FP, u64::MAX);
    assert_eq!(archive.snapshot_positions(), vec![1024]);
    drop(archive);
    // Cut inside the file header: the whole entry (and its snapshots) goes.
    fs::OpenOptions::new()
        .write(true)
        .open(&rows)
        .unwrap()
        .set_len(50)
        .unwrap();
    let archive = open(dir.path(), FP, u64::MAX);
    assert!(archive.snapshot_positions().is_empty());
    assert!(dir.files().is_empty(), "{:?}", dir.files());
}

#[test]
fn another_model_or_version_is_deleted_not_loaded() {
    let dir = TempDir::new("identity");
    let tokens = toks(7, 3000);
    {
        let archive = open(dir.path(), FP, u64::MAX);
        write_conversation(&archive, &tokens);
    }
    // A different model fingerprint.
    {
        let archive = open(dir.path(), FP + 1, u64::MAX);
        assert!(archive.snapshot_positions().is_empty());
        assert_eq!(archive.stats().entries, 0);
    }
    assert!(dir.files().is_empty(), "{:?}", dir.files());

    // A different state-format version, headers resealed so that only the version differs.
    let archive = open(dir.path(), FP, u64::MAX);
    write_conversation(&archive, &tokens);
    drop(archive);
    for name in dir.files() {
        let path = dir.path().join(name);
        let file = fs::OpenOptions::new()
            .write(true)
            .read(true)
            .open(&path)
            .unwrap();
        let mut header = vec![0u8; 128];
        file.read_exact_at(&mut header, 0).unwrap();
        header[8..12].copy_from_slice(&999u32.to_le_bytes());
        let sum = checksum(&header[..120]);
        header[120..].copy_from_slice(&sum.to_le_bytes());
        file.write_all_at(&header, 0).unwrap();
    }
    let archive = open(dir.path(), FP, u64::MAX);
    assert!(archive.snapshot_positions().is_empty());
    assert!(dir.files().is_empty(), "{:?}", dir.files());
}

#[test]
fn a_damaged_payload_is_found_on_load_and_deleted() {
    let dir = TempDir::new("damage");
    let tokens = toks(8, 3000);
    {
        let archive = open(dir.path(), FP, u64::MAX);
        write_conversation(&archive, &tokens);
    }
    // Flip a byte in the rows of the second record.
    let rows = dir.rows_file();
    let file = fs::OpenOptions::new()
        .write(true)
        .read(true)
        .open(&rows)
        .unwrap();
    let at = 128 + (32 + 1024 * (4 + 64) + 8) as u64 + 32 + 4096 + 100;
    let mut byte = [0u8];
    file.read_exact_at(&mut byte, at).unwrap();
    byte[0] ^= 0x55;
    file.write_all_at(&byte, at).unwrap();
    drop(file);

    let archive = open(dir.path(), FP, u64::MAX);
    // The scan reads headers only; the damage is caught when the rows are read for a restore.
    assert_eq!(archive.snapshot_positions(), vec![1024, 3000]);
    let mut longer = tokens.clone();
    longer.extend(toks(9, 10));
    let hit = archive.lookup(&longer, false).unwrap();
    assert_eq!(hit.position, 3000);
    let mut fake = Fake::default();
    let err = archive.restore(&hit, &longer, &mut fake).unwrap_err();
    assert!(matches!(err, RestoreError::Corrupt { .. }), "{err}");
    assert!(archive.lookup(&longer, false).is_none());
    assert!(dir.files().is_empty(), "{:?}", dir.files());
    // The wrapper falls back to "nothing archived".
    assert_eq!(restore(&archive, &longer).0, 0);
}

#[test]
fn the_budget_evicts_the_least_recently_used_conversation() {
    let dir = TempDir::new("budget");
    // One 3000-token conversation: rows ~ 3000 * 68 B plus two snapshots of a few hundred bytes.
    let one = 3000 * 68 + 2000;
    let archive = open(dir.path(), FP, (one * 5 / 2) as u64);
    let conversations: Vec<Vec<u32>> = (0..4).map(|i| toks(100 + i, 3000)).collect();
    for c in &conversations {
        write_conversation(&archive, c);
        // A distinct modification time per conversation, whatever the clock's resolution.
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let stats = archive.stats();
    assert!(stats.bytes <= (one * 5 / 2) as u64, "{stats:?}");
    assert_eq!(stats.entries, 2, "{stats:?}");
    let probe = |c: &Vec<u32>| {
        let mut p = c.clone();
        p.push(1);
        archive.lookup(&p, false).map(|h| h.position)
    };
    assert_eq!(probe(&conversations[0]), None);
    assert_eq!(probe(&conversations[1]), None);
    assert_eq!(probe(&conversations[2]), Some(3000));
    assert_eq!(probe(&conversations[3]), Some(3000));
    // The files are gone, not just the index.
    assert_eq!(
        dir.files().iter().filter(|n| n.ends_with(".rows")).count(),
        2
    );
}

#[test]
fn a_shared_prefix_is_stored_once_and_a_parent_outlives_its_children() {
    let dir = TempDir::new("branch");
    let archive = open(dir.path(), FP, u64::MAX);
    let prefix = toks(20, 2048);
    // Conversation A: the prefix, marked at its end, then its own continuation; B rewinds to the
    // mark and continues differently.
    // The shared prefix ends at an anchor, as the system prompt does (D-022: a mark that is not
    // one is dropped once the chain holds two newer snapshots).
    let mut a = Archived::new(Fake::default(), Arc::clone(&archive), OPTS);
    a.archive_anchor(Some(2048));
    a.feed_batched(&prefix[..1024]).unwrap();
    a.feed_batched(&prefix[1024..]).unwrap();
    a.mark().unwrap();
    let tail_a = toks(21, 600);
    a.feed_batched(&tail_a).unwrap();
    a.archive_sync();
    a.rewind_to_mark().unwrap();
    let tail_b = toks(22, 700);
    a.feed_batched(&tail_b).unwrap();
    a.archive_sync();
    drop(a);
    archive.flush();
    assert_eq!(archive.stats().entries, 2, "A and the child B");

    let with = |tail: &[u32]| {
        let mut p = prefix.clone();
        p.extend_from_slice(tail);
        p.push(7);
        p
    };
    let (n, fake) = restore(&archive, &with(&tail_a));
    assert_eq!(n, 2648);
    assert_eq!(fake.state, Fake::fed(&with(&tail_a)[..2648]));
    let (n, fake) = restore(&archive, &with(&tail_b));
    assert_eq!(n, 2748, "branch B restores through its parent's rows");
    assert_eq!(fake.state, Fake::fed(&with(&tail_b)[..2748]));
    // A prompt that shares only the prefix lands on the anchor (the snapshot at 2048).
    let (n, fake) = restore(&archive, &with(&toks(23, 10)));
    assert_eq!(n, 2048);
    assert_eq!(fake.state, Fake::fed(&prefix));

    // The rows of the prefix are in one file: the child's file holds only its own 700.
    let rows_files: Vec<_> = dir
        .files()
        .into_iter()
        .filter(|n| n.ends_with(".rows"))
        .collect();
    assert_eq!(rows_files.len(), 2);
    let sizes: Vec<u64> = rows_files
        .iter()
        .map(|n| fs::metadata(dir.path().join(n)).unwrap().len())
        .collect();
    assert!(sizes.iter().min().unwrap() < &(800 * 68 + 600), "{sizes:?}");
}

#[test]
fn damage_in_a_child_deletes_the_child_and_spares_its_parent_and_siblings() {
    let dir = TempDir::new("leaf");
    let archive = open(dir.path(), FP, u64::MAX);
    let prefix = toks(70, 2048);
    let mut a = Archived::new(Fake::default(), Arc::clone(&archive), OPTS);
    a.archive_anchor(Some(2048));
    a.feed_batched(&prefix).unwrap();
    a.mark().unwrap();
    let (tail_a, tail_b) = (toks(71, 600), toks(72, 700));
    a.feed_batched(&tail_a).unwrap();
    a.archive_sync();
    a.rewind_to_mark().unwrap();
    a.feed_batched(&tail_b).unwrap();
    a.archive_sync();
    drop(a);
    archive.flush();
    let with = |tail: &[u32]| {
        let mut p = prefix.clone();
        p.extend_from_slice(tail);
        p.push(7);
        p
    };
    // The child is the entry whose file starts after the prefix: the smaller of the two.
    let mut rows: Vec<_> = dir
        .files()
        .into_iter()
        .filter(|n| n.ends_with(".rows"))
        .collect();
    rows.sort_by_key(|n| fs::metadata(dir.path().join(n)).unwrap().len());
    let child = dir.path().join(&rows[0]);
    let file = fs::OpenOptions::new()
        .write(true)
        .read(true)
        .open(&child)
        .unwrap();
    let at = 128 + 32 + 4 * 700 + 100;
    let mut byte = [0u8];
    file.read_exact_at(&mut byte, at).unwrap();
    byte[0] ^= 0xff;
    file.write_all_at(&byte, at).unwrap();
    drop(file);
    // The next process: the first one is gone (and has released the directory).
    drop(archive);
    let archive = open(dir.path(), FP, u64::MAX);
    let prompt_b = with(&tail_b);
    let hit = archive.lookup(&prompt_b, false).unwrap();
    assert_eq!(hit.position, 2748);
    let err = archive
        .restore(&hit, &prompt_b, &mut Fake::default())
        .unwrap_err();
    assert!(
        matches!(err, RestoreError::Corrupt { entry: Some(_), .. }),
        "{err}"
    );
    assert!(!child.exists(), "the damaged child is deleted");
    // The parent and the prefix it holds are intact: A and the mark restore.
    let (n, fake) = restore(&archive, &with(&tail_a));
    assert_eq!(n, 2648);
    assert_eq!(fake.state, Fake::fed(&with(&tail_a)[..2648]));
    // What is left of B's branch falls back to the anchor at the end of the shared prefix.
    let (n, fake) = restore(&archive, &prompt_b);
    assert_eq!(n, 2048);
    assert_eq!(fake.state, Fake::fed(&prefix));
}

#[test]
fn a_parent_is_not_evicted_while_a_child_needs_it() {
    let dir = TempDir::new("parent");
    let prefix = toks(30, 2048);
    let one = 2048 * 68 + 1000;
    let archive = open(dir.path(), FP, (one * 3 / 2) as u64);
    let mut a = Archived::new(Fake::default(), Arc::clone(&archive), OPTS);
    a.archive_anchor(Some(2048));
    a.feed_batched(&prefix).unwrap();
    a.mark().unwrap();
    a.feed_batched(&toks(31, 600)).unwrap();
    a.rewind_to_mark().unwrap();
    a.feed_batched(&toks(32, 600)).unwrap();
    a.archive_sync();
    drop(a);
    archive.flush();
    // Over budget, but the only evictable entry is the child's sibling, and the parent has
    // children: whatever is left must still restore.
    let mut p = prefix.clone();
    p.extend(toks(32, 600));
    p.push(5);
    let hit = archive.lookup(&p, false);
    assert!(hit.is_some(), "{:?}", archive.stats());
    let (n, fake) = restore(&archive, &p);
    assert_eq!(n, hit.unwrap().position);
    assert_eq!(fake.state, Fake::fed(&p[..n]));
}

// ---- retention (D-022) ----

fn snap_files(dir: &TempDir) -> Vec<String> {
    dir.files()
        .into_iter()
        .filter(|n| n.ends_with(".snap"))
        .collect()
}

/// A session the way Claude Code drives the server: an anchored system prompt, then requests that
/// each rewind to the mark, feed 300 new tokens, mark, decode 20 tokens and end.
/// Returns every request's prompt and the snapshot files after each request.
fn run_session(
    archive: &Arc<Archive>,
    dir: &TempDir,
    requests: usize,
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let mut a = Archived::new(Fake::default(), Arc::clone(archive), OPTS);
    a.archive_anchor(Some(1024));
    let mut prompt = toks(90, 2048);
    a.feed_batched(&prompt[..1024]).unwrap();
    a.feed_batched(&prompt[1024..]).unwrap();
    let (mut prompts, mut counts) = (Vec::new(), Vec::new());
    for i in 0..requests {
        if i > 0 {
            a.rewind_to_mark().unwrap();
            let more = toks(100 + i as u32, 300);
            a.feed_batched(&more).unwrap();
            prompt.extend_from_slice(&more);
        }
        a.mark().unwrap();
        prompts.push(prompt.clone());
        let mut t = 7u32;
        for _ in 0..20 {
            t = a.step(t, false).unwrap().token;
        }
        a.archive_sync();
        archive.flush();
        counts.push(snap_files(dir).len());
    }
    drop(a);
    archive.flush();
    (prompts, counts)
}

#[test]
fn a_chain_keeps_its_anchor_and_two_snapshots_however_many_requests() {
    let dir = TempDir::new("retain");
    let archive = open(dir.path(), FP, u64::MAX);
    let (_, counts) = run_session(&archive, &dir, 8);
    // From the second request on: the anchor, the last mark and the last tip.
    assert!(counts[1..].iter().all(|&n| n == 3), "{counts:?}");
    let anchors = snap_files(&dir)
        .iter()
        .filter(|n| n.contains(".1024."))
        .count();
    assert_eq!(anchors, 1, "the anchor stays");
    assert_eq!(archive.stats().snapshots, 3);
}

#[test]
fn a_restart_restores_the_last_request_exactly_and_older_ones_fall_back() {
    let dir = TempDir::new("fallback");
    let prompts = {
        let archive = open(dir.path(), FP, u64::MAX);
        run_session(&archive, &dir, 6).0
    };
    let archive = open(dir.path(), FP, u64::MAX);
    assert_eq!(archive.stats().snapshots, 3, "retention survives a restart");
    // The last request's prompt, extended: its mark is kept, so nothing but the extension is fed.
    let last = prompts.last().unwrap();
    let mut next = last.clone();
    next.extend(toks(500, 40));
    let (n, fake) = restore(&archive, &next);
    assert_eq!(n, last.len());
    assert_eq!(fake.state, Fake::fed(&next[..n]));
    // A request that branches before every kept snapshot (here: the end of the third prompt, then
    // other tokens) falls back to the anchor and still reproduces the state exactly once the
    // rest of the prompt is fed.
    let early = &prompts[2];
    let mut branched = early.clone();
    branched.extend(toks(501, 200));
    let (n, mut fake) = restore(&archive, &branched);
    assert_eq!(
        n, 1024,
        "the nearest kept snapshot at or before the branch point"
    );
    assert_eq!(fake.state, Fake::fed(&branched[..n]));
    for &t in &branched[n..] {
        fake.state.feed(t);
    }
    assert_eq!(fake.state, Fake::fed(&branched));
}

#[test]
fn nothing_below_the_minimum_is_written() {
    let dir = TempDir::new("min");
    let archive = open(dir.path(), FP, u64::MAX);
    let opts = ArchiveOptions {
        min_tokens: 2000,
        ..OPTS
    };
    let mut a = Archived::new(Fake::default(), Arc::clone(&archive), opts);
    a.feed_batched(&toks(40, 1500)).unwrap();
    a.mark().unwrap();
    a.archive_sync();
    drop(a);
    archive.flush();
    assert_eq!(archive.stats().entries, 0);
    assert!(dir.files().is_empty());
}

#[test]
fn decode_rows_are_streamed_in_batches_and_the_session_tip_follows() {
    let dir = TempDir::new("decode");
    let archive = open(dir.path(), FP, u64::MAX);
    let prompt = toks(50, 1100);
    let mut a = Archived::new(Fake::default(), Arc::clone(&archive), OPTS);
    a.feed_batched(&prompt).unwrap();
    a.mark().unwrap();
    let mut t = 7u32;
    let mut all = prompt.clone();
    for _ in 0..21 {
        let step = a.step(t, false).unwrap();
        all.push(t);
        t = step.token;
    }
    a.archive_sync();
    drop(a);
    archive.flush();
    let mut p = all.clone();
    p.push(1);
    let (n, fake) = restore(&archive, &p);
    assert_eq!(n, 1121, "the end of the generation");
    assert_eq!(fake.state, Fake::fed(&all));
}

#[test]
fn the_directory_is_private() {
    let dir = TempDir::new("mode");
    let archive = open(dir.path(), FP, u64::MAX);
    write_conversation(&archive, &toks(60, 1500));
    assert_eq!(
        fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777,
        0o700
    );
    for name in dir.files() {
        let mode = fs::metadata(dir.path().join(&name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "{name}");
    }
    drop(archive);
    // A loose directory that holds only archive files is tightened, not refused.
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
    drop(Archive::open(dir.path(), FP, GEO, u64::MAX).unwrap());
    assert_eq!(
        fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777,
        0o700
    );
    // One that holds anything else (a home directory, say) is refused and left alone.
    fs::write(dir.path().join("notes.txt"), "mine").unwrap();
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
    let err = Archive::open(dir.path(), FP, GEO, u64::MAX)
        .err()
        .expect("refused")
        .to_string();
    assert!(err.contains("accessible to other users"), "{err}");
    assert_eq!(
        fs::metadata(dir.path()).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert!(dir.path().join("notes.txt").exists());
}

// ---- through the server ----

#[derive(Default)]
struct Collect(String);

impl inkling::server::Sink for Collect {
    fn delta(&mut self, delta: &inkling::generate::Delta, _: usize) -> Result<()> {
        self.0.push_str(&delta.text);
        Ok(())
    }
}

fn request(text: &str) -> inkling::server::ChatRequest {
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 40,
        "temperature": 0.7,
        "stream": false
    });
    inkling::server::parse_chat_request(body.to_string().as_bytes()).unwrap()
}

#[test]
fn the_server_reuses_the_archive_after_a_restart_and_reports_it() {
    let dir = TempDir::new("server");
    let first = format!("{}{}", "q".repeat(3000), "and then?");
    let second = format!("{}{}", "q".repeat(3000), "and another thing entirely");
    let (text_fresh, text_after_restart);
    {
        let archive = open(dir.path(), FP, u64::MAX);
        let mut backend = LocalBackend::new(
            Archived::new(Fake::default(), Arc::clone(&archive), OPTS),
            ByteCodec,
            MARKERS,
            vec![EOS],
        );
        let mut sink = Collect::default();
        let out = backend.run(&request(&first), &mut sink).unwrap();
        assert_eq!(out.reused_tokens, 0);
        drop(backend);
        archive.flush();
        // The same conversation without an archive, for the identity check below.
        let mut plain = LocalBackend::new(Fake::default(), ByteCodec, MARKERS, vec![EOS]);
        let mut sink = Collect::default();
        plain.run(&request(&second), &mut sink).unwrap();
        text_fresh = sink.0;
    }
    // A new process.
    let archive = open(dir.path(), FP, u64::MAX);
    let mut backend = LocalBackend::new(
        Archived::new(Fake::default(), Arc::clone(&archive), OPTS),
        ByteCodec,
        MARKERS,
        vec![EOS],
    );
    let mut sink = Collect::default();
    let out = backend.run(&request(&second), &mut sink).unwrap();
    text_after_restart = sink.0;
    // "user:" + 3000 q + "and another thing entirely" + "\n": the prompts share "user:" + 3000
    // q and the first letters of what follows; the archive holds the first prompt's mark (all but
    // the last token, down to a multiple of 8), whose tokens are not all shared, and the tip of
    // its generation: so the longest archived prefix that is a prefix of the new prompt is the
    // anchor-less state at the shared part. Whatever it is, it must be reported as reused.
    assert!(out.reused_tokens > 0, "{out:?}");
    assert_eq!(
        out.reused_tokens % 8,
        0,
        "restored at a position that is not a mark: {out:?}"
    );
    assert_eq!(
        text_after_restart, text_fresh,
        "an archive hit changed the answer"
    );
}

/// The mark a restore came from is the state the next restart needs again: retention must not
/// drop it in favour of the end-of-answer snapshots written after it (found on the real server:
/// the third start of the same prompt recomputed everything).
#[test]
fn the_snapshot_a_restore_used_survives_retention_across_restarts() {
    let dir = TempDir::new("reused-mark");
    let mut reused = Vec::new();
    for ending in ["a", "b", "c", "d"] {
        // A new process each time, and a prompt that differs only after the mark, so that every
        // round restores from the same mark and leaves a new end-of-answer snapshot.
        let prompt = format!("{}and then{ending}", "q".repeat(3000));
        let archive = open(dir.path(), FP, u64::MAX);
        let mut backend = LocalBackend::new(
            Archived::new(Fake::default(), Arc::clone(&archive), OPTS),
            ByteCodec,
            MARKERS,
            vec![EOS],
        );
        let mut sink = Collect::default();
        let out = backend.run(&request(&prompt), &mut sink).unwrap();
        reused.push(out.reused_tokens);
        drop(backend);
        archive.flush();
    }
    assert_eq!(reused[0], 0);
    assert!(reused[1] > 0, "{reused:?}");
    assert!(
        reused[2..].iter().all(|&r| r == reused[1]),
        "a later restart restored less than the first one: {reused:?}"
    );
}

// ---- the real model (ignored: minutes of GPU time, one test at a time) ----

mod real {
    use super::*;
    use inkling::generate::NativeEngine;
    use inkling::model::engine::{Engine, EngineOptions, Model};
    use inkling::tokenizer::Tokenizer;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    const CHUNK: usize = 1024;
    const GREEDY: usize = 100;

    fn english(tokenizer: &Tokenizer, tokens: usize) -> Vec<u32> {
        const WORDS: &str = "the of and to in is that it was for on are as with his they at be this from \
            have or by one had not but what all were when we there can an your which their said if do will \
            each about how up out them then she many some so these would other into has more her two like \
            him see time could no make than first been its who now people my made over did down only way \
            find use may water long little very after words called just where most know get through back \
            much before go good new write our used me man too any day same right look think also around \
            another came come work three word must because does part even place well such here take why \
            things help put years different away again off went old number great tell men say small every \
            found still between name should home big give air line set own under read last never us left \
            end along while might next sound below saw something thought both few those always looked show \
            large often together asked house don't world going want school important until form food keep \
            children feet land side without boy once animals life enough took sometimes four head above \
            kind began almost live page got earth need far hand high year mother light country father let \
            night picture being study second soon story since white ever paper hard near sentence better \
            best across during today however sure knew try told young sun thing whole hear example heard \
            several change answer room sea against top turned learn point city play toward five using \
            himself usually";
        let words: Vec<&str> = WORDS.split_whitespace().collect();
        let mut x = 12345u32;
        let mut text = String::new();
        let mut sentence = 0;
        while text.len() < tokens * 6 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let w = words[(x >> 12) as usize % words.len()];
            if sentence == 0 {
                let mut c = w.chars();
                text.extend(c.next().unwrap().to_uppercase());
                text.push_str(c.as_str());
            } else {
                text.push_str(w);
            }
            sentence += 1;
            if sentence > 6 + (x >> 28) as usize {
                text.push_str(". ");
                sentence = 0;
            } else {
                text.push(' ');
            }
        }
        let mut ids = tokenizer.encode(&text).unwrap();
        assert!(ids.len() >= tokens, "text too short");
        ids.truncate(tokens);
        ids
    }

    /// What `Generation::resume_marking` does with the head of a prompt: pieces that never cross
    /// a chunk of the unbroken prefill.
    fn feed_like_the_server(e: &mut impl TokenEngine, head: &[u32]) {
        let mut pos = e.position().unwrap();
        while pos < head.len() {
            let end = ((pos / CHUNK + 1) * CHUNK).min(head.len());
            e.feed_batched(&head[pos..end]).unwrap();
            pos = end;
        }
    }

    fn fnv(logits: &[f32]) -> u64 {
        logits.iter().fold(0xcbf29ce484222325u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3)
        })
    }

    /// Steps the last prompt token (keeping the logits) and decodes `GREEDY` tokens greedily the
    /// way the server does (the chained path).
    fn finish(e: &mut impl TokenEngine, last: u32) -> (u64, Vec<u32>) {
        let first = e.step(last, true).unwrap();
        let hash = fnv(first.logits.as_ref().unwrap());
        let mut out = vec![first.token];
        for _ in 1..GREEDY {
            out.push(e.step_greedy(*out.last().unwrap()).unwrap().token);
        }
        (hash, out)
    }

    fn engine(model: &Model, context: usize) -> Engine<'_> {
        Engine::new(
            model,
            EngineOptions {
                context,
                ..EngineOptions::default()
            },
        )
        .unwrap()
    }

    fn fingerprint(model_dir: &Path) -> u64 {
        inkling::archive::fingerprint(model_dir).unwrap()
    }

    fn identity_at(model: &Model, tokenizer: &Tokenizer, n: usize) {
        let dir = inkling::default_model_dir();
        let prompt = english(tokenizer, n);
        let head = &prompt[..n - 1];
        let last = prompt[n - 1];
        let anchor = (n - 150) / 8 * 8;
        let context = n + 256;

        // 0. No archive, no split: what the server computes without any of this.
        let (hash0, tokens0) = {
            let mut raw = engine(model, context);
            let mut e = NativeEngine::new(&mut raw, context);
            e.reset().unwrap();
            let started = Instant::now();
            feed_like_the_server(&mut e, head);
            eprintln!(
                "[n={n}] fresh prefill {:.1}s",
                started.elapsed().as_secs_f64()
            );
            finish(&mut e, last)
        };
        // 1. The in-memory restore point at the same split.
        let (hash1, tokens1) = {
            let mut raw = engine(model, context);
            let mut e = NativeEngine::new(&mut raw, context);
            e.reset().unwrap();
            feed_like_the_server(&mut e, &prompt[..anchor]);
            e.mark().unwrap();
            e.feed_batched(&toks(77, 40)).unwrap();
            e.rewind_to_mark().unwrap();
            feed_like_the_server(&mut e, head);
            finish(&mut e, last)
        };
        // 2. The archive: written by one process, read by the next.
        let tmp = TempDir::new(&format!("real{n}"));
        {
            let archive = Archive::open(
                tmp.path(),
                fingerprint(&dir),
                model_geometry(model, context),
                u64::MAX,
            )
            .unwrap();
            let mut raw = engine(model, context);
            let mut e = Archived::new(
                NativeEngine::new(&mut raw, context),
                Arc::clone(&archive),
                ArchiveOptions {
                    min_tokens: 0,
                    ..ArchiveOptions::default()
                },
            );
            e.reset().unwrap();
            e.archive_anchor(Some(anchor));
            let started = Instant::now();
            feed_like_the_server(&mut e, head);
            let (hash, tokens) = finish(&mut e, last);
            eprintln!(
                "[n={n}] prefill + decode with archiving on {:.1}s",
                started.elapsed().as_secs_f64()
            );
            assert_eq!(
                tokens, tokens0,
                "archiving on changed the first run's tokens"
            );
            assert_eq!(hash, hash0, "archiving on changed the first run's logits");
            e.archive_sync();
            drop(e);
            archive.flush();
            let stats = archive.stats();
            eprintln!(
                "[n={n}] archive: {} entries, {} snapshots, {:.1} MB",
                stats.entries,
                stats.snapshots,
                stats.bytes as f64 / 1e6
            );
        }
        let archive = Archive::open(
            tmp.path(),
            fingerprint(&dir),
            model_geometry(model, context),
            u64::MAX,
        )
        .unwrap();
        let mut raw = engine(model, context);
        let mut e = Archived::new(
            NativeEngine::new(&mut raw, context),
            archive,
            ArchiveOptions {
                min_tokens: 0,
                ..ArchiveOptions::default()
            },
        );
        e.reset().unwrap();
        let started = Instant::now();
        let restored = e.restore_archived(&prompt, false).unwrap();
        eprintln!(
            "[n={n}] restore of {restored} tokens {:.3}s",
            started.elapsed().as_secs_f64()
        );
        assert_eq!(
            restored, anchor,
            "the anchor is the longest archived prefix"
        );
        let tail = Instant::now();
        feed_like_the_server(&mut e, head);
        let (hash2, tokens2) = finish(&mut e, last);
        eprintln!(
            "[n={n}] tail of {} tokens + {GREEDY} decoded {:.2}s",
            n - anchor,
            tail.elapsed().as_secs_f64()
        );
        eprintln!("[n={n}] logits hash: fresh {hash0:016x}, in-memory rewind {hash1:016x}, archive {hash2:016x}");
        assert_eq!(
            hash2, hash1,
            "logits after restore + tail differ from the in-memory rewind path"
        );
        assert_eq!(
            tokens1, tokens0,
            "the in-memory split differs from the unbroken prefill"
        );
        assert_eq!(
            tokens2, tokens0,
            "the continuation after a restore differs from the one without the archive"
        );
        assert_eq!(
            hash2, hash0,
            "logits after restore + tail differ from the unbroken prefill"
        );
    }

    fn model_geometry(model: &Model, context: usize) -> ArchiveGeometry {
        let _ = model;
        // The geometry is a property of the model; any engine states it.
        let _ = context;
        GEOMETRY.get().copied().expect("geometry set by the test")
    }

    static GEOMETRY: std::sync::OnceLock<ArchiveGeometry> = std::sync::OnceLock::new();

    /// Records the geometry of the real model. Several tests of this module call it in the same
    /// process (`cargo test -- --ignored` runs them one after another), so the second call must find
    /// the same value rather than fail.
    fn set_geometry(g: ArchiveGeometry) {
        assert_eq!(*GEOMETRY.get_or_init(|| g), g);
    }

    #[test]
    #[ignore = "real model; about 6 minutes of GPU time"]
    fn real_continuations_are_identical_with_the_archive_at_500_3000_and_23000_tokens() {
        let dir = inkling::default_model_dir();
        let model = Model::open(&dir).unwrap();
        let tokenizer = Tokenizer::open(&dir).unwrap();
        let probe = engine(&model, 1024);
        set_geometry(probe.archive_geometry());
        drop(probe);
        for n in [500, 3000, 23000] {
            identity_at(&model, &tokenizer, n);
        }
    }

    // ---- what archiving costs (D-020: prefill at 512 and 30 000 tokens, decode at short context) ----

    fn english_seeded(tokenizer: &Tokenizer, tokens: usize, seed: u32) -> Vec<u32> {
        // The same word bank as `english`, another stream of words per seed.
        let mut ids = english(tokenizer, tokens + 64 + (seed as usize % 7));
        ids.rotate_left(seed as usize % 31);
        ids.truncate(tokens);
        for (i, id) in ids.iter_mut().enumerate().take(8) {
            *id = (*id + seed + i as u32) % 100_000 + 1000; // a distinct start: no shared prefix between runs
        }
        ids
    }

    /// Feeds like `Generation::resume_marking` with a restore point at the head's end (a multiple of
    /// 8) and steps the last token: the time to the first token of a fresh prompt.
    fn first_token(e: &mut impl TokenEngine, prompt: &[u32]) -> Duration {
        let started = Instant::now();
        e.reset().unwrap();
        let head = &prompt[..prompt.len() - 1];
        let mark_at = head.len() / 8 * 8;
        let mut pos = 0;
        while pos < head.len() {
            let mut end = ((pos / CHUNK + 1) * CHUNK).min(head.len());
            if pos < mark_at && mark_at < end {
                end = mark_at;
            }
            e.feed_batched(&head[pos..end]).unwrap();
            pos = end;
            if pos == mark_at {
                e.mark().unwrap();
            }
        }
        e.step(prompt[prompt.len() - 1], false).unwrap();
        started.elapsed()
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    }

    fn overhead_prefill(
        model: &Model,
        tokenizer: &Tokenizer,
        n: usize,
        runs: usize,
        min_tokens: usize,
    ) {
        let dir = inkling::default_model_dir();
        let context = n + 64;
        let mut raw = engine(model, context);
        let tmp = TempDir::new(&format!("overhead{n}"));
        let archive = Archive::open(
            tmp.path(),
            fingerprint(&dir),
            raw.archive_geometry(),
            u64::MAX,
        )
        .unwrap();
        let options = ArchiveOptions {
            min_tokens,
            ..ArchiveOptions::default()
        };
        let (mut on, mut off) = (Vec::new(), Vec::new());
        let mut engine_ = NativeEngine::new(&mut raw, context);
        // Set-up costs of the first run (pipelines, scratch) are not measured.
        first_token(&mut engine_, &english_seeded(tokenizer, n.min(600), 999));
        let mut archived = Archived::new(engine_, Arc::clone(&archive), options);
        first_token(&mut archived, &english_seeded(tokenizer, n.min(600), 998));
        archived.archive_sync();
        archive.flush();
        for run in 0..runs {
            // A B B A A B ...: the slot of a mode alternates, so drift and warm-up average out.
            let order = if run % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for with_archive in order {
                let prompt = english_seeded(tokenizer, n, run as u32 * 2 + u32::from(with_archive));
                if with_archive {
                    archived.archive_anchor(Some(n * 99 / 100 / 8 * 8));
                    let t = first_token(&mut archived, &prompt).as_secs_f64();
                    archived.archive_sync();
                    archive.flush(); // outside the timer: the writer finishes before the next run
                    on.push(t);
                } else {
                    off.push(first_token(archived.inner_mut(), &prompt).as_secs_f64());
                }
            }
        }
        let (a, b) = (median(&mut on.clone()), median(&mut off.clone()));
        eprintln!(
            "[prefill n={n}, archive min {min_tokens}] on {:?}\n[prefill n={n}] off {:?}\n[prefill n={n}] median on {a:.3} s, off {b:.3} s, on/off {:.4}",
            on.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>(),
            off.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>(),
            a / b
        );
    }

    fn overhead_decode(model: &Model, tokenizer: &Tokenizer, runs: usize, min_tokens: usize) {
        let dir = inkling::default_model_dir();
        let context = 1024;
        let mut raw = engine(model, context);
        let tmp = TempDir::new("overhead-decode");
        let archive = Archive::open(
            tmp.path(),
            fingerprint(&dir),
            raw.archive_geometry(),
            u64::MAX,
        )
        .unwrap();
        let options = ArchiveOptions {
            min_tokens,
            ..ArchiveOptions::default()
        };
        let engine_ = NativeEngine::new(&mut raw, context);
        let mut archived = Archived::new(engine_, Arc::clone(&archive), options);
        let decode = |e: &mut dyn FnMut(u32) -> u32, first: u32| {
            let started = Instant::now();
            let mut t = first;
            for _ in 0..300 {
                t = e(t);
            }
            300.0 / started.elapsed().as_secs_f64()
        };
        let (mut on, mut off) = (Vec::new(), Vec::new());
        for run in 0..runs + 1 {
            let order = if run % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for with_archive in order {
                let prompt =
                    english_seeded(tokenizer, 200, run as u32 * 2 + u32::from(with_archive));
                let rate = if with_archive {
                    archived.archive_anchor(None);
                    archived.reset().unwrap();
                    archived.feed_batched(&prompt[..199]).unwrap();
                    let first = archived.step(prompt[199], false).unwrap().token;
                    let rate = decode(&mut |t| archived.step_greedy(t).unwrap().token, first);
                    archived.archive_sync();
                    archive.flush();
                    rate
                } else {
                    let bare = archived.inner_mut();
                    bare.reset().unwrap();
                    bare.feed_batched(&prompt[..199]).unwrap();
                    let first = bare.step(prompt[199], false).unwrap().token;
                    decode(&mut |t| bare.step_greedy(t).unwrap().token, first)
                };
                if run > 0 {
                    if with_archive {
                        on.push(rate)
                    } else {
                        off.push(rate)
                    }
                }
            }
        }
        let (a, b) = (median(&mut on.clone()), median(&mut off.clone()));
        eprintln!(
            "[decode, 200-token prompt, archive min {min_tokens}] on {:?}\n[decode] off {:?}\n[decode] median on {a:.2} tok/s, off {b:.2} tok/s, on/off {:.4}",
            on.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>(),
            off.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>(),
            a / b
        );
    }

    /// One request the way the server drives the engine: the rest of the prompt is fed with the
    /// restore point near the head's end, the last token stepped, 20 tokens decoded, the archive
    /// synced, and the engine rewound to its restore point. Returns the restore point.
    fn serve_request(e: &mut impl TokenEngine, prompt: &[u32]) -> usize {
        let head = &prompt[..prompt.len() - 1];
        let mark_at = head.len() / 8 * 8;
        let mut pos = e.position().unwrap();
        let mut marked = false;
        loop {
            if pos == mark_at && !marked {
                e.mark().unwrap();
                marked = true;
            }
            if pos >= head.len() {
                break;
            }
            let mut end = ((pos / CHUNK + 1) * CHUNK).min(head.len());
            if !marked && pos < mark_at && mark_at < end {
                end = mark_at;
            }
            e.feed_batched(&head[pos..end]).unwrap();
            pos = end;
        }
        let mut t = e.step(prompt[prompt.len() - 1], false).unwrap().token;
        for _ in 0..20 {
            t = e.step_greedy(t).unwrap().token;
        }
        e.archive_sync();
        mark_at
    }

    fn dir_bytes(dir: &Path) -> u64 {
        fs::read_dir(dir)
            .unwrap()
            .map(|f| f.unwrap().metadata().unwrap().len())
            .sum()
    }

    /// D-022 on the real model: a 23 000-token conversation of five requests (each extends the
    /// last by 200 tokens) stops adding snapshots after the second request, and after a restart
    /// the last request's prefix is restored in at most 3 s (D-020's bound).
    #[test]
    #[ignore = "real model; about 4 minutes of GPU time"]
    fn real_retention_bounds_the_archive_and_a_restart_still_restores_the_last_request() {
        let dir = inkling::default_model_dir();
        let model = Model::open(&dir).unwrap();
        let tokenizer = Tokenizer::open(&dir).unwrap();
        let context = 24_000;
        let probe = engine(&model, 1024);
        set_geometry(probe.archive_geometry());
        drop(probe);
        let tmp = TempDir::new("real-retention");
        let full = english(&tokenizer, 23_000 + 5 * 200 + 400);
        let opts = ArchiveOptions::default();
        let mut sizes = Vec::new();
        let last_prompt;
        {
            let archive = Archive::open(
                tmp.path(),
                fingerprint(&dir),
                model_geometry(&model, context),
                u64::MAX,
            )
            .unwrap();
            let mut raw = engine(&model, context);
            let mut e = Archived::new(
                NativeEngine::new(&mut raw, context),
                Arc::clone(&archive),
                opts,
            );
            e.reset().unwrap();
            e.archive_anchor(Some(2048));
            let mut len = 23_000;
            for request in 0..5 {
                if request > 0 {
                    e.rewind_to_mark().unwrap();
                    len += 200;
                }
                let started = Instant::now();
                serve_request(&mut e, &full[..len]);
                archive.flush();
                let stats = archive.stats();
                sizes.push((dir_bytes(tmp.path()), stats.snapshots));
                eprintln!(
                    "[request {request}] {:.1}s, archive {:.1} MB, {} snapshots, {} entries",
                    started.elapsed().as_secs_f64(),
                    dir_bytes(tmp.path()) as f64 / 1e6,
                    stats.snapshots,
                    stats.entries
                );
            }
            last_prompt = full[..len].to_vec();
        }
        for w in sizes.windows(2).skip(1) {
            eprintln!(
                "[bytes added by a request] {:.1} MB, snapshots {} -> {}",
                (w[1].0 as f64 - w[0].0 as f64) / 1e6,
                w[0].1,
                w[1].1
            );
            assert_eq!(
                w[0].1, w[1].1,
                "the snapshot count of the chain keeps growing"
            );
        }
        // Restart: a new request extends the last prompt by 150 tokens.
        let archive = Archive::open(
            tmp.path(),
            fingerprint(&dir),
            model_geometry(&model, context),
            u64::MAX,
        )
        .unwrap();
        let mut raw = engine(&model, context);
        let mut e = Archived::new(NativeEngine::new(&mut raw, context), archive, opts);
        e.reset().unwrap();
        let mut next = last_prompt.clone();
        next.extend_from_slice(&full[last_prompt.len()..last_prompt.len() + 150]);
        let started = Instant::now();
        let restored = e.restore_archived(&next, false).unwrap();
        let restore_time = started.elapsed();
        let head = &next[..next.len() - 1];
        let tail_started = Instant::now();
        feed_like_the_server(&mut e, head);
        let tail_time = tail_started.elapsed();
        e.step(next[next.len() - 1], false).unwrap();
        let ttft = started.elapsed();
        eprintln!(
            "[restart] tail of {} tokens fed in {:.2}s (cold engine: first use of every kernel)",
            head.len() - restored,
            tail_time.as_secs_f64()
        );
        eprintln!(
            "[restart] restored {restored} of {} tokens in {:.2}s, first token after {:.2}s",
            next.len(),
            restore_time.as_secs_f64(),
            ttft.as_secs_f64()
        );
        assert!(
            restored >= last_prompt.len() - 8,
            "restored only {restored}"
        );
        assert!(
            ttft <= Duration::from_secs(3),
            "time to first token {ttft:?}"
        );
    }

    #[test]
    #[ignore = "real model; GPU time: about 5 minutes for 512 and decode, 20 for 30 000 tokens (INKLING_OVERHEAD_30000=1)"]
    fn real_overhead_of_archiving() {
        let dir = inkling::default_model_dir();
        let model = Model::open(&dir).unwrap();
        let tokenizer = Tokenizer::open(&dir).unwrap();
        overhead_prefill(&model, &tokenizer, 512, 9, 0);
        overhead_prefill(&model, &tokenizer, 512, 9, 1024);
        overhead_decode(&model, &tokenizer, 7, 0);
        if std::env::var_os("INKLING_OVERHEAD_30000").is_some() {
            overhead_prefill(&model, &tokenizer, 30000, 5, 0);
        }
    }

    // ---- the server process ----

    struct Server {
        child: Child,
        port: u16,
    }

    impl Server {
        fn start(archive: Option<&Path>) -> Self {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_inkling"));
            cmd.args(["serve", "--port", "0", "--side-lanes", "0"]);
            if let Some(dir) = archive {
                cmd.arg("--archive").arg(dir);
            }
            cmd.env("INKLING_LOG_REQUESTS", "1")
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            let mut child = cmd.spawn().unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap());
            let mut port = 0;
            loop {
                let mut line = String::new();
                assert!(
                    lines.read_line(&mut line).unwrap() > 0,
                    "the server ended before it was ready"
                );
                if let Some(rest) = line.trim().strip_prefix("listening on http://") {
                    port = rest.rsplit(':').next().unwrap().parse().unwrap();
                }
                if line.trim() == "ready" {
                    break;
                }
            }
            // Keep draining stdout so the child never blocks on a full pipe.
            std::thread::spawn(move || {
                let mut sink = Vec::new();
                let _ = lines.read_to_end(&mut sink);
            });
            Self { child, port }
        }

        fn post(&self, body: &serde_json::Value) -> Option<serde_json::Value> {
            let mut s = TcpStream::connect(("127.0.0.1", self.port)).ok()?;
            let body = body.to_string();
            write!(
                s,
                "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .ok()?;
            let mut raw = Vec::new();
            s.read_to_end(&mut raw).ok()?;
            let at = raw.windows(4).position(|w| w == b"\r\n\r\n")? + 4;
            let text = String::from_utf8_lossy(&raw[at..]).into_owned();
            let start = text.find('{')?;
            let end = text.rfind('}')?;
            serde_json::from_str(&text[start..=end]).ok()
        }
    }

    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn message(system: &str, question: &str) -> serde_json::Value {
        serde_json::json!({
            "model": "inkling",
            "max_tokens": 40,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": question}]
        })
    }

    #[test]
    #[ignore = "real model; starts three servers, about 5 minutes"]
    fn real_kill_during_prefill_restores_up_to_the_last_committed_chunk() {
        let model_dir = inkling::default_model_dir();
        let tokenizer = Tokenizer::open(&model_dir).unwrap();
        let system = tokenizer.decode(&english(&tokenizer, 9000)).unwrap();
        let tmp = TempDir::new("kill");
        let request = message(&system, "Summarise the text above in one sentence.");

        // First server: killed once a few chunks have been committed.
        let mut first = Server::start(Some(tmp.path()));
        let port = first.port;
        let body = request.clone();
        let sender = std::thread::spawn(move || {
            let s = Server {
                child: Command::new("true").spawn().unwrap(),
                port,
            };
            s.post(&body)
        });
        let started = Instant::now();
        loop {
            let snaps: Vec<usize> = tmp
                .files()
                .iter()
                .filter(|n| n.ends_with(".snap"))
                .filter_map(|n| n.split('.').nth(1)?.parse().ok())
                .collect();
            if snaps.iter().any(|&p| p >= 3 * CHUNK) {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(120),
                "no snapshot after 3 chunks"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        first.child.kill().unwrap();
        first.child.wait().unwrap();
        let _ = sender.join();
        let snaps: Vec<usize> = tmp
            .files()
            .iter()
            .filter(|n| n.ends_with(".snap"))
            .filter_map(|n| n.split('.').nth(1)?.parse().ok())
            .collect();
        let expected = *snaps.iter().max().unwrap();
        eprintln!(
            "killed with snapshots at {snaps:?}; rows file {} bytes",
            fs::metadata(tmp.rows_file()).unwrap().len()
        );
        drop(first);

        // Second server, same directory: restores to the snapshot, continues, answers.
        let second = Server::start(Some(tmp.path()));
        let started = Instant::now();
        let answer = second.post(&request).expect("answer");
        eprintln!(
            "restored request took {:.1}s",
            started.elapsed().as_secs_f64()
        );
        let reused = answer["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize;
        assert_eq!(
            reused, expected,
            "restored to the last committed snapshot: {answer}"
        );
        let text_archive = answer["content"][0]["text"].as_str().unwrap().to_owned();
        drop(second);

        // Third, no archive: the same request from scratch.
        let third = Server::start(None);
        let answer = third.post(&request).expect("answer");
        assert_eq!(
            answer["usage"]["cache_read_input_tokens"].as_u64().unwrap(),
            0
        );
        assert_eq!(
            answer["content"][0]["text"].as_str().unwrap(),
            text_archive,
            "the archive changed the answer"
        );
    }
}

/// A same-sized checkpoint swap (a fine-tune, an in-place update) changes the fingerprint: the
/// tensor bytes are sampled, not only the file sizes.
#[test]
fn fingerprint_sees_a_same_sized_change_of_the_tensor_bytes() {
    let tmp = TempDir::new("fingerprint");
    let dir = tmp.path();
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), b"{}").unwrap();
    fs::write(dir.join("model.safetensors.index.json"), b"{}").unwrap();
    let header = br#"{"w":{"dtype":"U8","shape":[1048576],"data_offsets":[0,1048576]}}"#;
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend_from_slice(header);
    let data_start = shard.len();
    shard.extend((0..1_048_576u32).map(|i| (i % 251) as u8));
    let path = dir.join("model-00001-of-00001.safetensors");
    fs::write(&path, &shard).unwrap();
    let before = inkling::archive::fingerprint(dir).unwrap();
    assert_eq!(
        before,
        inkling::archive::fingerprint(dir).unwrap(),
        "deterministic"
    );
    for at in [data_start, data_start + 524_288, shard.len() - 1] {
        let mut changed = shard.clone();
        changed[at] ^= 1;
        fs::write(&path, &changed).unwrap();
        assert_ne!(
            before,
            inkling::archive::fingerprint(dir).unwrap(),
            "a flipped byte at {at} is seen"
        );
    }
    // The header too (same length: a dtype changed).
    let mut changed = shard.clone();
    changed[8 + header.iter().position(|&b| b == b'U').unwrap()] = b'I';
    fs::write(&path, &changed).unwrap();
    assert_ne!(before, inkling::archive::fingerprint(dir).unwrap());
}

/// A second process cannot open an archive directory that is in use: it would delete the first
/// one's temporary files and truncate the rows files it appends to.
#[test]
fn a_directory_in_use_is_refused_until_released() {
    let dir = TempDir::new("locked");
    let first = open(dir.path(), FP, u64::MAX);
    let second = Archive::open(dir.path(), FP, GEO, u64::MAX);
    assert!(second.is_err());
    assert!(format!("{:#}", second.err().unwrap()).contains("in use"));
    drop(first);
    let _again = open(dir.path(), FP, u64::MAX);
}
