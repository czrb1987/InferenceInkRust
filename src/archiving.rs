//! [`Archived`]: a [`TokenEngine`] that streams the state of what it is fed into the archive
//! (`crate::archive`) and can restore it.
//!
//! The wrapper sees every token that goes in (`feed*`, `step*`), so it knows the token ids of the
//! sequence without the caller's help, and it sees the engine's restore point (`mark`,
//! `rewind_to_mark`), which is what decides where an entry branches. It never changes what the
//! engine computes: it only reads rows and snapshots out of the engine's buffers between calls and
//! hands them to the writer thread.
//!
//! # Which positions can be restored exactly
//!
//! A snapshot at position `P` restores the state bit for bit (the same bytes are written back that
//! were read). What the state *means* for the continuation is the same as for the in-memory
//! restore point: feeding the rest of a prompt after a restore gives the logits of the unbroken
//! batched prefill if the pieces start at multiples of 8 tokens and a short piece goes through the
//! batched path (measured, LOOP 36). So the archive takes snapshots only where a feed piece ended:
//!
//! * at the end of a prefill piece that is a multiple of 8 (chunk ends, the engine's mark, the
//!   anchor of a shared prefix): restoring there and feeding the tail with pieces that start at
//!   `P` is what the unbroken prefill does; the continuation equals the one from a fresh prefill;
//! * at the end of a generation (the sequence's tip, any position): restoring there equals the
//!   in-memory continuation of the session (which already is not the fresh prefill of the same
//!   tokens, because the generated tokens were decoded one by one, not batched).
//!
//! A position inside a batched chunk has no state of its own (the chunk is one computation), and
//! a position that is not a multiple of 8 would start the next piece off the 8-grid: neither is
//! offered.

use std::sync::Arc;

use anyhow::Result;

use crate::archive::{prefix_hash, Archive, ArchiveGeometry, Pin, RestoreError, SnapKind, StateIo};
use crate::generate::{NativeEngine, Step, TokenEngine};

/// Tuning of what is written.
#[derive(Debug, Clone, Copy)]
pub struct ArchiveOptions {
    /// A sequence shorter than this is not archived at all (a title request, a short subagent):
    /// re-prefilling it costs less than the disk traffic.
    pub min_tokens: usize,
    /// During a prefill, a snapshot is taken at a chunk end when this many tokens have passed
    /// since the last one: it bounds what an interrupted prefill loses. The K/V rows are queued
    /// after every piece regardless.
    pub snapshot_every: usize,
    /// While decoding, rows are queued in batches of this many tokens.
    pub decode_batch: usize,
}

impl Default for ArchiveOptions {
    fn default() -> Self {
        Self {
            min_tokens: 1024,
            snapshot_every: 1024,
            decode_batch: 32,
        }
    }
}

/// Shortest prefill piece that gets a periodic snapshot (a smaller one is a tail, not a chunk).
const TIP_PIECE_MIN: usize = 256;

/// The engine's restore point as the archive sees it.
struct MarkInfo {
    pos: usize,
    /// The entry that holds rows `0..pos` (pinned while the mark lives), if the sequence was
    /// archived by then.
    pin: Option<Arc<Pin>>,
}

pub struct Archived<E: TokenEngine + StateIo> {
    inner: E,
    archive: Arc<Archive>,
    options: ArchiveOptions,
    /// The tokens fed since the sequence began (what the engine holds).
    tokens: Vec<u32>,
    /// The entry rows are appended to, once there is one.
    entry: Option<u64>,
    /// Where the next entry branches from (rows `0..base` live in `parent`'s chain).
    parent: Option<Arc<Pin>>,
    base: usize,
    /// Rows `base..sent` have been queued.
    sent: usize,
    mark: Option<MarkInfo>,
    /// Position of the last snapshot of this sequence.
    last_snapshot: usize,
    anchor: Option<usize>,
    /// The archive failed for this sequence: nothing more is written until the next reset.
    disabled: bool,
    /// Engine-thread time spent copying rows and snapshots out of the engine since the request
    /// began: (before the generation, after it). Logged with `INKLING_LOG_REQUESTS`.
    spent: [std::time::Duration; 2],
    synced: bool,
}

impl<E: TokenEngine + StateIo> Archived<E> {
    pub fn new(inner: E, archive: Arc<Archive>, options: ArchiveOptions) -> Self {
        Self {
            inner,
            archive,
            options,
            tokens: Vec::new(),
            entry: None,
            parent: None,
            base: 0,
            sent: 0,
            mark: None,
            last_snapshot: 0,
            anchor: None,
            disabled: false,
            spent: Default::default(),
            synced: false,
        }
    }

    pub fn inner(&self) -> &E {
        &self.inner
    }

    /// The engine itself, for a caller that wants to step it without the archive seeing (after
    /// which the wrapper's bookkeeping is stale until the next `reset`).
    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.inner
    }

    fn forget_sequence(&mut self) {
        if let Some(entry) = self.entry.take() {
            self.archive.close_entry(entry);
        }
        self.tokens.clear();
        self.parent = None;
        self.base = 0;
        self.sent = 0;
        self.mark = None;
        self.last_snapshot = 0;
        self.disabled = false;
    }

    fn ensure_entry(&mut self) -> Option<u64> {
        if self.disabled {
            return None;
        }
        if self.entry.is_none() {
            match self.archive.begin_entry(self.parent.as_deref(), self.base) {
                Ok(id) => self.entry = Some(id),
                Err(e) => {
                    eprintln!("[archive] not archiving this sequence: {e:#}");
                    self.disabled = true;
                }
            }
        }
        self.entry
    }

    /// Queues the rows fed since the last call.
    fn flush_rows(&mut self) {
        let pos = self.tokens.len();
        if self.disabled || pos < self.options.min_tokens || self.sent >= pos {
            return;
        }
        let Some(entry) = self.ensure_entry() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut rows = self.archive.take_buffer();
        let exported = self.inner.export_rows(self.sent, pos, &mut rows);
        self.spent[usize::from(self.synced)] += started.elapsed();
        match exported {
            Ok(()) => {
                self.archive
                    .append(entry, self.sent, &self.tokens[self.sent..pos], rows);
                self.sent = pos;
            }
            Err(e) => {
                eprintln!("[archive] reading rows {}..{pos}: {e:#}", self.sent);
                self.disabled = true;
            }
        }
    }

    /// Queues the state at the current position as a snapshot (the rows go first).
    fn snapshot(&mut self, kind: SnapKind) {
        let pos = self.tokens.len();
        if self.disabled || pos < self.options.min_tokens || !self.inner.can_snapshot() {
            return;
        }
        if self.archive.has_snapshot_at(&self.tokens) {
            self.last_snapshot = pos;
            return;
        }
        self.flush_rows();
        let Some(entry) = self.entry else { return };
        let started = std::time::Instant::now();
        let mut payload = self.archive.take_buffer();
        let exported = self.inner.export_snapshot(&mut payload);
        self.spent[usize::from(self.synced)] += started.elapsed();
        match exported {
            Ok(at) if at == pos => {
                let hash = prefix_hash(&self.tokens);
                self.archive.snapshot(entry, pos, kind, hash, payload);
                self.last_snapshot = pos;
            }
            Ok(at) => eprintln!("[archive] the engine is at {at}, not {pos}: no snapshot"),
            Err(e) => eprintln!("[archive] snapshot at {pos}: {e:#}"),
        }
    }

    /// After a prefill piece of `piece` tokens ended at the current position.
    fn after_prefill(&mut self, piece: usize) {
        self.flush_rows();
        let pos = self.tokens.len();
        if self.anchor == Some(pos) {
            self.anchor = None;
            self.snapshot(SnapKind::Anchor);
        } else if piece >= TIP_PIECE_MIN
            && pos.is_multiple_of(8)
            && pos >= self.last_snapshot + self.options.snapshot_every
        {
            self.snapshot(SnapKind::Tip);
        }
    }

    fn after_step(&mut self) {
        if self.tokens.len() >= self.sent + self.options.decode_batch {
            self.flush_rows();
        }
    }

    /// Feeds `tokens` through `feed`, in two pieces when the anchor falls strictly inside (the
    /// split is at a multiple of 8, which the unbroken chunk does not notice: LOOP 36).
    fn feed_in_pieces(
        &mut self,
        tokens: &[u32],
        feed: fn(&mut E, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let pos = self.tokens.len();
        if let Some(at) = self
            .anchor
            .filter(|&at| at > pos && at < pos + tokens.len() && at.is_multiple_of(8))
        {
            let (first, rest) = tokens.split_at(at - pos);
            self.feed_piece(first, feed)?;
            return self.feed_piece(rest, feed);
        }
        self.feed_piece(tokens, feed)
    }

    fn feed_piece(&mut self, tokens: &[u32], feed: fn(&mut E, &[u32]) -> Result<()>) -> Result<()> {
        feed(&mut self.inner, tokens)?;
        self.tokens.extend_from_slice(tokens);
        self.after_prefill(tokens.len());
        Ok(())
    }
}

impl<E: TokenEngine + StateIo> Drop for Archived<E> {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            self.archive.close_entry(entry);
        }
    }
}

impl<E: TokenEngine + StateIo> TokenEngine for Archived<E> {
    fn reset(&mut self) -> Result<()> {
        self.forget_sequence();
        self.inner.reset()
    }

    fn feed(&mut self, token: u32) -> Result<()> {
        self.inner.feed(token)?;
        self.tokens.push(token);
        self.after_step();
        Ok(())
    }

    fn feed_many(&mut self, tokens: &[u32]) -> Result<()> {
        // Never split: a piece of fewer than 10 tokens is stepped by the native engine, which is
        // not what the unbroken chunk computes (LOOP 36), so a split inside would change numbers.
        self.feed_piece(tokens, |e, t| e.feed_many(t))
    }

    fn feed_batched(&mut self, tokens: &[u32]) -> Result<()> {
        self.feed_in_pieces(tokens, |e, t| e.feed_batched(t))
    }

    fn step(&mut self, token: u32, logits: bool) -> Result<Step> {
        let step = self.inner.step(token, logits)?;
        self.tokens.push(token);
        self.after_step();
        Ok(step)
    }

    fn step_greedy(&mut self, token: u32) -> Result<Step> {
        let step = self.inner.step_greedy(token)?;
        self.tokens.push(token);
        self.after_step();
        Ok(step)
    }

    fn context(&self) -> usize {
        self.inner.context()
    }

    fn position(&self) -> Option<usize> {
        self.inner.position()
    }

    fn marked_position(&self) -> Option<usize> {
        self.inner.marked_position()
    }

    fn mark(&mut self) -> Result<()> {
        self.inner.mark()?;
        // The rows up to the restore point are queued now, so that an entry can branch from it.
        self.flush_rows();
        let pos = self.tokens.len();
        self.mark = Some(MarkInfo {
            pos,
            pin: self.entry.and_then(|e| self.archive.pin(e)).map(Arc::new),
        });
        self.snapshot(SnapKind::Mark);
        Ok(())
    }

    fn rewind_to_mark(&mut self) -> Result<()> {
        self.inner.rewind_to_mark()?;
        let Some(mark) = &self.mark else {
            // The engine had a restore point the archive did not see (set before the wrapper).
            self.forget_sequence();
            self.disabled = true;
            return Ok(());
        };
        let (pos, pin) = (mark.pos, mark.pin.clone());
        if let Some(entry) = self.entry.take() {
            self.archive.close_entry(entry);
        }
        self.tokens.truncate(pos);
        self.disabled = false;
        // The rows past the restore point belong to the entry that is left; what is fed next
        // starts a child of the entry that holds `0..pos` (or a new root when none did).
        self.base = if pin.is_some() { pos } else { 0 };
        self.sent = self.base;
        self.parent = pin;
        self.last_snapshot = pos;
        Ok(())
    }

    fn continues_after_greedy(&self) -> bool {
        self.inner.continues_after_greedy()
    }

    fn archived_prefix(&self, prompt: &[u32], whole: bool) -> usize {
        self.archive.lookup(prompt, whole).map_or(0, |h| h.position)
    }

    fn restore_archived(&mut self, prompt: &[u32], whole: bool) -> Result<usize> {
        let Some(hit) = self.archive.lookup(prompt, whole) else {
            return Ok(0);
        };
        self.forget_sequence();
        let started = std::time::Instant::now();
        match self.archive.restore(&hit, prompt, &mut self.inner) {
            Ok(stats) => {
                if crate::anthropic::logging() {
                    eprintln!(
                        "[archive] restored {} tokens ({:.0} MB) in {:.0} ms: read and verify {:.0} ms, into the engine {:.0} ms",
                        hit.position,
                        stats.bytes as f64 / 1e6,
                        started.elapsed().as_secs_f64() * 1e3,
                        stats.read.as_secs_f64() * 1e3,
                        stats.import.as_secs_f64() * 1e3
                    );
                }
            }
            Err(RestoreError::Gone) => {
                self.inner.reset()?;
                return Ok(0);
            }
            Err(e) => {
                // Corrupt files are deleted by the archive; the engine's state is undefined.
                self.inner.reset()?;
                eprintln!("[archive] {e}");
                return Ok(0);
            }
        }
        let pos = hit.position;
        self.tokens.extend_from_slice(&prompt[..pos]);
        let pin = self.archive.pin(hit.entry).map(Arc::new);
        self.base = pos;
        self.sent = pos;
        self.last_snapshot = pos;
        self.parent = pin.clone();
        self.disabled = pin.is_none();
        // The engine's own restore point, where the archive put it: a later request that shares
        // this prefix rewinds in memory.
        self.inner.mark()?;
        self.mark = Some(MarkInfo { pos, pin });
        Ok(pos)
    }

    fn archive_anchor(&mut self, at: Option<usize>) {
        self.anchor = at;
        self.spent = Default::default();
        self.synced = false;
    }

    fn archive_sync(&mut self) {
        self.synced = true;
        self.flush_rows();
        if self.tokens.len() > self.last_snapshot {
            self.snapshot(SnapKind::Tip);
        }
        if crate::anthropic::logging() {
            eprintln!(
                "[archive] engine thread: {:.0} ms copying state out before the answer, {:.0} ms after it",
                self.spent[0].as_secs_f64() * 1e3,
                self.spent[1].as_secs_f64() * 1e3
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------

impl StateIo for NativeEngine<'_, '_> {
    fn geometry(&self) -> ArchiveGeometry {
        self.engine().archive_geometry()
    }

    fn can_snapshot(&self) -> bool {
        self.engine().can_snapshot()
    }

    fn export_rows(&mut self, from: usize, to: usize, out: &mut Vec<u8>) -> Result<()> {
        self.engine().export_rows(from, to, out)
    }

    fn export_snapshot(&mut self, out: &mut Vec<u8>) -> Result<usize> {
        self.engine().export_snapshot(out)
    }

    fn snapshot_bytes(&self, position: usize) -> usize {
        self.engine().snapshot_bytes(position)
    }

    fn import_begin(&mut self) -> Result<()> {
        self.engine_mut().import_begin()
    }

    fn import_rows(
        &mut self,
        start: usize,
        count: usize,
        use_rows: usize,
        rows: &[u8],
    ) -> Result<()> {
        self.engine_mut().import_rows(start, count, use_rows, rows)
    }

    fn import_snapshot(&mut self, position: usize, payload: &[u8]) -> Result<()> {
        self.engine_mut().import_snapshot(position, payload)
    }
}
