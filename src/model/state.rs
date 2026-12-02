//! Per-sequence state of the engine: the K/V caches and convolution states of every layer
//! visit (the looped core runs three times, and each pass has its own caches), and the
//! bookkeeping of where the next token lands.
//!
//! Sliding visits keep a window of the last `window` rows (the query plus `window - 1`
//! earlier keys, as the reference's `AttentionSinkKVCache`). Their buffers hold twice the
//! window by default; when the next append would not fit, the newest `window - 1` rows move to the front
//! and appending resumes after them, so the visible rows are always contiguous and in
//! chronological order. Global visits keep every row up to the context limit.

use anyhow::{ensure, Context, Result};

use crate::config::Config;
use crate::gpu::{Binding, Buffer, Gpu, Kernel, Pass};
use crate::model::attention::{KvWindow, KV_ROW};
use crate::model::blocks::{CONV_STATE_ROWS, HIDDEN};

const SHADER: &str = include_str!("../../shaders/state.metal");
const COPY_THREADS: usize = 256;
/// Bytes of one K or V cache row (BF16 bits).
const ROW_BYTES: usize = KV_ROW * size_of::<u16>();

/// Copies 32-bit words between non-overlapping GPU ranges.
pub struct Copier {
    kernel: Kernel,
    rows: Kernel,
}

impl Copier {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let library = gpu.library(SHADER).context("compiling state.metal")?;
        Ok(Self {
            kernel: library.kernel("copy_words", 2)?,
            rows: library.kernel("copy_rows", 2)?,
        })
    }

    /// Copies `words` words of each of `tokens` rows: row `t` from `t * src_stride` words after
    /// `src` to `t * dst_stride` words after `dst` (prefill chunks keep one row per token).
    pub fn encode_rows<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        src: Binding<'b>,
        dst: Binding<'b>,
        words: usize,
        tokens: usize,
        strides: (usize, usize),
    ) -> Result<()> {
        pass.dispatch(
            &self.rows,
            &[src, dst],
            &[
                u32::try_from(words).context("copy larger than u32 words")?,
                u32::try_from(tokens).context("too many rows")?,
                u32::try_from(strides.0).context("stride")?,
                u32::try_from(strides.1).context("stride")?,
            ],
            [words.div_ceil(COPY_THREADS), tokens, 1],
            [COPY_THREADS, 1, 1],
        )
    }

    /// Copies `words` 32-bit words from `src` to `dst`.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        src: Binding<'b>,
        dst: Binding<'b>,
        words: usize,
    ) -> Result<()> {
        pass.dispatch(
            &self.kernel,
            &[src, dst],
            &[u32::try_from(words).context("copy larger than u32 words")?],
            [words.div_ceil(COPY_THREADS), 1, 1],
            [COPY_THREADS, 1, 1],
        )
    }
}

/// Caches and convolution states of one layer visit.
pub struct VisitState {
    /// K and V rows, BF16 bits, `[capacity, 8, 128]`.
    pub keys: Buffer,
    pub values: Buffer,
    /// Convolution states `[3, channels]` FP32: the k and v convolutions, and the two layer
    /// convolutions after attention and after the MLP.
    pub k_conv: Buffer,
    pub v_conv: Buffer,
    pub attn_conv: Buffer,
    pub mlp_conv: Buffer,
    sliding: bool,
}

impl VisitState {
    /// Whether the visit keeps a sliding window (else every row up to the context).
    pub fn is_sliding(&self) -> bool {
        self.sliding
    }
}

/// Where one token goes in the caches of sliding and global visits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    /// Row the token's K and V are written to.
    pub row: u32,
    /// Rows attention reads, ending at `row`.
    pub window: KvWindow,
}

/// What the next token needs from the state, computed before its pass is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSlots {
    /// Tokens before this one (the position used by the log scaling).
    pub position: u32,
    /// The sliding caches must be compacted before the append (see the module docs).
    pub compact: bool,
    pub sliding: Slot,
    pub global: Slot,
}

/// Where a chunk of consecutive tokens goes in the caches (batched prefill).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSlots {
    /// Tokens before the chunk (the log scaling of the first token counts from it).
    pub position: u32,
    pub tokens: usize,
    /// The sliding caches keep their newest `window - 1` rows only: move them to the front
    /// before the chunk (see [`State::encode_chunk_compaction`]).
    pub compact: bool,
    /// Rows the compaction moves: `[from_row, from_row + window - 1)` go to the front.
    pub compact_from: u32,
    /// Row of the chunk's first token in the sliding caches (after the compaction); token `t`
    /// goes to `sliding_row + t`, the global caches take token `t` at row `position + t`.
    pub sliding_row: u32,
}

/// The restore point of [`State::mark`].
struct Mark {
    position: usize,
    sliding_end: usize,
    /// Convolution states of every visit (k, v, attention, mlp, in that order), FP32.
    convs: Vec<[Vec<f32>; 4]>,
    /// The sliding rows the mark needs have been copied to [`State::spare`] (the first compaction
    /// after the mark did that, in the same command buffer and before it moved any row).
    saved: bool,
}

pub struct State {
    visits: Vec<VisitState>,
    window: usize,
    sliding_capacity: usize,
    global_capacity: usize,
    position: usize,
    /// Staging area for [`State::encode_compaction`] when the rows to keep overlap their
    /// destination (a sliding cache of fewer than `2 * (window - 1)` rows); `None` otherwise.
    overlap_scratch: Option<Buffer>,
    /// Row of the next append in the sliding caches.
    sliding_end: usize,
    /// The live restore point, if any (see [`State::mark`]).
    mark: Option<Mark>,
    /// Per sliding visit (keys, values): room for the `window - 1` rows a mark can need; allocated
    /// by the first [`State::mark`].
    spare: Vec<(Buffer, Buffer)>,
    /// A mutation of the GPU state (convolution states, cache rows) began and the host state was
    /// not advanced past it: the GPU holds something the host bookkeeping does not describe. Set
    /// by [`State::poison`] before the first command buffer of a token or chunk is committed,
    /// cleared by [`State::advance`] / [`State::advance_chunk`] (the mutation completed) and by
    /// [`State::reset`]. While set, nothing that reads or extends the sequence is allowed.
    poisoned: bool,
}

/// Rows of a cache the decode kernels address with 32-bit element offsets (`row * KV_ROW`): the
/// largest cache is `2^32 / KV_ROW` rows.
const MAX_ROWS: usize = 1 << 22;

impl State {
    /// `global_rows` is the context limit of the global visits; `sliding_rows` the rows of a
    /// sliding visit's cache (at least the window, twice the window when `None`).
    pub fn new(
        gpu: &Gpu,
        config: &Config,
        global_rows: usize,
        sliding_rows: Option<usize>,
    ) -> Result<Self> {
        let text = &config.text;
        let window = text.sliding_window_size;
        ensure!(window >= 2, "sliding window of {window} rows is too small");
        ensure!(
            global_rows < MAX_ROWS,
            "a context of {global_rows} tokens is too large: the kernels address cache rows with 32 bits (below {MAX_ROWS})"
        );
        let sliding_capacity = sliding_rows.unwrap_or(2 * window);
        ensure!(
            sliding_capacity < MAX_ROWS,
            "a sliding cache of {sliding_capacity} rows is too large (below {MAX_ROWS})"
        );
        ensure!(
            sliding_capacity >= window,
            "a sliding cache of {sliding_capacity} rows cannot hold a window of {window}"
        );
        let visits = text
            .layer_indices()
            .into_iter()
            .map(|layer| {
                let sliding = text.layer_is_sliding(layer);
                let rows = if sliding {
                    sliding_capacity
                } else {
                    global_rows
                };
                let conv = |channels: usize| gpu.alloc::<f32>(CONV_STATE_ROWS * channels);
                Ok(VisitState {
                    keys: gpu.alloc::<u16>(rows * KV_ROW)?,
                    values: gpu.alloc::<u16>(rows * KV_ROW)?,
                    k_conv: conv(KV_ROW)?,
                    v_conv: conv(KV_ROW)?,
                    attn_conv: conv(HIDDEN)?,
                    mlp_conv: conv(HIDDEN)?,
                    sliding,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let keep = window - 1;
        let overlap_scratch = if sliding_capacity < 2 * keep {
            Some(gpu.alloc::<u8>(keep * ROW_BYTES)?)
        } else {
            None
        };
        Ok(Self {
            visits,
            window,
            sliding_capacity,
            global_capacity: global_rows,
            position: 0,
            overlap_scratch,
            sliding_end: 0,
            mark: None,
            spare: Vec::new(),
            poisoned: false,
        })
    }

    /// Marks the GPU state as possibly ahead of the host bookkeeping; call it before the first
    /// command buffer of a token or chunk is committed. [`State::advance`] and
    /// [`State::advance_chunk`] (the mutation completed) and [`State::reset`] clear it.
    pub fn poison(&mut self) {
        self.poisoned = true;
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Errors while the state is poisoned (see [`State::poison`]).
    pub fn ensure_clean(&self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "a step failed part-way and left the caches in an unknown state: call reset() first"
        );
        Ok(())
    }

    /// Tokens the global caches hold at most.
    pub fn context(&self) -> usize {
        self.global_capacity
    }

    /// Whether the live mark's sliding rows have been saved to the spare buffers.
    pub fn mark_is_saved(&self) -> bool {
        self.mark.as_ref().is_some_and(|m| m.saved)
    }

    pub fn visit(&self, visit: usize) -> &VisitState {
        &self.visits[visit]
    }

    /// Tokens fed since the last reset.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Forgets the sequence. Only the convolution states need clearing: cache rows are read
    /// only after the current sequence has written them.
    pub fn reset(&mut self) -> Result<()> {
        for visit in &self.visits {
            for conv in [
                &visit.k_conv,
                &visit.v_conv,
                &visit.attn_conv,
                &visit.mlp_conv,
            ] {
                conv.write(&vec![0.0f32; conv.len() / size_of::<f32>()])?;
            }
        }
        self.position = 0;
        self.sliding_end = 0;
        self.mark = None;
        self.poisoned = false;
        Ok(())
    }

    /// Sliding rows the state at `sliding_end` still reads: the `window - 1` before it.
    fn needed_rows(&self, sliding_end: usize) -> std::ops::Range<usize> {
        sliding_end.saturating_sub(self.window - 1)..sliding_end
    }

    /// Position of the live mark.
    pub fn marked_position(&self) -> Option<usize> {
        self.mark.as_ref().map(|m| m.position)
    }

    /// Records the current state as the restore point (replacing any earlier one). The GPU
    /// must be idle. Cost: the convolution states are copied to the CPU (a few MB); nothing
    /// else is copied now. The K/V rows are append-only, so they stay where they are, except
    /// that a compaction of the sliding caches overwrites rows: the first compaction after the
    /// mark first copies the (at most `window - 1`) sliding rows the mark needs into a spare
    /// buffer, in the same command buffer ([`State::encode_compaction`]). Hence a mark stays
    /// restorable across any number of compactions, until [`State::reset`] or a new mark.
    /// The spare buffers (`window - 1` rows, keys and values, per sliding visit) are allocated
    /// by the first call.
    pub fn mark(&mut self, gpu: &Gpu) -> Result<()> {
        self.ensure_clean()?;
        if self.spare.is_empty() {
            let bytes = (self.window - 1) * ROW_BYTES;
            for _ in self.visits.iter().filter(|v| v.sliding) {
                self.spare
                    .push((gpu.alloc::<u8>(bytes)?, gpu.alloc::<u8>(bytes)?));
            }
        }
        let convs = self
            .visits
            .iter()
            .map(|v| {
                [
                    v.k_conv.read::<f32>(),
                    v.v_conv.read::<f32>(),
                    v.attn_conv.read::<f32>(),
                    v.mlp_conv.read::<f32>(),
                ]
            })
            .collect();
        self.mark = Some(Mark {
            position: self.position,
            sliding_end: self.sliding_end,
            convs,
            saved: false,
        });
        Ok(())
    }

    /// Makes the state exactly what it was at the mark: position, sliding end, convolution
    /// states and the visible cache rows (bytes identical, so every later step is bit-identical
    /// to one that never left the mark). The mark stays live. The GPU must be idle. Errors
    /// (leaving the state untouched) when there is no mark, i.e. none was set since the last
    /// [`State::reset`].
    pub fn rewind_to_mark(&mut self, gpu: &Gpu, copier: &Copier) -> Result<()> {
        self.ensure_clean()?;
        let mark = self
            .mark
            .as_ref()
            .context("no restore point: mark() was not called since the last reset")?;
        // The restore writes the GPU state in several steps; a failure in the middle leaves it
        // neither at the mark nor where it was.
        self.poisoned = true;
        if mark.saved {
            let rows = self.needed_rows(mark.sliding_end);
            let words = rows.len() * ROW_BYTES / size_of::<u32>();
            if words > 0 {
                let to = rows.start * ROW_BYTES;
                let mut pass = gpu.pass()?;
                let sliding = self.visits.iter().filter(|v| v.sliding);
                for (visit, (keys, values)) in sliding.zip(&self.spare) {
                    copier.encode(&mut pass, keys.at(0), visit.keys.at(to), words)?;
                    copier.encode(&mut pass, values.at(0), visit.values.at(to), words)?;
                }
                pass.finish()?;
            }
        }
        for (visit, convs) in self.visits.iter().zip(&mark.convs) {
            let buffers = [
                &visit.k_conv,
                &visit.v_conv,
                &visit.attn_conv,
                &visit.mlp_conv,
            ];
            for (buffer, data) in buffers.into_iter().zip(convs) {
                buffer.write(data)?;
            }
        }
        self.position = mark.position;
        self.sliding_end = mark.sliding_end;
        self.poisoned = false;
        Ok(())
    }

    /// Copies the sliding rows a live, unsaved mark needs to the spare buffers; encoded before
    /// the first compaction after the mark moves anything.
    fn encode_mark_save<'b>(&'b self, pass: &mut Pass<'b>, copier: &'b Copier) -> Result<()> {
        let Some(mark) = self.mark.as_ref().filter(|m| !m.saved) else {
            return Ok(());
        };
        let rows = self.needed_rows(mark.sliding_end);
        let words = rows.len() * ROW_BYTES / size_of::<u32>();
        if words == 0 {
            return Ok(());
        }
        let from = rows.start * ROW_BYTES;
        let sliding = self.visits.iter().filter(|v| v.sliding);
        for (visit, (keys, values)) in sliding.zip(&self.spare) {
            copier.encode(pass, visit.keys.at(from), keys.at(0), words)?;
            copier.encode(pass, visit.values.at(from), values.at(0), words)?;
        }
        Ok(())
    }

    /// A compaction pass has completed on the GPU: the mark's rows are in the spares now. The
    /// token and chunk paths call it themselves when they advance; a chunk calls it as soon as
    /// the pass that holds the compaction has finished, before the remaining passes can fail.
    pub fn note_compaction(&mut self) {
        if let Some(mark) = &mut self.mark {
            mark.saved = true;
        }
    }

    /// Slots of the next token; errors when the global caches are full.
    pub fn next_token(&self) -> Result<TokenSlots> {
        self.ensure_clean()?;
        ensure!(
            self.position < self.global_capacity,
            "context of {} tokens is full; raise the context limit",
            self.global_capacity
        );
        let compact = self.sliding_end == self.sliding_capacity;
        let end = if compact {
            self.window - 1
        } else {
            self.sliding_end
        };
        let count = (end + 1).min(self.window);
        let to_u32 = |n: usize| n as u32;
        Ok(TokenSlots {
            position: to_u32(self.position),
            compact,
            sliding: Slot {
                row: to_u32(end),
                window: KvWindow {
                    first_row: to_u32(end + 1 - count),
                    row_count: to_u32(count),
                },
            },
            global: Slot {
                row: to_u32(self.position),
                window: KvWindow {
                    first_row: 0,
                    row_count: to_u32(self.position + 1),
                },
            },
        })
    }

    /// Largest chunk [`State::next_chunk`] accepts: the sliding caches must hold the rows kept
    /// by a compaction plus the chunk.
    pub fn max_chunk(&self) -> usize {
        self.sliding_capacity + 1 - self.window
    }

    /// Slots of the next `tokens` tokens fed as one chunk; errors when they do not fit.
    pub fn next_chunk(&self, tokens: usize) -> Result<ChunkSlots> {
        self.ensure_clean()?;
        ensure!(tokens > 0, "an empty chunk");
        ensure!(
            self.position + tokens <= self.global_capacity,
            "a chunk of {tokens} tokens exceeds the context of {} tokens ({} fed); raise the context limit",
            self.global_capacity,
            self.position
        );
        ensure!(
            tokens <= self.max_chunk(),
            "a chunk of {tokens} tokens does not fit the sliding caches ({} rows, window {})",
            self.sliding_capacity,
            self.window
        );
        let compact = self.sliding_end + tokens > self.sliding_capacity;
        let keep = self.window - 1;
        // A compaction is only needed when the cache is nearly full, so it holds more than
        // `keep` rows then.
        let sliding_row = if compact { keep } else { self.sliding_end };
        Ok(ChunkSlots {
            position: self.position as u32,
            tokens,
            compact,
            compact_from: self.sliding_end.saturating_sub(keep) as u32,
            sliding_row: sliding_row as u32,
        })
    }

    /// Records that the chunk of `slots` has been encoded and executed.
    pub fn advance_chunk(&mut self, slots: &ChunkSlots) {
        if slots.compact {
            self.note_compaction();
        }
        self.position += slots.tokens;
        self.sliding_end = slots.sliding_row as usize + slots.tokens;
        self.poisoned = false;
    }

    /// Moves the newest `window - 1` rows of every sliding cache to the front, for a chunk
    /// whose [`ChunkSlots::compact`] is set. The ranges may overlap, so the rows travel
    /// through `scratch` (`window - 1` cache rows of 16-bit values).
    pub fn encode_chunk_compaction<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        copier: &'b Copier,
        scratch: &'b Buffer,
        slots: &ChunkSlots,
    ) -> Result<()> {
        self.encode_mark_save(pass, copier)?;
        let keep = self.window - 1;
        let words = keep * ROW_BYTES / size_of::<u32>();
        let from = slots.compact_from as usize * ROW_BYTES;
        for visit in self.visits.iter().filter(|v| v.sliding) {
            for cache in [&visit.keys, &visit.values] {
                copier.encode(pass, cache.at(from), scratch.at(0), words)?;
                copier.encode(pass, scratch.at(0), cache.at(0), words)?;
            }
        }
        Ok(())
    }

    /// Bytes of the scratch [`State::encode_chunk_compaction`] needs.
    pub fn compaction_scratch_bytes(&self) -> usize {
        (self.window - 1) * ROW_BYTES
    }

    /// The newest `rows` cache rows of `visit` in chronological order (keys, values; BF16
    /// bits), at most those that exist; for inspection.
    pub fn tail(&self, visit: usize, rows: usize) -> (Vec<u16>, Vec<u16>) {
        let v = &self.visits[visit];
        let end = if v.sliding {
            self.sliding_end
        } else {
            self.position
        };
        let rows = rows.min(end);
        let (from, to) = ((end - rows) * KV_ROW, end * KV_ROW);
        (
            v.keys.read::<u16>()[from..to].to_vec(),
            v.values.read::<u16>()[from..to].to_vec(),
        )
    }

    /// Records that the token of `slots` has been encoded and executed.
    pub fn advance(&mut self, slots: &TokenSlots) {
        if slots.compact {
            self.note_compaction();
        }
        self.position += 1;
        self.sliding_end = slots.sliding.row as usize + 1;
        self.poisoned = false;
    }

    /// Moves the newest `window - 1` rows of every sliding cache to the front. Only valid
    /// when [`TokenSlots::compact`] is set (the buffer is full). `copy_words` forbids
    /// overlapping ranges, so a cache of fewer than `2 * (window - 1)` rows moves the rows
    /// through a scratch buffer; the default cache (two windows) copies directly.
    pub fn encode_compaction<'b>(&'b self, pass: &mut Pass<'b>, copier: &'b Copier) -> Result<()> {
        self.encode_mark_save(pass, copier)?;
        let keep = self.window - 1;
        let from = (self.sliding_capacity - keep) * ROW_BYTES;
        let words = keep * ROW_BYTES / size_of::<u32>();
        for visit in self.visits.iter().filter(|v| v.sliding) {
            for cache in [&visit.keys, &visit.values] {
                match &self.overlap_scratch {
                    None => copier.encode(pass, cache.at(from), cache.at(0), words)?,
                    Some(scratch) => {
                        copier.encode(pass, cache.at(from), scratch.at(0), words)?;
                        copier.encode(pass, scratch.at(0), cache.at(0), words)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// What the state archive stores per token and per snapshot, derived from the model (see
/// `crate::archive`): the global visits' K/V rows are appended as they are produced, the rest of
/// the state at a position (convolution states and the sliding caches' newest `window - 1` rows)
/// goes into a snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveGeometry {
    pub window: usize,
    pub global_visits: usize,
    pub sliding_visits: usize,
    /// Bytes of one K or V row.
    pub row_bytes: usize,
}

impl ArchiveGeometry {
    /// Bytes the global caches take per token (K and V of every global visit).
    pub fn global_bytes_per_token(&self) -> usize {
        self.global_visits * 2 * self.row_bytes
    }
}

impl State {
    pub fn archive_geometry(&self) -> ArchiveGeometry {
        let sliding = self.visits.iter().filter(|v| v.sliding).count();
        ArchiveGeometry {
            window: self.window,
            global_visits: self.visits.len() - sliding,
            sliding_visits: sliding,
            row_bytes: ROW_BYTES,
        }
    }

    /// Bytes of the convolution states of all visits (k, v, attention, mlp of each, FP32).
    fn conv_bytes(&self) -> usize {
        self.visits
            .iter()
            .map(|v| v.k_conv.len() + v.v_conv.len() + v.attn_conv.len() + v.mlp_conv.len())
            .sum()
    }

    /// Sliding rows a snapshot at `position` holds per sliding visit and per K or V.
    fn snapshot_rows(&self, position: usize) -> usize {
        position.min(self.window - 1)
    }

    /// Bytes of the payload of a snapshot at `position` (see [`State::export_snapshot`]).
    pub fn snapshot_bytes(&self, position: usize) -> usize {
        let sliding = self.visits.iter().filter(|v| v.sliding).count();
        self.conv_bytes() + sliding * 2 * self.snapshot_rows(position) * ROW_BYTES
    }

    /// Appends the K/V rows `from..to` of every global visit to `out`: per visit in order, the
    /// keys of the rows, then the values (`to - from` rows of [`ROW_BYTES`] each). The rows
    /// below the position are complete and never change, so the GPU may be running a step that
    /// writes later rows.
    pub fn export_global_rows(&self, from: usize, to: usize, out: &mut Vec<u8>) -> Result<()> {
        self.ensure_clean()?;
        ensure!(
            from <= to && to <= self.position,
            "rows {from}..{to} of a sequence of {} tokens",
            self.position
        );
        let (offset, len) = (from * ROW_BYTES, (to - from) * ROW_BYTES);
        for visit in self.visits.iter().filter(|v| !v.sliding) {
            visit.keys.extend_vec(offset, len, out)?;
            visit.values.extend_vec(offset, len, out)?;
        }
        Ok(())
    }

    /// Appends the rest of the state at the current position to `out`: the four convolution
    /// states of every visit (FP32), then per sliding visit the keys and the values of its newest
    /// `min(position, window - 1)` rows, oldest first. The GPU must be idle (no chained step in
    /// flight).
    pub fn export_snapshot(&self, out: &mut Vec<u8>) -> Result<()> {
        self.ensure_clean()?;
        let before = out.len();
        for visit in &self.visits {
            for conv in [
                &visit.k_conv,
                &visit.v_conv,
                &visit.attn_conv,
                &visit.mlp_conv,
            ] {
                conv.extend_vec(0, conv.len(), out)?;
            }
        }
        let rows = self.snapshot_rows(self.position);
        let from = (self.sliding_end - rows) * ROW_BYTES;
        for visit in self.visits.iter().filter(|v| v.sliding) {
            visit.keys.extend_vec(from, rows * ROW_BYTES, out)?;
            visit.values.extend_vec(from, rows * ROW_BYTES, out)?;
        }
        debug_assert_eq!(out.len() - before, self.snapshot_bytes(self.position));
        Ok(())
    }

    /// Writes the first `use_rows` rows of each block of `rows` (the layout of
    /// [`State::export_global_rows`] for `count` rows) to the global caches from row `start`.
    /// For a state restored by [`State::import_snapshot`], which must follow. The GPU must be
    /// idle.
    pub fn import_global_rows(
        &mut self,
        start: usize,
        count: usize,
        use_rows: usize,
        rows: &[u8],
    ) -> Result<()> {
        ensure!(
            self.position == 0,
            "rows can only be imported into a fresh sequence"
        );
        ensure!(use_rows <= count, "{use_rows} rows of a block of {count}");
        ensure!(
            start + use_rows <= self.global_capacity,
            "rows {start}..{} exceed the context of {} tokens",
            start + use_rows,
            self.global_capacity
        );
        let global = self.visits.iter().filter(|v| !v.sliding).count();
        ensure!(
            rows.len() == global * 2 * count * ROW_BYTES,
            "a block of {} bytes for {count} rows of {global} global visits",
            rows.len()
        );
        // Until the snapshot completes the import, the GPU state is not one a step may extend.
        self.poisoned = true;
        let block = count * ROW_BYTES;
        for (index, visit) in self.visits.iter().filter(|v| !v.sliding).enumerate() {
            let at = start * ROW_BYTES;
            let keys = &rows[2 * index * block..][..use_rows * ROW_BYTES];
            let values = &rows[(2 * index + 1) * block..][..use_rows * ROW_BYTES];
            visit.keys.write_at(at, keys)?;
            visit.values.write_at(at, values)?;
        }
        Ok(())
    }

    /// Completes an import: writes the convolution states and the sliding rows of `payload` (the
    /// layout of [`State::export_snapshot`] at `position`) and makes `position` the sequence's
    /// length. The global rows `0..position` must have been imported. The state is then
    /// as the one the snapshot was taken from, without a restore point.
    pub fn import_snapshot(&mut self, position: usize, payload: &[u8]) -> Result<()> {
        ensure!(
            self.position == 0,
            "a snapshot can only be imported into a fresh sequence"
        );
        ensure!(
            position <= self.global_capacity,
            "a snapshot at {position} exceeds the context of {} tokens",
            self.global_capacity
        );
        ensure!(
            payload.len() == self.snapshot_bytes(position),
            "a snapshot payload of {} bytes at {position}; {} expected",
            payload.len(),
            self.snapshot_bytes(position)
        );
        self.poisoned = true;
        let mut cursor = 0;
        let mut take = |bytes: usize| {
            let part = &payload[cursor..cursor + bytes];
            cursor += bytes;
            part
        };
        for visit in &self.visits {
            for conv in [
                &visit.k_conv,
                &visit.v_conv,
                &visit.attn_conv,
                &visit.mlp_conv,
            ] {
                conv.write_at(0, take(conv.len()))?;
            }
        }
        let rows = self.snapshot_rows(position);
        for visit in self.visits.iter().filter(|v| v.sliding) {
            visit.keys.write_at(0, take(rows * ROW_BYTES))?;
            visit.values.write_at(0, take(rows * ROW_BYTES))?;
        }
        self.position = position;
        self.sliding_end = rows;
        self.mark = None;
        self.poisoned = false;
        Ok(())
    }
}
