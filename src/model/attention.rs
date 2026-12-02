//! Attention core for one query token: everything between the q/k/v/r/gate projections and
//! `o_proj` (reference: `Attention.__call__` in mlx_vlm `models/inkling2/language.py`), in one
//! dispatch ([`AttentionCore`]): head preparation (L2 clip, value RMS norm, log scaling), the
//! K/V cache append, attention with the banded relative mask and the sink, and the output
//! gate.
//!
//! # Cache layout
//!
//! The keys and values of one visit live in two buffers of BF16 bit patterns, `[capacity, 8,
//! 128]` row-major by position. The kernel receives a [`KvWindow`]: the rows
//! `first_row .. first_row + row_count` are the visible history in chronological order and
//! the last one is the current token (its k and v are appended there by the kernel itself).
//! Backward distances are measured from that last row, so a ring buffer only has to present
//! its rows in order (this module has no ring policy).

use anyhow::{ensure, Context, Result};

use crate::config::Config;
use crate::gpu::{Binding, Buffer, Gpu, Kernel, Pass, Weights};

/// Source of `shaders/attention.metal`.
pub const ATTENTION_SHADER: &str = include_str!("../../shaders/attention.metal");

pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
/// Longest relative band the attention kernels stage in threadgroup memory (`MASK_MAX`).
pub const MASK_MAX: usize = 1024;
pub const D_REL: usize = 16;
/// Elements of one cache row (all KV heads).
pub const KV_ROW: usize = KV_HEADS * HEAD_DIM;

/// Threads of the attention kernel: 32 SIMD groups, one per residue of the key index modulo
/// 32, like MLX's `sdpa_vector`.
const THREADS: usize = 1024;

/// Global visits over at least this many rows run `attention_core_split` (T804): below it the
/// 24 threadgroups of `attention_core` are not latency-bound (measured at short context: no gain).
const SPLIT_MIN_ROWS: u32 = 4096;
/// Threadgroups per head of `attention_core_split`: 24 * 4 = 96 groups, three per core of the
/// 32-core GPU (fixed before measuring; 2 and 8 are recorded in LOOP.md as probe figures only).
const SPLITS: u32 = 4;
/// Floats per head and split of the partial results: 128 outputs, the running max and sum.
const PARTIAL_STRIDE: usize = HEAD_DIM + 2;

fn check_shape(config: &Config) -> Result<()> {
    let t = &config.text;
    ensure!(
        t.num_attention_heads == HEADS
            && t.num_key_value_heads == KV_HEADS
            && t.head_dim == HEAD_DIM
            && t.d_rel == D_REL,
        "attention kernels are built for {HEADS} heads, {KV_HEADS} KV heads, head dim \
         {HEAD_DIM}, d_rel {D_REL}; config has {}, {}, {}, {}",
        t.num_attention_heads,
        t.num_key_value_heads,
        t.head_dim,
        t.d_rel
    );
    Ok(())
}

fn layer_name(layer: usize, tensor: &str) -> String {
    format!("language_model.model.layers.{layer}.self_attn.{tensor}")
}

/// Raw inputs of one token: the projection outputs (FP32 holding BF16 values) q `[24*128]`,
/// k and v `[8*128]` (after their short convolution), r `[24*16]`, the sink logits `[24]` and
/// the output gate `[24*128]`.
#[derive(Clone, Copy)]
pub struct CoreInputs<'b> {
    pub q: Binding<'b>,
    pub k: Binding<'b>,
    pub v: Binding<'b>,
    pub r: Binding<'b>,
    pub sinks: Binding<'b>,
    pub gate: Binding<'b>,
}

/// Prepared heads, same shapes as the inputs. q and r include the log scaling. Written for
/// inspection (the engine's trace probes); attention itself does not read them back.
#[derive(Clone, Copy)]
pub struct HeadOutputs<'b> {
    pub q: Binding<'b>,
    pub k: Binding<'b>,
    pub v: Binding<'b>,
    pub r: Binding<'b>,
}

/// What [`AttentionCore::encode`] writes besides the cache row.
#[derive(Clone, Copy)]
pub struct CoreOutputs<'b> {
    pub heads: HeadOutputs<'b>,
    /// Attention output before the gate, `[24*128]` (BF16 values).
    pub attended: Binding<'b>,
    /// `attended * sigmoid(gate)`, rounded to BF16: the input of `o_proj`.
    pub gated: Binding<'b>,
}

struct CoreLayer<'w> {
    q_scale: Binding<'w>,
    rel_scale: Binding<'w>,
    rel_proj: Binding<'w>,
    rel_extent: u32,
    window: u32,
    global: bool,
}

/// The attention core of every layer, one dispatch per call.
pub struct AttentionCore<'w> {
    kernel: Kernel,
    prefill_heads: Kernel,
    prefill_attention: Kernel,
    prefill_rel_mask: Kernel,
    prefill_attention_tiled: Kernel,
    split: Kernel,
    merge: Kernel,
    /// Partial results of `attention_core_split`, `[24, SPLITS, 130]`; the dispatches of a pass
    /// run in order, so one buffer serves every layer.
    partials: Buffer,
    layers: Vec<CoreLayer<'w>>,
    scale: f32,
    qk_clip: f32,
    rel_clip: f32,
    eps: f32,
    log_alpha: f32,
    log_floor: u32,
    /// Global visits of at least this many rows take the split kernel (`u32::MAX`: never).
    split_min_rows: u32,
}

impl<'w> AttentionCore<'w> {
    /// Whether decode attention over long global visits uses the split kernel (D-021, the
    /// default). Its sums run in another order than the reference's, which can move a greedy
    /// path on long real prompts; without it every visit takes `attention_core`.
    pub fn set_split(&mut self, on: bool) {
        self.split_min_rows = if on { SPLIT_MIN_ROWS } else { u32::MAX };
    }

    pub fn new(gpu: &Gpu, weights: &'w Weights, config: &Config) -> Result<Self> {
        check_shape(config)?;
        let t = &config.text;
        ensure!(
            t.use_value_norm_no_gamma,
            "only the value norm without gamma is implemented"
        );
        let layers = (0..t.num_hidden_layers)
            .map(|layer| {
                let window = if t.layer_is_sliding(layer) {
                    t.sliding_window_size
                } else {
                    0
                };
                // The reference sizes rel_proj by the window on local layers.
                let rel_extent = if window > 0 { window } else { t.rel_extent };
                // `MASK_MAX` in attention.metal: the per-head mask is staged in threadgroup memory.
                ensure!(
                    rel_extent <= MASK_MAX,
                    "relative extent {rel_extent} of layer {layer} exceeds the kernels' {MASK_MAX}"
                );
                Ok(CoreLayer {
                    q_scale: weights.tensor(&layer_name(layer, "q_scale"))?,
                    rel_scale: weights.tensor(&layer_name(layer, "rel_scale"))?,
                    rel_proj: weights.tensor(&layer_name(layer, "rel_proj"))?,
                    rel_extent: u32::try_from(rel_extent).context("rel_extent")?,
                    window: u32::try_from(window).context("sliding window")?,
                    global: !t.layer_is_sliding(layer),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let library = gpu
            .library(ATTENTION_SHADER)
            .context("compiling shaders/attention.metal")?;
        let kernel = library.kernel("attention_core", 17)?;
        let prefill_heads = library.kernel("prefill_heads", 10)?;
        let prefill_attention = library.kernel("prefill_attention", 9)?;
        let prefill_rel_mask = library.kernel("prefill_rel_mask", 3)?;
        let prefill_attention_tiled = library.kernel("prefill_attention_tiled", 7)?;
        let split = library.kernel("attention_core_split", 16)?;
        let merge = library.kernel("attention_merge", 4)?;
        ensure!(
            split.max_threads_per_threadgroup() >= THREADS,
            "the split attention kernel allows only {} threads per group",
            split.max_threads_per_threadgroup()
        );
        ensure!(
            kernel.max_threads_per_threadgroup() >= THREADS,
            "the attention kernel needs {THREADS} threads per group, the pipeline allows {}",
            kernel.max_threads_per_threadgroup()
        );
        ensure!(
            prefill_attention.max_threads_per_threadgroup() >= THREADS,
            "the prefill attention kernel allows only {} threads per group",
            prefill_attention.max_threads_per_threadgroup()
        );
        Ok(Self {
            kernel,
            prefill_heads,
            prefill_attention,
            prefill_rel_mask,
            prefill_attention_tiled,
            split,
            merge,
            partials: gpu.alloc::<f32>(HEADS * SPLITS as usize * PARTIAL_STRIDE)?,
            layers,
            scale: (HEAD_DIM as f64).powf(-0.5) as f32,
            qk_clip: t.qk_l2_clip_threshold,
            rel_clip: t.rel_l2_clip_threshold,
            eps: t.rms_norm_eps,
            split_min_rows: SPLIT_MIN_ROWS,
            log_alpha: t.log_scaling_alpha,
            log_floor: u32::try_from(t.log_scaling_n_floor)
                .context("log_scaling_n_floor does not fit u32")?,
        })
    }

    /// Sliding window of `layer` in rows, 0 for global layers.
    pub fn window(&self, layer: usize) -> Option<u32> {
        self.layers.get(layer).map(|l| l.window)
    }

    /// Runs the core of `layer` for the token at absolute `position` (the number of tokens
    /// before it). Its k and v are written as BF16 into row `window.last_row()` of the cache
    /// buffers `keys` and `values` (`[capacity, 8, 128]`; the row must lie inside them, which
    /// the GPU does not check).
    #[allow(clippy::too_many_arguments)]
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        layer: usize,
        position: u32,
        window: KvWindow,
        input: CoreInputs<'b>,
        keys: Binding<'b>,
        values: Binding<'b>,
        output: CoreOutputs<'b>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let info = self
            .layers
            .get(layer)
            .with_context(|| format!("layer {layer} out of range"))?;
        ensure!(window.row_count >= 1, "attention needs at least one row");
        let params = [
            position,
            u32::from(info.global),
            self.log_floor,
            self.log_alpha.to_bits(),
            self.qk_clip.to_bits(),
            self.rel_clip.to_bits(),
            self.eps.to_bits(),
            window.first_row,
            window.row_count,
            info.window,
            info.rel_extent,
            self.scale.to_bits(),
            window.first_row + window.row_count - 1,
            SPLITS,
        ];
        if info.global && window.row_count >= self.split_min_rows {
            pass.dispatch(
                &self.split,
                &[
                    input.q,
                    input.k,
                    input.v,
                    input.r,
                    input.sinks,
                    input.gate,
                    info.q_scale,
                    info.rel_scale,
                    info.rel_proj,
                    keys,
                    values,
                    output.heads.q,
                    output.heads.k,
                    output.heads.v,
                    output.heads.r,
                    self.partials.at(0),
                ],
                &params,
                [HEADS * SPLITS as usize, 1, 1],
                [THREADS, 1, 1],
            )?;
            return pass.dispatch(
                &self.merge,
                &[
                    self.partials.at(0),
                    input.gate,
                    output.attended,
                    output.gated,
                ],
                &params,
                [HEADS, 1, 1],
                [HEAD_DIM, 1, 1],
            );
        }
        pass.dispatch(
            &self.kernel,
            &[
                input.q,
                input.k,
                input.v,
                input.r,
                input.sinks,
                input.gate,
                info.q_scale,
                info.rel_scale,
                info.rel_proj,
                keys,
                values,
                output.heads.q,
                output.heads.k,
                output.heads.v,
                output.heads.r,
                output.attended,
                output.gated,
            ],
            &params,
            [HEADS, 1, 1],
            [THREADS, 1, 1],
        )
    }
}

/// Inputs of [`AttentionCore::encode_tokens`]: rows of a prefill chunk, token `t`'s row at `t`
/// times the stride after the binding. The bindings of `q`, `r`, `sinks` and `gate` point into
/// the projection rows (stride `proj_stride`), `k` and `v` are the convolved rows (stride
/// `kv_stride`).
#[derive(Clone, Copy)]
pub struct PrefillInputs<'b> {
    pub q: Binding<'b>,
    pub r: Binding<'b>,
    pub sinks: Binding<'b>,
    pub gate: Binding<'b>,
    pub proj_stride: usize,
    pub k: Binding<'b>,
    pub v: Binding<'b>,
    pub kv_stride: usize,
}

/// Scratch and outputs of [`AttentionCore::encode_tokens`]: the prepared q heads (`[tokens +
/// 16, 3072]` half bits) and relative vectors (`[tokens, 384]` floats), the BF16 relative mask
/// (`[tokens, 24, 1024]` bits at most), and the gated attention output (`[tokens, 3072]` floats,
/// the input of `o_proj`). `attended` (`[tokens, 3072]`) is only written by the scalar kernel.
#[derive(Clone, Copy)]
pub struct PrefillOutputs<'b> {
    pub heads_q: Binding<'b>,
    pub heads_r: Binding<'b>,
    pub rel_mask: Binding<'b>,
    pub attended: Binding<'b>,
    pub gated: Binding<'b>,
}

/// Which prefill attention kernel runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillAttention {
    /// Flash attention on simdgroup matrices (production).
    Tiled,
    /// One threadgroup per (token, head) with the decode kernel's operation order; slow, the
    /// oracle of the tiled kernel's tests.
    Scalar,
}

/// Tokens per threadgroup of the tiled attention (`PA_TQ`), its threads, and the columns of the
/// mask GEMM per threadgroup.
pub(crate) const TILED_TOKENS: usize = 24;
const TILED_THREADS: usize = 288;

impl<'w> AttentionCore<'w> {
    /// The attention of `layer` for `tokens` consecutive tokens at once. The first token is
    /// number `position` of the sequence (the log scaling counts from it) and its K/V row goes
    /// to cache row `append_row`; the others follow, and each attends to the (at most window)
    /// rows ending at its own.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        kind: PrefillAttention,
        layer: usize,
        position: u32,
        append_row: u32,
        tokens: usize,
        input: PrefillInputs<'b>,
        keys: Binding<'b>,
        values: Binding<'b>,
        output: PrefillOutputs<'b>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let info = self
            .layers
            .get(layer)
            .with_context(|| format!("layer {layer} out of range"))?;
        let params = [
            u32::try_from(tokens).context("chunk size")?,
            position,
            u32::from(info.global),
            self.log_floor,
            self.log_alpha.to_bits(),
            self.qk_clip.to_bits(),
            self.rel_clip.to_bits(),
            self.eps.to_bits(),
            append_row,
            info.window,
            info.rel_extent,
            self.scale.to_bits(),
            u32::try_from(input.proj_stride).context("projection stride")?,
            u32::try_from(input.kv_stride).context("k/v stride")?,
        ];
        pass.dispatch(
            &self.prefill_heads,
            &[
                input.q,
                input.r,
                input.k,
                input.v,
                info.q_scale,
                info.rel_scale,
                keys,
                values,
                output.heads_q,
                output.heads_r,
            ],
            &params,
            [HEADS, tokens, 1],
            [128, 1, 1],
        )?;
        match kind {
            PrefillAttention::Scalar => pass.dispatch(
                &self.prefill_attention,
                &[
                    output.heads_q,
                    output.heads_r,
                    input.sinks,
                    input.gate,
                    info.rel_proj,
                    keys,
                    values,
                    output.attended,
                    output.gated,
                ],
                &params,
                [HEADS, tokens, 1],
                [THREADS, 1, 1],
            ),
            PrefillAttention::Tiled => {
                // Distances the chunk can need, in columns of 64.
                let needed = (append_row as usize + tokens).min(info.rel_extent as usize);
                let cols = needed.next_multiple_of(64).min(info.rel_extent as usize);
                ensure!(
                    cols.is_multiple_of(64),
                    "relative extent {} is not a multiple of 64",
                    info.rel_extent
                );
                let rows = tokens * HEADS;
                pass.dispatch(
                    &self.prefill_rel_mask,
                    &[output.heads_r, info.rel_proj, output.rel_mask],
                    &[rows as u32, cols as u32, info.rel_extent],
                    [cols / 64, rows.div_ceil(64), 1],
                    [128, 1, 1],
                )?;
                pass.dispatch(
                    &self.prefill_attention_tiled,
                    &[
                        output.heads_q,
                        output.rel_mask,
                        input.sinks,
                        input.gate,
                        keys,
                        values,
                        output.gated,
                    ],
                    &[
                        tokens as u32,
                        append_row,
                        info.window,
                        cols as u32,
                        self.scale.to_bits(),
                        input.proj_stride as u32,
                    ],
                    [KV_HEADS, tokens.div_ceil(TILED_TOKENS), 1],
                    [TILED_THREADS, 1, 1],
                )
            }
        }
    }
}

/// The visible part of a K/V cache buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvWindow {
    /// First visible row.
    pub first_row: u32,
    /// Number of rows, at least 1; the last row belongs to the current token.
    pub row_count: u32,
}

impl KvWindow {
    /// The row of the current token.
    pub fn last_row(&self) -> u32 {
        self.first_row + self.row_count - 1
    }
}
