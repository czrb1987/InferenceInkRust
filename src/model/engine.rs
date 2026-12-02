//! The engine: the 48 layer visits of one token in one GPU pass ([`Engine::step`], also chained
//! greedily with [`Engine::step_chained`]); a prompt goes through the batched path of `prefill`
//! (a chunk of tokens per visit).
//!
//! The schedule mirrors `TextModel.__call__` and `DecoderLayer.__call__` of the reference
//! (mlx_vlm `models/inkling2/language.py`); every sub-step of a visit is one `encode_*`
//! function below. All buffers and kernels are created in [`Engine::new`] (the prefill scratch at
//! its first use); stepping only appends dispatches, commits once and reads back what the caller
//! asked for.
//!
//! # Data flow
//!
//! `stream` holds the partial block state `x` as it evolves: row 0 is the embedding and row
//! `v + 1` the output of visit `v`. "Replacing x by the prelude" at the start of a core pass
//! is therefore only a change of row, and the per-visit outputs stay available for parity.
//! The saved blocks of the attention residuals live in `blocks` (rows copied from `stream`).
//! Scratch buffers are shared by all visits (a pass executes serially), except in trace mode
//! where every visit gets its own so that sub-block outputs can be compared afterwards.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};

use crate::config::{Config, TextConfig};
use crate::gpu::{Binding, Buffer, Gpu, InFlight, Pass, Weights};
use crate::model::affine::{
    AffineKernels, ConvEpilogue, Embedding, FusedPart, FusedProjections, KvConvIo, KvKind,
    Projection, Unembedding,
};
use crate::model::attention::{
    AttentionCore, CoreInputs, CoreOutputs, HeadOutputs, D_REL, HEADS, HEAD_DIM, KV_ROW,
};
use crate::model::blocks::{
    BlockKernels, ControllerSite, ControllerSpec, Controllers, Mix, Norm, NormRow, NormSet,
    Precision, ShortConv, HIDDEN, MAX_STATES, MESSAGE_QUERIES,
};
use crate::model::dynconv::{DynConv, DynConvKernel};
use crate::model::experts::{ConvTail, ExpertKernels, Experts, Router};
use crate::model::state::{ArchiveGeometry, Copier, Slot, State, TokenSlots};
use crate::weights::Checkpoint;

const F32: usize = size_of::<f32>();
const Q_WIDTH: usize = HEADS * HEAD_DIM;
const R_WIDTH: usize = HEADS * D_REL;
/// Inputs of one attention: q, k and v each get their own (normalised) row.
const ATTENTION_INPUTS: usize = 3;

/// Layout (in floats) of the fused attention projections' output, `Scratch::proj`.
const SINK_WIDTH: usize = HEADS;
const TAPS_WIDTH: usize = 32;
const PROJ_Q: usize = 0;
const PROJ_K: usize = PROJ_Q + Q_WIDTH;
const PROJ_V: usize = PROJ_K + KV_ROW;
const PROJ_R: usize = PROJ_V + KV_ROW;
const PROJ_GATE: usize = PROJ_R + R_WIDTH;
const PROJ_SINK: usize = PROJ_GATE + Q_WIDTH;
const PROJ_TAPS_K: usize = PROJ_SINK + SINK_WIDTH.next_multiple_of(4);
const PROJ_TAPS_V: usize = PROJ_TAPS_K + TAPS_WIDTH;
const PROJ_LEN: usize = PROJ_TAPS_V + TAPS_WIDTH;

/// Default chunk of the batched prefill, in tokens: the best of 256 / 512 / 1024 on prompts of
/// 1024 and 2048 tokens (LOOP.md), at 1.4 GB of scratch memory.
pub const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// Everything that does not change between sequences: the GPU, the checkpoint bound to it
/// and the compiled kernels. Build once (it makes the checkpoint resident, which takes a
/// moment), then create [`Engine`]s over it.
pub struct Model {
    gpu: Gpu,
    config: Config,
    dir: std::path::PathBuf,
    checkpoint: Arc<Checkpoint>,
    weights: Weights,
    affine: Arc<AffineKernels>,
    block_kernels: BlockKernels,
    expert_kernels: ExpertKernels,
    dynconv_kernel: DynConvKernel,
    copier: Copier,
}

impl Model {
    pub fn open(dir: &Path) -> Result<Self> {
        let gpu = Gpu::new()?;
        let config = Config::load(dir)?;
        let checkpoint = Arc::new(
            Checkpoint::open(dir)
                .with_context(|| format!("opening checkpoint {}", dir.display()))?,
        );
        let weights = Weights::new(&gpu, &checkpoint)?;
        weights.load_all().context("making the shards resident")?;
        Ok(Self {
            affine: AffineKernels::new(&gpu)?,
            block_kernels: BlockKernels::new(&gpu, &config)?,
            expert_kernels: ExpertKernels::new(&gpu, &config)?,
            dynconv_kernel: DynConvKernel::new(&gpu)?,
            copier: Copier::new(&gpu)?,
            gpu,
            config,
            dir: dir.to_path_buf(),
            checkpoint,
            weights,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The checkpoint directory the model was opened from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EngineOptions {
    /// Context limit of the global-attention caches, in tokens.
    pub context: usize,
    /// Rows of each sliding visit's cache, at least the window (default: twice the window). A
    /// tight cache compacts more often; results do not depend on it.
    pub sliding_rows: Option<usize>,
    /// Keep every visit's sub-block outputs (see [`Engine::probe`]); the arithmetic is
    /// unchanged, only more memory is used.
    pub trace: bool,
    /// Tokens per chunk of [`Engine::prefill`]; the scratch memory grows with it (about 1.35 MB
    /// per token).
    pub prefill_chunk: usize,
    /// Split decode attention for global visits of 4096 rows or more (D-021; see
    /// [`AttentionCore::set_split`]).
    pub split_attention: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            context: 8192,
            sliding_rows: None,
            trace: false,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            split_attention: true,
        }
    }
}

/// What to read back after a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Want {
    /// Nothing: the token only extends the state (prefill). The unembedding is skipped.
    Nothing,
    /// The arg-max token.
    Token,
    /// The arg-max token and all logits.
    Logits,
}

#[derive(Debug, Clone, Copy)]
pub struct StepTiming {
    pub gpu: Duration,
    /// Encoding, GPU and wake-up of the step's command buffer.
    pub wall: Duration,
    pub dispatches: usize,
}

pub struct StepOutput {
    /// The arg-max token (lowest id on ties), unless [`Want::Nothing`].
    pub token: Option<i32>,
    pub logits: Option<Vec<f32>>,
    pub timing: StepTiming,
}

/// A sub-block output of one visit that [`Engine::probe`] can read in trace mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Probe {
    /// The attention-input mix: 1 or 3 rows of the hidden size.
    AttentionMix,
    /// A message controller output (the attention rows, or the MLP row).
    Controller(ControllerSite),
    ProjQ,
    ProjK,
    ProjV,
    ProjR,
    ProjGate,
    ProjO,
    /// k and v after their short convolution.
    ConvK,
    ConvV,
    /// Prepared heads (after clip, norm and log scaling).
    HeadsQ,
    HeadsK,
    HeadsV,
    HeadsR,
    /// Attention output before the output gate.
    Attended,
    /// The layer convolution after attention (with its residual): the FP32 partial block.
    AttentionConv,
    MlpMix,
    /// Output of the MoE.
    Moe,
}

/// Scratch buffers of one visit, all FP32.
struct Scratch {
    mixed: Buffer,
    blended: Buffer,
    attention_in: Buffer,
    /// Outputs of the fused attention projections, see the `PROJ_*` offsets.
    proj: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    heads_q: Buffer,
    heads_k: Buffer,
    heads_v: Buffer,
    heads_r: Buffer,
    attended: Buffer,
    gated: Buffer,
    attn_out: Buffer,
    residual: Buffer,
    mlp_mixed: Buffer,
    mlp_blended: Buffer,
    mlp_in: Buffer,
    moe_out: Buffer,
}

impl Scratch {
    fn new(gpu: &Gpu) -> Result<Self> {
        let rows = |n: usize| gpu.alloc::<f32>(n * HIDDEN);
        let floats = |n: usize| gpu.alloc::<f32>(n);
        Ok(Self {
            mixed: rows(ATTENTION_INPUTS)?,
            blended: rows(ATTENTION_INPUTS)?,
            attention_in: rows(ATTENTION_INPUTS)?,
            proj: floats(PROJ_LEN)?,
            k_conv: floats(KV_ROW)?,
            v_conv: floats(KV_ROW)?,
            heads_q: floats(Q_WIDTH)?,
            heads_k: floats(KV_ROW)?,
            heads_v: floats(KV_ROW)?,
            heads_r: floats(R_WIDTH)?,
            attended: floats(Q_WIDTH)?,
            gated: floats(Q_WIDTH)?,
            attn_out: rows(1)?,
            residual: rows(1)?,
            mlp_mixed: rows(1)?,
            mlp_blended: rows(1)?,
            mlp_in: rows(1)?,
            moe_out: rows(1)?,
        })
    }

    /// The buffer holding a probe and the float range of it.
    fn probe(&self, probe: Probe) -> (&Buffer, std::ops::Range<usize>) {
        let projected = |offset: usize, width: usize| (&self.proj, offset..offset + width);
        let buffer = match probe {
            Probe::AttentionMix => &self.mixed,
            Probe::Controller(ControllerSite::Mlp) => &self.mlp_blended,
            Probe::Controller(_) => &self.blended,
            Probe::ProjQ => return projected(PROJ_Q, Q_WIDTH),
            Probe::ProjK => return projected(PROJ_K, KV_ROW),
            Probe::ProjV => return projected(PROJ_V, KV_ROW),
            Probe::ProjR => return projected(PROJ_R, R_WIDTH),
            Probe::ProjGate => return projected(PROJ_GATE, Q_WIDTH),
            Probe::ProjO => &self.attn_out,
            Probe::ConvK => &self.k_conv,
            Probe::ConvV => &self.v_conv,
            Probe::HeadsQ => &self.heads_q,
            Probe::HeadsK => &self.heads_k,
            Probe::HeadsV => &self.heads_v,
            Probe::HeadsR => &self.heads_r,
            Probe::Attended => &self.attended,
            Probe::AttentionConv => &self.residual,
            Probe::MlpMix => &self.mlp_mixed,
            Probe::Moe => &self.moe_out,
        };
        (buffer, 0..buffer.len() / F32)
    }
}

/// The k and v convolutions of a layer: static for sliding layers, input-dependent for
/// global ones.
enum KvConvolutions<'m> {
    Static {
        k: ShortConv<'m>,
        v: ShortConv<'m>,
    },
    /// Boxed: a dynamic convolution carries its projection and scratch, far more than a static one.
    Dynamic {
        k: Box<DynConv<'m>>,
        v: Box<DynConv<'m>>,
    },
}

struct Attention<'m> {
    /// q, k, v, r, gate, sink (and the dynamic convolution taps of global layers) in one
    /// dispatch.
    projections: FusedProjections<'m>,
    /// Sliding layers: the same with a normalised row of their own for q, k and v, which a
    /// layer with messages has.
    message_projections: Option<FusedProjections<'m>>,
    o: Projection<'m>,
    /// `o_proj` for the prefill GEMM.
    o_gemm: FusedProjections<'m>,
    convolutions: KvConvolutions<'m>,
}

/// Message controllers and the message-bank readout of a core layer.
struct Messaging<'m> {
    readout: Mix<'m>,
    /// The attn, k and v controllers, one dispatch pair.
    attention_controllers: Controllers<'m>,
    mlp_controller: Controllers<'m>,
}

/// Everything of one distinct layer (a looped layer's visits share it).
struct Layer<'m> {
    sliding: bool,
    /// Block boundary: the layer input is saved as a block and the attention convolution
    /// takes no residual.
    boundary: bool,
    attention_mix: Option<Mix<'m>>,
    /// The attention input norms: one row for sliding layers, q/k/v rows for global ones.
    attention_norm: NormSet<'m>,
    /// The same on the three rows the controllers blend (core layers).
    attention_norm_messages: Option<NormSet<'m>>,
    messaging: Option<Messaging<'m>>,
    attention: Attention<'m>,
    attention_conv: ShortConv<'m>,
    mlp_mix: Mix<'m>,
    post_attention_norm: Norm<'m>,
    router: Router<'m>,
    experts: Experts<'m>,
    mlp_conv: ShortConv<'m>,
}

fn layer_tensor(layer: usize, suffix: &str) -> String {
    format!("language_model.model.layers.{layer}.{suffix}")
}

impl<'m> Layer<'m> {
    fn new(model: &'m Model, layer: usize) -> Result<Self> {
        let Model {
            gpu,
            config,
            checkpoint,
            weights,
            affine,
            block_kernels: kernels,
            expert_kernels,
            dynconv_kernel,
            ..
        } = model;
        let text = &config.text;
        let sliding = text.layer_is_sliding(layer);
        let proj = |name: &str| {
            Projection::new(
                affine,
                weights,
                checkpoint,
                config,
                &layer_tensor(layer, &format!("self_attn.{name}_proj")),
            )
        };
        let norm = |name: &str, input, output| {
            Norm::new(
                kernels,
                weights,
                &layer_tensor(layer, &format!("{name}.weight")),
                input,
                output,
            )
        };
        // Only the embedding feeding layer 0 is a BF16 tensor in the reference; every other
        // norm input is an FP32 mix, controller or residual.
        let input = if layer == 0 {
            Precision::Bf16
        } else {
            Precision::Fp32
        };
        let norm_weights: Vec<String> = if sliding {
            vec![layer_tensor(layer, "input_layernorm.weight")]
        } else {
            ["q", "k", "v"]
                .iter()
                .map(|p| layer_tensor(layer, &format!("{p}_input_layernorm.weight")))
                .collect()
        };
        // Row `i` of the attention inputs is normalised by norm `i` (sliding layers share one).
        let norm_rows = |rows: usize, src: &dyn Fn(usize) -> usize| -> Result<NormSet<'m>> {
            let specs: Vec<NormRow> = (0..rows)
                .map(|i| NormRow {
                    weight_name: &norm_weights[i.min(norm_weights.len() - 1)],
                    src_row: src(i),
                    out_row: i,
                    input,
                    output: Precision::Bf16,
                })
                .collect();
            NormSet::new(kernels, weights, &specs)
        };
        // Without messages the rows come from the mix (one row for sliding layers, three for
        // global ones); with messages from the three blended rows.
        let attention_norm = norm_rows(norm_weights.len(), &|i| i)?;
        let convolutions = if sliding {
            let conv = |name: &str| {
                ShortConv::new(
                    kernels,
                    weights,
                    &layer_tensor(layer, &format!("self_attn.{name}.conv.weight")),
                    KV_ROW,
                )
            };
            KvConvolutions::Static {
                k: conv("k_sconv")?,
                v: conv("v_sconv")?,
            }
        } else {
            let conv = |name: &str| {
                DynConv::new(
                    dynconv_kernel,
                    affine,
                    weights,
                    checkpoint,
                    config,
                    &layer_tensor(layer, &format!("self_attn.{name}")),
                )
            };
            KvConvolutions::Dynamic {
                k: Box::new(conv("k_sconv")?),
                v: Box::new(conv("v_sconv")?),
            }
        };
        let layer_conv = |name: &str| {
            ShortConv::new(
                kernels,
                weights,
                &layer_tensor(layer, &format!("{name}.conv.weight")),
                HIDDEN,
            )
        };
        let (q, k, v) = (proj("q")?, proj("k")?, proj("v")?);
        let (r, gate, sink) = (proj("r")?, proj("gate")?, proj("sink")?);
        let o = proj("o")?;
        let o_gemm = FusedProjections::new(
            affine,
            weights,
            &[FusedPart {
                projection: &o,
                input_row: 0,
                output_offset: 0,
                conv: None,
            }],
        )?;
        ensure!(
            q.rows() == Q_WIDTH
                && k.rows() == KV_ROW
                && v.rows() == KV_ROW
                && r.rows() == R_WIDTH
                && gate.rows() == Q_WIDTH
                && sink.rows() == SINK_WIDTH,
            "layer {layer}: unexpected projection shapes"
        );
        // `rows`: the input row of q, k and v. Sliding layers without messages share row 0;
        // with messages (and in global layers) each has its own normalised row.
        let fuse = |rows: [usize; 3]| -> Result<FusedProjections<'m>> {
            let part = |projection, input_row, output_offset| FusedPart {
                projection,
                input_row,
                output_offset,
                conv: None,
            };
            let conv_part =
                |projection, input_row, output_offset, kind, conv: &ShortConv<'m>| FusedPart {
                    conv: Some((kind, conv.weight())),
                    ..part(projection, input_row, output_offset)
                };
            let (k_part, v_part) = match &convolutions {
                KvConvolutions::Static {
                    k: conv_k,
                    v: conv_v,
                } => (
                    conv_part(&k, rows[1], PROJ_K, KvKind::K, conv_k),
                    conv_part(&v, rows[2], PROJ_V, KvKind::V, conv_v),
                ),
                KvConvolutions::Dynamic { .. } => {
                    (part(&k, rows[1], PROJ_K), part(&v, rows[2], PROJ_V))
                }
            };
            let mut parts = vec![
                part(&q, rows[0], PROJ_Q),
                k_part,
                v_part,
                part(&r, rows[0], PROJ_R),
                part(&gate, rows[0], PROJ_GATE),
                part(&sink, rows[0], PROJ_SINK),
            ];
            if let KvConvolutions::Dynamic { k, v } = &convolutions {
                parts.push(part(k.weight_projection(), rows[1], PROJ_TAPS_K));
                parts.push(part(v.weight_projection(), rows[2], PROJ_TAPS_V));
            }
            FusedProjections::new(affine, weights, &parts)
        };
        let projections = fuse(if sliding { [0, 0, 0] } else { [0, 1, 2] })?;
        let message_projections = if sliding {
            Some(fuse([0, 1, 2])?)
        } else {
            None
        };
        let core = &text.loop_config;
        let messaging = if (core.core_start..core.core_end).contains(&layer) {
            let rows = |site, x_row, message_row, out_row| ControllerSpec {
                site,
                x_row,
                message_row,
                out_row,
            };
            // Sliding layers have one mix row for all three sites.
            let x_row = |i: usize| if sliding { 0 } else { i };
            Some(Messaging {
                readout: Mix::messages(kernels, weights, config, layer)?,
                attention_controllers: Controllers::new(
                    kernels,
                    weights,
                    layer,
                    &[
                        rows(ControllerSite::Attn, x_row(0), 0, 0),
                        rows(ControllerSite::K, x_row(1), 1, 1),
                        rows(ControllerSite::V, x_row(2), 2, 2),
                    ],
                )?,
                mlp_controller: Controllers::new(
                    kernels,
                    weights,
                    layer,
                    &[rows(ControllerSite::Mlp, 0, 0, 0)],
                )?,
            })
        } else {
            None
        };
        let attention_norm_messages = messaging
            .is_some()
            .then(|| norm_rows(ATTENTION_INPUTS, &|i| i))
            .transpose()?;
        Ok(Self {
            sliding,
            boundary: layer.is_multiple_of(text.n_layers_per_attn_res_block),
            attention_mix: if layer > 0 {
                Some(Mix::attention_input(kernels, weights, config, layer)?)
            } else {
                None
            },
            attention_norm,
            attention_norm_messages,
            messaging,
            attention: Attention {
                projections,
                message_projections,
                o,
                o_gemm,
                convolutions,
            },
            attention_conv: layer_conv("attn_sconv")?,
            mlp_mix: Mix::mlp_input(kernels, weights, layer)?,
            post_attention_norm: norm(
                "post_attention_layernorm",
                Precision::Fp32,
                Precision::Bf16,
            )?,
            router: Router::new(gpu, expert_kernels, weights, layer)?,
            experts: Experts::new(gpu, expert_kernels, weights, config, layer)?,
            mlp_conv: layer_conv("mlp_sconv")?,
        })
    }
}

/// Position of the schedule between visits of one token.
struct Schedule {
    /// Stream row of the partial block state entering the next visit.
    x: usize,
    /// Saved blocks in `Engine::blocks`.
    blocks: usize,
    /// Row of `x` and number of blocks at the start of the looped core.
    prelude: Option<(usize, usize)>,
    /// Message bank of the previous pass: blocks in `Engine::bank` plus the stream row of
    /// the last partial.
    bank: Option<(usize, usize)>,
}

pub struct Engine<'m> {
    model: &'m Model,
    options: EngineOptions,
    visits: Vec<usize>,
    layers: Vec<Layer<'m>>,
    embedding: Embedding<'m>,
    attention_core: AttentionCore<'m>,
    final_mix: Mix<'m>,
    final_norm: Norm<'m>,
    unembedding: Unembedding<'m>,
    state: State,
    scratch: Vec<Scratch>,
    /// `[visits + 1, hidden]`: embedding, then the output of every visit.
    stream: Buffer,
    /// Saved block states `[MAX_STATES, hidden]`.
    blocks: Buffer,
    /// The blocks the message bank reads, copied because the next pass overwrites `blocks`.
    bank: Buffer,
    /// Message-bank readouts, [`MESSAGE_QUERIES`] rows per visit (written once per pass).
    messages: Buffer,
    final_mixed: Buffer,
    hidden: Buffer,
    logits: Buffer,
    token: Buffer,
    next_token: Buffer,
    /// Greedy chaining ([`Engine::step_chained`]): the arg-max token of consecutive steps
    /// alternates between these two buffers; the next step's embedding reads the previous
    /// step's, so no CPU round trip lies between two steps.
    chain_tokens: [Buffer; 2],
    /// The speculative step committed ahead of the caller (see [`Engine::step_chained`]).
    chain: Option<ChainedStep>,
    /// The token the speculative step in `chain` feeds (the previous step's result).
    chain_feeds: i32,
    /// Router output of every visit, `[visits, top_k]`.
    route_indices: Buffer,
    route_weights: Buffer,
    top_k: usize,
    /// Scratch of the batched prefill, allocated by its first use.
    prefill: Option<prefill::PrefillBuffers>,
    /// Test hook ([`Engine::fail_next_mutation`]): the next token or chunk fails after it began.
    inject_failure: AtomicBool,
}

#[derive(Clone, Copy)]
enum ChainInput {
    /// The token the host wrote to `Engine::token`.
    Host,
    /// The arg-max of the step that wrote `chain_tokens[i]`.
    Previous(usize),
}

/// A step committed to the GPU whose result has not been read yet.
struct ChainedStep {
    flight: InFlight,
    /// Which of `chain_tokens` its arg-max goes to.
    out: usize,
}

mod prefill;

fn row<'b>(buffer: &'b Buffer, index: usize) -> Binding<'b> {
    buffer.at(index * HIDDEN * F32)
}

impl<'m> Engine<'m> {
    pub fn new(model: &'m Model, options: EngineOptions) -> Result<Self> {
        let Model {
            gpu,
            config,
            checkpoint,
            weights,
            affine,
            block_kernels,
            expert_kernels,
            ..
        } = model;
        let text: &TextConfig = &config.text;
        let visits = text.layer_indices();
        ensure!(options.context > 0, "the context limit must be positive");
        let layers = (0..text.num_hidden_layers)
            .map(|layer| {
                Layer::new(model, layer).with_context(|| format!("building layer {layer}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let unembedding = Unembedding::new(gpu, affine, weights, checkpoint, config)?;
        let top_k = expert_kernels.top_k();
        let scratch_sets = if options.trace { visits.len() } else { 1 };
        Ok(Self {
            model,
            options,
            layers,
            embedding: Embedding::new(affine, weights, checkpoint, config)?,
            attention_core: {
                let mut core = AttentionCore::new(gpu, weights, config)?;
                core.set_split(options.split_attention);
                core
            },
            final_mix: Mix::final_input(block_kernels, weights)?,
            final_norm: Norm::new(
                block_kernels,
                weights,
                "language_model.model.norm.weight",
                Precision::Fp32,
                Precision::Fp32,
            )?,
            state: State::new(gpu, config, options.context, options.sliding_rows)?,
            scratch: (0..scratch_sets)
                .map(|_| Scratch::new(gpu))
                .collect::<Result<_>>()?,
            stream: gpu.alloc::<f32>((visits.len() + 1) * HIDDEN)?,
            blocks: gpu.alloc::<f32>(MAX_STATES * HIDDEN)?,
            bank: gpu.alloc::<f32>(MAX_STATES * HIDDEN)?,
            messages: gpu.alloc::<f32>(visits.len() * MESSAGE_QUERIES * HIDDEN)?,
            final_mixed: gpu.alloc::<f32>(HIDDEN)?,
            hidden: gpu.alloc::<f32>(HIDDEN)?,
            logits: gpu.alloc::<f32>(unembedding.vocab())?,
            token: gpu.alloc::<i32>(1)?,
            next_token: gpu.alloc::<i32>(1)?,
            chain_tokens: [gpu.alloc::<i32>(1)?, gpu.alloc::<i32>(1)?],
            chain: None,
            chain_feeds: 0,
            route_indices: gpu.alloc::<i32>(visits.len() * top_k)?,
            route_weights: gpu.alloc::<f32>(visits.len() * top_k)?,
            unembedding,
            top_k,
            visits,
            prefill: None,
            inject_failure: AtomicBool::new(false),
        })
    }

    pub fn config(&self) -> &Config {
        &self.model.config
    }

    /// Starts a new sequence.
    pub fn reset(&mut self) -> Result<()> {
        // A speculative step still in flight is simply waited for: the state is cleared anyway.
        self.chain = None;
        self.state.reset()
    }

    /// Test hook: makes the next token or prefill chunk fail after it has begun mutating the
    /// state (a chunk fails after its first command buffer completed), the way a GPU error
    /// would. The engine is then poisoned until [`Engine::reset`].
    #[doc(hidden)]
    pub fn fail_next_mutation(&self) {
        self.inject_failure.store(true, Ordering::Relaxed);
    }

    fn injected_failure(&self) -> Result<()> {
        ensure!(
            !self.inject_failure.swap(false, Ordering::Relaxed),
            "injected failure"
        );
        Ok(())
    }

    /// Tokens fed since the last reset (not counting a speculative step of
    /// [`Engine::step_chained`] that has been committed but not asked for).
    pub fn position(&self) -> usize {
        self.state.position() - usize::from(self.chain.is_some())
    }

    /// Records the current state (position, caches, convolution states) as the restore point
    /// for [`Engine::rewind_to_mark`], replacing any earlier one; for prompt-prefix reuse:
    /// feed the prompt, mark, generate, rewind, feed the next prompt's new tail. Refused
    /// while a speculative step of [`Engine::step_chained`] is in flight (the state is one
    /// token past what the caller has seen): mark before the chain starts. The mark survives
    /// sliding-window compactions (see [`State::mark`]) and dies only at `reset` or at the
    /// next `mark`.
    pub fn mark(&mut self) -> Result<()> {
        self.ensure_settled()?;
        self.state.mark(&self.model.gpu)
    }

    /// Position of the live mark (tokens fed when it was set), if any.
    pub fn marked_position(&self) -> Option<usize> {
        self.state.marked_position()
    }

    /// Returns to the state at the last [`Engine::mark`], bit for bit: whatever was fed or
    /// generated since (a chained run included, whose speculative step is waited for and
    /// discarded) is forgotten, and the next step behaves as if it had been the one after
    /// the mark. The mark stays live. Errors when there is no mark (never set, or `reset`
    /// since); the engine is then unchanged.
    pub fn rewind_to_mark(&mut self) -> Result<()> {
        self.state.ensure_clean()?;
        let had_mark = self.state.marked_position().is_some();
        ensure!(
            had_mark,
            "no restore point: mark() was not called since the last reset"
        );
        // The speculative step is waited for and its result discarded, but not its failure:
        // its command buffer may have carried the first compaction after the mark (which saves
        // the mark's rows), so a failed one leaves the restore point unknown.
        if let Some(pending) = self.chain.take() {
            if let Err(e) = pending.flight.wait() {
                self.state.poison();
                return Err(e.context("the discarded speculative step failed; reset() first"));
            }
        }
        self.state
            .rewind_to_mark(&self.model.gpu, &self.model.copier)
    }

    /// What the state archive stores for this engine (see [`crate::archive`]).
    pub fn archive_geometry(&self) -> ArchiveGeometry {
        self.state.archive_geometry()
    }

    /// Whether [`Engine::export_snapshot`] can run now: no speculative chained step is in flight
    /// (it advanced the convolution states one token past the sequence) and the state is sound.
    pub fn can_snapshot(&self) -> bool {
        self.chain.is_none() && !self.state.is_poisoned()
    }

    /// Appends the K/V rows `from..to` of the global visits to `out` (see
    /// [`State::export_global_rows`]); `to` is at most [`Engine::position`]. Safe while a
    /// chained step runs: the rows below the position are complete and the step writes later ones.
    pub fn export_rows(&self, from: usize, to: usize, out: &mut Vec<u8>) -> Result<()> {
        ensure!(
            to <= self.position(),
            "rows up to {to} of a sequence of {} tokens",
            self.position()
        );
        self.state.export_global_rows(from, to, out)
    }

    /// Appends the rest of the state at the current position to `out` (see
    /// [`State::export_snapshot`]) and returns that position. Needs [`Engine::can_snapshot`].
    pub fn export_snapshot(&self, out: &mut Vec<u8>) -> Result<usize> {
        self.ensure_settled()?;
        self.state.export_snapshot(out)?;
        Ok(self.state.position())
    }

    /// Bytes [`Engine::export_snapshot`] appends at `position`.
    pub fn snapshot_bytes(&self, position: usize) -> usize {
        self.state.snapshot_bytes(position)
    }

    /// Starts restoring an archived sequence: forgets the current one; follow with
    /// [`Engine::import_rows`] for the global rows and [`Engine::import_snapshot`] to finish.
    /// Until then (and after a failure in between) the engine must not be stepped, which its
    /// poisoned state enforces; `reset` recovers.
    pub fn import_begin(&mut self) -> Result<()> {
        self.reset()
    }

    /// See [`State::import_global_rows`].
    pub fn import_rows(
        &mut self,
        start: usize,
        count: usize,
        use_rows: usize,
        rows: &[u8],
    ) -> Result<()> {
        self.state.import_global_rows(start, count, use_rows, rows)
    }

    /// Completes the restore (see [`State::import_snapshot`]); the engine is then at
    /// `position`, bit for bit what it was when the snapshot was exported.
    pub fn import_snapshot(&mut self, position: usize, payload: &[u8]) -> Result<()> {
        self.state.import_snapshot(position, payload)
    }

    /// Feeds one token and returns what `want` asks for.
    pub fn step(&mut self, token: i32, want: Want) -> Result<StepOutput> {
        self.ensure_settled()?;
        self.check_token(token)?;
        let slots = self.state.next_token()?;
        self.token.write(&[token])?;
        // From here the GPU state may change; it is the host's again once `advance` ran.
        self.state.poison();
        self.injected_failure()?;
        let mut pass = self.model.gpu.pass()?;
        self.encode_token(
            &mut pass,
            &slots,
            want,
            self.token.at(0),
            self.next_token.at(0),
        )?;
        let dispatches = pass.dispatches();
        let timing = pass.finish()?;
        self.state.advance(&slots);
        Ok(StepOutput {
            token: (want != Want::Nothing).then(|| self.next_token.read::<i32>()[0]),
            logits: (want == Want::Logits).then(|| self.logits.read::<f32>()),
            timing: StepTiming {
                gpu: timing.gpu,
                wall: timing.wall,
                dispatches,
            },
        })
    }

    /// Rejects an id outside the vocabulary: the embedding kernel would read past its table (or,
    /// for a negative id, before it) and feed whatever lies there.
    fn check_token(&self, token: i32) -> Result<()> {
        ensure!(
            usize::try_from(token).is_ok_and(|t| t < self.unembedding.vocab()),
            "token id {token} is outside the vocabulary of {} tokens",
            self.unembedding.vocab()
        );
        Ok(())
    }

    /// Profiling runs every dispatch to completion in a command buffer of its own, which a
    /// chained step cannot be: refused before any state changes or anything is encoded.
    fn ensure_not_profiling() -> Result<()> {
        ensure!(
            !crate::gpu::profiling_enabled(),
            "step_chained cannot run while kernel profiling is on"
        );
        Ok(())
    }

    fn ensure_settled(&self) -> Result<()> {
        ensure!(
            self.chain.is_none(),
            "a speculative chained step is in flight: call reset() before another kind of step"
        );
        Ok(())
    }

    /// Commits one token's command buffer without waiting for it. The embedding reads
    /// `input`, the arg-max goes to `chain_tokens[out]`. The host-side state advances now, as
    /// the slots of a step depend only on the position.
    fn launch(&mut self, input: ChainInput, out: usize) -> Result<ChainedStep> {
        Self::ensure_not_profiling()?;
        let slots = self.state.next_token()?;
        self.state.poison();
        self.injected_failure()?;
        let mut pass = self.model.gpu.pass_retained()?;
        let input = match input {
            ChainInput::Host => self.token.at(0),
            ChainInput::Previous(buffer) => self.chain_tokens[buffer].at(0),
        };
        self.encode_token(
            &mut pass,
            &slots,
            Want::Token,
            input,
            self.chain_tokens[out].at(0),
        )?;
        let flight = pass.commit(Arc::clone(&self.model.checkpoint))?;
        self.state.advance(&slots);
        Ok(ChainedStep { flight, out })
    }

    /// Feeds `token` and returns the arg-max next token, like `step(token, Want::Token)`, but
    /// with the *next* step already committed to the GPU (it reads this step's arg-max from
    /// a GPU buffer), so that consecutive greedy steps run back to back without a CPU round
    /// trip (about 0.6 ms per token). Contract: after the first call (which starts a chain),
    /// every call must pass the token the previous call returned. Anything else is rejected;
    /// start over with [`Engine::reset`].
    ///
    /// Nothing is ever undone: when the caller stops (end token, stop string, budget), one
    /// speculative step is in flight or done and has advanced the state by one token. That is
    /// harmless because a finished sequence is never continued (every generation begins with
    /// `reset`, which waits for it), and `step`/`prefill` refuse to run on top of it rather
    /// than silently continue a sequence one token too far. The speculative step is skipped
    /// when the context is full.
    pub fn step_chained(&mut self, token: i32) -> Result<StepOutput> {
        Self::ensure_not_profiling()?;
        ensure!(
            self.chain.is_none() || self.chain_feeds == token,
            "step_chained: token {token} is not the previous result {}; reset() first",
            self.chain_feeds
        );
        let current = match self.chain.take() {
            Some(pending) => pending,
            None => {
                self.check_token(token)?;
                self.token.write(&[token])?;
                self.launch(ChainInput::Host, 0)?
            }
        };
        let dispatches = current.flight.dispatches();
        let next = if self.state.next_token().is_ok() {
            Some(self.launch(ChainInput::Previous(current.out), 1 - current.out)?)
        } else {
            None
        };
        let timing = match current.flight.wait() {
            Ok(timing) => timing,
            Err(e) => {
                // The host state already counts both committed steps; the GPU did not run them.
                self.state.poison();
                return Err(e);
            }
        };
        let result = self.chain_tokens[current.out].read::<i32>()[0];
        self.chain = next;
        self.chain_feeds = result;
        Ok(StepOutput {
            token: Some(result),
            logits: None,
            timing: StepTiming {
                gpu: timing.gpu,
                wall: timing.wall,
                dispatches,
            },
        })
    }

    /// Waits for the speculative step of [`Engine::step_chained`], if one is in flight. The
    /// getters below read buffers that step writes; afterwards they describe it (the newest
    /// step that was committed), not the step whose result the caller last saw.
    fn settle(&self) {
        if let Some(chain) = &self.chain {
            chain.flight.wait_idle();
        }
    }

    /// The stream of the last step: `[visits + 1, hidden]`, the embedding then every visit's
    /// output. During a chain, the stream of the speculative step (see [`Engine::settle`]).
    pub fn stream(&self) -> Vec<f32> {
        self.settle();
        self.stream.read()
    }

    /// The final normalised hidden state of the last step that read out tokens (FP32; the
    /// unembedding rounds it to BF16).
    pub fn hidden(&self) -> Vec<f32> {
        self.settle();
        self.hidden.read()
    }

    /// Router selection and weights of every visit of the last step, `[visits, top_k]`.
    pub fn routes(&self) -> (Vec<i32>, Vec<f32>) {
        self.settle();
        (self.route_indices.read(), self.route_weights.read())
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// A sub-block output of `visit` in the last step (one row for a controller, all three
    /// rows for the attention mix). Needs [`EngineOptions::trace`].
    pub fn probe(&self, visit: usize, probe: Probe) -> Result<Vec<f32>> {
        ensure!(self.options.trace, "probing needs a trace-mode engine");
        self.settle();
        let scratch = self
            .scratch
            .get(visit)
            .with_context(|| format!("visit {visit} out of range"))?;
        let (buffer, range) = scratch.probe(probe);
        let values = buffer.read::<f32>()[range].to_vec();
        Ok(match probe {
            Probe::Controller(ControllerSite::Attn) => values[..HIDDEN].to_vec(),
            Probe::Controller(ControllerSite::K) => values[HIDDEN..2 * HIDDEN].to_vec(),
            Probe::Controller(ControllerSite::V) => values[2 * HIDDEN..].to_vec(),
            _ => values,
        })
    }

    /// The final attention-residual output after the last visit (trace key `final.out`).
    pub fn final_mix_output(&self) -> Vec<f32> {
        self.settle();
        self.final_mixed.read()
    }

    fn scratch_of(&self, visit: usize) -> &Scratch {
        &self.scratch[if self.options.trace { visit } else { 0 }]
    }

    /// The whole token: embedding, the visit schedule, final mix, norm and unembedding.
    fn encode_token<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        slots: &TokenSlots,
        want: Want,
        input: Binding<'b>,
        output: Binding<'b>,
    ) -> Result<()> {
        let core = &self.model.config.text.loop_config;
        self.embedding.encode(pass, input, row(&self.stream, 0))?;
        if slots.compact {
            self.state
                .encode_compaction(pass, &self.model.copier)
                .context("compacting the sliding caches")?;
        }
        let mut s = Schedule {
            x: 0,
            blocks: 0,
            prelude: None,
            bank: None,
        };
        for (visit, &layer) in self.visits.iter().enumerate() {
            if layer == core.core_start {
                self.enter_core(pass, &mut s)?;
                if let Some((count, partial)) = s.bank {
                    // Every core layer of this pass reads the same bank and partial with its own
                    // queries: one dispatch, one grid row per layer, rows of `messages` by visit
                    // (the core layers are visited in order).
                    let messaging = self.layers[layer].messaging.as_ref().with_context(|| {
                        format!("layer {layer} has a message bank but no queries")
                    })?;
                    messaging.readout.encode_layers(
                        pass,
                        self.bank.at(0),
                        count,
                        row(&self.stream, partial),
                        row(&self.messages, visit * MESSAGE_QUERIES),
                        core.core_end - core.core_start,
                    )?;
                }
            }
            // Messages exist from the second pass on, for core layers only: the first row of
            // this visit's rows in `self.messages`.
            let messages = s
                .bank
                .filter(|_| layer < core.core_end)
                .map(|_| visit * MESSAGE_QUERIES);
            s.x = self
                .encode_visit(pass, visit, layer, &mut s, messages, slots)
                .with_context(|| format!("visit {visit} (layer {layer})"))?;
        }
        self.final_mix.encode_with_norm(
            pass,
            self.blocks.at(0),
            s.blocks,
            row(&self.stream, s.x),
            self.final_mixed.at(0),
            self.final_norm.as_set(),
            self.hidden.at(0),
        )?;
        if want != Want::Nothing {
            self.unembedding
                .encode(pass, self.hidden.at(0), self.logits.at(0))?;
            self.unembedding
                .encode_argmax(pass, self.logits.at(0), output)?;
        }
        Ok(())
    }

    /// The start of every core pass. The first one snapshots the prelude. Each later pass
    /// builds the message bank from the blocks the previous pass appended (except the
    /// prelude partial it began with) plus its last partial, then restarts from the prelude.
    fn enter_core<'b>(&'b self, pass: &mut Pass<'b>, s: &mut Schedule) -> Result<()> {
        let Some((prelude_x, prelude_blocks)) = s.prelude else {
            s.prelude = Some((s.x, s.blocks));
            return Ok(());
        };
        // The first block appended in the core is the prelude partial itself.
        let first = prelude_blocks + 1;
        let count = s.blocks.saturating_sub(first);
        if count > 0 {
            self.model.copier.encode(
                pass,
                self.blocks.at(first * HIDDEN * F32),
                self.bank.at(0),
                count * HIDDEN,
            )?;
        }
        s.bank = Some((count, s.x));
        s.x = prelude_x;
        s.blocks = prelude_blocks;
        Ok(())
    }

    /// One `DecoderLayer.__call__`. `s.x` is the layer input; returns the stream row of its
    /// output. `s.blocks` grows at block boundaries.
    fn encode_visit<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        visit: usize,
        layer: usize,
        s: &mut Schedule,
        messages: Option<usize>,
        slots: &TokenSlots,
    ) -> Result<usize> {
        let l = &self.layers[layer];
        let scratch = self.scratch_of(visit);
        let x = row(&self.stream, s.x);

        self.encode_attention_inputs(pass, l, scratch, x, s.blocks, messages)?;
        let slot = if l.sliding {
            slots.sliding
        } else {
            slots.global
        };
        // The attention convolution (FP32, in `o_proj`'s dispatch) takes the layer input as its
        // residual, except at block boundaries.
        self.encode_attention(
            pass,
            visit,
            layer,
            scratch,
            messages.is_some(),
            (!l.boundary).then_some(x),
            slot,
            slots.position,
        )?;
        if l.boundary {
            ensure!(
                s.blocks + 1 < MAX_STATES,
                "more saved blocks than one mix reads"
            );
            self.model
                .copier
                .encode(pass, x, row(&self.blocks, s.blocks), HIDDEN)?;
            s.blocks += 1;
        }
        let out = visit + 1;
        self.encode_mlp(pass, visit, layer, scratch, s.blocks, messages)?;
        Ok(out)
    }

    /// The q, k and v inputs of attention (rows of `scratch.attention_in`): the attention-residual
    /// mix, blended with the messages when there are any, then normalised. A sliding layer
    /// without messages normalises one row, which all projections read.
    fn encode_attention_inputs<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        l: &'b Layer<'m>,
        scratch: &'b Scratch,
        x: Binding<'b>,
        blocks: usize,
        messages: Option<usize>,
    ) -> Result<()> {
        // Without messages, a sliding layer norms the one mixed row right after the mix: one dispatch.
        let message_case = matches!(
            (&l.messaging, &l.attention_norm_messages, messages),
            (Some(_), Some(_), Some(_))
        );
        if let (Some(mix), false) = (&l.attention_mix, message_case) {
            if mix.n_queries() == 1 && l.attention_norm.rows() == 1 {
                return mix.encode_with_norm(
                    pass,
                    self.blocks.at(0),
                    blocks,
                    x,
                    scratch.mixed.at(0),
                    &l.attention_norm,
                    scratch.attention_in.at(0),
                );
            }
        }
        let mixed = match &l.attention_mix {
            Some(mix) => {
                mix.encode(pass, self.blocks.at(0), blocks, x, scratch.mixed.at(0))?;
                scratch.mixed.at(0)
            }
            None => x,
        };
        match (&l.messaging, &l.attention_norm_messages, messages) {
            (Some(messaging), Some(norm), Some(first_row)) => {
                messaging.attention_controllers.encode(
                    pass,
                    mixed,
                    row(&self.messages, first_row),
                    scratch.blended.at(0),
                )?;
                norm.encode(pass, scratch.blended.at(0), scratch.attention_in.at(0))
            }
            _ => l
                .attention_norm
                .encode(pass, mixed, scratch.attention_in.at(0)),
        }
    }

    /// `Attention.__call__`: projections, k/v convolutions, head preparation, cache append,
    /// attention, output gate, `o_proj` (into `scratch.attn_out`) and the layer's attention
    /// convolution (into `scratch.residual`).
    #[allow(clippy::too_many_arguments)]
    fn encode_attention<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        visit: usize,
        layer: usize,
        scratch: &'b Scratch,
        messages: bool,
        residual: Option<Binding<'b>>,
        slot: Slot,
        position: u32,
    ) -> Result<()> {
        let a = &self.layers[layer].attention;
        let attention_conv = &self.layers[layer].attention_conv;
        let state = self.state.visit(visit);
        let at = |offset: usize| scratch.proj.at(offset * F32);
        let (q, k, v, r) = (at(PROJ_Q), at(PROJ_K), at(PROJ_V), at(PROJ_R));
        let projections = match (&a.message_projections, messages) {
            (Some(with_messages), true) => with_messages,
            _ => &a.projections,
        };
        // The static k/v convolutions of sliding layers are epilogues of the projections.
        let epilogues = matches!(a.convolutions, KvConvolutions::Static { .. }).then(|| KvConvIo {
            k_state: state.k_conv.at(0),
            v_state: state.v_conv.at(0),
            k_out: scratch.k_conv.at(0),
            v_out: scratch.v_conv.at(0),
        });
        projections.encode(
            pass,
            scratch.attention_in.at(0),
            scratch.proj.at(0),
            epilogues,
        )?;
        match &a.convolutions {
            KvConvolutions::Static { .. } => {}
            KvConvolutions::Dynamic {
                k: conv_k,
                v: conv_v,
            } => {
                conv_k.encode_pair(
                    pass,
                    conv_v,
                    [at(PROJ_TAPS_K), k, state.k_conv.at(0), scratch.k_conv.at(0)],
                    [at(PROJ_TAPS_V), v, state.v_conv.at(0), scratch.v_conv.at(0)],
                )?;
            }
        }
        self.attention_core.encode(
            pass,
            layer,
            position,
            slot.window,
            CoreInputs {
                q,
                k: scratch.k_conv.at(0),
                v: scratch.v_conv.at(0),
                r,
                sinks: at(PROJ_SINK),
                gate: at(PROJ_GATE),
            },
            state.keys.at(0),
            state.values.at(0),
            CoreOutputs {
                heads: HeadOutputs {
                    q: scratch.heads_q.at(0),
                    k: scratch.heads_k.at(0),
                    v: scratch.heads_v.at(0),
                    r: scratch.heads_r.at(0),
                },
                attended: scratch.attended.at(0),
                gated: scratch.gated.at(0),
            },
        )?;
        a.o.encode_with_conv(
            pass,
            scratch.gated.at(0),
            scratch.attn_out.at(0),
            ConvEpilogue {
                weight: attention_conv.weight(),
                state: state.attn_conv.at(0),
                residual,
                out: scratch.residual.at(0),
            },
        )
    }

    /// The MLP half of a layer: input mix, message controller, normalisation, router, experts
    /// (the MoE output lands in `scratch.moe_out`) and the layer's short convolution, which
    /// writes the visit's output row of the stream.
    fn encode_mlp<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        visit: usize,
        layer: usize,
        scratch: &'b Scratch,
        blocks: usize,
        messages: Option<usize>,
    ) -> Result<()> {
        let l = &self.layers[layer];
        match (&l.messaging, messages) {
            (Some(messaging), Some(first_row)) => {
                l.mlp_mix.encode(
                    pass,
                    self.blocks.at(0),
                    blocks,
                    scratch.residual.at(0),
                    scratch.mlp_mixed.at(0),
                )?;
                messaging.mlp_controller.encode(
                    pass,
                    scratch.mlp_mixed.at(0),
                    row(&self.messages, first_row + 3),
                    scratch.mlp_blended.at(0),
                )?;
                l.post_attention_norm.encode(
                    pass,
                    scratch.mlp_blended.at(0),
                    scratch.mlp_in.at(0),
                )?;
            }
            // Without messages the norm follows the mix directly: one dispatch.
            _ => l.mlp_mix.encode_with_norm(
                pass,
                self.blocks.at(0),
                blocks,
                scratch.residual.at(0),
                scratch.mlp_mixed.at(0),
                l.post_attention_norm.as_set(),
                scratch.mlp_in.at(0),
            )?,
        }
        let indices = self.route_indices.at(visit * self.top_k * size_of::<i32>());
        let weights = self.route_weights.at(visit * self.top_k * F32);
        let selection = l
            .router
            .encode(pass, scratch.mlp_in.at(0), indices, weights)?;
        l.experts.encode(
            pass,
            scratch.mlp_in.at(0),
            selection,
            scratch.moe_out.at(0),
            ConvTail {
                weight: l.mlp_conv.weight(),
                state: self.state.visit(visit).mlp_conv.at(0),
                residual: scratch.residual.at(0),
                out: row(&self.stream, visit + 1),
            },
        )
    }
}
