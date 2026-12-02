//! The sparse MoE of one layer visit: top-8 router and NVFP4 / MXFP8 / affine 3-bit expert
//! projections.
//!
//! [`ExpertKernels`] compiles the shaders once; a [`Router`] and an [`Experts`] are built per
//! layer from it and only append dispatches to a [`Pass`]. Selected experts and their
//! weights travel between the router and the experts through GPU buffers, never the CPU.

use anyhow::{bail, ensure, Context, Result};

use crate::config::{Config, QuantMode};
use crate::gpu::{Binding, Buffer, Gpu, Kernel, Pass, Weights};
use crate::layout::Format;

const SHADER: &str = include_str!("../../shaders/experts.metal");

const SIMD_WIDTH: usize = 32;
/// Expert kernels: threads per threadgroup, and output rows per threadgroup of the up/gate
/// and of the down kernels (`NV_THREADS`, `UG_ROWS`, `DN_ROWS` in the shader).
const EXPERT_THREADS: usize = 256;
const UP_GATE_ROWS: usize = 32;
const DOWN_ROWS: usize = 8;
/// The affine 3-bit decode kernels' rows per threadgroup (`Q3_UG_ROWS`, `Q3_DN_ROWS`).
const AFFINE3_UP_GATE_ROWS: usize = 32;
const AFFINE3_DOWN_ROWS: usize = 8;
const ROUTER_EXPERTS: usize = 128;
/// SIMD groups of the router's scoring kernel, which gives one threadgroup to each expert row.
const ROUTER_SIMD_GROUPS: usize = 8;
/// Columns one SIMD group consumes per step of the router's dot product.
const ROUTER_COLUMN_STEP: usize = 4 * SIMD_WIDTH;
/// Prefill: entries per tile, output rows per threadgroup and threads of the grouped GEMMs
/// (`PF_TM`, `PF_TN`, `PF_THREADS` in the shader), threads of the bucketing kernel.
const PREFILL_TILE_ENTRIES: usize = 32;
const PREFILL_TILE_ROWS: usize = 64;
const PREFILL_THREADS: usize = 128;
const BUCKET_THREADS: usize = 1024;
const COMBINE_THREADS: usize = 256;
/// Tokens and experts per threadgroup of the router GEMM.
const ROUTER_GEMM_TOKENS: usize = 16;
const ROUTER_GEMM_EXPERTS: usize = 64;

/// Compiled kernels and the dimensions they were specialised for.
pub struct ExpertKernels {
    router_scores: Kernel,
    nvfp4_up_gate: Kernel,
    nvfp4_down: Kernel,
    mxfp8_up_gate: Kernel,
    mxfp8_down: Kernel,
    router_gemm: Kernel,
    route_select: Kernel,
    route_bucket: Kernel,
    combine: Kernel,
    nvfp4_up_gate_gemm: Kernel,
    nvfp4_down_gemm: Kernel,
    mxfp8_up_gate_gemm: Kernel,
    mxfp8_down_gemm: Kernel,
    /// The affine 3-bit kernels, compiled only for a [`Format::Oq`] checkpoint.
    affine3: Option<Affine3Kernels>,
    hidden: usize,
    intermediate: usize,
    top_k: usize,
    /// `[gate_cap, up_cap, route_scale]`: the soft caps of the SwiGLU, the router weight scale.
    params: [f32; 3],
}

struct Affine3Kernels {
    up_gate: Kernel,
    down: Kernel,
    up_gate_gemm: Kernel,
    down_gemm: Kernel,
}

/// Routes per token the decode expert kernels handle (one SIMD group each).
const DECODE_ROUTES: usize = 8;

impl ExpertKernels {
    pub fn new(gpu: &Gpu, config: &Config) -> Result<Self> {
        let text = &config.text;
        let (hidden, intermediate) = (text.hidden_size, text.intermediate_size);
        let (experts, top_k) = (text.n_routed_experts, text.num_experts_per_tok);
        // The decode down-projection kernels give each route one SIMD group of a 256-thread
        // threadgroup (`route = sg`, `weighted[TOP_K]`): exactly 8 routes.
        ensure!(
            experts == ROUTER_EXPERTS && top_k == DECODE_ROUTES,
            "the expert kernels are written for {ROUTER_EXPERTS} experts and top-k {DECODE_ROUTES}, \
             config has {experts} and {top_k}"
        );
        ensure!(
            hidden.is_multiple_of(ROUTER_COLUMN_STEP),
            "hidden size {hidden} must be a multiple of {ROUTER_COLUMN_STEP}"
        );
        ensure!(
            intermediate.is_multiple_of(UP_GATE_ROWS) && hidden.is_multiple_of(DOWN_ROWS),
            "projection rows must fit the expert threadgroups"
        );
        ensure!(
            intermediate.is_multiple_of(32),
            "intermediate size {intermediate} must be a multiple of 32 (one scale group)"
        );
        let oq = config.format == Format::Oq;
        let affine3_defines = if oq { "#define EXPERT_AFFINE3\n" } else { "" };
        let source = format!(
            "#define HIDDEN {hidden}\n#define INTER {intermediate}\n\
             #define EXPERTS {experts}\n#define TOP_K {top_k}\n\
             #define PF_TM {PREFILL_TILE_ENTRIES}u\n{affine3_defines}{SHADER}"
        );
        let library = gpu
            .library(&source)
            .context("compiling shaders/experts.metal")?;
        Ok(Self {
            router_scores: library.kernel("moe_router_scores", 3)?,
            nvfp4_up_gate: library.kernel("nvfp4_up_gate", 12)?,
            nvfp4_down: library.kernel("nvfp4_down", 11)?,
            mxfp8_up_gate: library.kernel("mxfp8_up_gate", 10)?,
            mxfp8_down: library.kernel("mxfp8_down", 10)?,
            router_gemm: library.kernel("moe_router_gemm", 4)?,
            route_select: library.kernel("route_select", 4)?,
            route_bucket: library.kernel("route_bucket", 4)?,
            combine: library.kernel("moe_combine", 3)?,
            nvfp4_up_gate_gemm: library.kernel("nvfp4_up_gate_gemm", 11)?,
            nvfp4_down_gemm: library.kernel("nvfp4_down_gemm", 8)?,
            mxfp8_up_gate_gemm: library.kernel("mxfp8_up_gate_gemm", 9)?,
            mxfp8_down_gemm: library.kernel("mxfp8_down_gemm", 7)?,
            affine3: if oq {
                Some(Affine3Kernels {
                    up_gate: library.kernel("affine3_up_gate", 9)?,
                    down: library.kernel("affine3_down", 11)?,
                    up_gate_gemm: library.kernel("affine3_up_gate_gemm", 8)?,
                    down_gemm: library.kernel("affine3_down_gemm", 8)?,
                })
            } else {
                None
            },
            hidden,
            intermediate,
            top_k,
            params: [text.mlp_gate_softcap, text.mlp_up_softcap, text.route_scale],
        })
    }

    /// Number of experts selected per token.
    pub fn top_k(&self) -> usize {
        self.top_k
    }
}

/// Scratch of the MoE of a prefill chunk, shared by all layers (a pass executes serially): the
/// router scores and selection, the entries (`token * top_k + route`) grouped by expert with
/// the tile list the grouped GEMMs walk, and the two intermediate results.
pub struct PrefillMoe {
    tokens: usize,
    scores: Buffer,
    indices: Buffer,
    route_weights: Buffer,
    entries: Buffer,
    /// The experts' input rows as half (written by the router GEMM).
    x_half: Buffer,
    tiles: Buffer,
    tile_count: Buffer,
    /// SwiGLU activations of the entries in grouped order, `[entries, intermediate]` half bits.
    act: Buffer,
    /// Down projection per entry, `[tokens * top_k, hidden]`, rounded to BF16, unweighted.
    down_out: Buffer,
    /// Upper bound of the tiles any routing can produce.
    tile_bound: usize,
}

impl PrefillMoe {
    pub fn new(gpu: &Gpu, kernels: &ExpertKernels, tokens: usize) -> Result<Self> {
        let entries = tokens * kernels.top_k;
        let tile_bound = entries / PREFILL_TILE_ENTRIES + ROUTER_EXPERTS;
        Ok(Self {
            tokens,
            scores: gpu.alloc::<f32>(tokens * ROUTER_EXPERTS)?,
            indices: gpu.alloc::<i32>(entries)?,
            route_weights: gpu.alloc::<f32>(entries)?,
            entries: gpu.alloc::<u32>(entries)?,
            x_half: gpu.alloc::<u16>(tokens * kernels.hidden)?,
            tiles: gpu.alloc::<u32>(3 * tile_bound)?,
            tile_count: gpu.alloc::<u32>(1)?,
            act: gpu.alloc::<u16>(entries * kernels.intermediate)?,
            down_out: gpu.alloc::<f32>(entries * kernels.hidden)?,
            tile_bound,
        })
    }

    /// Bytes of scratch memory.
    pub fn bytes(&self) -> usize {
        [
            &self.scores,
            &self.indices,
            &self.route_weights,
            &self.entries,
            &self.x_half,
            &self.tiles,
            &self.act,
            &self.down_out,
        ]
        .iter()
        .map(|b| b.len())
        .sum()
    }

    /// The experts chosen per token, `[tokens, top_k]` (best first).
    pub fn indices(&self) -> &Buffer {
        &self.indices
    }

    /// Their weights, `[tokens, top_k]`.
    pub fn route_weights(&self) -> &Buffer {
        &self.route_weights
    }
}

fn layer_tensor(layer: usize, suffix: &str) -> String {
    format!("language_model.model.layers.{layer}.mlp.{suffix}")
}

/// The router's hand-over to the experts: scores and bias to select from, and where the
/// selection (`indices`, i32 `[top_k]`, best first; `weights`, f32 `[top_k]`) is written.
#[derive(Clone, Copy)]
pub struct Selection<'b> {
    scores: Binding<'b>,
    bias: Binding<'b>,
    indices: Binding<'b>,
    weights: Binding<'b>,
}

/// Top-k routing of one layer: `sigmoid(x . gate_weight^T)` in FP32 (one dispatch), then the
/// `top_k` largest of `score + bias` (lowest index wins ties), weights
/// `score / sum(score) * route_scale`, which [`Experts::encode`] selects in its first kernel.
pub struct Router<'a> {
    kernels: &'a ExpertKernels,
    gate_weight: Binding<'a>,
    bias: Binding<'a>,
    /// Scores `[experts]` handed from the scoring dispatch to the experts.
    scores: Buffer,
}

impl<'a> Router<'a> {
    pub fn new(
        gpu: &Gpu,
        kernels: &'a ExpertKernels,
        weights: &'a Weights,
        layer: usize,
    ) -> Result<Self> {
        let bind = |suffix: &str| {
            weights
                .tensor(&layer_tensor(layer, suffix))
                .with_context(|| format!("binding router tensor {suffix} of layer {layer}"))
        };
        Ok(Self {
            kernels,
            gate_weight: bind("gate_weight")?,
            bias: bind("e_score_correction_bias")?,
            scores: gpu.alloc::<f32>(ROUTER_EXPERTS)?,
        })
    }

    /// `x`: f32 `[hidden]` (BF16-valued). The experts will write `indices` and
    /// `route_weights` when given the returned selection.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        indices: Binding<'b>,
        route_weights: Binding<'b>,
    ) -> Result<Selection<'b>> {
        let scores = self.scores.at(0);
        pass.dispatch::<f32>(
            &self.kernels.router_scores,
            &[x, self.gate_weight, scores],
            &[],
            [ROUTER_EXPERTS, 1, 1],
            [SIMD_WIDTH * ROUTER_SIMD_GROUPS, 1, 1],
        )?;
        Ok(Selection {
            scores,
            bias: self.bias,
            indices,
            weights: route_weights,
        })
    }

    /// The routing of `tokens` rows of `x` (`[tokens, hidden]`, BF16-valued): scores, top-k
    /// selection and the grouping by expert, into `moe`.
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        tokens: usize,
        moe: &'b PrefillMoe,
    ) -> Result<()> {
        ensure!(
            tokens <= moe.tokens,
            "chunk larger than the prefill scratch"
        );
        let k = self.kernels;
        pass.dispatch(
            &k.router_gemm,
            &[x, self.gate_weight, moe.scores.at(0), moe.x_half.at(0)],
            &[tokens as u32],
            [
                tokens.div_ceil(ROUTER_GEMM_TOKENS),
                ROUTER_EXPERTS / ROUTER_GEMM_EXPERTS,
                1,
            ],
            [PREFILL_THREADS, 1, 1],
        )?;
        pass.dispatch(
            &k.route_select,
            &[
                moe.scores.at(0),
                self.bias,
                moe.indices.at(0),
                moe.route_weights.at(0),
            ],
            &[k.params[2]],
            [tokens, 1, 1],
            [SIMD_WIDTH, 1, 1],
        )?;
        pass.dispatch(
            &k.route_bucket,
            &[
                moe.indices.at(0),
                moe.entries.at(0),
                moe.tiles.at(0),
                moe.tile_count.at(0),
            ],
            &[(tokens * k.top_k) as u32],
            [1, 1, 1],
            [BUCKET_THREADS, 1, 1],
        )
    }
}

/// One NVFP4 projection: packed codes, E4M3 group scales, FP32 scale per expert.
#[derive(Clone, Copy)]
struct Nvfp4Projection<'a> {
    weight: Binding<'a>,
    scales: Binding<'a>,
    expert_scale: Binding<'a>,
}

/// One MXFP8 projection: E4M3 codes and E8M0 group scales.
#[derive(Clone, Copy)]
struct Mxfp8Projection<'a> {
    weight: Binding<'a>,
    scales: Binding<'a>,
}

/// One affine 3-bit matrix of every expert: packed codes, BF16 group scales and biases. `w13`
/// interleaves the rows of the gate and up projections (gate `i` is row `2i`, up `i` row `2i + 1`).
#[derive(Clone, Copy)]
struct AffineProjection<'a> {
    weight: Binding<'a>,
    scales: Binding<'a>,
    biases: Binding<'a>,
}

enum Projections<'a> {
    /// `w13` holds the up and gate rows of every expert, `w2` the down projection.
    Affine3 {
        w13: AffineProjection<'a>,
        w2: AffineProjection<'a>,
    },
    Nvfp4 {
        up: Nvfp4Projection<'a>,
        gate: Nvfp4Projection<'a>,
        down: Nvfp4Projection<'a>,
    },
    Mxfp8 {
        up: Mxfp8Projection<'a>,
        gate: Mxfp8Projection<'a>,
        down: Mxfp8Projection<'a>,
    },
}

/// What follows the down projection in the same dispatch: the layer's short convolution of
/// the MoE output (see [`ShortConv`](crate::model::blocks::ShortConv), same arithmetic, result
/// rounded to BF16) plus the residual.
#[derive(Clone, Copy)]
pub struct ConvTail<'b> {
    /// BF16 `[hidden, 4, 1]`.
    pub weight: Binding<'b>,
    /// `[3, hidden]` FP32, advanced in place.
    pub state: Binding<'b>,
    /// FP32 `[hidden]`.
    pub residual: Binding<'b>,
    pub out: Binding<'b>,
}

/// The routed experts of one layer: up and gate projections, soft-capped SwiGLU, down
/// projection, FP32 weighted sum over the selected experts.
///
/// Rounding points of the reference: each projection output is rounded to BF16 (after the
/// per-expert FP32 scale for NVFP4), so is the activation, and so is each expert's final
/// output before the FP32 weighted sum, whose result is rounded to BF16 once more.
pub struct Experts<'a> {
    kernels: &'a ExpertKernels,
    projections: Projections<'a>,
    /// Activations `[top_k, intermediate]` between the two dispatches of this layer.
    activation: Buffer,
}

impl<'a> Experts<'a> {
    pub fn new(
        gpu: &Gpu,
        kernels: &'a ExpertKernels,
        weights: &'a Weights,
        config: &Config,
        layer: usize,
    ) -> Result<Self> {
        let module =
            |name: &str| format!("language_model.model.layers.{layer}.mlp.switch_mlp.{name}");
        if config.format == Format::Oq {
            return Self::new_affine3(gpu, kernels, weights, config, layer);
        }
        let modes = ["up_proj", "gate_proj", "down_proj"].map(|name| {
            let quant = config.quantization.get(&module(name));
            (quant.mode, quant.bits, quant.group_size)
        });
        ensure!(
            modes.iter().all(|m| *m == modes[0]),
            "layer {layer}: projections use different quantisations {modes:?}"
        );
        let bind = |name: &str, suffix: &str| {
            weights
                .tensor(&format!("{}.{suffix}", module(name)))
                .with_context(|| format!("binding {name}.{suffix} of layer {layer}"))
        };
        let projections = match modes[0] {
            (QuantMode::Nvfp4, 4, 16) => {
                let nvfp4 = |name: &str| -> Result<_> {
                    Ok(Nvfp4Projection {
                        weight: bind(name, "weight")?,
                        scales: bind(name, "scales")?,
                        expert_scale: bind(name, "weight_scale_2")?,
                    })
                };
                Projections::Nvfp4 {
                    up: nvfp4("up_proj")?,
                    gate: nvfp4("gate_proj")?,
                    down: nvfp4("down_proj")?,
                }
            }
            (QuantMode::Mxfp8, 8, 32) => {
                let mxfp8 = |name: &str| -> Result<_> {
                    Ok(Mxfp8Projection {
                        weight: bind(name, "weight")?,
                        scales: bind(name, "scales")?,
                    })
                };
                Projections::Mxfp8 {
                    up: mxfp8("up_proj")?,
                    gate: mxfp8("gate_proj")?,
                    down: mxfp8("down_proj")?,
                }
            }
            other => bail!("layer {layer}: unsupported expert quantisation {other:?}"),
        };
        Ok(Self {
            kernels,
            projections,
            activation: gpu.alloc::<f32>(kernels.top_k * kernels.intermediate)?,
        })
    }

    /// The oQ3e layout: affine 3-bit, group 64, `w13` = up and gate stacked, `w2` = down.
    fn new_affine3(
        gpu: &Gpu,
        kernels: &'a ExpertKernels,
        weights: &'a Weights,
        config: &Config,
        layer: usize,
    ) -> Result<Self> {
        for name in ["up_proj", "gate_proj", "down_proj"] {
            let quant = config.quantization.get(&format!(
                "language_model.model.layers.{layer}.mlp.switch_mlp.{name}"
            ));
            ensure!(
                (quant.mode, quant.bits, quant.group_size) == (QuantMode::Affine, 3, 64),
                "layer {layer}: experts are {quant:?}, the kernels are written for affine 3-bit group 64"
            );
        }
        let bind = |matrix: &str| -> Result<AffineProjection<'a>> {
            let name = |part: &str| format!("model.layers.{layer}.mlp.experts.{matrix}.{part}");
            let tensor = |part: &str| {
                weights
                    .tensor(&name(part))
                    .with_context(|| format!("binding {} of layer {layer}", name(part)))
            };
            Ok(AffineProjection {
                weight: tensor("weight")?,
                scales: tensor("scales")?,
                biases: tensor("biases")?,
            })
        };
        Ok(Self {
            kernels,
            projections: Projections::Affine3 {
                w13: bind("w13")?,
                w2: bind("w2")?,
            },
            activation: gpu.alloc::<f32>(kernels.top_k * kernels.intermediate)?,
        })
    }

    /// `x`: f32 `[hidden]` (BF16-valued); `selection` from [`Router::encode`] (its indices
    /// and weights are written here); `out`: f32 `[hidden]`, BF16-valued; `conv`: see
    /// [`ConvTail`].
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        selection: Selection<'b>,
        out: Binding<'b>,
        conv: ConvTail<'b>,
    ) -> Result<()> {
        let Selection {
            scores,
            bias,
            indices,
            weights: route_weights,
        } = selection;
        let k = self.kernels;
        let threads = [EXPERT_THREADS, 1, 1];
        let up_gate_groups = [1, k.intermediate / UP_GATE_ROWS, k.top_k];
        let down_groups = [k.hidden / DOWN_ROWS, 1, 1];
        let act = self.activation.at(0);
        match &self.projections {
            Projections::Affine3 { w13, w2 } => {
                let a3 = k
                    .affine3
                    .as_ref()
                    .context("affine 3-bit experts need the kernels of an oQ3e checkpoint")?;
                pass.dispatch(
                    &a3.up_gate,
                    &[
                        w13.weight,
                        w13.scales,
                        w13.biases,
                        x,
                        scores,
                        bias,
                        indices,
                        route_weights,
                        act,
                    ],
                    &k.params,
                    [1, k.intermediate / AFFINE3_UP_GATE_ROWS, k.top_k],
                    threads,
                )?;
                pass.dispatch::<f32>(
                    &a3.down,
                    &[
                        w2.weight,
                        w2.scales,
                        w2.biases,
                        act,
                        indices,
                        route_weights,
                        out,
                        conv.weight,
                        conv.state,
                        conv.residual,
                        conv.out,
                    ],
                    &[],
                    [k.hidden / AFFINE3_DOWN_ROWS, 1, 1],
                    threads,
                )
            }
            Projections::Nvfp4 { up, gate, down } => {
                pass.dispatch(
                    &k.nvfp4_up_gate,
                    &[
                        up.weight,
                        up.scales,
                        up.expert_scale,
                        gate.weight,
                        gate.scales,
                        gate.expert_scale,
                        x,
                        scores,
                        bias,
                        indices,
                        route_weights,
                        act,
                    ],
                    &k.params,
                    up_gate_groups,
                    threads,
                )?;
                pass.dispatch::<f32>(
                    &k.nvfp4_down,
                    &[
                        down.weight,
                        down.scales,
                        down.expert_scale,
                        act,
                        indices,
                        route_weights,
                        out,
                        conv.weight,
                        conv.state,
                        conv.residual,
                        conv.out,
                    ],
                    &[],
                    down_groups,
                    threads,
                )
            }
            Projections::Mxfp8 { up, gate, down } => {
                pass.dispatch(
                    &k.mxfp8_up_gate,
                    &[
                        up.weight,
                        up.scales,
                        gate.weight,
                        gate.scales,
                        x,
                        scores,
                        bias,
                        indices,
                        route_weights,
                        act,
                    ],
                    &k.params,
                    up_gate_groups,
                    threads,
                )?;
                pass.dispatch::<f32>(
                    &k.mxfp8_down,
                    &[
                        down.weight,
                        down.scales,
                        act,
                        indices,
                        route_weights,
                        out,
                        conv.weight,
                        conv.state,
                        conv.residual,
                        conv.out,
                    ],
                    &[],
                    down_groups,
                    threads,
                )
            }
        }
    }

    /// The experts of the routing in `moe` (see [`Router::encode_tokens`], which also leaves the
    /// rows of its `x` as half in `moe`) for `tokens` rows; `out` (`[tokens, hidden]`,
    /// BF16-valued) receives the weighted sum over the routes.
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        tokens: usize,
        moe: &'b PrefillMoe,
        out: Binding<'b>,
    ) -> Result<()> {
        ensure!(
            tokens <= moe.tokens,
            "chunk larger than the prefill scratch"
        );
        let k = self.kernels;
        let threads = [PREFILL_THREADS, 1, 1];
        let up_gate_groups = [moe.tile_bound, k.intermediate / PREFILL_TILE_ROWS, 1];
        let down_groups = [moe.tile_bound, k.hidden / PREFILL_TILE_ROWS, 1];
        let (entries, tiles, tile_count) =
            (moe.entries.at(0), moe.tiles.at(0), moe.tile_count.at(0));
        let act = moe.act.at(0);
        let down_out = moe.down_out.at(0);
        match &self.projections {
            Projections::Affine3 { w13, w2 } => {
                let a3 = k
                    .affine3
                    .as_ref()
                    .context("affine 3-bit experts need the kernels of an oQ3e checkpoint")?;
                pass.dispatch(
                    &a3.up_gate_gemm,
                    &[
                        w13.weight,
                        w13.scales,
                        w13.biases,
                        moe.x_half.at(0),
                        entries,
                        tiles,
                        tile_count,
                        act,
                    ],
                    &k.params,
                    up_gate_groups,
                    threads,
                )?;
                pass.dispatch::<f32>(
                    &a3.down_gemm,
                    &[
                        w2.weight, w2.scales, w2.biases, act, entries, tiles, tile_count, down_out,
                    ],
                    &[],
                    down_groups,
                    threads,
                )?;
            }
            Projections::Nvfp4 { up, gate, down } => {
                pass.dispatch(
                    &k.nvfp4_up_gate_gemm,
                    &[
                        up.weight,
                        up.scales,
                        up.expert_scale,
                        gate.weight,
                        gate.scales,
                        gate.expert_scale,
                        moe.x_half.at(0),
                        entries,
                        tiles,
                        tile_count,
                        act,
                    ],
                    &k.params,
                    up_gate_groups,
                    threads,
                )?;
                pass.dispatch::<f32>(
                    &k.nvfp4_down_gemm,
                    &[
                        down.weight,
                        down.scales,
                        down.expert_scale,
                        act,
                        entries,
                        tiles,
                        tile_count,
                        down_out,
                    ],
                    &[],
                    down_groups,
                    threads,
                )?;
            }
            Projections::Mxfp8 { up, gate, down } => {
                pass.dispatch(
                    &k.mxfp8_up_gate_gemm,
                    &[
                        up.weight,
                        up.scales,
                        gate.weight,
                        gate.scales,
                        moe.x_half.at(0),
                        entries,
                        tiles,
                        tile_count,
                        act,
                    ],
                    &k.params,
                    up_gate_groups,
                    threads,
                )?;
                pass.dispatch::<f32>(
                    &k.mxfp8_down_gemm,
                    &[
                        down.weight,
                        down.scales,
                        act,
                        entries,
                        tiles,
                        tile_count,
                        down_out,
                    ],
                    &[],
                    down_groups,
                    threads,
                )?;
            }
        }
        pass.dispatch::<f32>(
            &k.combine,
            &[down_out, moe.route_weights.at(0), out],
            &[],
            [k.hidden.div_ceil(COMBINE_THREADS), tokens, 1],
            [COMBINE_THREADS, 1, 1],
        )
    }
}
