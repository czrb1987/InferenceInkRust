//! The small FP32 blocks around attention and the MoE: attention-residual mixes (also the
//! message bank readout), RMS norms, message controllers and the static short convolution.
//!
//! Every block is built once and its `encode` only appends one dispatch to a [`Pass`]. The
//! compiled kernels are shared through [`BlockKernels`]; a block borrows them together with
//! the weights it binds. Activations are FP32 buffers; where the reference holds a BF16 value
//! the buffer holds that value rounded to BF16.

use anyhow::{ensure, Context, Result};

use crate::config::Config;
use crate::gpu::{Binding, Buffer, Gpu, Kernel, Pass, Weights};
use crate::model::affine::SHARDS;

/// Source of `shaders/blocks.metal`.
pub const BLOCKS_SHADER: &str = include_str!("../../shaders/blocks.metal");

/// Model width the kernels are specialised to (`HIDDEN` in the shader).
pub const HIDDEN: usize = 2304;
/// Most states (saved blocks plus the partial) one mix can read (`MAX_STATES` in the shader).
pub const MAX_STATES: usize = 8;
/// Most queries of one mix (`MAX_QUERIES`).
const MAX_QUERIES: usize = 4;
/// Queries of the message bank readout: attn, k, v, mlp.
pub const MESSAGE_QUERIES: usize = 4;
/// Rank of the message controllers (`GATE_RANK`).
const GATE_RANK: usize = 64;
/// Most controllers one dispatch pair serves (attn, k, v).
const MAX_CONTROLLER_SITES: usize = 3;
/// Width of the short convolutions (`CONV_WIDTH`).
pub const CONV_WIDTH: usize = 4;
/// Rows of convolution state kept between tokens.
pub const CONV_STATE_ROWS: usize = CONV_WIDTH - 1;
/// The reference hard-codes this epsilon for every attention-residual key.
const MIX_EPS: f32 = 1e-6;
/// Threads per group of the mix, norm and controller stage 1 kernels (`NORM_THREADS`): four
/// consecutive values each, as in MLX's `rms_single_row`.
const NORM_THREADS: usize = HIDDEN / 4;
/// Threads per group of the mix kernels (`MIX_THREADS`).
const MIX_THREADS: usize = 576;
/// Threads per group of the short convolution and of controller stage 2.
const CONV_THREADS: usize = 256;
const GATE_THREADS: usize = 64;
/// Prefill controllers: tokens per threadgroup of the down GEMM and of the gate GEMM, output
/// columns per threadgroup of the latter, threads of both.
const CONTROLLER_DOWN_TOKENS: usize = 16;
const CONTROLLER_GATE_TOKENS: usize = 32;
const CONTROLLER_GATE_COLUMNS: usize = 64;
const CONTROLLER_GEMM_THREADS: usize = 128;

/// Precision of a short-convolution result at its call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Rounded to BF16 (held in an FP32 buffer).
    Bf16,
    /// Unrounded FP32.
    Fp32,
}

/// The compiled kernels of this module, shared by all blocks.
pub struct BlockKernels {
    /// Indexed by `query count - 1`; 2 has no kernel.
    mix: [Option<Kernel>; MAX_QUERIES],
    /// One-query mix followed by the norm of its row, in one dispatch.
    mix_norm: Kernel,
    norm_rows: Kernel,
    controller_down: Kernel,
    controller_gate: Kernel,
    controller_pair_norm: Kernel,
    controller_down_gemm: Kernel,
    controller_gate_gemm: Kernel,
    short_conv: Kernel,
    short_conv_batch: Kernel,
    conv_state_update: Kernel,
    /// The 64 hidden values per site passing from controller stage 1 to stage 2. Shared by
    /// every controller: the pass is serial and the two stages are encoded back to back.
    controller_hidden: Buffer,
    norm_eps_bits: u32,
}

impl BlockKernels {
    /// Compiles the kernels and checks that the model matches what they are specialised to.
    pub fn new(gpu: &Gpu, config: &Config) -> Result<Self> {
        let text = &config.text;
        ensure!(
            text.hidden_size == HIDDEN,
            "block kernels are built for hidden size {HIDDEN}, config has {}",
            text.hidden_size
        );
        ensure!(
            text.attn_res_normalize_values,
            "block kernels implement attention residuals with normalised values only"
        );
        ensure!(
            text.sconv_kernel_size == CONV_WIDTH,
            "block kernels implement convolution width {CONV_WIDTH}, config has {}",
            text.sconv_kernel_size
        );
        ensure!(
            text.loop_config.gate_rank == GATE_RANK,
            "block kernels implement controller rank {GATE_RANK}, config has {}",
            text.loop_config.gate_rank
        );
        let library = gpu.library(BLOCKS_SHADER)?;
        let mix_kernel = |queries: usize| library.kernel(&format!("attention_mix_{queries}"), 4);
        Ok(Self {
            mix: [
                Some(mix_kernel(1)?),
                None,
                Some(mix_kernel(3)?),
                Some(mix_kernel(MESSAGE_QUERIES)?),
            ],
            mix_norm: library.kernel("attention_mix_norm_1", 9)?,
            norm_rows: library.kernel("rms_norm_rows", 6)?,
            controller_down: library.kernel("controller_down", 7)?,
            controller_gate: library.kernel("controller_gate", 8)?,
            controller_pair_norm: library.kernel("controller_pair_norm", 3)?,
            controller_down_gemm: library.kernel("controller_down_gemm", 6)?,
            controller_gate_gemm: library.kernel("controller_gate_gemm", 8)?,
            short_conv: library.kernel("short_conv", 5)?,
            short_conv_batch: library.kernel("short_conv_batch", 5)?,
            conv_state_update: library.kernel("conv_state_update", 2)?,
            controller_hidden: gpu.alloc::<f32>(MAX_CONTROLLER_SITES * GATE_RANK)?,
            norm_eps_bits: text.rms_norm_eps.to_bits(),
        })
    }
}

impl BlockKernels {
    /// `state` (`[3, channels]`, FP32) <- the last three rows of `[state; x_0 .. x_{tokens-1}]`,
    /// rows of `x` `in_stride` floats apart.
    pub fn encode_conv_state_update<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        in_stride: usize,
        state: Binding<'b>,
        channels: usize,
        tokens: usize,
    ) -> Result<()> {
        pass.dispatch(
            &self.conv_state_update,
            &[x, state],
            &[channels as u32, tokens as u32, in_stride as u32],
            [channels.div_ceil(CONV_THREADS), 1, 1],
            [CONV_THREADS, 1, 1],
        )
    }
}

fn layer_tensor(layer: usize, suffix: &str) -> String {
    format!("language_model.model.layers.{layer}.{suffix}")
}

/// Attention residual: softmax-weighted mix of RMS-normalised states (the saved blocks and
/// the current partial), one output row of [`HIDDEN`] values per query. Also the readout of
/// the message bank, which has the same arithmetic with four queries.
pub struct Mix<'a> {
    kernels: &'a BlockKernels,
    query: Binding<'a>,
    n_queries: usize,
}

impl<'a> Mix<'a> {
    /// The mix feeding the attention of `layer` (1 query for sliding layers, 3 for global).
    pub fn attention_input(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        config: &Config,
        layer: usize,
    ) -> Result<Self> {
        ensure!(layer > 0, "layer 0 has no attention input mix");
        let n_queries = if config.text.layer_is_sliding(layer) {
            1
        } else {
            3
        };
        let query = weights.tensor(&layer_tensor(layer, "attention_input.query"))?;
        Ok(Self {
            kernels,
            query,
            n_queries,
        })
    }

    /// The mix feeding the MLP of `layer`.
    pub fn mlp_input(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        layer: usize,
    ) -> Result<Self> {
        let query = weights.tensor(&layer_tensor(layer, "mlp_input.query"))?;
        Ok(Self {
            kernels,
            query,
            n_queries: 1,
        })
    }

    /// The last mix, after the final visit.
    pub fn final_input(kernels: &'a BlockKernels, weights: &'a Weights) -> Result<Self> {
        let query = weights.tensor("language_model.model.final_input.query")?;
        Ok(Self {
            kernels,
            query,
            n_queries: 1,
        })
    }

    /// The message bank readout of core layer `layer`: its four `message_queries` against
    /// the bank states. Output rows: attn, k, v, mlp.
    pub fn messages(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        config: &Config,
        layer: usize,
    ) -> Result<Self> {
        let core = &config.text.loop_config;
        ensure!(
            (core.core_start..core.core_end).contains(&layer),
            "layer {layer} is outside the looped core, it has no message queries"
        );
        let bytes_per_layer = MESSAGE_QUERIES * HIDDEN * size_of::<f32>();
        let query = weights.tensor_at(
            "language_model.model.message_queries",
            (layer - core.core_start) * bytes_per_layer,
        )?;
        Ok(Self {
            kernels,
            query,
            n_queries: MESSAGE_QUERIES,
        })
    }

    /// Number of output rows.
    pub fn n_queries(&self) -> usize {
        self.n_queries
    }

    /// A one-query mix and, in the same dispatch, `norm` over its row into `norm_out`: the
    /// results are bit for bit those of [`Mix::encode`] followed by [`Norm::encode`] on `out`
    /// (`out` is still written).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_norm<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        blocks: Binding<'b>,
        n_blocks: usize,
        partial: Binding<'b>,
        out: Binding<'b>,
        norm: &'b NormSet<'a>,
        norm_out: Binding<'b>,
    ) -> Result<()>
    where
        'a: 'b,
    {
        ensure!(self.n_queries == 1, "only a one-query mix can carry a norm");
        ensure!(
            n_blocks < MAX_STATES,
            "mix of {n_blocks} blocks and a partial exceeds {MAX_STATES} states"
        );
        let set = norm;
        ensure!(set.rows == 1, "the fused norm has one row");
        let [s0, s1, s2, s3] = set.shards;
        let mut params = vec![n_blocks as u32, MIX_EPS.to_bits(), 0, 0, 0];
        params.extend_from_slice(&set.table);
        pass.dispatch(
            &self.kernels.mix_norm,
            &[blocks, partial, self.query, out, s0, s1, s2, s3, norm_out],
            &params,
            [1, 1, 1],
            [MIX_THREADS, 1, 1],
        )
    }

    /// Mixes `blocks` (`n_blocks` rows of FP32) and `partial` into `out` (`n_queries` rows).
    /// `blocks` is not read when `n_blocks` is 0.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        blocks: Binding<'b>,
        n_blocks: usize,
        partial: Binding<'b>,
        out: Binding<'b>,
    ) -> Result<()>
    where
        'a: 'b,
    {
        self.encode_layers(pass, blocks, n_blocks, partial, out, 1)
    }

    /// [`Mix::encode`] for `layers` consecutive layers at once (the message readout of the core
    /// layers): `self` is the first layer's mix, the next layers' queries follow its own in
    /// memory, and layer `i` writes its `n_queries` rows at row `i * n_queries` of `out`.
    pub fn encode_layers<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        blocks: Binding<'b>,
        n_blocks: usize,
        partial: Binding<'b>,
        out: Binding<'b>,
        layers: usize,
    ) -> Result<()>
    where
        'a: 'b,
    {
        self.encode_tokens(
            pass,
            blocks,
            n_blocks,
            partial,
            out,
            layers,
            1,
            MixStrides::default(),
        )
    }

    /// [`Mix::encode_layers`] for `tokens` tokens of a prefill chunk at once; token `t` reads
    /// its blocks and partial and writes its rows `strides` floats further than token 0.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        blocks: Binding<'b>,
        n_blocks: usize,
        partial: Binding<'b>,
        out: Binding<'b>,
        layers: usize,
        tokens: usize,
        strides: MixStrides,
    ) -> Result<()>
    where
        'a: 'b,
    {
        ensure!(
            n_blocks < MAX_STATES,
            "mix of {n_blocks} blocks and a partial exceeds {MAX_STATES} states"
        );
        let kernel = self.kernels.mix[self.n_queries - 1]
            .as_ref()
            .context("no mix kernel for this query count")?;
        pass.dispatch(
            kernel,
            &[blocks, partial, self.query, out],
            &[
                n_blocks as u32,
                MIX_EPS.to_bits(),
                strides.blocks as u32,
                strides.partial as u32,
                strides.out as u32,
            ],
            [layers, tokens, 1],
            [MIX_THREADS, 1, 1],
        )
    }
}

/// Floats between the blocks, the partial and the output rows of consecutive tokens of a
/// batched [`Mix`]; zero for a single token.
#[derive(Debug, Clone, Copy, Default)]
pub struct MixStrides {
    pub blocks: usize,
    pub partial: usize,
    pub out: usize,
}

/// One row of a [`NormSet`]: `weight_name` is the checkpoint name, e.g.
/// `...layers.3.input_layernorm.weight`; the row `src_row` of the input becomes row `out_row`
/// of the output (rows of [`HIDDEN`] floats).
///
/// `input` is the dtype the reference holds the row in: MLX rounds `x * inverse` to BF16
/// before the weight when it is BF16 (only the input of layer 0), not when it is FP32.
/// `output` is the dtype of the result (the model casts it to BF16).
pub struct NormRow<'s> {
    pub weight_name: &'s str,
    pub src_row: usize,
    pub out_row: usize,
    pub input: Precision,
    pub output: Precision,
}

/// RMS norms with BF16 weights over several rows, in one dispatch.
pub struct NormSet<'a> {
    kernels: &'a BlockKernels,
    shards: [Binding<'a>; SHARDS],
    table: Vec<u32>,
    rows: usize,
}

impl<'a> NormSet<'a> {
    /// Rows the set norms.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn new(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        rows: &[NormRow<'_>],
    ) -> Result<Self> {
        ensure!(!rows.is_empty(), "no norm rows");
        let mut table = vec![kernels.norm_eps_bits, 0, 0];
        for row in rows {
            let (shard, offset) = weights.locate(weights.tensor(row.weight_name)?)?;
            table.extend([
                row.src_row as u32,
                row.out_row as u32,
                shard as u32,
                offset as u32,
                (offset >> 32) as u32,
                u32::from(row.input == Precision::Bf16),
                u32::from(row.output == Precision::Bf16),
            ]);
        }
        Ok(Self {
            kernels,
            shards: weights.shard_bindings()?,
            table,
            rows: rows.len(),
        })
    }

    /// Norms the rows of `x` into the rows of `out`.
    pub fn encode<'b>(&'b self, pass: &mut Pass<'b>, x: Binding<'b>, out: Binding<'b>) -> Result<()>
    where
        'a: 'b,
    {
        self.encode_tokens(pass, x, out, 1, 0, 0)
    }

    /// [`NormSet::encode`] for `tokens` tokens of a prefill chunk: token `t` reads its rows
    /// `t * src_stride` floats and writes them `t * out_stride` floats after token 0's.
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        out: Binding<'b>,
        tokens: usize,
        src_stride: usize,
        out_stride: usize,
    ) -> Result<()>
    where
        'a: 'b,
    {
        let [s0, s1, s2, s3] = self.shards;
        let mut table = self.table.clone();
        table[1] = src_stride as u32;
        table[2] = out_stride as u32;
        pass.dispatch(
            &self.kernels.norm_rows,
            &[s0, s1, s2, s3, x, out],
            &table,
            [self.rows, tokens, 1],
            [NORM_THREADS, 1, 1],
        )
    }
}

/// RMS norm with a BF16 weight over one row (see [`NormRow`] for the precisions).
pub struct Norm<'a>(NormSet<'a>);

impl<'a> Norm<'a> {
    /// `weight_name` is the checkpoint name, e.g. `...layers.3.input_layernorm.weight`.
    pub fn new(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        weight_name: &str,
        input: Precision,
        output: Precision,
    ) -> Result<Self> {
        let row = NormRow {
            weight_name,
            src_row: 0,
            out_row: 0,
            input,
            output,
        };
        Ok(Self(NormSet::new(kernels, weights, &[row])?))
    }

    /// The norm as a one-row [`NormSet`], e.g. for [`Mix::encode_with_norm`].
    pub fn as_set(&self) -> &NormSet<'a> {
        &self.0
    }

    /// Norm applied to `x` (one row, FP32) into `out`.
    pub fn encode<'b>(&'b self, pass: &mut Pass<'b>, x: Binding<'b>, out: Binding<'b>) -> Result<()>
    where
        'a: 'b,
    {
        self.0.encode(pass, x, out)
    }

    /// [`Norm::encode`] for `tokens` rows `src_stride` floats apart into rows `out_stride`
    /// floats apart.
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        out: Binding<'b>,
        tokens: usize,
        src_stride: usize,
        out_stride: usize,
    ) -> Result<()>
    where
        'a: 'b,
    {
        self.0
            .encode_tokens(pass, x, out, tokens, src_stride, out_stride)
    }
}

/// Which message controller of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControllerSite {
    Attn,
    K,
    V,
    Mlp,
}

impl ControllerSite {
    /// Call order in the decoder layer, which is also the row of the message bank readout.
    pub const ALL: [ControllerSite; 4] = [Self::Attn, Self::K, Self::V, Self::Mlp];

    fn name(self) -> &'static str {
        match self {
            Self::Attn => "attn",
            Self::K => "k",
            Self::V => "v",
            Self::Mlp => "mlp",
        }
    }
}

/// One controller of a [`Controllers`] dispatch: its site and which rows of the input, the
/// message and the output buffers it uses (rows of [`HIDDEN`] floats).
#[derive(Debug, Clone, Copy)]
pub struct ControllerSpec {
    pub site: ControllerSite,
    pub x_row: usize,
    pub message_row: usize,
    pub out_row: usize,
}

/// MessageControllers of one layer: blend a message into sublayer inputs through a rank-64
/// gate. Two dispatches serve all their sites: the down projections spread over 64 groups
/// each, then the gates.
pub struct Controllers<'a> {
    kernels: &'a BlockKernels,
    shards: [Binding<'a>; SHARDS],
    table: Vec<u32>,
    sites: usize,
}

impl<'a> Controllers<'a> {
    pub fn new(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        layer: usize,
        specs: &[ControllerSpec],
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_CONTROLLER_SITES).contains(&specs.len()),
            "one dispatch pair serves 1..={MAX_CONTROLLER_SITES} controllers, got {}",
            specs.len()
        );
        let mut table = vec![kernels.norm_eps_bits, specs.len() as u32, 0, 0, 0, 0];
        for spec in specs {
            let locate = |kind: &str| {
                weights.locate(weights.tensor(&layer_tensor(
                    layer,
                    &format!("controllers.{}.{kind}", spec.site.name()),
                ))?)
            };
            let (down, forget, gain) = (
                locate("down_weight")?,
                locate("forget_weight")?,
                locate("gain_weight")?,
            );
            ensure!(
                down.0 == forget.0 && down.0 == gain.0,
                "the tensors of controller {:?} of layer {layer} live in different shards",
                spec.site
            );
            table.extend([
                spec.x_row as u32,
                spec.message_row as u32,
                spec.out_row as u32,
                down.0 as u32,
                down.1 as u32,
                (down.1 >> 32) as u32,
                forget.1 as u32,
                (forget.1 >> 32) as u32,
                gain.1 as u32,
                (gain.1 >> 32) as u32,
            ]);
        }
        Ok(Self {
            kernels,
            shards: weights.shard_bindings()?,
            table,
            sites: specs.len(),
        })
    }

    /// `out = (1 - forget) * x + gain * message` per site, rows FP32 of [`HIDDEN`] values.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        message: Binding<'b>,
        out: Binding<'b>,
    ) -> Result<()>
    where
        'a: 'b,
    {
        let [s0, s1, s2, s3] = self.shards;
        let hidden = self.kernels.controller_hidden.at(0);
        pass.dispatch(
            &self.kernels.controller_down,
            &[s0, s1, s2, s3, x, message, hidden],
            &self.table,
            [GATE_RANK, self.sites, 1],
            [NORM_THREADS, 1, 1],
        )?;
        pass.dispatch(
            &self.kernels.controller_gate,
            &[s0, s1, s2, s3, x, message, hidden, out],
            &self.table,
            [HIDDEN / GATE_THREADS, self.sites, 1],
            [GATE_THREADS, 1, 1],
        )
    }

    /// [`Controllers::encode`] for `tokens` tokens of a prefill chunk, as GEMMs over the tokens.
    /// `pair` is scratch for `tokens * sites * 2 * HIDDEN` half values, `hidden` for
    /// `tokens * sites * 64` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        message: Binding<'b>,
        pair: Binding<'b>,
        hidden: Binding<'b>,
        out: Binding<'b>,
        tokens: usize,
        strides: ControllerStrides,
    ) -> Result<()>
    where
        'a: 'b,
    {
        let [s0, s1, s2, s3] = self.shards;
        let mut table = self.table.clone();
        table[2] = strides.x as u32;
        table[3] = strides.message as u32;
        table[4] = strides.out as u32;
        table[5] = tokens as u32;
        pass.dispatch(
            &self.kernels.controller_pair_norm,
            &[x, message, pair],
            &table,
            [self.sites, tokens, 1],
            [NORM_THREADS, 1, 1],
        )?;
        pass.dispatch(
            &self.kernels.controller_down_gemm,
            &[s0, s1, s2, s3, pair, hidden],
            &table,
            [tokens.div_ceil(CONTROLLER_DOWN_TOKENS), self.sites, 1],
            [CONTROLLER_GEMM_THREADS, 1, 1],
        )?;
        pass.dispatch(
            &self.kernels.controller_gate_gemm,
            &[s0, s1, s2, s3, x, message, hidden, out],
            &table,
            [
                HIDDEN / CONTROLLER_GATE_COLUMNS,
                tokens.div_ceil(CONTROLLER_GATE_TOKENS),
                self.sites,
            ],
            [CONTROLLER_GEMM_THREADS, 1, 1],
        )
    }
}

/// Floats between the x, message and output rows of consecutive tokens of a batched
/// [`Controllers`] call; zero for a single token.
#[derive(Debug, Clone, Copy, Default)]
pub struct ControllerStrides {
    pub x: usize,
    pub message: usize,
    pub out: usize,
}

/// Static short convolution (kernel 4) over one row, with its state of the 3 previous rows.
pub struct ShortConv<'a> {
    kernels: &'a BlockKernels,
    weight: Binding<'a>,
    channels: usize,
}

impl<'a> ShortConv<'a> {
    /// `weight_name` names a BF16 `[channels, 4, 1]` tensor such as
    /// `...layers.3.attn_sconv.conv.weight`.
    pub fn new(
        kernels: &'a BlockKernels,
        weights: &'a Weights,
        weight_name: &str,
        channels: usize,
    ) -> Result<Self> {
        Ok(Self {
            kernels,
            weight: weights.tensor(weight_name)?,
            channels,
        })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The BF16 `[channels, 4, 1]` tap weights.
    pub fn weight(&self) -> Binding<'a> {
        self.weight
    }

    /// Convolves `x` (`channels` values, BF16-valued) with `state` (`[3, channels]` FP32, the
    /// previous rows, advanced in place to include `x`). The result is `out`, plus `residual`
    /// (FP32) when given, rounded to BF16 when `output` asks for it. Test oracle: the engine fuses
    /// the convolution into the kernel that produces its input (and the prefill runs
    /// [`ShortConv::encode_tokens`]); the tests compare those against this stand-alone kernel.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        state: Binding<'b>,
        residual: Option<Binding<'b>>,
        output: Precision,
        out: Binding<'b>,
    ) -> Result<()>
    where
        'a: 'b,
    {
        pass.dispatch(
            &self.kernels.short_conv,
            // Without a residual the shader never reads that slot; bind `x` to fill it.
            &[self.weight, x, state, residual.unwrap_or(x), out],
            &[
                self.channels as u32,
                u32::from(residual.is_some()),
                u32::from(output == Precision::Bf16),
            ],
            [self.channels.div_ceil(CONV_THREADS), 1, 1],
            [CONV_THREADS, 1, 1],
        )
    }

    /// [`ShortConv::encode`] over `tokens` rows of a prefill chunk (row `t` at `t * stride`
    /// floats): token `t` sees the three rows before it, from the chunk or from `state`, which
    /// is then advanced past the whole chunk. With a `residual`, that is taken from the rows of
    /// the same token; `out` rows are `out_stride` floats apart.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        in_stride: usize,
        state: Binding<'b>,
        residual: Option<(Binding<'b>, usize)>,
        output: Precision,
        out: Binding<'b>,
        out_stride: usize,
        tokens: usize,
    ) -> Result<()>
    where
        'a: 'b,
    {
        let (residual_binding, residual_stride) = residual.unwrap_or((x, 0));
        pass.dispatch(
            &self.kernels.short_conv_batch,
            &[self.weight, x, state, residual_binding, out],
            &[
                self.channels as u32,
                tokens as u32,
                u32::from(residual.is_some()),
                u32::from(output == Precision::Bf16),
                in_stride as u32,
                residual_stride as u32,
                out_stride as u32,
            ],
            [self.channels.div_ceil(CONV_THREADS), tokens, 1],
            [CONV_THREADS, 1, 1],
        )?;
        self.encode_state_update(pass, x, in_stride, state, tokens)
    }

    /// Advances `state` past `tokens` rows of `x`.
    pub fn encode_state_update<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        in_stride: usize,
        state: Binding<'b>,
        tokens: usize,
    ) -> Result<()>
    where
        'a: 'b,
    {
        self.kernels
            .encode_conv_state_update(pass, x, in_stride, state, self.channels, tokens)
    }
}
