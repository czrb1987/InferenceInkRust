//! The input-dependent short convolution of the global layers (k and v): the tap weights of
//! each KV head are `static_weight` plus a quantised projection of the layer input
//! (reference: `DynamicShortConvolution`). The projection is part of the layer's fused
//! attention projections; this module owns the convolution (`shaders/dynconv.metal`).

use std::sync::Arc;

use anyhow::{ensure, Context, Result};

use crate::config::Config;
use crate::gpu::{Binding, Gpu, Kernel, Pass, Weights};
use crate::model::affine::{AffineKernels, Projection};
use crate::model::blocks::CONV_WIDTH;
use crate::weights::{Checkpoint, Dtype};

const SHADER: &str = include_str!("../../shaders/dynconv.metal");
const THREADS: usize = 256;

/// The compiled convolution kernels (one convolution, k and v as a pair, a chunk of tokens),
/// shared by every [`DynConv`].
pub struct DynConvKernel {
    kernel: Kernel,
    pair: Kernel,
    batch: Kernel,
}

impl DynConvKernel {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let library = gpu.library(SHADER).context("compiling dynconv.metal")?;
        Ok(Self {
            kernel: library.kernel("dynamic_conv", 5)?,
            pair: library.kernel("dynamic_conv_pair", 10)?,
            batch: library.kernel("dynamic_conv_batch", 5)?,
        })
    }
}

/// One dynamic convolution (the k or the v one of a global layer).
pub struct DynConv<'a> {
    kernel: &'a DynConvKernel,
    weight_proj: Projection<'a>,
    static_weight: Binding<'a>,
    channels: usize,
    heads: usize,
}

impl<'a> DynConv<'a> {
    /// `module` is the checkpoint path of the convolution, e.g.
    /// `language_model.model.layers.5.self_attn.k_sconv`.
    pub fn new(
        kernel: &'a DynConvKernel,
        affine: &Arc<AffineKernels>,
        weights: &'a Weights,
        checkpoint: &Checkpoint,
        config: &Config,
        module: &str,
    ) -> Result<Self> {
        let heads = config.text.num_key_value_heads;
        let channels = heads * config.text.head_dim;
        ensure!(
            config.text.sconv_kernel_size == CONV_WIDTH
                && channels.is_multiple_of(heads)
                && channels.is_multiple_of(THREADS),
            "dynamic convolution is built for width {CONV_WIDTH}, {THREADS} | channels"
        );
        let weight_proj = Projection::new(
            affine,
            weights,
            checkpoint,
            config,
            &format!("{module}.weight_proj"),
        )?;
        ensure!(
            weight_proj.rows() == heads * CONV_WIDTH
                && weight_proj.cols() == config.text.hidden_size,
            "{module}.weight_proj is {}x{}, expected {}x{}",
            weight_proj.rows(),
            weight_proj.cols(),
            heads * CONV_WIDTH,
            config.text.hidden_size
        );
        let name = format!("{module}.static_weight");
        let tensor = checkpoint.get(&name)?;
        ensure!(
            tensor.dtype == Dtype::Bf16 && tensor.shape == [CONV_WIDTH, channels],
            "{name}: expected BF16 [{CONV_WIDTH}, {channels}]"
        );
        Ok(Self {
            kernel,
            weight_proj,
            static_weight: weights.tensor(&name)?,
            channels,
            heads,
        })
    }

    /// The projection of the (normalised) layer input that gives the tap offsets, `[heads, 4]`.
    pub fn weight_projection(&self) -> &Projection<'a> {
        &self.weight_proj
    }

    /// Convolves `x` (`channels` BF16-valued floats, the k or v projection) with `state`
    /// (`[3, channels]` FP32, advanced in place). `taps` are the tap offsets
    /// ([`DynConv::weight_projection`] of the layer input). `out` is BF16-valued. Test oracle: the
    /// engine runs [`DynConv::encode_pair`] (k and v in one dispatch) and the prefill
    /// [`DynConv::encode_tokens`]; the tests compare them against this one-convolution kernel.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        taps: Binding<'b>,
        x: Binding<'b>,
        state: Binding<'b>,
        out: Binding<'b>,
    ) -> Result<()>
    where
        'a: 'b,
    {
        pass.dispatch(
            &self.kernel.kernel,
            &[self.static_weight, taps, x, state, out],
            &[self.channels as u32, self.heads as u32],
            [self.channels / THREADS, 1, 1],
            [THREADS, 1, 1],
        )
    }

    /// [`DynConv::encode`] of this (k) and of `other` (v) convolution in one dispatch; each takes its
    /// own `(taps, x, state, out)`. Both must have the same shape.
    pub fn encode_pair<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        other: &'b DynConv<'a>,
        k: [Binding<'b>; 4],
        v: [Binding<'b>; 4],
    ) -> Result<()>
    where
        'a: 'b,
    {
        ensure!(
            self.channels == other.channels && self.heads == other.heads,
            "the k and v convolutions differ in shape"
        );
        let [taps_k, x_k, state_k, out_k] = k;
        let [taps_v, x_v, state_v, out_v] = v;
        pass.dispatch(
            &self.kernel.pair,
            &[
                self.static_weight,
                taps_k,
                x_k,
                state_k,
                out_k,
                other.static_weight,
                taps_v,
                x_v,
                state_v,
                out_v,
            ],
            &[self.channels as u32, self.heads as u32],
            [self.channels / THREADS, 2, 1],
            [THREADS, 1, 1],
        )
    }

    /// [`DynConv::encode`] over `tokens` rows of a prefill chunk: row `t` of `x`, of the tap
    /// offsets and of `out` start `t * stride` floats after row 0. `state` is read only: the
    /// caller advances it past the chunk afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        taps: (Binding<'b>, usize),
        x: (Binding<'b>, usize),
        state: Binding<'b>,
        out: (Binding<'b>, usize),
        tokens: usize,
    ) -> Result<()>
    where
        'a: 'b,
    {
        pass.dispatch(
            &self.kernel.batch,
            &[self.static_weight, taps.0, x.0, state, out.0],
            &[
                self.channels as u32,
                self.heads as u32,
                tokens as u32,
                x.1 as u32,
                taps.1 as u32,
                out.1 as u32,
            ],
            [self.channels / THREADS, tokens, 1],
            [THREADS, 1, 1],
        )
    }
}
