//! Affine quantised matrix-vector products and their three uses: attention projections,
//! the token embedding and the unembedding head. Kernels live in `shaders/affine.metal`. Every
//! matrix is group 64 with a BF16 scale and bias per group; the code width (4 bits in the
//! LM Studio checkpoint; 8 and 6 in the oQ3e one, D-025) specialises the kernels at compile
//! time, one [`KernelSet`] per width, built when the first matrix of that width is bound.
//!
//! Every `encode` only appends dispatches to the caller's [`Pass`]; activations are `f32`
//! buffers holding the reference's BF16 values where the reference rounds.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{ensure, Context, Result};

use crate::config::{Config, QuantMode};
use crate::gpu::{Binding, Buffer, Gpu, Kernel, Pass, Weights};
use crate::weights::{Checkpoint, Dtype};

const SHADER: &str = include_str!("../../shaders/affine.metal");

/// Quantisation group size of every affine tensor in this checkpoint.
const GROUP: usize = 64;
/// Output rows served by one thread group (4 simd groups x 2 rows), see `affine.metal`.
const ROWS_PER_GROUP: usize = 8;
const MATVEC_THREADS: usize = 128;
/// MLX switches to its `qmv_fast` kernel, which sums 16 values per lane at a time instead of
/// 8, when the input width is a multiple of this and the output rows fill whole groups.
const FAST_MATVEC_COLUMNS: usize = 512;
/// The unembedding's own layout: 2 simd groups x 8 rows (see `affine.metal`).
const UNEMBED_ROWS_PER_GROUP: usize = 16;
const UNEMBED_THREADS: usize = 64;
/// Most segments of `affine_multi_bf16` (`MULTI_MAX_SEGMENTS` in the shader).
const MULTI_MAX_SEGMENTS: usize = 8;
/// Groups of the first argmax stage (`ARGMAX_GROUPS` in the shader); the second stage reads 2 per lane.
const ARGMAX_GROUPS: usize = 64;
const EMBED_THREADS: usize = 256;
/// Rows of output and tokens per threadgroup of the prefill GEMM, and its threads
/// (`GEMM_TN`, `GEMM_TM` in the shader).
const GEMM_ROWS: usize = 64;
const GEMM_TOKENS: usize = 64;
const GEMM_THREADS: usize = 128;

const ARGMAX_THREADS: usize = 1024;
/// Largest hidden size the embedding kernel keeps in threadgroup memory.
const EMBED_MAX_K: usize = 4096;

/// Code widths the kernels are written for.
const SUPPORTED_BITS: [u32; 3] = [4, 6, 8];

/// The kernels of this module compiled for one code width.
pub struct KernelSet {
    matvec_bf16: Kernel,
    matvec_bf16_fast: Kernel,
    matvec_softcap: Kernel,
    matvec_conv: Kernel,
    multi: Kernel,
    gemm: Kernel,
    embed: Kernel,
    argmax_partial: Kernel,
    argmax: Kernel,
}

impl KernelSet {
    fn compile(gpu: &Gpu, bits: u32) -> Result<Arc<Self>> {
        // Width 4 is the shader's default and compiles from the unmodified source.
        let source = if bits == 4 {
            SHADER.to_string()
        } else {
            format!("#define AFFINE_BITS {bits}\n{SHADER}")
        };
        let library = gpu
            .library(&source)
            .with_context(|| format!("compiling affine.metal for {bits}-bit codes"))?;
        Ok(Arc::new(Self {
            matvec_bf16: library.kernel("affine_matvec_bf16", 5)?,
            matvec_bf16_fast: library.kernel("affine_matvec_bf16_fast", 5)?,
            matvec_softcap: library.kernel("affine_matvec_softcap", 5)?,
            matvec_conv: library.kernel("affine_matvec_conv", 9)?,
            multi: library.kernel("affine_multi_bf16", 10)?,
            gemm: library.kernel("affine_gemm_multi", 6)?,
            embed: library.kernel("affine_embed", 6)?,
            argmax_partial: library.kernel("affine_argmax_partial", 3)?,
            argmax: library.kernel("affine_argmax", 3)?,
        }))
    }
}

/// The kernels of this module for every code width in use; build once and share between blocks.
pub struct AffineKernels {
    gpu: Gpu,
    sets: Mutex<HashMap<u32, Arc<KernelSet>>>,
}

impl AffineKernels {
    /// Compiles the 4-bit set now; other widths are compiled when first asked for.
    pub fn new(gpu: &Gpu) -> Result<Arc<Self>> {
        let kernels = Arc::new(Self {
            gpu: gpu.clone(),
            sets: Mutex::new(HashMap::new()),
        });
        kernels.for_bits(4)?;
        Ok(kernels)
    }

    /// The kernels for `bits`-wide codes.
    pub fn for_bits(&self, bits: u32) -> Result<Arc<KernelSet>> {
        ensure!(
            SUPPORTED_BITS.contains(&bits),
            "no affine kernels for {bits}-bit codes (supported: {SUPPORTED_BITS:?})"
        );
        let mut sets = self
            .sets
            .lock()
            .map_err(|_| anyhow::anyhow!("affine kernel table poisoned"))?;
        if let Some(set) = sets.get(&bits) {
            return Ok(Arc::clone(set));
        }
        let set = KernelSet::compile(&self.gpu, bits)?;
        sets.insert(bits, Arc::clone(&set));
        Ok(set)
    }
}

/// The three tensors of one affine-quantised matrix, bound.
struct Matrix<'w> {
    weight: Binding<'w>,
    scales: Binding<'w>,
    biases: Binding<'w>,
    rows: usize,
    cols: usize,
    bits: u32,
}

impl<'w> Matrix<'w> {
    /// Binds `module` (the tensor path without `.weight`), checking the quantisation table,
    /// the dtypes and the shapes against the checkpoint.
    fn bind(
        weights: &'w Weights,
        checkpoint: &Checkpoint,
        config: &Config,
        module: &str,
    ) -> Result<Self> {
        let quant = config.quantization.get(module);
        ensure!(
            quant.mode == QuantMode::Affine
                && SUPPORTED_BITS.contains(&quant.bits)
                && quant.group_size as usize == GROUP,
            "{module} is not 4/6/8-bit affine with group size {GROUP}: {quant:?}"
        );
        let bits = quant.bits;
        let packed = checkpoint.get(&format!("{module}.weight"))?;
        ensure!(
            packed.dtype == Dtype::U32 && packed.shape.len() == 2,
            "{module}.weight: expected a 2-D U32 tensor"
        );
        let (rows, cols) = (packed.shape[0], packed.shape[1] * 32 / bits as usize);
        ensure!(
            cols.is_multiple_of(GROUP) && cols * bits as usize == packed.shape[1] * 32,
            "{module}: {cols} inputs of {bits} bits is not a multiple of {GROUP} filling whole words"
        );
        for part in ["scales", "biases"] {
            let t = checkpoint.get(&format!("{module}.{part}"))?;
            ensure!(
                t.dtype == Dtype::Bf16 && t.shape == [rows, cols / GROUP],
                "{module}.{part}: expected BF16 [{rows}, {}], found {} {:?}",
                cols / GROUP,
                t.dtype.as_str(),
                t.shape
            );
        }
        Ok(Self {
            weight: weights.tensor(&format!("{module}.weight"))?,
            scales: weights.tensor(&format!("{module}.scales"))?,
            biases: weights.tensor(&format!("{module}.biases"))?,
            rows,
            cols,
            bits,
        })
    }
}

fn matvec_groups(rows: usize) -> [usize; 3] {
    [rows.div_ceil(ROWS_PER_GROUP), 1, 1]
}

/// `y = W x` for one quantised matrix, accumulated in FP32 and rounded to BF16.
pub struct Projection<'w> {
    kernels: Arc<KernelSet>,
    matrix: Matrix<'w>,
}

impl<'w> Projection<'w> {
    /// `module` is the tensor path without `.weight`, e.g.
    /// `language_model.model.layers.0.self_attn.q_proj`.
    pub fn new(
        kernels: &Arc<AffineKernels>,
        weights: &'w Weights,
        checkpoint: &Checkpoint,
        config: &Config,
        module: &str,
    ) -> Result<Self> {
        let matrix = Matrix::bind(weights, checkpoint, config, module)?;
        Ok(Self {
            kernels: kernels.for_bits(matrix.bits)?,
            matrix,
        })
    }

    pub fn rows(&self) -> usize {
        self.matrix.rows
    }

    pub fn cols(&self) -> usize {
        self.matrix.cols
    }

    /// `x` holds `cols()` floats, `y` receives `rows()` floats. Test oracle: the engine runs the
    /// fused projections ([`FusedProjections`], [`Projection::encode_with_conv`]); the tests compare
    /// those against this single-matrix kernel.
    pub fn encode<'b>(&'b self, pass: &mut Pass<'b>, x: Binding<'b>, y: Binding<'b>) -> Result<()>
    where
        'w: 'b,
    {
        let m = &self.matrix;
        let kernel = if m.cols.is_multiple_of(FAST_MATVEC_COLUMNS) && m.rows.is_multiple_of(8) {
            &self.kernels.matvec_bf16_fast
        } else {
            &self.kernels.matvec_bf16
        };
        pass.dispatch(
            kernel,
            &[m.weight, m.scales, m.biases, x, y],
            &[m.rows as u32, m.cols as u32, 0],
            matvec_groups(m.rows),
            [MATVEC_THREADS, 1, 1],
        )
    }
}

/// What follows an [`Projection::encode_with_conv`] projection in the same dispatch: the
/// layer's short convolution over the output row (same arithmetic as
/// [`ShortConv`](crate::model::blocks::ShortConv), result unrounded FP32).
#[derive(Clone, Copy)]
pub struct ConvEpilogue<'b> {
    /// BF16 `[rows, 4, 1]`.
    pub weight: Binding<'b>,
    /// `[3, rows]` FP32, advanced in place.
    pub state: Binding<'b>,
    /// Added to the convolution when present.
    pub residual: Option<Binding<'b>>,
    pub out: Binding<'b>,
}

/// Checkpoint shards the multi-tensor kernels bind whole.
pub const SHARDS: usize = 4;

/// Several [`Projection`]s that read rows of one input buffer, in one dispatch.
pub struct FusedProjections<'w> {
    kernels: Arc<KernelSet>,
    shards: [Binding<'w>; SHARDS],
    table: Vec<u32>,
    groups: usize,
    /// The table of the prefill GEMM: three words of per-call parameters, then the segments of
    /// `table` with their first threadgroup counted in tiles of [`GEMM_ROWS`] rows.
    gemm_table: Vec<u32>,
    gemm_tiles: usize,
}

/// One member of a [`FusedProjections`]: which input row it reads and where its output goes.
pub struct FusedPart<'a, 'w> {
    pub projection: &'a Projection<'w>,
    /// Row of the input buffer (each row is `cols` floats).
    pub input_row: usize,
    /// Offset of the output in floats.
    pub output_offset: usize,
    /// The static k or v convolution applied to the output as an epilogue, with its BF16
    /// `[rows, 4, 1]` tap weights.
    pub conv: Option<(KvKind, Binding<'w>)>,
}

/// Which of the two convolution slots of [`KvConvIo`] a part's epilogue uses.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum KvKind {
    K,
    V,
}

/// Convolution states (`[3, rows]` FP32, advanced in place) and outputs of the k and v
/// epilogues of a [`FusedProjections`].
#[derive(Clone, Copy)]
pub struct KvConvIo<'b> {
    pub k_state: Binding<'b>,
    pub v_state: Binding<'b>,
    pub k_out: Binding<'b>,
    pub v_out: Binding<'b>,
}

impl<'w> FusedProjections<'w> {
    /// All parts must have the same `cols()`; output ranges must not overlap (not checked).
    pub fn new(
        kernels: &Arc<AffineKernels>,
        weights: &'w Weights,
        parts: &[FusedPart<'_, 'w>],
    ) -> Result<Self> {
        ensure!(!parts.is_empty(), "no projections to fuse");
        ensure!(
            parts.len() <= MULTI_MAX_SEGMENTS,
            "at most {MULTI_MAX_SEGMENTS} projections per fused dispatch"
        );
        let cols = parts[0].projection.cols();
        let bits = parts[0].projection.matrix.bits;
        let mut table = vec![parts.len() as u32, cols as u32];
        let mut gemm_table = vec![0, 0, 0, parts.len() as u32, cols as u32];
        let (mut groups, mut gemm_tiles) = (0, 0);
        for part in parts {
            let m = &part.projection.matrix;
            ensure!(m.cols == cols, "fused projections differ in input width");
            ensure!(m.bits == bits, "fused projections differ in code width");
            let mut offsets = [0u32; 6];
            let mut shard = None;
            for (i, binding) in [m.weight, m.scales, m.biases].into_iter().enumerate() {
                let (s, offset) = weights.locate(binding)?;
                ensure!(
                    *shard.get_or_insert(s) == s,
                    "the tensors of one matrix live in different shards"
                );
                offsets[2 * i] = offset as u32;
                offsets[2 * i + 1] = (offset >> 32) as u32;
            }
            let head = [
                shard.unwrap_or(0) as u32,
                m.rows as u32,
                groups as u32,
                part.input_row as u32,
                part.output_offset as u32,
            ];
            table.extend(head);
            table.extend(offsets);
            gemm_table.extend(head);
            let first_tile = gemm_table.len() - 3;
            gemm_table[first_tile] = gemm_tiles as u32;
            gemm_table.extend(offsets);
            gemm_table.extend([0; 4]);
            gemm_tiles += m.rows.div_ceil(GEMM_ROWS);
            match part.conv {
                None => table.extend([0, 0, 0, 0]),
                Some((kind, weight)) => {
                    let (conv_shard, offset) = weights.locate(weight)?;
                    table.extend([
                        if kind == KvKind::K { 1 } else { 2 },
                        conv_shard as u32,
                        offset as u32,
                        (offset >> 32) as u32,
                    ]);
                }
            }
            groups += m.rows.div_ceil(ROWS_PER_GROUP);
        }
        Ok(Self {
            kernels: kernels.for_bits(bits)?,
            shards: weights.shard_bindings()?,
            table,
            groups,
            gemm_table,
            gemm_tiles,
        })
    }

    /// The prefill GEMM of all parts: `tokens` rows of inputs (token `t`'s input rows start
    /// `t * x_stride` floats after `x`) become rows of outputs (`t * y_stride` floats after `y`).
    /// The convolution epilogues are not applied. Outputs are rounded to BF16 like the
    /// matrix-vector kernels'.
    pub fn encode_gemm<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        x_stride: usize,
        y: Binding<'b>,
        y_stride: usize,
        tokens: usize,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let mut table = self.gemm_table.clone();
        table[0] = u32::try_from(tokens).context("chunk size")?;
        table[1] = u32::try_from(x_stride).context("input stride")?;
        table[2] = u32::try_from(y_stride).context("output stride")?;
        pass.dispatch(
            &self.kernels.gemm,
            &[
                self.shards[0],
                self.shards[1],
                self.shards[2],
                self.shards[3],
                x,
                y,
            ],
            &table,
            [self.gemm_tiles, tokens.div_ceil(GEMM_TOKENS), 1],
            [GEMM_THREADS, 1, 1],
        )
    }

    /// `x` holds the input rows, `y` receives every part's output at its offset. `convs` must
    /// be given when a part has a convolution epilogue.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        y: Binding<'b>,
        convs: Option<KvConvIo<'b>>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        // Without epilogues the shader never touches these slots; bind `y` to fill them.
        let io = convs.unwrap_or(KvConvIo {
            k_state: y,
            v_state: y,
            k_out: y,
            v_out: y,
        });
        pass.dispatch(
            &self.kernels.multi,
            &[
                self.shards[0],
                self.shards[1],
                self.shards[2],
                self.shards[3],
                x,
                y,
                io.k_state,
                io.v_state,
                io.k_out,
                io.v_out,
            ],
            &self.table,
            [self.groups, 1, 1],
            [MATVEC_THREADS, 1, 1],
        )
    }
}

impl<'w> Projection<'w> {
    /// Like [`Projection::encode`], with the short convolution of `conv` over the output as
    /// the epilogue of the same dispatch. The input width must be a multiple of 512.
    pub fn encode_with_conv<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        x: Binding<'b>,
        y: Binding<'b>,
        conv: ConvEpilogue<'b>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let m = &self.matrix;
        ensure!(
            m.cols.is_multiple_of(FAST_MATVEC_COLUMNS) && m.rows.is_multiple_of(8),
            "the convolution epilogue is built on the 16-values-per-lane kernel"
        );
        pass.dispatch(
            &self.kernels.matvec_conv,
            &[
                m.weight,
                m.scales,
                m.biases,
                x,
                y,
                conv.weight,
                conv.state,
                // Without a residual the shader never reads that slot; bind `x` to fill it.
                conv.residual.unwrap_or(x),
                conv.out,
            ],
            &[
                m.rows as u32,
                m.cols as u32,
                u32::from(conv.residual.is_some()),
            ],
            matvec_groups(m.rows),
            [MATVEC_THREADS, 1, 1],
        )
    }
}

/// The embedding lookup fused with `embed_norm`, in one dispatch.
pub struct Embedding<'w> {
    kernels: Arc<KernelSet>,
    matrix: Matrix<'w>,
    norm_weight: Binding<'w>,
    eps: f32,
}

impl<'w> Embedding<'w> {
    pub fn new(
        kernels: &Arc<AffineKernels>,
        weights: &'w Weights,
        checkpoint: &Checkpoint,
        config: &Config,
    ) -> Result<Self> {
        let matrix = Matrix::bind(
            weights,
            checkpoint,
            config,
            "language_model.model.embed_tokens",
        )?;
        let kernels = kernels.for_bits(matrix.bits)?;
        let hidden = config.text.hidden_size;
        ensure!(
            matrix.cols == hidden && hidden <= EMBED_MAX_K,
            "embedding width {} does not match the hidden size {hidden} (kernel limit {EMBED_MAX_K})",
            matrix.cols
        );
        let norm = "language_model.model.embed_norm.weight";
        let t = checkpoint.get(norm)?;
        ensure!(
            t.dtype == Dtype::Bf16 && t.shape == [hidden],
            "{norm}: expected BF16 [{hidden}]"
        );
        Ok(Self {
            kernels,
            matrix,
            norm_weight: weights.tensor(norm)?,
            eps: config.text.rms_norm_eps,
        })
    }

    /// `token` is one `i32` token id on the GPU, `out` receives `hidden_size` floats. An id
    /// outside the table yields zeros.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        token: Binding<'b>,
        out: Binding<'b>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        self.encode_tokens(pass, token, out, 1, 0)
    }

    /// [`Embedding::encode`] for `tokens` ids of a prefill chunk; the row of token `t` goes
    /// `t * out_stride` floats after `out`.
    pub fn encode_tokens<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        token: Binding<'b>,
        out: Binding<'b>,
        tokens: usize,
        out_stride: usize,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let m = &self.matrix;
        pass.dispatch(
            &self.kernels.embed,
            &[m.weight, m.scales, m.biases, self.norm_weight, token, out],
            &[
                m.rows as u32,
                m.cols as u32,
                self.eps.to_bits(),
                out_stride as u32,
            ],
            [1, tokens, 1],
            [EMBED_THREADS, 1, 1],
        )
    }
}

/// The unembedding head: FP32 logits `cap * tanh(W h / cap)` for the unpadded vocabulary.
pub struct Unembedding<'w> {
    kernels: Arc<KernelSet>,
    matrix: Matrix<'w>,
    vocab: usize,
    cap: f32,
    /// The best value and index of each group of the first argmax stage.
    argmax_partials: [Buffer; 2],
}

impl<'w> Unembedding<'w> {
    pub fn new(
        gpu: &Gpu,
        kernels: &Arc<AffineKernels>,
        weights: &'w Weights,
        checkpoint: &Checkpoint,
        config: &Config,
    ) -> Result<Self> {
        let matrix = Matrix::bind(weights, checkpoint, config, "language_model.lm_head")?;
        let kernels = kernels.for_bits(matrix.bits)?;
        let vocab = config.text.unpadded_vocab_size;
        ensure!(
            matrix.cols == config.text.hidden_size && vocab <= matrix.rows,
            "lm_head is {}x{}, expected at least {vocab} rows of {}",
            matrix.rows,
            matrix.cols,
            config.text.hidden_size
        );
        Ok(Self {
            kernels,
            matrix,
            vocab,
            cap: config.text.final_logit_softcapping,
            argmax_partials: [
                gpu.alloc::<f32>(ARGMAX_GROUPS)?,
                gpu.alloc::<u32>(ARGMAX_GROUPS)?,
            ],
        })
    }

    /// Number of logits written (the unpadded vocabulary).
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// `hidden` holds `hidden_size` floats, the FP32 output of the final norm (the kernel
    /// rounds it to BF16 as the reference does); `logits` receives `vocab()` floats.
    pub fn encode<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        hidden: Binding<'b>,
        logits: Binding<'b>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let m = &self.matrix;
        pass.dispatch(
            &self.kernels.matvec_softcap,
            &[m.weight, m.scales, m.biases, hidden, logits],
            &[self.vocab as u32, m.cols as u32, self.cap.to_bits()],
            [self.vocab.div_ceil(UNEMBED_ROWS_PER_GROUP), 1, 1],
            [UNEMBED_THREADS, 1, 1],
        )
    }

    /// Writes the index of the largest of `vocab()` logits (lowest on ties) into the `i32` at
    /// `token`, ready to be read by [`Embedding::encode`].
    pub fn encode_argmax<'b>(
        &'b self,
        pass: &mut Pass<'b>,
        logits: Binding<'b>,
        token: Binding<'b>,
    ) -> Result<()>
    where
        'w: 'b,
    {
        let [partial_value, partial_index] = &self.argmax_partials;
        pass.dispatch(
            &self.kernels.argmax_partial,
            &[logits, partial_value.at(0), partial_index.at(0)],
            &[self.vocab as u32],
            [ARGMAX_GROUPS, 1, 1],
            [ARGMAX_THREADS, 1, 1],
        )?;
        pass.dispatch::<u32>(
            &self.kernels.argmax,
            &[partial_value.at(0), partial_index.at(0), token],
            &[],
            [1, 1, 1],
            [32, 1, 1],
        )
    }
}
