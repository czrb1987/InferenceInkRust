//! Checkpoint layouts (D-025). The engine addresses tensors by the names of the LM Studio
//! conversion (`language_model.model.layers.N.self_attn.q_proj.weight`, ...). The oQ3e
//! conversion (`mlx-community/Inkling-2-Mini-oQ3e-mtp`, oMLX naming) stores the same tensors
//! under other names, several of them merged into one matrix. [`Format`] is detected from the
//! tensor names; for the oQ3e layout [`add_canonical_names`] adds the LM Studio names to the
//! index so that nothing above `weights.rs` knows which checkpoint it reads:
//!
//! * a renamed tensor, a row range of a merged matrix (`attn.in_proj` = q, k, v, r, gate and
//!   sink projections stacked), a reshaped tensor: a [`TensorRef`] over the same bytes of the
//!   mapped file, nothing is copied;
//! * a tensor that must change dtype or be gathered (router weights F32 to BF16, the loop
//!   controllers, the message queries of 12 layers): a few tens of MB written once into the
//!   *synthetic shard*, an in-memory shard that follows the files.
//!
//! The routed experts keep their own names (`model.layers.N.mlp.experts.w13`/`w2`): their
//! kernels are a different family (affine 3-bit) and read them directly.

use std::collections::HashMap;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;

use crate::weights::{Dtype, TensorRef};

/// Which conversion of the model a checkpoint directory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// `lmstudio-community/Inkling-2-Mini-MLX-4bit` (the reference of the project).
    LmStudio,
    /// `mlx-community/Inkling-2-Mini-oQ3e-mtp`: affine 3-bit experts, 8-bit projections.
    Oq,
}

impl Format {
    /// From the tensor names of a checkpoint.
    pub fn detect<'a>(mut names: impl Iterator<Item = &'a str>) -> Self {
        if names.any(|n| n == "model.layers.0.attn.o_proj.weight") {
            Self::Oq
        } else {
            Self::LmStudio
        }
    }
}

/// Where the tensors that had to be converted or gathered live: shard `shard` (the index
/// after the last file) with these bytes.
#[derive(Default)]
pub struct SyntheticShard {
    pub bytes: Vec<u8>,
}

/// Synthetic tensors start at multiples of this, so every binding is aligned.
const SYNTHETIC_ALIGN: usize = 16;

impl SyntheticShard {
    fn push(&mut self, shard: usize, dtype: Dtype, shape: Vec<usize>, data: &[u8]) -> TensorRef {
        while !self.bytes.len().is_multiple_of(SYNTHETIC_ALIGN) {
            self.bytes.push(0);
        }
        let offset = self.bytes.len();
        self.bytes.extend_from_slice(data);
        TensorRef {
            shard,
            offset,
            nbytes: data.len(),
            shape,
            dtype,
        }
    }
}

/// BF16 bits of an f32, rounded to nearest even (what MLX's `astype(bfloat16)` does).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let rounding = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn f32s_as_bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect()
}

fn f32_bytes_as_bf16(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(4)
        .flat_map(|c| f32_to_bf16_bits(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes())
        .collect()
}

/// Rows of the merged attention matrices, in storage order (verified against the 4-bit
/// conversion by `tools/check_oq_layout.py`, DECISIONS D-025).
const ROWS_Q: usize = 3072;
const ROWS_KV: usize = 1024;
const ROWS_R: usize = 384;
const ROWS_GATE: usize = 3072;
const ROWS_SINK: usize = 24;
const ROWS_TAPS: usize = 32;

/// `(canonical name, rows)` of the pieces of `attn.in_proj` of a sliding layer, in row order.
const IN_PROJ: [(&str, usize); 6] = [
    ("q_proj", ROWS_Q),
    ("k_proj", ROWS_KV),
    ("v_proj", ROWS_KV),
    ("r_proj", ROWS_R),
    ("gate_proj", ROWS_GATE),
    ("sink_proj", ROWS_SINK),
];
/// The pieces of `attn.q_proj` of a global layer.
const GLOBAL_Q: [(&str, usize); 4] = [
    ("q_proj", ROWS_Q),
    ("r_proj", ROWS_R),
    ("gate_proj", ROWS_GATE),
    ("sink_proj", ROWS_SINK),
];

/// Order of the four controllers inside `loop_down` / `loop_gain_forget`. The oQ3e names are
/// confusing: `loop_down` `[site, 2, hidden, 64]` holds the two halves of the *down* matrix
/// (`down_weight[:, h * hidden + c] = loop_down[site, h, c, :]`), `loop_gain_forget`
/// `[site, 64, 2 * hidden]` the transposed gain (first `hidden` columns) and forget matrices.
const CONTROLLER_SITES: [&str; 4] = ["attn", "k", "v", "mlp"];

struct Builder<'a> {
    index: &'a mut HashMap<String, TensorRef>,
    shards: &'a [Mmap],
    synthetic: SyntheticShard,
    synthetic_shard: usize,
}

impl Builder<'_> {
    fn physical(&self, name: &str) -> Result<TensorRef> {
        self.index
            .get(name)
            .cloned()
            .with_context(|| format!("oQ3e checkpoint lacks tensor {name}"))
    }

    fn bytes(&self, t: &TensorRef) -> &[u8] {
        &self.shards[t.shard][t.offset..t.offset + t.nbytes]
    }

    /// `canonical` is another name for `physical`, with `shape` (same element count).
    fn alias(
        &mut self,
        canonical: String,
        physical: &str,
        shape: Option<Vec<usize>>,
    ) -> Result<()> {
        let mut t = self.physical(physical)?;
        if let Some(shape) = shape {
            ensure!(
                shape.iter().product::<usize>() == t.shape.iter().product::<usize>(),
                "{physical}: cannot view {:?} as {shape:?}",
                t.shape
            );
            t.shape = shape;
        }
        self.index.insert(canonical, t);
        Ok(())
    }

    /// Splits the quantised matrix `physical` (weight, scales, biases) by rows into
    /// `{canonical_prefix}.{piece}.{weight|scales|biases}`.
    fn split_rows(
        &mut self,
        physical: &str,
        canonical_prefix: &str,
        pieces: &[(&str, usize)],
    ) -> Result<()> {
        for part in ["weight", "scales", "biases"] {
            let whole = self.physical(&format!("{physical}.{part}"))?;
            ensure!(whole.shape.len() == 2, "{physical}.{part} is not 2-D");
            let total: usize = pieces.iter().map(|p| p.1).sum();
            ensure!(
                whole.shape[0] == total,
                "{physical}.{part} has {} rows, expected {total}",
                whole.shape[0]
            );
            let row_bytes = whole.nbytes / whole.shape[0];
            let mut first = 0;
            for &(name, rows) in pieces {
                self.index.insert(
                    format!("{canonical_prefix}.{name}.{part}"),
                    TensorRef {
                        shard: whole.shard,
                        offset: whole.offset + first * row_bytes,
                        nbytes: rows * row_bytes,
                        shape: vec![rows, whole.shape[1]],
                        dtype: whole.dtype,
                    },
                );
                first += rows;
            }
        }
        Ok(())
    }

    fn quantised_alias(&mut self, canonical: &str, physical: &str) -> Result<()> {
        for part in ["weight", "scales", "biases"] {
            self.alias(
                format!("{canonical}.{part}"),
                &format!("{physical}.{part}"),
                None,
            )?;
        }
        Ok(())
    }

    fn synthesise(&mut self, canonical: String, dtype: Dtype, shape: Vec<usize>, data: &[u8]) {
        let t = self
            .synthetic
            .push(self.synthetic_shard, dtype, shape, data);
        self.index.insert(canonical, t);
    }
}

/// Adds the LM Studio names of an oQ3e checkpoint to `index` (see the module comment) and
/// returns the synthetic shard, which the caller must append to its shards as shard number
/// `shards.len()`.
pub fn add_canonical_names(
    index: &mut HashMap<String, TensorRef>,
    shards: &[Mmap],
) -> Result<SyntheticShard> {
    let mut layers = 0;
    while index.contains_key(&format!("model.layers.{layers}.attn.o_proj.weight")) {
        layers += 1;
    }
    ensure!(layers > 0, "oQ3e checkpoint has no layers");
    let mut b = Builder {
        index,
        shards,
        synthetic: SyntheticShard::default(),
        synthetic_shard: shards.len(),
    };
    let lm = "language_model";

    b.quantised_alias(&format!("{lm}.model.embed_tokens"), "model.embed")?;
    b.quantised_alias(&format!("{lm}.lm_head"), "lm_head")?;
    b.alias(
        format!("{lm}.model.embed_norm.weight"),
        "model.embed_norm.weight",
        None,
    )?;
    b.alias(format!("{lm}.model.norm.weight"), "model.norm.weight", None)?;
    let hidden = b.physical("model.embed_norm.weight")?.shape[0];
    b.alias(
        format!("{lm}.model.final_input.query"),
        "model.final_input.query",
        Some(vec![hidden]),
    )?;

    let mut messages: Vec<u8> = Vec::new();
    let mut message_shape = None;
    for layer in 0..layers {
        let p = format!("model.layers.{layer}");
        let c = format!("{lm}.model.layers.{layer}");
        let sliding = b.index.contains_key(&format!("{p}.attn.in_proj.weight"));

        b.quantised_alias(
            &format!("{c}.self_attn.o_proj"),
            &format!("{p}.attn.o_proj"),
        )?;
        if sliding {
            b.split_rows(
                &format!("{p}.attn.in_proj"),
                &format!("{c}.self_attn"),
                &IN_PROJ,
            )?;
            for k_or_v in ["k", "v"] {
                let conv = b.physical(&format!("{p}.attn.{k_or_v}_conv"))?;
                let channels = conv.shape[0];
                b.alias(
                    format!("{c}.self_attn.{k_or_v}_sconv.conv.weight"),
                    &format!("{p}.attn.{k_or_v}_conv"),
                    Some(vec![channels, conv.shape[1], 1]),
                )?;
            }
            b.alias(
                format!("{c}.input_layernorm.weight"),
                &format!("{p}.attn_norm.weight"),
                None,
            )?;
        } else {
            b.split_rows(
                &format!("{p}.attn.q_proj"),
                &format!("{c}.self_attn"),
                &GLOBAL_Q,
            )?;
            for (k_or_v, name) in [("k", "k_proj"), ("v", "v_proj")] {
                b.split_rows(
                    &format!("{p}.attn.{name}"),
                    &format!("{c}.self_attn"),
                    &[
                        (name, ROWS_KV),
                        (&format!("{k_or_v}_sconv.weight_proj"), ROWS_TAPS),
                    ],
                )?;
                b.alias(
                    format!("{c}.self_attn.{k_or_v}_sconv.static_weight"),
                    &format!("{p}.attn.{k_or_v}_static"),
                    None,
                )?;
                b.alias(
                    format!("{c}.{k_or_v}_input_layernorm.weight"),
                    &format!("{p}.{k_or_v}_input_norm.weight"),
                    None,
                )?;
            }
            b.alias(
                format!("{c}.q_input_layernorm.weight"),
                &format!("{p}.q_input_norm.weight"),
                None,
            )?;
        }
        b.alias(
            format!("{c}.self_attn.q_scale"),
            &format!("{p}.attn.q_scale"),
            None,
        )?;
        b.alias(
            format!("{c}.self_attn.rel_scale"),
            &format!("{p}.attn.r_scale"),
            None,
        )?;
        b.alias(
            format!("{c}.self_attn.rel_proj"),
            &format!("{p}.attn.rel_proj"),
            None,
        )?;
        for (canonical, physical) in [("attn_sconv", "attn_conv"), ("mlp_sconv", "mlp_conv")] {
            let conv = b.physical(&format!("{p}.{physical}"))?;
            b.alias(
                format!("{c}.{canonical}.conv.weight"),
                &format!("{p}.{physical}"),
                Some(vec![conv.shape[0], conv.shape[1], 1]),
            )?;
        }
        b.alias(
            format!("{c}.post_attention_layernorm.weight"),
            &format!("{p}.mlp_norm.weight"),
            None,
        )?;
        for (canonical, physical) in [
            ("attention_input", "attn_input"),
            ("mlp_input", "mlp_input"),
        ] {
            // Layer 0 has no attention input mix: nothing precedes it.
            if !b.index.contains_key(&format!("{p}.{physical}.query")) {
                continue;
            }
            let query = b.physical(&format!("{p}.{physical}.query"))?;
            // The one-query mixes are stored `[1, hidden]`, the three-query one `[3, hidden]`.
            let shape = if query.shape[0] == 1 {
                vec![query.shape[1]]
            } else {
                query.shape.clone()
            };
            b.alias(
                format!("{c}.{canonical}.query"),
                &format!("{p}.{physical}.query"),
                Some(shape),
            )?;
        }
        b.alias(
            format!("{c}.mlp.e_score_correction_bias"),
            &format!("{p}.mlp.router_bias"),
            None,
        )?;
        // The reference keeps the router matrix in BF16.
        let router = b.physical(&format!("{p}.mlp.router_weight"))?;
        ensure!(
            router.dtype == Dtype::F32,
            "{p}.mlp.router_weight is not F32"
        );
        let converted = f32_bytes_as_bf16(b.bytes(&router));
        b.synthesise(
            format!("{c}.mlp.gate_weight"),
            Dtype::Bf16,
            router.shape.clone(),
            &converted,
        );

        if b.index.contains_key(&format!("{p}.loop_down")) {
            let down = b.physical(&format!("{p}.loop_down"))?;
            let gain_forget = b.physical(&format!("{p}.loop_gain_forget"))?;
            ensure!(
                down.dtype == Dtype::F32
                    && down.shape == [4, 2, hidden, 64]
                    && gain_forget.shape == [4, 64, 2 * hidden],
                "{p}: unexpected loop controller shapes {:?} {:?}",
                down.shape,
                gain_forget.shape
            );
            let down_f32: Vec<f32> = f32_vec(b.bytes(&down));
            let gf_f32: Vec<f32> = f32_vec(b.bytes(&gain_forget));
            let rank = 64;
            for (site, name) in CONTROLLER_SITES.iter().enumerate() {
                // down_weight [64, 2 * hidden]: element (r, h * hidden + c) is loop_down[site, h, c, r].
                let mut down_weight = vec![0f32; rank * 2 * hidden];
                for h in 0..2 {
                    for c in 0..hidden {
                        for r in 0..rank {
                            down_weight[r * 2 * hidden + h * hidden + c] =
                                down_f32[((site * 2 + h) * hidden + c) * rank + r];
                        }
                    }
                }
                // gain_weight / forget_weight [hidden, 64]: loop_gain_forget[site, r, c] and
                // loop_gain_forget[site, r, hidden + c], transposed.
                let (mut gain, mut forget) = (vec![0f32; hidden * rank], vec![0f32; hidden * rank]);
                for r in 0..rank {
                    for c in 0..hidden {
                        let row = (site * rank + r) * 2 * hidden;
                        gain[c * rank + r] = gf_f32[row + c];
                        forget[c * rank + r] = gf_f32[row + hidden + c];
                    }
                }
                for (kind, shape, data) in [
                    ("down_weight", vec![rank, 2 * hidden], &down_weight),
                    ("gain_weight", vec![hidden, rank], &gain),
                    ("forget_weight", vec![hidden, rank], &forget),
                ] {
                    let bytes = f32s_as_bf16(data);
                    b.synthesise(
                        format!("{c}.controllers.{name}.{kind}"),
                        Dtype::Bf16,
                        shape,
                        &bytes,
                    );
                }
            }
            let query = b.physical(&format!("{p}.loop_message.query"))?;
            ensure!(
                query.dtype == Dtype::F32,
                "{p}.loop_message.query is not F32"
            );
            messages.extend_from_slice(b.bytes(&query));
            message_shape = Some(query.shape.clone());
        }
    }
    if let Some(shape) = message_shape {
        let looped = messages.len() / (shape.iter().product::<usize>() * 4);
        let mut full = vec![looped];
        full.extend(shape);
        b.synthesise(
            format!("{lm}.model.message_queries"),
            Dtype::F32,
            full,
            &messages,
        );
    } else {
        bail!("oQ3e checkpoint has no loop controllers");
    }
    Ok(b.synthetic)
}
