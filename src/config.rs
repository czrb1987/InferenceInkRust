//! `config.json`: the text model hyper-parameters and the per-tensor quantisation table.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;

use crate::layout::Format;

/// The looped core: layers `core_start..core_end` run `num_passes` times.
#[derive(Debug, Clone, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
}

/// `config.json:text_config`, the fields the text path needs.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub route_scale: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub final_logit_softcapping: f32,
    pub rms_norm_eps: f32,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub use_value_norm_no_gamma: bool,
    pub loop_config: LoopConfig,
}

/// The loop and block fields the engine indexes with: checked once here so that a bad
/// `config.json` is an error, not an underflow or an out-of-range layer index later.
fn validate_layout(t: &TextConfig) -> Result<()> {
    let l = &t.loop_config;
    ensure!(
        l.core_start <= l.core_end && l.core_end <= t.num_hidden_layers,
        "loop_config: core {}..{} does not fit in {} layers",
        l.core_start,
        l.core_end,
        t.num_hidden_layers
    );
    ensure!(
        l.num_passes >= 1,
        "loop_config: num_passes must be at least 1"
    );
    ensure!(
        t.n_layers_per_attn_res_block > 0,
        "n_layers_per_attn_res_block must be positive"
    );
    ensure!(
        l.core_start.is_multiple_of(t.n_layers_per_attn_res_block),
        "loop_config: core_start {} is not a block boundary (blocks of {})",
        l.core_start,
        t.n_layers_per_attn_res_block
    );
    ensure!(
        t.local_layer_ids.iter().all(|&i| i < t.num_hidden_layers),
        "local_layer_ids names a layer past {}",
        t.num_hidden_layers
    );
    Ok(())
}

impl TextConfig {
    /// Layer executed at each visit: `0..core_start`, the core `num_passes` times, then the rest.
    pub fn layer_indices(&self) -> Vec<usize> {
        let l = &self.loop_config;
        let core = l.core_start..l.core_end;
        (0..l.core_start)
            .chain((0..l.num_passes).flat_map(|_| core.clone()))
            .chain(l.core_end..self.num_hidden_layers)
            .collect()
    }

    /// Sliding-window attention (true) or global attention (false).
    pub fn layer_is_sliding(&self, index: usize) -> bool {
        self.local_layer_ids.contains(&index)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Affine,
    Nvfp4,
    Mxfp8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quant {
    pub bits: u32,
    pub group_size: u32,
    pub mode: QuantMode,
}

impl Quant {
    fn from_json(v: &Value) -> Result<Self> {
        let field = |name: &str| {
            v.get(name)
                .with_context(|| format!("quantization entry lacks `{name}`"))
        };
        let number = |name: &str| -> Result<u32> {
            field(name)?
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .with_context(|| format!("quantization `{name}` is not a small integer"))
        };
        let mode = match field("mode")?.as_str() {
            Some("affine") => QuantMode::Affine,
            Some("nvfp4") => QuantMode::Nvfp4,
            Some("mxfp8") => QuantMode::Mxfp8,
            other => bail!("unsupported quantization mode {other:?}"),
        };
        Ok(Self {
            bits: number("bits")?,
            group_size: number("group_size")?,
            mode,
        })
    }
}

/// Per-module quantisation: explicit overrides, otherwise the top-level default.
#[derive(Debug, Clone)]
pub struct Quantization {
    default: Quant,
    overrides: HashMap<String, Quant>,
}

impl Quantization {
    /// `path` is the module path without the `.weight` suffix, e.g.
    /// `language_model.model.layers.0.self_attn.q_proj`.
    pub fn get(&self, path: &str) -> Quant {
        self.overrides.get(path).copied().unwrap_or(self.default)
    }
}

/// The parts of `config.json` the engine uses.
#[derive(Debug, Clone)]
pub struct Config {
    pub text: TextConfig,
    /// Keyed by the LM Studio tensor names whatever the checkpoint's own naming (see
    /// [`crate::layout`]).
    pub quantization: Quantization,
    pub format: Format,
}

/// The LM Studio module paths a module of the oQ3e naming (`model.layers.3.attn.in_proj`)
/// covers; empty for names the text path does not use.
fn lm_studio_modules(oq_module: &str) -> Vec<String> {
    let lm = "language_model";
    match oq_module {
        "model.embed" => return vec![format!("{lm}.model.embed_tokens")],
        "lm_head" => return vec![format!("{lm}.lm_head")],
        _ => {}
    }
    let mut parts = oq_module.split('.');
    let (Some("model"), Some("layers"), Some(layer), Some("attn"), Some(tensor), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return Vec::new();
    };
    let attn = format!("{lm}.model.layers.{layer}.self_attn");
    let pieces: &[&str] = match tensor {
        "in_proj" => &[
            "q_proj",
            "k_proj",
            "v_proj",
            "r_proj",
            "gate_proj",
            "sink_proj",
        ],
        "q_proj" => &["q_proj", "r_proj", "gate_proj", "sink_proj"],
        "k_proj" => &["k_proj", "k_sconv.weight_proj"],
        "v_proj" => &["v_proj", "v_sconv.weight_proj"],
        "o_proj" => &["o_proj"],
        _ => &[],
    };
    pieces.iter().map(|p| format!("{attn}.{p}")).collect()
}

impl Config {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let root: Value =
            serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))?;

        let text = serde_json::from_value(
            root.get("text_config")
                .cloned()
                .context("config.json has no text_config")?,
        )
        .context("parsing text_config")?;
        validate_layout(&text)?;

        let table = root
            .get("quantization")
            .and_then(Value::as_object)
            .context("config.json has no quantization table")?;
        let default = Quant::from_json(&Value::Object(
            table
                .iter()
                .filter(|(_, v)| !v.is_object())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        ))
        .context("top-level quantization default")?;
        let format = if table.keys().any(|k| k.starts_with("language_model.")) {
            Format::LmStudio
        } else {
            Format::Oq
        };
        let mut overrides = HashMap::new();
        for (key, value) in table.iter().filter(|(_, v)| v.is_object()) {
            let quant = Quant::from_json(value).with_context(|| key.clone())?;
            match format {
                Format::LmStudio => {
                    overrides.insert(key.clone(), quant);
                }
                Format::Oq => {
                    for module in lm_studio_modules(key) {
                        overrides.insert(module, quant);
                    }
                }
            }
        }

        Ok(Self {
            text,
            quantization: Quantization { default, overrides },
            format,
        })
    }
}
