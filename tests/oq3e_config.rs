//! The oQ3e checkpoint's `config.json` (a committed copy in `tests/fixtures/oq3e_config`):
//! format detection, the quantisation table under LM Studio names, and the shaders compiling
//! for it (no weights needed). D-025.

use inkling::config::{Config, QuantMode};
use inkling::gpu::Gpu;
use inkling::layout::Format;
use inkling::model::affine::AffineKernels;
use inkling::model::experts::ExpertKernels;

fn config() -> Config {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/oq3e_config");
    Config::load(&dir).unwrap()
}

#[test]
fn quantization_table_uses_lm_studio_names() {
    let config = config();
    assert_eq!(config.format, Format::Oq);
    let q = &config.quantization;
    let lm = "language_model.model.layers";
    // Sliding layer 0: in_proj covers six projections, 8-bit.
    for part in ["q", "k", "v", "r", "gate", "sink"] {
        let quant = q.get(&format!("{lm}.0.self_attn.{part}_proj"));
        assert_eq!(
            (quant.mode, quant.bits, quant.group_size),
            (QuantMode::Affine, 8, 64),
            "{part}"
        );
    }
    // Global layer 5: q_proj covers q, r, gate, sink; k_proj and v_proj also the tap weights.
    for part in [
        "q",
        "r",
        "gate",
        "sink",
        "k",
        "v",
        "o",
        "k_sconv.weight",
        "v_sconv.weight",
    ] {
        let name = match part {
            "k_sconv.weight" => format!("{lm}.5.self_attn.k_sconv.weight_proj"),
            "v_sconv.weight" => format!("{lm}.5.self_attn.v_sconv.weight_proj"),
            _ => format!("{lm}.5.self_attn.{part}_proj"),
        };
        assert_eq!(q.get(&name).bits, 8, "{name}");
    }
    assert_eq!(q.get("language_model.model.embed_tokens").bits, 8);
    assert_eq!(q.get("language_model.lm_head").bits, 6);
    // The experts take the default.
    let experts = q.get(&format!("{lm}.3.mlp.switch_mlp.up_proj"));
    assert_eq!(
        (experts.mode, experts.bits, experts.group_size),
        (QuantMode::Affine, 3, 64)
    );
}

#[test]
fn shaders_compile_for_every_code_width() {
    let gpu = Gpu::new().expect("Metal device");
    let config = config();
    ExpertKernels::new(&gpu, &config).expect("expert kernels with the affine 3-bit family");
    let kernels = AffineKernels::new(&gpu).unwrap();
    for bits in [4, 6, 8] {
        kernels
            .for_bits(bits)
            .unwrap_or_else(|e| panic!("{bits}-bit kernels: {e:#}"));
    }
    assert!(kernels.for_bits(3).is_err());
}
