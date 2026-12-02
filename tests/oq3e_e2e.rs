//! End to end on the real oQ3e checkpoint (D-025). Ignored by default: it needs the 12.8 GB
//! checkpoint (its directory in `INKLING_OQ3E_DIR`) and the GPU for
//! about a minute. Run with `cargo test --release --test oq3e_e2e -- --ignored --nocapture`.

use std::path::PathBuf;
use std::process::Command;

use inkling::layout::{f32_to_bf16_bits, Format};
use inkling::weights::{Checkpoint, Dtype};

fn oq_dir() -> PathBuf {
    PathBuf::from(
        std::env::var_os("INKLING_OQ3E_DIR")
            .expect("set INKLING_OQ3E_DIR to the oQ3e checkpoint directory"),
    )
}

fn inkling(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_inkling"))
        .args(args)
        .arg("--model")
        .arg(oq_dir())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "inkling {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[test]
#[ignore = "needs the oQ3e checkpoint"]
fn names_shapes_and_conversions_of_the_checkpoint() {
    let checkpoint = Checkpoint::open(&oq_dir()).unwrap();
    assert_eq!(checkpoint.format(), Format::Oq);
    let lm = "language_model.model.layers";
    // The merged matrices are views of the stored ones: same bytes, row ranges.
    let in_proj = checkpoint
        .get("model.layers.0.attn.in_proj.weight")
        .unwrap();
    let q = checkpoint
        .get(&format!("{lm}.0.self_attn.q_proj.weight"))
        .unwrap();
    let sink = checkpoint
        .get(&format!("{lm}.0.self_attn.sink_proj.weight"))
        .unwrap();
    assert_eq!(
        (q.shape.clone(), q.offset),
        (vec![3072, 576], in_proj.offset)
    );
    assert_eq!(sink.offset + sink.nbytes, in_proj.offset + in_proj.nbytes);
    let wp = checkpoint
        .get(&format!("{lm}.5.self_attn.k_sconv.weight_proj.scales"))
        .unwrap();
    assert_eq!((wp.shape.clone(), wp.dtype), (vec![32, 36], Dtype::Bf16));
    // Converted tensors: the router matrix is BF16 now, equal to the rounded F32 original.
    let router = checkpoint
        .bf16_as_f32(&format!("{lm}.3.mlp.gate_weight"))
        .unwrap();
    let original = checkpoint
        .f32_vec("model.layers.3.mlp.router_weight")
        .unwrap();
    assert_eq!(router.len(), original.len());
    for (b, o) in router.iter().zip(&original).take(10_000) {
        assert_eq!(b.to_bits() >> 16, u32::from(f32_to_bf16_bits(*o)));
    }
    assert_eq!(
        checkpoint
            .get(&format!("{lm}.7.controllers.mlp.down_weight"))
            .unwrap()
            .shape,
        [64, 4608]
    );
    assert_eq!(
        checkpoint
            .get("language_model.model.message_queries")
            .unwrap()
            .shape,
        [12, 4, 2304]
    );
    // The unused draft model is not part of the checkpoint.
    assert!(checkpoint.names().all(|n| !n.starts_with("mtp.")));
}

#[test]
#[ignore = "needs the oQ3e checkpoint and the GPU"]
fn generates_a_coherent_answer_and_is_deterministic() {
    let text = inkling(&[
        "generate",
        "--prompt",
        "Explain how tides work in three sentences.",
        "--max-tokens",
        "400",
        "--show-reasoning",
    ]);
    let lower = text.to_lowercase();
    assert!(
        lower.contains("moon") && lower.contains("gravit"),
        "incoherent answer: {text}"
    );

    let hash = |text: &str| {
        text.lines()
            .find(|l| l.contains("logits hash"))
            .unwrap_or_default()
            .to_string()
    };
    let a = hash(&inkling(&["bench", "--prompt-tokens", "512", "--check"]));
    let b = hash(&inkling(&["bench", "--prompt-tokens", "512", "--check"]));
    assert!(a.contains("logits hash") && a == b, "{a} / {b}");
}
