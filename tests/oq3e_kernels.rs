//! The kernels of the oQ3e checkpoint (D-025) against MLX's own arithmetic: real tensors of the
//! checkpoint cut small (`tools/make_oq_fixtures.py` writes the fixtures and the expected results
//! with `mx.dequantize` followed by a float product). Affine 8-bit projections and embedding,
//! affine 6-bit unembedding, affine 3-bit experts (decode and the batched prefill).

use std::path::PathBuf;
use std::sync::Arc;

use inkling::config::Config;
use inkling::golden::{rel_rms, Golden};
use inkling::gpu::{Gpu, Weights};
use inkling::model::affine::{
    AffineKernels, Embedding, FusedPart, FusedProjections, Projection, Unembedding,
};
use inkling::model::blocks::CONV_STATE_ROWS;
use inkling::model::experts::{ConvTail, ExpertKernels, Experts, PrefillMoe, Router};
use inkling::weights::Checkpoint;

/// The kernels' own gate for single-matrix products (SPEC section 4, unit gate).
const UNIT_GATE: f64 = 0.005;

struct Fixture {
    gpu: Gpu,
    config: Config,
    checkpoint: Arc<Checkpoint>,
    expected: Golden,
}

fn fixture(name: &str) -> Fixture {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    let checkpoint = Arc::new(Checkpoint::open(&dir).unwrap());
    Fixture {
        gpu: Gpu::new().expect("Metal device"),
        config: Config::load(&dir).unwrap(),
        expected: Golden::open_tensors(&dir.join("expected.safetensors")).unwrap(),
        checkpoint,
    }
}

fn upload(gpu: &Gpu, data: &[f32]) -> inkling::gpu::Buffer {
    let buffer = gpu.alloc::<f32>(data.len()).unwrap();
    buffer.write(data).unwrap();
    buffer
}

const Q: &str = "language_model.model.layers.0.self_attn.q_proj";
const K: &str = "language_model.model.layers.0.self_attn.k_proj";
const O: &str = "language_model.model.layers.0.self_attn.o_proj";

#[test]
fn projections_8bit_match_mx_dequantize() {
    let f = fixture("oq3e_proj");
    let weights = Weights::new(&f.gpu, &f.checkpoint).unwrap();
    let kernels = AffineKernels::new(&f.gpu).unwrap();
    let project = |module: &str| {
        Projection::new(&kernels, &weights, &f.checkpoint, &f.config, module).unwrap()
    };
    let (q, k, o) = (project(Q), project(K), project(O));
    assert_eq!(
        (q.rows(), q.cols(), k.rows(), o.rows(), o.cols()),
        (61, 2304, 40, 64, 3072)
    );

    let x = f.expected.f32("x").unwrap();
    let xb = upload(&f.gpu, &x);
    let (yq, yk) = (
        f.gpu.alloc::<f32>(61).unwrap(),
        f.gpu.alloc::<f32>(40).unwrap(),
    );
    let xo = upload(&f.gpu, &f.expected.f32("x_o").unwrap());
    let yo = f.gpu.alloc::<f32>(64).unwrap();
    let mut pass = f.gpu.pass().unwrap();
    q.encode(&mut pass, xb.at(0), yq.at(0)).unwrap();
    k.encode(&mut pass, xb.at(0), yk.at(0)).unwrap();
    o.encode(&mut pass, xo.at(0), yo.at(0)).unwrap();
    pass.finish().unwrap();
    let errors = [
        (
            "q (61 rows, plain kernel)",
            rel_rms(&yq.read::<f32>(), &f.expected.f32("q_out").unwrap()),
        ),
        (
            "k (40 rows)",
            rel_rms(&yk.read::<f32>(), &f.expected.f32("k_out").unwrap()),
        ),
        (
            "o (64 rows x 3072, 16-values-per-lane kernel)",
            rel_rms(&yo.read::<f32>(), &f.expected.f32("o_out").unwrap()),
        ),
    ];
    for (label, error) in errors {
        println!("8-bit {label}: rel RMS {error:.3e}");
        assert!(error <= UNIT_GATE, "8-bit {label}: {error:.3e}");
    }

    // The fused dispatch (decode) and the prefill GEMM over the same two matrices.
    let fused = FusedProjections::new(
        &kernels,
        &weights,
        &[
            FusedPart {
                projection: &q,
                input_row: 0,
                output_offset: 0,
                conv: None,
            },
            FusedPart {
                projection: &k,
                input_row: 0,
                output_offset: 61,
                conv: None,
            },
        ],
    )
    .unwrap();
    let want_one: Vec<f32> = [
        f.expected.f32("q_out").unwrap(),
        f.expected.f32("k_out").unwrap(),
    ]
    .concat();
    let y = f.gpu.alloc::<f32>(101).unwrap();
    let mut pass = f.gpu.pass().unwrap();
    fused.encode(&mut pass, xb.at(0), y.at(0), None).unwrap();
    pass.finish().unwrap();
    let error = rel_rms(&y.read::<f32>(), &want_one);
    println!("8-bit fused decode: rel RMS {error:.3e}");
    assert!(error <= UNIT_GATE, "fused decode {error:.3e}");

    let tokens = 37;
    let xg = upload(&f.gpu, &f.expected.f32("x_gemm").unwrap());
    let yg = f.gpu.alloc::<f32>(tokens * 101).unwrap();
    let mut pass = f.gpu.pass().unwrap();
    fused
        .encode_gemm(&mut pass, xg.at(0), 2304, yg.at(0), 101, tokens)
        .unwrap();
    pass.finish().unwrap();
    let error = rel_rms(&yg.read::<f32>(), &f.expected.f32("gemm_out").unwrap());
    println!("8-bit prefill GEMM ({tokens} tokens): rel RMS {error:.3e}");
    assert!(error <= UNIT_GATE, "prefill GEMM {error:.3e}");
}

#[test]
fn embedding_8bit_and_unembedding_6bit_match_mx_dequantize() {
    let f = fixture("oq3e_proj");
    let weights = Weights::new(&f.gpu, &f.checkpoint).unwrap();
    let kernels = AffineKernels::new(&f.gpu).unwrap();

    let embedding = Embedding::new(&kernels, &weights, &f.checkpoint, &f.config).unwrap();
    let ids: Vec<i32> = f
        .expected
        .f32("token_ids")
        .unwrap()
        .iter()
        .map(|&v| v as i32)
        .collect();
    let tokens = f.gpu.alloc::<i32>(ids.len()).unwrap();
    tokens.write(&ids).unwrap();
    let out = f.gpu.alloc::<f32>(ids.len() * 2304).unwrap();
    let mut pass = f.gpu.pass().unwrap();
    embedding
        .encode_tokens(&mut pass, tokens.at(0), out.at(0), ids.len(), 2304)
        .unwrap();
    pass.finish().unwrap();
    let error = rel_rms(&out.read::<f32>(), &f.expected.f32("embed_out").unwrap());
    println!("8-bit embedding + norm: rel RMS {error:.3e}");
    assert!(error <= UNIT_GATE, "embedding {error:.3e}");

    let head = Unembedding::new(&f.gpu, &kernels, &weights, &f.checkpoint, &f.config).unwrap();
    assert_eq!(head.vocab(), 96);
    let h = upload(&f.gpu, &f.expected.f32("h").unwrap());
    let logits = f.gpu.alloc::<f32>(96).unwrap();
    let top = f.gpu.alloc::<i32>(1).unwrap();
    let mut pass = f.gpu.pass().unwrap();
    head.encode(&mut pass, h.at(0), logits.at(0)).unwrap();
    head.encode_argmax(&mut pass, logits.at(0), top.at(0))
        .unwrap();
    pass.finish().unwrap();
    let got = logits.read::<f32>();
    let error = rel_rms(&got, &f.expected.f32("logits").unwrap());
    println!("6-bit unembedding: rel RMS {error:.3e}");
    assert!(error <= UNIT_GATE, "unembedding {error:.3e}");
    let want_top = f.expected.f32("top").unwrap()[0] as i32;
    assert_eq!(top.read::<i32>()[0], want_top, "argmax");
}

struct ExpertSetup<'a> {
    f: &'a Fixture,
    kernels: ExpertKernels,
}

impl ExpertSetup<'_> {
    /// `ConvTail` buffers: the tail's output is not checked here (it is shared with the other
    /// expert families), the tail only has to be bound.
    fn run_decode(&self, weights: &Weights) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
        let (f, k) = (self.f, &self.kernels);
        let hidden = f.config.text.hidden_size;
        let router = Router::new(&f.gpu, k, weights, 0).unwrap();
        let experts = Experts::new(&f.gpu, k, weights, &f.config, 0).unwrap();
        let x = upload(&f.gpu, &f.expected.f32("x").unwrap());
        let indices = f.gpu.alloc::<i32>(k.top_k()).unwrap();
        let route_weights = f.gpu.alloc::<f32>(k.top_k()).unwrap();
        let out = f.gpu.alloc::<f32>(hidden).unwrap();
        let state = f.gpu.alloc::<f32>(CONV_STATE_ROWS * hidden).unwrap();
        let residual = f.gpu.alloc::<f32>(hidden).unwrap();
        let conv_out = f.gpu.alloc::<f32>(hidden).unwrap();
        let mut pass = f.gpu.pass().unwrap();
        let selection = router
            .encode(&mut pass, x.at(0), indices.at(0), route_weights.at(0))
            .unwrap();
        experts
            .encode(
                &mut pass,
                x.at(0),
                selection,
                out.at(0),
                ConvTail {
                    weight: weights
                        .tensor("language_model.model.layers.0.mlp_sconv.conv.weight")
                        .unwrap(),
                    state: state.at(0),
                    residual: residual.at(0),
                    out: conv_out.at(0),
                },
            )
            .unwrap();
        pass.finish().unwrap();
        (indices.read(), route_weights.read(), out.read())
    }
}

#[test]
fn affine3_experts_match_mx_dequantize() {
    let f = fixture("oq3e_experts");
    let weights = Weights::new(&f.gpu, &f.checkpoint).unwrap();
    let kernels = ExpertKernels::new(&f.gpu, &f.config).unwrap();
    let setup = ExpertSetup { f: &f, kernels };
    let hidden = f.config.text.hidden_size;

    // Decode: router (forced onto the eight experts of the file) and the experts.
    let (indices, route_weights, out) = setup.run_decode(&weights);
    let want_indices: Vec<i32> = f
        .expected
        .f32("indices")
        .unwrap()
        .iter()
        .map(|&v| v as i32)
        .collect();
    assert_eq!(indices, want_indices, "selected experts");
    let want_weights = f.expected.f32("weights").unwrap();
    let weight_error = route_weights
        .iter()
        .zip(&want_weights)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        weight_error < 1e-3,
        "route weights differ by {weight_error}"
    );
    let decode = rel_rms(&out, &f.expected.f32("out").unwrap());
    println!("affine 3-bit experts, decode: rel RMS {decode:.3e}");

    // Prefill: the grouped GEMMs on 45 tokens (two tiles per expert).
    let tokens = 45;
    let router = Router::new(&f.gpu, &setup.kernels, &weights, 0).unwrap();
    let experts = Experts::new(&f.gpu, &setup.kernels, &weights, &f.config, 0).unwrap();
    let moe = PrefillMoe::new(&f.gpu, &setup.kernels, tokens).unwrap();
    let x = upload(&f.gpu, &f.expected.f32("xp").unwrap());
    let batch_out = f.gpu.alloc::<f32>(tokens * hidden).unwrap();
    let mut pass = f.gpu.pass().unwrap();
    router
        .encode_tokens(&mut pass, x.at(0), tokens, &moe)
        .unwrap();
    experts
        .encode_tokens(&mut pass, tokens, &moe, batch_out.at(0))
        .unwrap();
    pass.finish().unwrap();
    let prefill = rel_rms(&batch_out.read::<f32>(), &f.expected.f32("outp").unwrap());
    println!("affine 3-bit experts, prefill GEMMs ({tokens} tokens): rel RMS {prefill:.3e}");

    // Eight chained BF16 roundings on each side: a one-ulp flip in an intermediate moves the
    // result by a few tenths of a percent, so the gate is twice the unit gate for decode and
    // four times for the half-precision prefill tiles (accepted on end-to-end evidence, D-012).
    assert!(decode <= 2.0 * UNIT_GATE, "decode {decode:.3e}");
    assert!(prefill <= 4.0 * UNIT_GATE, "prefill {prefill:.3e}");
}
