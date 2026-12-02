//! Batched prefill kernels against the single-token kernels they extend: the quantised GEMM,
//! the convolutions over a chunk, the token-grid variants of the small blocks, the expert
//! grouping. One test per family; each compares a chunk with the same tokens run one by one.

use std::sync::Arc;

use inkling::config::Config;
use inkling::golden::rel_rms;
use inkling::gpu::{Buffer, Gpu, Weights};
use inkling::model::affine::{AffineKernels, FusedPart, FusedProjections, Projection};
use inkling::weights::Checkpoint;

const LAYER_PREFIX: &str = "language_model.model.layers";
const GEMM_GATE: f64 = 2e-3;

/// Arbitrary BF16-valued test data.
fn pattern(n: usize, seed: usize, amplitude: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (((i + seed * 7919) * 2654435761usize) % 1009) as f32 / 504.5 - 1.0;
            f32::from_bits(((x * amplitude).to_bits() + 0x8000) & 0xFFFF_0000)
        })
        .collect()
}

fn upload(gpu: &Gpu, data: &[f32]) -> Buffer {
    let buffer = gpu.alloc::<f32>(data.len()).unwrap();
    buffer.write(data).unwrap();
    buffer
}

struct Setup {
    gpu: Gpu,
    checkpoint: Arc<Checkpoint>,
    config: Config,
    weights: Weights,
    kernels: Arc<AffineKernels>,
}

fn setup() -> Setup {
    let gpu = Gpu::new().expect("Metal device");
    let checkpoint = Arc::new(Checkpoint::open(&inkling::default_model_dir()).unwrap());
    let config = Config::load(&inkling::default_model_dir()).unwrap();
    let weights = Weights::new(&gpu, &checkpoint).unwrap();
    let kernels = AffineKernels::new(&gpu).unwrap();
    Setup {
        gpu,
        checkpoint,
        config,
        weights,
        kernels,
    }
}

/// The GEMM of the attention projections (q, k, v, r, gate, sink over three input rows) and
/// of o_proj against the matrix-vector kernels, token by token.
#[test]
fn affine_gemm_matches_matvec() {
    if inkling::skip_without_checkpoint("affine_gemm_matches_matvec") {
        return;
    }
    let s = setup();
    let hidden = s.config.text.hidden_size;
    let tokens = 100usize;
    let proj = |layer: usize, name: &str| {
        Projection::new(
            &s.kernels,
            &s.weights,
            &s.checkpoint,
            &s.config,
            &format!("{LAYER_PREFIX}.{layer}.self_attn.{name}"),
        )
        .unwrap()
    };
    let mut worst = 0.0f64;
    for layer in [0usize, 5, 7, 23] {
        let (q, k, v) = (
            proj(layer, "q_proj"),
            proj(layer, "k_proj"),
            proj(layer, "v_proj"),
        );
        let (r, gate, sink) = (
            proj(layer, "r_proj"),
            proj(layer, "gate_proj"),
            proj(layer, "sink_proj"),
        );
        let o = proj(layer, "o_proj");
        let layout = [
            (&q, 0, 0),
            (&k, 1, 3072),
            (&v, 2, 4096),
            (&r, 0, 5120),
            (&gate, 1, 5504),
            (&sink, 2, 8576),
        ];
        let parts: Vec<FusedPart> = layout
            .iter()
            .map(|&(projection, input_row, output_offset)| FusedPart {
                projection,
                input_row,
                output_offset,
                conv: None,
            })
            .collect();
        let fused = FusedProjections::new(&s.kernels, &s.weights, &parts).unwrap();
        let out_stride = 8600;
        let x = upload(&s.gpu, &pattern(tokens * 3 * hidden, layer, 2.0));
        let y = s.gpu.alloc::<f32>(tokens * out_stride).unwrap();
        let expected = s.gpu.alloc::<f32>(tokens * out_stride).unwrap();
        let mut pass = s.gpu.pass().unwrap();
        fused
            .encode_gemm(&mut pass, x.at(0), 3 * hidden, y.at(0), out_stride, tokens)
            .unwrap();
        for t in 0..tokens {
            fused
                .encode(
                    &mut pass,
                    x.at(t * 3 * hidden * 4),
                    expected.at(t * out_stride * 4),
                    None,
                )
                .unwrap();
        }
        pass.finish().unwrap();
        let (got, want) = (y.read::<f32>(), expected.read::<f32>());
        for (name, _, offset) in layout.iter().map(|(p, r, o)| (p.rows(), *r, *o)) {
            let mut g = Vec::new();
            let mut w = Vec::new();
            for t in 0..tokens {
                g.extend_from_slice(&got[t * out_stride + offset..t * out_stride + offset + name]);
                w.extend_from_slice(&want[t * out_stride + offset..t * out_stride + offset + name]);
            }
            let error = rel_rms(&g, &w);
            worst = worst.max(error);
            assert!(
                error < GEMM_GATE,
                "layer {layer} segment at {offset}: {error:.3e}"
            );
        }

        // o_proj as a one-part GEMM.
        let o_part = [FusedPart {
            projection: &o,
            input_row: 0,
            output_offset: 0,
            conv: None,
        }];
        let o_fused = FusedProjections::new(&s.kernels, &s.weights, &o_part).unwrap();
        let x = upload(&s.gpu, &pattern(tokens * 3072, layer + 1, 1.0));
        let y = s.gpu.alloc::<f32>(tokens * hidden).unwrap();
        let expected = s.gpu.alloc::<f32>(tokens * hidden).unwrap();
        let mut pass = s.gpu.pass().unwrap();
        o_fused
            .encode_gemm(&mut pass, x.at(0), 3072, y.at(0), hidden, tokens)
            .unwrap();
        for t in 0..tokens {
            o.encode(&mut pass, x.at(t * 3072 * 4), expected.at(t * hidden * 4))
                .unwrap();
        }
        pass.finish().unwrap();
        let error = rel_rms(&y.read::<f32>(), &expected.read::<f32>());
        worst = worst.max(error);
        assert!(error < GEMM_GATE, "layer {layer} o_proj: {error:.3e}");
    }
    println!("gemm: worst relative RMS against the matrix-vector kernels {worst:.3e}");
}

/// Speed of the GEMM at a chunk of 512 tokens (no accuracy check, see the test above).
#[test]
fn affine_gemm_speed() {
    if inkling::skip_without_checkpoint("affine_gemm_speed") {
        return;
    }
    let s = setup();
    let hidden = s.config.text.hidden_size;
    let proj = |layer: usize, name: &str| {
        Projection::new(
            &s.kernels,
            &s.weights,
            &s.checkpoint,
            &s.config,
            &format!("{LAYER_PREFIX}.{layer}.self_attn.{name}"),
        )
        .unwrap()
    };
    // q, k, v, r, gate, sink of a global layer.
    let layer = 5;
    let (q, k, v) = (
        proj(layer, "q_proj"),
        proj(layer, "k_proj"),
        proj(layer, "v_proj"),
    );
    let (r, gate, sink) = (
        proj(layer, "r_proj"),
        proj(layer, "gate_proj"),
        proj(layer, "sink_proj"),
    );
    let layout = [
        (&q, 0, 0),
        (&k, 1, 3072),
        (&v, 2, 4096),
        (&r, 0, 5120),
        (&gate, 1, 5504),
        (&sink, 2, 8576),
    ];
    let parts: Vec<FusedPart> = layout
        .iter()
        .map(|&(projection, input_row, output_offset)| FusedPart {
            projection,
            input_row,
            output_offset,
            conv: None,
        })
        .collect();
    let fused = FusedProjections::new(&s.kernels, &s.weights, &parts).unwrap();
    let tokens = 512;
    let x = upload(&s.gpu, &pattern(tokens * 3 * hidden, 1, 2.0));
    let y = s.gpu.alloc::<f32>(tokens * 8600).unwrap();
    let best = (0..5)
        .map(|_| {
            let mut pass = s.gpu.pass().unwrap();
            fused
                .encode_gemm(&mut pass, x.at(0), 3 * hidden, y.at(0), 8600, tokens)
                .unwrap();
            pass.finish().unwrap().gpu.as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min);
    let macs = tokens as f64 * (3072.0 + 1024.0 + 1024.0 + 384.0 + 3072.0 + 24.0) * hidden as f64;
    println!(
        "gemm 512 tokens, six projections: {:.0} us, {:.2} TMAC/s",
        best * 1e6,
        macs / best / 1e12
    );
}

/// The grouped expert GEMMs against the single-token expert kernels on the real MoE inputs of
/// the goldens (the recorded steps of the three prompts form a chunk of tokens per visit),
/// plus the speed of a 512-token chunk.
#[test]
fn grouped_experts_match_single_token_experts() {
    if inkling::skip_without_checkpoint("grouped_experts_match_single_token_experts") {
        return;
    }
    use inkling::golden::{visit_key, Golden};
    use inkling::model::blocks::{BlockKernels, ShortConv, CONV_STATE_ROWS};
    use inkling::model::experts::{ConvTail, ExpertKernels, Experts, PrefillMoe, Router};

    let s = setup();
    let hidden = s.config.text.hidden_size;
    let kernels = ExpertKernels::new(&s.gpu, &s.config).unwrap();
    let top_k = kernels.top_k();
    let block_kernels = BlockKernels::new(&s.gpu, &s.config).unwrap();
    let layers = s.config.text.layer_indices();
    let goldens: Vec<Golden> = ["fridge", "merge", "riddle"]
        .iter()
        .map(|n| Golden::open(&inkling::golden_dir().join(format!("{n}.safetensors"))).unwrap())
        .collect();
    let cases: Vec<(usize, usize)> = goldens
        .iter()
        .enumerate()
        .flat_map(|(g, golden)| golden.meta().recorded_steps.iter().map(move |&st| (g, st)))
        .collect();
    let tokens = cases.len();
    let moe = PrefillMoe::new(&s.gpu, &kernels, 1024).unwrap();
    println!(
        "prefill moe scratch for 1024 tokens: {} MB",
        moe.bytes() >> 20
    );

    let (mut worst_nvfp4, mut worst_mxfp8) = (0.0f64, 0.0f64);
    let mut routing_mismatch = 0usize;
    for (visit, &layer) in layers.iter().enumerate() {
        if ![0usize, 5, 8, 14, 19, 20, 23].contains(&layer) {
            continue;
        }
        let mut x = Vec::new();
        for &(g, step) in &cases {
            x.extend(goldens[g].f32(&visit_key(step, visit, "mlp_in")).unwrap());
        }
        let x_buffer = upload(&s.gpu, &x);
        let router = Router::new(&s.gpu, &kernels, &s.weights, layer).unwrap();
        let experts = Experts::new(&s.gpu, &kernels, &s.weights, &s.config, layer).unwrap();
        let conv = ShortConv::new(
            &block_kernels,
            &s.weights,
            &format!("{LAYER_PREFIX}.{layer}.mlp_sconv.conv.weight"),
            hidden,
        )
        .unwrap();
        let state = s.gpu.alloc::<f32>(CONV_STATE_ROWS * hidden).unwrap();
        let residual = s.gpu.alloc::<f32>(hidden).unwrap();
        let conv_out = s.gpu.alloc::<f32>(hidden).unwrap();
        let single_out = s.gpu.alloc::<f32>(tokens * hidden).unwrap();
        let single_indices = s.gpu.alloc::<i32>(tokens * top_k).unwrap();
        let single_weights = s.gpu.alloc::<f32>(tokens * top_k).unwrap();
        let batch_out = s.gpu.alloc::<f32>(tokens * hidden).unwrap();

        let mut pass = s.gpu.pass().unwrap();
        for t in 0..tokens {
            let selection = router
                .encode(
                    &mut pass,
                    x_buffer.at(t * hidden * 4),
                    single_indices.at(t * top_k * 4),
                    single_weights.at(t * top_k * 4),
                )
                .unwrap();
            experts
                .encode(
                    &mut pass,
                    x_buffer.at(t * hidden * 4),
                    selection,
                    single_out.at(t * hidden * 4),
                    ConvTail {
                        weight: conv.weight(),
                        state: state.at(0),
                        residual: residual.at(0),
                        out: conv_out.at(0),
                    },
                )
                .unwrap();
        }
        pass.finish().unwrap();
        let mut pass = s.gpu.pass().unwrap();
        router
            .encode_tokens(&mut pass, x_buffer.at(0), tokens, &moe)
            .unwrap();
        experts
            .encode_tokens(&mut pass, tokens, &moe, batch_out.at(0))
            .unwrap();
        pass.finish().unwrap();

        let batch_indices = moe.indices().read::<i32>();
        let single = single_indices.read::<i32>();
        routing_mismatch += batch_indices[..tokens * top_k]
            .iter()
            .zip(&single)
            .filter(|(a, b)| a != b)
            .count();
        let error = rel_rms(&batch_out.read::<f32>(), &single_out.read::<f32>());
        let nan = |b: &Buffer| b.read::<f32>().iter().filter(|v| !v.is_finite()).count();
        println!(
            "non-finite: batch {} single {}",
            nan(&batch_out),
            nan(&single_out)
        );
        println!(
            "layer {layer} ({}): grouped experts against single-token experts: relative RMS {error:.3e}",
            if (20..24).contains(&layer) { "mxfp8" } else { "nvfp4" }
        );
        if (20..24).contains(&layer) {
            worst_mxfp8 = worst_mxfp8.max(error);
        } else {
            worst_nvfp4 = worst_nvfp4.max(error);
        }
    }
    assert_eq!(
        routing_mismatch, 0,
        "routing differs from the single-token router"
    );
    assert!(
        worst_nvfp4 < 5e-3 && worst_mxfp8 < 5e-3,
        "{worst_nvfp4:.3e} {worst_mxfp8:.3e}"
    );

    // A chunk large enough to need many tiles (the tile list must cover every entry): 700
    // arbitrary tokens against the single-token kernels, on one NVFP4 and one MXFP8 layer.
    for layer in [8usize, 21] {
        let n = 700usize;
        let x = upload(&s.gpu, &pattern(n * hidden, layer + 40, 1.0));
        let router = Router::new(&s.gpu, &kernels, &s.weights, layer).unwrap();
        let experts = Experts::new(&s.gpu, &kernels, &s.weights, &s.config, layer).unwrap();
        let conv = ShortConv::new(
            &block_kernels,
            &s.weights,
            &format!("{LAYER_PREFIX}.{layer}.mlp_sconv.conv.weight"),
            hidden,
        )
        .unwrap();
        let state = s.gpu.alloc::<f32>(CONV_STATE_ROWS * hidden).unwrap();
        let residual = s.gpu.alloc::<f32>(hidden).unwrap();
        let conv_out = s.gpu.alloc::<f32>(hidden).unwrap();
        let single_out = s.gpu.alloc::<f32>(n * hidden).unwrap();
        let single_indices = s.gpu.alloc::<i32>(n * top_k).unwrap();
        let single_weights = s.gpu.alloc::<f32>(n * top_k).unwrap();
        let batch_out = s.gpu.alloc::<f32>(n * hidden).unwrap();
        let mut pass = s.gpu.pass().unwrap();
        for t in 0..n {
            let selection = router
                .encode(
                    &mut pass,
                    x.at(t * hidden * 4),
                    single_indices.at(t * top_k * 4),
                    single_weights.at(t * top_k * 4),
                )
                .unwrap();
            experts
                .encode(
                    &mut pass,
                    x.at(t * hidden * 4),
                    selection,
                    single_out.at(t * hidden * 4),
                    ConvTail {
                        weight: conv.weight(),
                        state: state.at(0),
                        residual: residual.at(0),
                        out: conv_out.at(0),
                    },
                )
                .unwrap();
        }
        pass.finish().unwrap();
        let mut pass = s.gpu.pass().unwrap();
        router.encode_tokens(&mut pass, x.at(0), n, &moe).unwrap();
        experts
            .encode_tokens(&mut pass, n, &moe, batch_out.at(0))
            .unwrap();
        pass.finish().unwrap();
        let error = rel_rms(&batch_out.read::<f32>(), &single_out.read::<f32>());
        println!("layer {layer}, {n} tokens: grouped experts against single-token experts: relative RMS {error:.3e}");
        assert!(error < 5e-3, "layer {layer}, {n} tokens: {error:.3e}");
    }

    // Speed: 512 tokens of arbitrary input routed by the real router.
    for layer in [8usize, 20] {
        let tokens = 512;
        let x = upload(&s.gpu, &pattern(tokens * hidden, layer, 1.0));
        let router = Router::new(&s.gpu, &kernels, &s.weights, layer).unwrap();
        let experts = Experts::new(&s.gpu, &kernels, &s.weights, &s.config, layer).unwrap();
        let out = s.gpu.alloc::<f32>(tokens * hidden).unwrap();
        let best = (0..5)
            .map(|_| {
                let mut pass = s.gpu.pass().unwrap();
                router
                    .encode_tokens(&mut pass, x.at(0), tokens, &moe)
                    .unwrap();
                experts
                    .encode_tokens(&mut pass, tokens, &moe, out.at(0))
                    .unwrap();
                pass.finish().unwrap().gpu.as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min);
        let macs = tokens as f64 * 8.0 * 3.0 * 2304.0 * 1152.0;
        println!(
            "moe layer {layer}, 512 tokens: {:.0} us, {:.2} TMAC/s",
            best * 1e6,
            macs / best / 1e12
        );
        inkling::gpu::set_profiling(true);
        let _ = inkling::gpu::take_profile();
        for _ in 0..3 {
            let mut pass = s.gpu.pass().unwrap();
            router
                .encode_tokens(&mut pass, x.at(0), tokens, &moe)
                .unwrap();
            experts
                .encode_tokens(&mut pass, tokens, &moe, out.at(0))
                .unwrap();
            pass.finish().unwrap();
        }
        inkling::gpu::set_profiling(false);
        for (name, (count, seconds)) in inkling::gpu::take_profile() {
            println!("    {name}: {:.0} us", seconds / count as f64 * 1e6);
        }
    }
}

/// The batched message controllers (pair norms, down GEMM, gate GEMM) against the single-token
/// kernels, for the three attention sites and the MLP site of core layers.
#[test]
fn batched_controllers_match_single_token_controllers() {
    if inkling::skip_without_checkpoint("batched_controllers_match_single_token_controllers") {
        return;
    }
    use inkling::model::blocks::{
        BlockKernels, ControllerSite, ControllerSpec, ControllerStrides, Controllers,
    };
    let s = setup();
    let hidden = s.config.text.hidden_size;
    let kernels = BlockKernels::new(&s.gpu, &s.config).unwrap();
    let tokens = 70usize;
    let sites = [ControllerSite::Attn, ControllerSite::K, ControllerSite::V];
    let mut worst = 0.0f64;
    for layer in [6usize, 11, 17] {
        let specs: Vec<ControllerSpec> = sites
            .iter()
            .enumerate()
            .map(|(i, &site)| ControllerSpec {
                site,
                x_row: i,
                message_row: i,
                out_row: i,
            })
            .collect();
        let controllers = Controllers::new(&kernels, &s.weights, layer, &specs).unwrap();
        let x = upload(&s.gpu, &pattern(tokens * 3 * hidden, layer, 4.0));
        let message = upload(&s.gpu, &pattern(tokens * 3 * hidden, layer + 9, 1.0));
        let batch = s.gpu.alloc::<f32>(tokens * 3 * hidden).unwrap();
        let single = s.gpu.alloc::<f32>(tokens * 3 * hidden).unwrap();
        let pair = s.gpu.alloc::<u16>(tokens * 3 * 2 * hidden).unwrap();
        let hidden_buffer = s.gpu.alloc::<f32>(tokens * 3 * 64).unwrap();
        let mut pass = s.gpu.pass().unwrap();
        controllers
            .encode_tokens(
                &mut pass,
                x.at(0),
                message.at(0),
                pair.at(0),
                hidden_buffer.at(0),
                batch.at(0),
                tokens,
                ControllerStrides {
                    x: 3 * hidden,
                    message: 3 * hidden,
                    out: 3 * hidden,
                },
            )
            .unwrap();
        for t in 0..tokens {
            controllers
                .encode(
                    &mut pass,
                    x.at(t * 3 * hidden * 4),
                    message.at(t * 3 * hidden * 4),
                    single.at(t * 3 * hidden * 4),
                )
                .unwrap();
        }
        pass.finish().unwrap();
        let error = rel_rms(&batch.read::<f32>(), &single.read::<f32>());
        worst = worst.max(error);
        assert!(error < 1e-3, "layer {layer}: {error:.3e}");
    }
    println!("controllers: worst relative RMS against the single-token kernels {worst:.3e}");
}

/// The tiled prefill attention against the scalar kernel (the decode kernel's operation
/// order): a sliding layer past its window with an offset into the cache, and a global layer.
#[test]
fn tiled_attention_matches_the_scalar_kernel() {
    if inkling::skip_without_checkpoint("tiled_attention_matches_the_scalar_kernel") {
        return;
    }
    use inkling::model::attention::{
        AttentionCore, PrefillAttention, PrefillInputs, PrefillOutputs,
    };
    let s = setup();
    let core = AttentionCore::new(&s.gpu, &s.weights, &s.config).unwrap();
    let proj_stride = 3072 + 1024 + 1024 + 384 + 3072 + 24;
    let (q_at, k_at, v_at, r_at, gate_at, sink_at) = (0, 3072, 4096, 5120, 5504, 8576);
    let mut worst = 0.0f64;
    // (layer, tokens, first cache row, position of the first token)
    for (layer, tokens, append_row, position) in [
        (0usize, 1300usize, 100u32, 100u32),
        (5, 300, 700, 700),
        (1, 90, 0, 0),
    ] {
        let rows = append_row as usize + tokens;
        let proj = upload(&s.gpu, &pattern(tokens * proj_stride, layer, 1.0));
        let k = upload(&s.gpu, &pattern(tokens * 1024, layer + 1, 1.0));
        let v = upload(&s.gpu, &pattern(tokens * 1024, layer + 2, 1.0));
        let caches: Vec<(Buffer, Buffer)> = (0..2)
            .map(|_| {
                (
                    s.gpu.alloc::<u16>(rows * 1024).unwrap(),
                    s.gpu.alloc::<u16>(rows * 1024).unwrap(),
                )
            })
            .collect();
        let heads_q = s.gpu.alloc::<u16>((tokens + 16) * 3072).unwrap();
        let heads_r = s.gpu.alloc::<f32>(tokens * 384).unwrap();
        let rel_mask = s.gpu.alloc::<u16>(tokens * 24 * 1024).unwrap();
        let attended = s.gpu.alloc::<f32>(tokens * 3072).unwrap();
        let outs: Vec<Buffer> = (0..2)
            .map(|_| s.gpu.alloc::<f32>(tokens * 3072).unwrap())
            .collect();
        let at = |offset: usize| proj.at(offset * 4);
        let mut pass = s.gpu.pass().unwrap();
        for (i, kind) in [PrefillAttention::Scalar, PrefillAttention::Tiled]
            .into_iter()
            .enumerate()
        {
            core.encode_tokens(
                &mut pass,
                kind,
                layer,
                position,
                append_row,
                tokens,
                PrefillInputs {
                    q: at(q_at),
                    r: at(r_at),
                    sinks: at(sink_at),
                    gate: at(gate_at),
                    proj_stride,
                    k: k.at(0),
                    v: v.at(0),
                    kv_stride: 1024,
                },
                caches[i].0.at(0),
                caches[i].1.at(0),
                PrefillOutputs {
                    heads_q: heads_q.at(0),
                    heads_r: heads_r.at(0),
                    rel_mask: rel_mask.at(0),
                    attended: attended.at(0),
                    gated: outs[i].at(0),
                },
            )
            .unwrap();
        }
        pass.finish().unwrap();
        let _ = (k_at, v_at);
        let (scalar, tiled) = (outs[0].read::<f32>(), outs[1].read::<f32>());
        let error = rel_rms(&tiled, &scalar);
        let worst_token = (0..tokens)
            .map(|t| {
                rel_rms(
                    &tiled[t * 3072..(t + 1) * 3072],
                    &scalar[t * 3072..(t + 1) * 3072],
                )
            })
            .fold(0.0, f64::max);
        println!("layer {layer}, {tokens} tokens from row {append_row}: tiled against scalar: relative RMS {error:.3e}, worst token {worst_token:.3e}");
        assert_eq!(
            caches[0].0.read::<u16>(),
            caches[1].0.read::<u16>(),
            "K caches differ"
        );
        worst = worst.max(error);
        assert!(
            error < 3e-3 && worst_token < 2e-2,
            "layer {layer}: {error:.3e} {worst_token:.3e}"
        );
    }
    println!("tiled attention: worst relative RMS {worst:.3e}");
}
