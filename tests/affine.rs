//! T201: affine projections, embedding and unembedding against the golden tensors.
//!
//! One test function covers every block so the checkpoint is bound (and the two misaligned
//! shards copied) once. Failures are collected and asserted after all summaries printed.

use std::sync::Arc;

use inkling::config::Config;
use inkling::golden::{max_abs_diff, rel_rms, visit_key, Golden};
use inkling::gpu::{Buffer, Gpu, Weights};
use inkling::model::affine::{
    AffineKernels, ConvEpilogue, Embedding, FusedPart, FusedProjections, KvConvIo, KvKind,
    Projection, Unembedding,
};
use inkling::model::blocks::{BlockKernels, Precision, ShortConv, CONV_STATE_ROWS};
use inkling::weights::Checkpoint;

const NAMES: [&str; 3] = ["fridge", "merge", "riddle"];
const VISITS: usize = 48;
const UNIT_GATE: f64 = 0.005;
const LOGIT_GATE: f64 = 0.05;
const KINDS: [&str; 6] = ["q", "k", "v", "r", "gate", "o"];
const LAYER_PREFIX: &str = "language_model.model.layers";

struct Suite<'w> {
    gpu: &'w Gpu,
    layers: Vec<usize>,
    /// `projections[kind][layer]`, then the sink projections.
    projections: Vec<Vec<Projection<'w>>>,
    sinks: Vec<Projection<'w>>,
    failures: Vec<String>,
}

fn open_base(name: &str) -> Golden {
    Golden::open(&inkling::golden_dir().join(format!("{name}.safetensors"))).unwrap()
}

fn open_trace(name: &str) -> Golden {
    Golden::open_tensors(&inkling::golden_dir().join(format!("{name}.trace.safetensors"))).unwrap()
}

/// Smallest GPU time in microseconds of five runs of one pass filled by `$body` (which sees
/// the pass as `$pass`).
macro_rules! best_gpu_us {
    ($gpu:expr, |$pass:ident| $body:block) => {
        (0..5)
            .map(|_| {
                let mut $pass = $gpu.pass().unwrap();
                $body
                $pass.finish().unwrap().gpu.as_secs_f64() * 1e6
            })
            .fold(f64::INFINITY, f64::min)
    };
}

impl Suite<'_> {
    fn check(&mut self, label: &str, error: f64, gate: f64) {
        if error.is_nan() || error > gate {
            self.failures.push(format!(
                "{label}: error {error:.3e} exceeds gate {gate:.3e}"
            ));
        }
    }

    /// Trace steps: the steps of the base golden that the trace also recorded.
    fn trace_steps(name: &str, trace: &Golden) -> Vec<usize> {
        open_base(name)
            .meta()
            .recorded_steps
            .iter()
            .copied()
            .filter(|&s| trace.has(&visit_key(s, 0, "proj_q.x")))
            .collect()
    }

    fn projections_against_trace(&mut self) {
        let gpu = self.gpu;
        let width = |p: &Projection| (p.cols(), p.rows());
        let (x_buffers, y_buffers): (Vec<Buffer>, Vec<Buffer>) = self.projections[0..6]
            .iter()
            .map(|per_layer| {
                let (cols, rows) = width(&per_layer[0]);
                (
                    gpu.alloc::<f32>(cols).unwrap(),
                    gpu.alloc::<f32>(rows).unwrap(),
                )
            })
            .unzip();
        let mut worst = [0.0f64; 6];
        let mut cases = 0usize;
        for name in NAMES {
            let trace = open_trace(name);
            for step in Self::trace_steps(name, &trace) {
                for (visit, &layer) in self.layers.clone().iter().enumerate() {
                    for (k, kind) in KINDS.iter().enumerate() {
                        let x = trace
                            .f32(&visit_key(step, visit, &format!("proj_{kind}.x")))
                            .unwrap();
                        x_buffers[k].write(&x).unwrap();
                    }
                    let mut pass = gpu.pass().unwrap();
                    for k in 0..6 {
                        self.projections[k][layer]
                            .encode(&mut pass, x_buffers[k].at(0), y_buffers[k].at(0))
                            .unwrap();
                    }
                    pass.finish().unwrap();
                    for (k, kind) in KINDS.iter().enumerate() {
                        let want = trace
                            .f32(&visit_key(step, visit, &format!("proj_{kind}.out")))
                            .unwrap();
                        let got = y_buffers[k].read::<f32>();
                        let error = rel_rms(&got, &want);
                        worst[k] = worst[k].max(error);
                        self.check(
                            &format!("proj_{kind} {name} s{step} v{visit}"),
                            error,
                            UNIT_GATE,
                        );
                    }
                    cases += 1;
                }
            }
        }
        for (k, kind) in KINDS.iter().enumerate() {
            let p = &self.projections[k][0];
            let us = best_gpu_us!(gpu, |pass| {
                for &layer in &self.layers {
                    self.projections[k][layer]
                        .encode(&mut pass, x_buffers[k].at(0), y_buffers[k].at(0))
                        .unwrap();
                }
            }) / VISITS as f64;
            println!(
                "SUMMARY proj_{kind} [{}x{}]: worst rel RMS {:.3e} over {cases} visits, {us:.1} us/call (48-chain)",
                p.rows(),
                p.cols(),
                worst[k]
            );
        }
    }

    fn sink_against_mask(&mut self) {
        let gpu = self.gpu;
        let x_buffer = gpu.alloc::<f32>(2304).unwrap();
        let y_buffer = gpu.alloc::<f32>(24).unwrap();
        let (mut worst, mut cases) = (0.0f64, 0usize);
        for name in NAMES {
            let base = open_base(name);
            let trace = open_trace(name);
            for step in Self::trace_steps(name, &trace) {
                for (visit, &layer) in self.layers.clone().iter().enumerate() {
                    x_buffer
                        .write(&base.f32(&visit_key(step, visit, "attn_q_in")).unwrap())
                        .unwrap();
                    let mut pass = gpu.pass().unwrap();
                    self.sinks[layer]
                        .encode(&mut pass, x_buffer.at(0), y_buffer.at(0))
                        .unwrap();
                    pass.finish().unwrap();
                    let key = visit_key(step, visit, "sdpa.mask");
                    let mask = trace.f32(&key).unwrap();
                    let shape = trace.shape(&key).unwrap();
                    let columns = shape[3];
                    assert_eq!(shape[1], 24, "{key}");
                    let want: Vec<f32> = (0..24).map(|h| mask[h * columns + columns - 1]).collect();
                    let error = rel_rms(&y_buffer.read::<f32>(), &want);
                    worst = worst.max(error);
                    self.check(&format!("sink {name} s{step} v{visit}"), error, UNIT_GATE);
                    cases += 1;
                }
            }
        }
        let us = best_gpu_us!(gpu, |pass| {
            for &layer in &self.layers {
                self.sinks[layer]
                    .encode(&mut pass, x_buffer.at(0), y_buffer.at(0))
                    .unwrap();
            }
        }) / VISITS as f64;
        println!("SUMMARY sink_proj [24x2304]: worst rel RMS {worst:.3e} over {cases} visits, {us:.1} us/call (48-chain)");
    }
}

fn embedding_block(suite: &mut Suite, embedding: &Embedding) {
    let gpu = suite.gpu;
    let token = gpu.alloc::<i32>(1).unwrap();
    let out = gpu.alloc::<f32>(2304).unwrap();
    let (mut worst, mut cases, mut inexact, mut elements) = (0.0f64, 0usize, 0usize, 0usize);
    for name in NAMES {
        let base = open_base(name);
        let tokens = base.i32("tokens").unwrap();
        for &step in &base.meta().recorded_steps {
            token.write(&[tokens[step]]).unwrap();
            let mut pass = gpu.pass().unwrap();
            embedding.encode(&mut pass, token.at(0), out.at(0)).unwrap();
            pass.finish().unwrap();
            let want = base.f32(&format!("s{step}.embed")).unwrap();
            let got = out.read::<f32>();
            inexact += got.iter().zip(&want).filter(|(g, w)| g != w).count();
            elements += want.len();
            let error = rel_rms(&got, &want);
            worst = worst.max(error);
            suite.check(&format!("embed {name} s{step}"), error, UNIT_GATE);
            cases += 1;
        }
    }
    let us = best_gpu_us!(gpu, |pass| {
        for _ in 0..VISITS {
            embedding.encode(&mut pass, token.at(0), out.at(0)).unwrap();
        }
    }) / VISITS as f64;
    println!(
        "SUMMARY embedding [201024x2304 + norm]: worst rel RMS {worst:.3e} over {cases} steps, \
         {inexact}/{elements} elements differ from the golden BF16 value, {us:.1} us/call (48-chain)"
    );
}

fn unembedding_block(suite: &mut Suite, head: &Unembedding) {
    let gpu = suite.gpu;
    let hidden = gpu.alloc::<f32>(2304).unwrap();
    let logits = gpu.alloc::<f32>(head.vocab()).unwrap();
    let token = gpu.alloc::<i32>(1).unwrap();
    let (mut worst_abs, mut worst_rel, mut cases, mut wrong_argmax) = (0.0f64, 0.0f64, 0usize, 0);
    for name in NAMES {
        let base = open_base(name);
        for &step in &base.meta().recorded_steps {
            hidden
                .write(&base.f32(&format!("s{step}.hidden")).unwrap())
                .unwrap();
            let mut pass = gpu.pass().unwrap();
            head.encode(&mut pass, hidden.at(0), logits.at(0)).unwrap();
            head.encode_argmax(&mut pass, logits.at(0), token.at(0))
                .unwrap();
            pass.finish().unwrap();
            let want = base.f32(&format!("s{step}.logits")).unwrap();
            let got = logits.read::<f32>();
            let abs = max_abs_diff(&got, &want);
            worst_abs = worst_abs.max(abs);
            worst_rel = worst_rel.max(rel_rms(&got, &want));
            let want_top = want
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |b, (i, &v)| if v > b.1 { (i, v) } else { b },
                )
                .0;
            let got_top = token.read::<i32>()[0];
            if got_top as usize != want_top {
                wrong_argmax += 1;
                suite.failures.push(format!(
                    "unembed {name} s{step}: argmax {got_top}, golden {want_top}"
                ));
            }
            suite.check(&format!("unembed {name} s{step}"), abs, LOGIT_GATE);
            cases += 1;
        }
    }
    let logits_us = best_gpu_us!(gpu, |pass| {
        for _ in 0..8 {
            head.encode(&mut pass, hidden.at(0), logits.at(0)).unwrap();
        }
    }) / 8.0;
    let argmax_us = best_gpu_us!(gpu, |pass| {
        for _ in 0..8 {
            head.encode_argmax(&mut pass, logits.at(0), token.at(0))
                .unwrap();
        }
    }) / 8.0;
    println!(
        "SUMMARY unembedding [{}x2304]: worst abs diff {worst_abs:.3e}, worst rel RMS {worst_rel:.3e} over {cases} \
         steps, {wrong_argmax} argmax mismatches, {logits_us:.0} us/call, argmax {argmax_us:.1} us/call (8-chain)",
        head.vocab()
    );
}

#[test]
fn affine_blocks_match_goldens() {
    if inkling::skip_without_checkpoint("affine_blocks_match_goldens") {
        return;
    }
    let gpu = Gpu::new().expect("Metal device");
    let checkpoint = Arc::new(Checkpoint::open(&inkling::default_model_dir()).unwrap());
    let config = Config::load(&inkling::default_model_dir()).unwrap();
    let weights = Weights::new(&gpu, &checkpoint).unwrap();
    let kernels = AffineKernels::new(&gpu).unwrap();

    let module = |layer: usize, part: &str| format!("{LAYER_PREFIX}.{layer}.self_attn.{part}");
    let build = |part: &str| -> Vec<Projection> {
        (0..config.text.num_hidden_layers)
            .map(|layer| {
                Projection::new(
                    &kernels,
                    &weights,
                    &checkpoint,
                    &config,
                    &module(layer, part),
                )
                .unwrap()
            })
            .collect()
    };
    let mut suite = Suite {
        gpu: &gpu,
        layers: config.text.layer_indices(),
        projections: KINDS
            .iter()
            .map(|kind| build(&format!("{kind}_proj")))
            .collect(),
        sinks: build("sink_proj"),
        failures: Vec::new(),
    };
    assert_eq!(suite.layers.len(), VISITS);

    suite.projections_against_trace();
    suite.sink_against_mask();

    let embedding = Embedding::new(&kernels, &weights, &checkpoint, &config).unwrap();
    embedding_block(&mut suite, &embedding);
    let head = Unembedding::new(&gpu, &kernels, &weights, &checkpoint, &config).unwrap();
    unembedding_block(&mut suite, &head);
    fused_blocks(&mut suite, &weights, &kernels, &config);

    assert!(
        suite.failures.is_empty(),
        "{} failures, first: {:#?}",
        suite.failures.len(),
        &suite.failures[..suite.failures.len().min(10)]
    );
}

/// Arbitrary BF16-valued test data.
fn pattern(n: usize, seed: usize, amplitude: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = ((i * 2654435761 + seed * 40503) % 1009) as f32 / 504.5 - 1.0;
            f32::from_bits(((x * amplitude).to_bits() + 0x8000) & 0xFFFF_0000)
        })
        .collect()
}

fn upload(gpu: &Gpu, data: &[f32]) -> Buffer {
    let buffer = gpu.alloc::<f32>(data.len()).unwrap();
    buffer.write(data).unwrap();
    buffer
}

/// The fused kernels against the blocks they replace, bit for bit: the attention projections
/// in one dispatch against one dispatch each, and `o_proj` with its convolution epilogue
/// against `o_proj` followed by the standalone convolution.
fn fused_blocks(
    suite: &mut Suite,
    weights: &Weights,
    kernels: &Arc<AffineKernels>,
    config: &Config,
) {
    let gpu = suite.gpu;
    let hidden = config.text.hidden_size;
    let block_kernels = BlockKernels::new(gpu, config).unwrap();
    for layer in 0..config.text.num_hidden_layers {
        let tag = format!("fused blocks, layer {layer}");

        // o_proj + convolution, with and without a residual.
        let o = &suite.projections[5][layer];
        let conv = ShortConv::new(
            &block_kernels,
            weights,
            &format!("{LAYER_PREFIX}.{layer}.attn_sconv.conv.weight"),
            hidden,
        )
        .unwrap();
        for with_residual in [true, false] {
            let x = upload(gpu, &pattern(o.cols(), layer, 2.0));
            let residual = upload(gpu, &pattern(hidden, layer + 1, 3.0));
            let init = pattern(CONV_STATE_ROWS * hidden, layer + 2, 1.5);
            let (fused_state, separate_state) = (upload(gpu, &init), upload(gpu, &init));
            let (y_fused, y_separate) = (
                gpu.alloc::<f32>(hidden).unwrap(),
                gpu.alloc::<f32>(hidden).unwrap(),
            );
            let (out_fused, out_separate) = (
                gpu.alloc::<f32>(hidden).unwrap(),
                gpu.alloc::<f32>(hidden).unwrap(),
            );
            let residual_binding = with_residual.then(|| residual.at(0));
            let mut pass = gpu.pass().unwrap();
            o.encode_with_conv(
                &mut pass,
                x.at(0),
                y_fused.at(0),
                ConvEpilogue {
                    weight: conv.weight(),
                    state: fused_state.at(0),
                    residual: residual_binding,
                    out: out_fused.at(0),
                },
            )
            .unwrap();
            o.encode(&mut pass, x.at(0), y_separate.at(0)).unwrap();
            conv.encode(
                &mut pass,
                y_separate.at(0),
                separate_state.at(0),
                residual_binding,
                Precision::Fp32,
                out_separate.at(0),
            )
            .unwrap();
            pass.finish().unwrap();
            for (what, a, b) in [
                ("o_proj", y_fused.read::<f32>(), y_separate.read::<f32>()),
                ("conv", out_fused.read(), out_separate.read()),
                ("state", fused_state.read(), separate_state.read()),
            ] {
                if a != b {
                    suite
                        .failures
                        .push(format!("{tag}: {what} differs (residual {with_residual})"));
                }
            }
        }

        // The attention projections: q, k, v, r, gate, sink over three input rows.
        let parts_of = [
            (&suite.projections[0][layer], 0, 0),
            (&suite.projections[1][layer], 1, 3072),
            (&suite.projections[2][layer], 2, 4096),
            (&suite.projections[3][layer], 0, 5120),
            (&suite.projections[4][layer], 1, 5504),
            (&suite.sinks[layer], 2, 8576),
        ];
        let parts: Vec<FusedPart> = parts_of
            .iter()
            .map(|&(projection, input_row, output_offset)| FusedPart {
                projection,
                input_row,
                output_offset,
                conv: None,
            })
            .collect();
        let fused = FusedProjections::new(kernels, weights, &parts).unwrap();
        let x = upload(gpu, &pattern(3 * hidden, layer + 3, 2.0));
        let y = gpu.alloc::<f32>(8600).unwrap();
        let separate: Vec<Buffer> = parts_of
            .iter()
            .map(|(p, _, _)| gpu.alloc::<f32>(p.rows()).unwrap())
            .collect();
        let mut pass = gpu.pass().unwrap();
        fused.encode(&mut pass, x.at(0), y.at(0), None).unwrap();
        for ((p, input_row, _), out) in parts_of.iter().zip(&separate) {
            p.encode(&mut pass, x.at(input_row * hidden * 4), out.at(0))
                .unwrap();
        }
        pass.finish().unwrap();
        let fused_out = y.read::<f32>();
        for ((p, _, offset), out) in parts_of.iter().zip(&separate) {
            if fused_out[*offset..*offset + p.rows()] != out.read::<f32>()[..] {
                suite
                    .failures
                    .push(format!("{tag}: fused projection at {offset} differs"));
            }
        }

        // Sliding layers: the k and v convolutions as epilogues of the projections.
        let conv_of = |name: &str| {
            ShortConv::new(
                &block_kernels,
                weights,
                &format!("{LAYER_PREFIX}.{layer}.self_attn.{name}.conv.weight"),
                1024,
            )
        };
        let (Ok(conv_k), Ok(conv_v)) = (conv_of("k_sconv"), conv_of("v_sconv")) else {
            continue;
        };
        let (k, v) = (&suite.projections[1][layer], &suite.projections[2][layer]);
        let parts = [
            FusedPart {
                projection: k,
                input_row: 0,
                output_offset: 0,
                conv: Some((KvKind::K, conv_k.weight())),
            },
            FusedPart {
                projection: v,
                input_row: 1,
                output_offset: 1024,
                conv: Some((KvKind::V, conv_v.weight())),
            },
        ];
        let fused = FusedProjections::new(kernels, weights, &parts).unwrap();
        let x = upload(gpu, &pattern(2 * hidden, layer + 4, 2.0));
        let init_k = pattern(CONV_STATE_ROWS * 1024, layer + 5, 1.5);
        let init_v = pattern(CONV_STATE_ROWS * 1024, layer + 6, 1.5);
        let states: Vec<Buffer> = [&init_k, &init_v, &init_k, &init_v]
            .iter()
            .map(|init| upload(gpu, init))
            .collect();
        let y = gpu.alloc::<f32>(2048).unwrap();
        let outs: Vec<Buffer> = (0..4).map(|_| gpu.alloc::<f32>(1024).unwrap()).collect();
        let y_separate = [
            gpu.alloc::<f32>(1024).unwrap(),
            gpu.alloc::<f32>(1024).unwrap(),
        ];
        let mut pass = gpu.pass().unwrap();
        fused
            .encode(
                &mut pass,
                x.at(0),
                y.at(0),
                Some(KvConvIo {
                    k_state: states[0].at(0),
                    v_state: states[1].at(0),
                    k_out: outs[0].at(0),
                    v_out: outs[1].at(0),
                }),
            )
            .unwrap();
        for (i, (projection, conv)) in [(k, &conv_k), (v, &conv_v)].into_iter().enumerate() {
            projection
                .encode(&mut pass, x.at(i * hidden * 4), y_separate[i].at(0))
                .unwrap();
            conv.encode(
                &mut pass,
                y_separate[i].at(0),
                states[2 + i].at(0),
                None,
                Precision::Bf16,
                outs[2 + i].at(0),
            )
            .unwrap();
        }
        pass.finish().unwrap();
        for (what, a, b) in [
            ("k conv", outs[0].read::<f32>(), outs[2].read::<f32>()),
            ("v conv", outs[1].read(), outs[3].read()),
            ("k state", states[0].read(), states[2].read()),
            ("v state", states[1].read(), states[3].read()),
        ] {
            if a != b {
                suite
                    .failures
                    .push(format!("{tag}: fused {what} epilogue differs"));
            }
        }
    }
}
