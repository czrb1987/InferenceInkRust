//! Router and experts against the goldens (T202): all recorded steps of the three base
//! prompts, 48 visits chained in one pass per case.

use std::sync::Arc;

use inkling::config::Config;
use inkling::golden::{rel_rms, visit_key, Golden};
use inkling::gpu::{Buffer, Gpu, Weights};
use inkling::model::blocks::{BlockKernels, Precision, ShortConv, CONV_STATE_ROWS};
use inkling::model::experts::{ConvTail, ExpertKernels, Experts, Router};
use inkling::weights::Checkpoint;

const NAMES: [&str; 3] = ["fridge", "merge", "riddle"];
const VISITS: usize = 48;
const UNIT_GATE: f64 = 0.005;
const WEIGHT_TOLERANCE: f32 = 1e-3;
/// Time of the MLX prototype for one visit's expert step (SPEC section 1).
const PROTOTYPE_MICROS: f64 = 234.0;
const TIMED_RUNS: usize = 7;

/// GPU buffers of one visit: the input, and the routing and output of both runs (the
/// engine's own routing).
struct VisitBuffers {
    x: Buffer,
    engine_indices: Buffer,
    engine_weights: Buffer,
    engine_out: Buffer,
    /// The convolution tail: fused into the experts, and the standalone block as its oracle.
    conv_state: Buffer,
    conv_out: Buffer,
    reference_state: Buffer,
    reference_out: Buffer,
    residual: Buffer,
}

impl VisitBuffers {
    fn new(gpu: &Gpu, hidden: usize, top_k: usize) -> Self {
        Self {
            x: gpu.alloc::<f32>(hidden).unwrap(),
            engine_indices: gpu.alloc::<i32>(top_k).unwrap(),
            engine_weights: gpu.alloc::<f32>(top_k).unwrap(),
            engine_out: gpu.alloc::<f32>(hidden).unwrap(),
            conv_state: gpu.alloc::<f32>(CONV_STATE_ROWS * hidden).unwrap(),
            conv_out: gpu.alloc::<f32>(hidden).unwrap(),
            reference_state: gpu.alloc::<f32>(CONV_STATE_ROWS * hidden).unwrap(),
            reference_out: gpu.alloc::<f32>(hidden).unwrap(),
            residual: gpu.alloc::<f32>(hidden).unwrap(),
        }
    }
}

#[derive(Default)]
struct Summary {
    cases: usize,
    visits: usize,
    identical_routing: usize,
    worst_extra_experts: usize,
    differing: Vec<String>,
    worst_weight_diff: f32,
    worst_engine_rms: f64,
    worst_engine_rms_all: f64,
    worst_conv: f64,
    worst_nvfp4: f64,
    worst_mxfp8: f64,
}

fn is_mxfp8(layer: usize) -> bool {
    (20..24).contains(&layer)
}

#[test]
fn router_and_experts_match_goldens() {
    if inkling::skip_without_checkpoint("router_and_experts_match_goldens") {
        return;
    }
    let gpu = Gpu::new().expect("Metal device");
    let model_dir = inkling::default_model_dir();
    let config = Config::load(&model_dir).unwrap();
    let checkpoint = Arc::new(Checkpoint::open(&model_dir).unwrap());
    let weights = Weights::new(&gpu, &checkpoint).unwrap();
    let kernels = ExpertKernels::new(&gpu, &config).unwrap();
    let layers = config.text.layer_indices();
    assert_eq!(layers.len(), VISITS);
    let hidden = config.text.hidden_size;
    let top_k = kernels.top_k();

    let routers: Vec<Router> = (0..config.text.num_hidden_layers)
        .map(|l| Router::new(&gpu, &kernels, &weights, l).unwrap())
        .collect();
    let experts: Vec<Experts> = (0..config.text.num_hidden_layers)
        .map(|l| Experts::new(&gpu, &kernels, &weights, &config, l).unwrap())
        .collect();
    let block_kernels = BlockKernels::new(&gpu, &config).unwrap();
    let convs: Vec<ShortConv> = (0..config.text.num_hidden_layers)
        .map(|l| {
            ShortConv::new(
                &block_kernels,
                &weights,
                &format!("language_model.model.layers.{l}.mlp_sconv.conv.weight"),
                hidden,
            )
            .unwrap()
        })
        .collect();
    let visits: Vec<VisitBuffers> = (0..VISITS)
        .map(|_| VisitBuffers::new(&gpu, hidden, top_k))
        .collect();

    let mut summary = Summary::default();
    for name in NAMES {
        let golden =
            Golden::open(&inkling::golden_dir().join(format!("{name}.safetensors"))).unwrap();
        for &step in &golden.meta().recorded_steps {
            let key = |v: usize, field: &str| visit_key(step, v, field);
            for (v, buffers) in visits.iter().enumerate() {
                buffers
                    .x
                    .write(&golden.f32(&key(v, "mlp_in")).unwrap())
                    .unwrap();
                // Same arbitrary convolution state and residual for the fused tail and the
                // standalone convolution that serves as its oracle.
                let init: Vec<f32> = (0..CONV_STATE_ROWS * hidden)
                    .map(|i| ((i * 7 + v * 13 + step) % 211) as f32 / 105.0 - 1.0)
                    .collect();
                let residual: Vec<f32> = (0..hidden)
                    .map(|i| ((i * 5 + v) % 97) as f32 / 48.0 - 1.0)
                    .collect();
                for state in [&buffers.conv_state, &buffers.reference_state] {
                    state.write(&init).unwrap();
                }
                buffers.residual.write(&residual).unwrap();
            }

            let mut pass = gpu.pass().unwrap();
            for (v, b) in visits.iter().enumerate() {
                let layer = layers[v];
                let selection = routers[layer]
                    .encode(
                        &mut pass,
                        b.x.at(0),
                        b.engine_indices.at(0),
                        b.engine_weights.at(0),
                    )
                    .unwrap();
                experts[layer]
                    .encode(
                        &mut pass,
                        b.x.at(0),
                        selection,
                        b.engine_out.at(0),
                        ConvTail {
                            weight: convs[layer].weight(),
                            state: b.conv_state.at(0),
                            residual: b.residual.at(0),
                            out: b.conv_out.at(0),
                        },
                    )
                    .unwrap();
            }
            pass.finish().unwrap();
            let mut pass = gpu.pass().unwrap();
            for (v, b) in visits.iter().enumerate() {
                convs[layers[v]]
                    .encode(
                        &mut pass,
                        b.engine_out.at(0),
                        b.reference_state.at(0),
                        Some(b.residual.at(0)),
                        Precision::Bf16,
                        b.reference_out.at(0),
                    )
                    .unwrap();
            }
            pass.finish().unwrap();

            summary.cases += 1;
            for (v, b) in visits.iter().enumerate() {
                // The fused convolution tail is the standalone block, bit for bit.
                summary.worst_conv = summary.worst_conv.max(rel_rms(
                    &b.conv_out.read::<f32>(),
                    &b.reference_out.read::<f32>(),
                ));
                summary.worst_conv = summary.worst_conv.max(rel_rms(
                    &b.conv_state.read::<f32>(),
                    &b.reference_state.read::<f32>(),
                ));
                let want_out = golden.f32(&key(v, "mlp_out")).unwrap();
                let want_idx = golden.i32(&key(v, "route_idx")).unwrap();
                let want_w = golden.f32(&key(v, "route_w")).unwrap();
                let got_idx = b.engine_indices.read::<i32>();
                let got_w = b.engine_weights.read::<f32>();

                let missing = want_idx.iter().filter(|e| !got_idx.contains(e)).count();
                summary.visits += 1;
                for (i, e) in got_idx.iter().enumerate() {
                    if let Some(j) = want_idx.iter().position(|w| w == e) {
                        summary.worst_weight_diff =
                            summary.worst_weight_diff.max((got_w[i] - want_w[j]).abs());
                    }
                }
                let engine_rms = rel_rms(&b.engine_out.read::<f32>(), &want_out);
                summary.worst_engine_rms_all = summary.worst_engine_rms_all.max(engine_rms);
                if missing == 0 {
                    summary.identical_routing += 1;
                    summary.worst_engine_rms = summary.worst_engine_rms.max(engine_rms);
                    let family = if is_mxfp8(layers[v]) {
                        &mut summary.worst_mxfp8
                    } else {
                        &mut summary.worst_nvfp4
                    };
                    *family = family.max(engine_rms);
                } else {
                    summary.worst_extra_experts = summary.worst_extra_experts.max(missing);
                    summary.differing.push(format!(
                        "{name} s{step} v{v} (layer {}): {missing} expert(s), mlp_out rms {engine_rms:.4}",
                        layers[v]
                    ));
                }
            }
        }
    }

    // Timing: the last case's routing, 48 visits (router + experts) in one pass.
    let timed = |with_experts: bool| -> f64 {
        let mut micros: Vec<f64> = (0..=TIMED_RUNS)
            .map(|_| {
                let mut pass = gpu.pass().unwrap();
                for (v, b) in visits.iter().enumerate() {
                    let layer = layers[v];
                    let selection = routers[layer]
                        .encode(
                            &mut pass,
                            b.x.at(0),
                            b.engine_indices.at(0),
                            b.engine_weights.at(0),
                        )
                        .unwrap();
                    if with_experts {
                        experts[layer]
                            .encode(
                                &mut pass,
                                b.x.at(0),
                                selection,
                                b.engine_out.at(0),
                                ConvTail {
                                    weight: convs[layer].weight(),
                                    state: b.conv_state.at(0),
                                    residual: b.residual.at(0),
                                    out: b.conv_out.at(0),
                                },
                            )
                            .unwrap();
                    }
                }
                pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / VISITS as f64
            })
            .skip(1) // the first run pays page faults on the weights
            .collect();
        micros.sort_by(f64::total_cmp);
        micros[0]
    };
    let router_micros = timed(false);
    let total_micros = timed(true);

    println!(
        "experts: {} cases x {VISITS} visits; routing identical in {}/{} visits, worst {} \
         expert(s) different, worst route_w diff {:.2e}",
        summary.cases,
        summary.identical_routing,
        summary.visits,
        summary.worst_extra_experts,
        summary.worst_weight_diff
    );
    for line in &summary.differing {
        println!("  routing differs: {line}");
    }
    println!(
        "experts: fused convolution tail vs the standalone block, worst rel RMS {:.1e}",
        summary.worst_conv
    );
    println!(
        "experts: mlp_out rms, engine routing (identical-routing visits) {:.5}, (all visits) \
         {:.5}; (NVFP4 {:.5}, MXFP8 {:.5})",
        summary.worst_engine_rms,
        summary.worst_engine_rms_all,
        summary.worst_nvfp4,
        summary.worst_mxfp8
    );
    println!(
        "experts: {total_micros:.1} us per visit (router + experts, best of {TIMED_RUNS}, \
         48-visit chain; router alone {router_micros:.1} us; MLX prototype {PROTOTYPE_MICROS} us \
         without router); other GPU jobs may add noise"
    );

    let identical = summary.identical_routing as f64 / summary.visits as f64;
    assert!(
        identical >= 0.99,
        "routing identical in {identical:.4} of visits"
    );
    assert!(
        summary.worst_extra_experts <= 1,
        "a visit differs in more than one expert"
    );
    assert!(
        summary.worst_weight_diff <= WEIGHT_TOLERANCE,
        "route weights"
    );
    assert!(summary.worst_engine_rms <= UNIT_GATE, "engine routing rms");
    assert!(
        summary.worst_conv == 0.0,
        "fused convolution tail differs from ShortConv"
    );
}
