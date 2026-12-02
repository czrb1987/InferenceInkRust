//! The input-dependent short convolution of the global layers against the reference traces
//! (all three prompts, every recorded step, every global visit, k and v), plus the state it
//! leaves behind and its cost over a 48-call chain.

use std::sync::Arc;

use inkling::config::Config;
use inkling::golden::{rel_rms, visit_key, Golden};
use inkling::gpu::{Buffer, Gpu, Weights};
use inkling::model::affine::AffineKernels;
use inkling::model::blocks::CONV_STATE_ROWS;
use inkling::model::dynconv::{DynConv, DynConvKernel};
use inkling::weights::Checkpoint;

/// SPEC section 4, "Unit".
const GATE: f64 = 0.005;
const NAMES: [&str; 3] = ["fridge", "merge", "riddle"];
const CHAIN: usize = 48;

fn upload(gpu: &Gpu, data: &[f32]) -> Buffer {
    let buffer = gpu.alloc::<f32>(data.len()).unwrap();
    buffer.write(data).unwrap();
    buffer
}

#[test]
fn dynamic_convolution_matches_the_reference() {
    if inkling::skip_without_checkpoint("dynamic_convolution_matches_the_reference") {
        return;
    }
    let gpu = Gpu::new().expect("Metal device");
    let dir = inkling::default_model_dir();
    let config = Config::load(&dir).unwrap();
    let checkpoint = Arc::new(Checkpoint::open(&dir).unwrap());
    let weights = Weights::new(&gpu, &checkpoint).unwrap();
    let affine = AffineKernels::new(&gpu).unwrap();
    let kernel = DynConvKernel::new(&gpu).unwrap();
    let text = &config.text;
    let layers = text.layer_indices();
    let global: Vec<usize> = (0..text.num_hidden_layers)
        .filter(|&l| !text.layer_is_sliding(l))
        .collect();
    assert_eq!(global.len(), 4, "the reference has four global layers");

    let convs: Vec<[DynConv; 2]> = global
        .iter()
        .map(|&layer| {
            ["k_sconv", "v_sconv"].map(|name| {
                DynConv::new(
                    &kernel,
                    &affine,
                    &weights,
                    &checkpoint,
                    &config,
                    &format!("language_model.model.layers.{layer}.self_attn.{name}"),
                )
                .unwrap()
            })
        })
        .collect();

    let channels = text.num_key_value_heads * text.head_dim;
    let (mut worst, mut state_worst, mut cases, mut exact) = (0.0f64, 0.0f64, 0usize, 0usize);
    let mut first_case = None;
    for name in NAMES {
        let trace =
            Golden::open_tensors(&inkling::golden_dir().join(format!("{name}.trace.safetensors")))
                .unwrap();
        for step in [0usize, 1, 2, 3, 24, 25, 29, 30, 32, 37, 38, 45, 46] {
            for (visit, &layer) in layers.iter().enumerate() {
                let Some(index) = global.iter().position(|&g| g == layer) else {
                    continue;
                };
                for (n, conv) in convs[index].iter().enumerate() {
                    let key = |field: &str| visit_key(step, visit, &format!("dsconv{n}.{field}"));
                    if !trace.has(&key("out")) {
                        continue;
                    }
                    let x = trace.f32(&key("x")).unwrap();
                    let dynamic = trace.f32(&key("dynamic")).unwrap();
                    let state = trace.f32(&key("state")).unwrap();
                    let want = trace.f32(&key("out")).unwrap();
                    assert_eq!(state.len(), CONV_STATE_ROWS * channels);

                    let (x_buffer, dynamic_buffer) = (upload(&gpu, &x), upload(&gpu, &dynamic));
                    let (state_buffer, out) =
                        (upload(&gpu, &state), gpu.alloc::<f32>(channels).unwrap());
                    let taps = gpu.alloc::<f32>(text.num_key_value_heads * 4).unwrap();
                    let mut pass = gpu.pass().unwrap();
                    conv.weight_projection()
                        .encode(&mut pass, dynamic_buffer.at(0), taps.at(0))
                        .unwrap();
                    conv.encode(
                        &mut pass,
                        taps.at(0),
                        x_buffer.at(0),
                        state_buffer.at(0),
                        out.at(0),
                    )
                    .unwrap();
                    pass.finish().unwrap();

                    let got = out.read::<f32>();
                    let error = rel_rms(&got, &want);
                    worst = worst.max(error);
                    exact += usize::from(got == want);
                    cases += 1;
                    first_case.get_or_insert((name, step, visit));
                    assert!(
                        error <= GATE,
                        "{name} s{step} v{visit} dsconv{n}: rel RMS {error:.3e} exceeds {GATE}"
                    );

                    // The state advances by one row: [s1, s2, x].
                    let advanced = state_buffer.read::<f32>();
                    let expected: Vec<f32> = state[channels..].iter().chain(&x).copied().collect();
                    state_worst = state_worst.max(rel_rms(&advanced, &expected));
                }
            }
        }
    }
    // The k and v convolutions in one dispatch equal two single dispatches bit for bit, outputs and states.
    {
        let (mut compared, mut x_data) = (0usize, 0usize);
        let trace =
            Golden::open_tensors(&inkling::golden_dir().join("fridge.trace.safetensors")).unwrap();
        for step in [0usize, 1, 2, 3, 24, 25, 29] {
            for (visit, &layer) in layers.iter().enumerate() {
                let Some(index) = global.iter().position(|&g| g == layer) else {
                    continue;
                };
                let key =
                    |n: usize, field: &str| visit_key(step, visit, &format!("dsconv{n}.{field}"));
                if !trace.has(&key(1, "out")) {
                    continue;
                }
                let load = |n: usize| {
                    (
                        upload(&gpu, &trace.f32(&key(n, "x")).unwrap()),
                        upload(&gpu, &trace.f32(&key(n, "state")).unwrap()),
                        upload(&gpu, &trace.f32(&key(n, "dynamic")).unwrap()),
                    )
                };
                let taps = |n: usize, dynamic: &Buffer| {
                    let taps = gpu.alloc::<f32>(text.num_key_value_heads * 4).unwrap();
                    let mut pass = gpu.pass().unwrap();
                    convs[index][n]
                        .weight_projection()
                        .encode(&mut pass, dynamic.at(0), taps.at(0))
                        .unwrap();
                    pass.finish().unwrap();
                    taps
                };
                let (xk, sk, dk) = load(0);
                let (xv, sv, dv) = load(1);
                let (tk, tv) = (taps(0, &dk), taps(1, &dv));
                let (ok, ov) = (
                    gpu.alloc::<f32>(channels).unwrap(),
                    gpu.alloc::<f32>(channels).unwrap(),
                );
                let mut pass = gpu.pass().unwrap();
                convs[index][0]
                    .encode(&mut pass, tk.at(0), xk.at(0), sk.at(0), ok.at(0))
                    .unwrap();
                convs[index][1]
                    .encode(&mut pass, tv.at(0), xv.at(0), sv.at(0), ov.at(0))
                    .unwrap();
                pass.finish().unwrap();
                let (xk2, sk2, _) = load(0);
                let (xv2, sv2, _) = load(1);
                let (pk, pv) = (
                    gpu.alloc::<f32>(channels).unwrap(),
                    gpu.alloc::<f32>(channels).unwrap(),
                );
                let mut pass = gpu.pass().unwrap();
                convs[index][0]
                    .encode_pair(
                        &mut pass,
                        &convs[index][1],
                        [tk.at(0), xk2.at(0), sk2.at(0), pk.at(0)],
                        [tv.at(0), xv2.at(0), sv2.at(0), pv.at(0)],
                    )
                    .unwrap();
                pass.finish().unwrap();
                assert_eq!(
                    ok.read::<f32>(),
                    pk.read::<f32>(),
                    "k out, s{step} v{visit}"
                );
                assert_eq!(
                    ov.read::<f32>(),
                    pv.read::<f32>(),
                    "v out, s{step} v{visit}"
                );
                assert_eq!(
                    sk.read::<f32>(),
                    sk2.read::<f32>(),
                    "k state, s{step} v{visit}"
                );
                assert_eq!(
                    sv.read::<f32>(),
                    sv2.read::<f32>(),
                    "v state, s{step} v{visit}"
                );
                compared += 1;
                x_data += xk.read::<f32>().len();
            }
        }
        assert!(
            compared > 0 && x_data > 0,
            "no k/v pair found in the traces"
        );
    }
    assert!(cases > 0, "no dynamic convolution case found in the traces");
    assert_eq!(state_worst, 0.0, "the convolution state must shift exactly");

    // Cost: one global layer's pair of convolutions, 48 calls in one pass.
    let x = upload(&gpu, &vec![0.5; channels]);
    let dynamic = upload(&gpu, &vec![0.01; text.hidden_size]);
    let state = upload(&gpu, &vec![0.1; CONV_STATE_ROWS * channels]);
    let out = gpu.alloc::<f32>(channels).unwrap();
    let taps = gpu.alloc::<f32>(text.num_key_value_heads * 4).unwrap();
    let micros = (0..5)
        .map(|_| {
            let mut pass = gpu.pass().unwrap();
            for _ in 0..CHAIN {
                convs[0][0]
                    .weight_projection()
                    .encode(&mut pass, dynamic.at(0), taps.at(0))
                    .unwrap();
                convs[0][0]
                    .encode(&mut pass, taps.at(0), x.at(0), state.at(0), out.at(0))
                    .unwrap();
            }
            pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / CHAIN as f64
        })
        .fold(f64::INFINITY, f64::min);
    println!(
        "dynconv: {cases} cases ({exact} bit-exact), worst rel RMS {worst:.3e} (gate {GATE}), \
         {micros:.2} us per call (projection + convolution, {CHAIN}-call chain)"
    );
}
